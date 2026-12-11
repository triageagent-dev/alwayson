package avatar

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/rs/zerolog"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/triageagent-dev/alwayson/internal/llm"
)

type recall struct {
	Query string   `json:"query" jsonschema:"what to recall"`
	Limit int      `json:"limit,omitempty"`
	Tags  []string `json:"tags,omitempty"`
}

type fakeBrain struct {
	mu    sync.Mutex
	calls []map[string]any
	reply string
}

func (f *fakeBrain) SystemPrompt(context.Context) string { return "you watch a cluster" }

func (f *fakeBrain) ToolDecls() []llm.ToolDecl {
	s, err := jsonschema.For[recall](nil)
	if err != nil {
		panic(err)
	}
	return []llm.ToolDecl{{Name: "recall_memory", Description: "Recall notes.", Schema: s}, {Name: "bad.name"}}
}

func (f *fakeBrain) CallTool(_ context.Context, _ string, args map[string]any) map[string]any {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, args)
	return map[string]any{"notes": f.reply}
}

type fakeRunway struct {
	mu      sync.Mutex
	seen    []string
	created sessionRequest
	fail    bool
}

func (f *fakeRunway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.seen = append(f.seen, r.Method+" "+r.URL.Path+" "+strings.TrimPrefix(r.Header.Get("Authorization"), "Bearer "))
	switch {
	case r.Method == http.MethodPost && r.URL.Path == "/v1/realtime_sessions":
		_ = json.NewDecoder(r.Body).Decode(&f.created)
		_, _ = w.Write([]byte(`{"id":"s1"}`))
	case strings.HasPrefix(r.URL.Path, "/v1/avatars/"):
		_, _ = w.Write([]byte(`{"personality":"You are Mia."}`))
	case r.Method == http.MethodGet:
		if f.fail {
			_, _ = w.Write([]byte(`{"status":"FAILED","failure":"no credits"}`))
			return
		}
		_, _ = w.Write([]byte(`{"status":"READY","sessionKey":"sk"}`))
	case strings.HasSuffix(r.URL.Path, "/consume"):
		_, _ = w.Write([]byte(`{"url":"wss://room","token":"browser"}`))
	case strings.HasSuffix(r.URL.Path, "/connect_backend"):
		_, _ = w.Write([]byte(`{"url":"wss://room","token":"backend"}`))
	}
}

func (f *fakeRunway) requests() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.seen...)
}

func newTest(t *testing.T, rw *fakeRunway, brain *fakeBrain) (*Service, *map[string]handler, *int) {
	t.Helper()
	srv := httptest.NewServer(rw)
	t.Cleanup(srv.Close)
	s, err := New(Options{Avatar: "preset:cat-character", Secret: "secret", Tools: []string{"*"}, Brain: brain, Log: zerolog.Nop()})
	require.NoError(t, err)
	s.runway.base, s.runway.poll = srv.URL, time.Millisecond
	tools := map[string]handler{}
	left := 0
	s.join = func(c roomCreds, h map[string]handler, _ func()) (func(), error) {
		assert.Equal(t, "backend", c.Token)
		for k, v := range h {
			tools[k] = v
		}
		return func() { left++ }, nil
	}
	return s, &tools, &left
}

func TestACall(t *testing.T) {
	rw, brain := &fakeRunway{}, &fakeBrain{reply: "all quiet"}
	s, tools, left := newTest(t, rw, brain)

	call, err := s.Start(context.Background())
	require.NoError(t, err)
	assert.Equal(t, Call{SessionID: "s1", URL: "wss://room", Token: "browser", MaxSeconds: 300}, call)

	assert.Equal(t, avatarRef{Type: "runway-preset", PresetID: "cat-character"}, rw.created.Avatar)
	assert.Equal(t, 300, rw.created.MaxDuration)
	assert.Contains(t, rw.created.Personality, "you watch a cluster")
	require.Len(t, rw.created.Tools, 2, "the bad name is left out, end_call added")
	got := rw.created.Tools[0]
	assert.Equal(t, "backend_rpc", got.Type)
	assert.Equal(t, 8, got.TimeoutSeconds)
	require.Len(t, got.Parameters, 3)
	assert.Equal(t, Param{Type: "integer", Name: "limit", Description: "limit"}, got.Parameters[0])
	assert.Equal(t, Param{Type: "string", Name: "query", Description: "what to recall", Required: true}, got.Parameters[1])
	assert.Equal(t, Param{Type: "array", Name: "tags", Description: "tags", Items: &Item{Type: "string"}}, got.Parameters[2])
	assert.Equal(t, "client_event", rw.created.Tools[1].Type)
	assert.Contains(t, rw.requests(), "POST /v1/realtime_sessions/s1/consume sk")

	reply, err := (*tools)["recall_memory"](`{"query":"checkout","other":"x"}`)
	require.NoError(t, err)
	assert.JSONEq(t, `{"notes":"all quiet"}`, reply)
	assert.Equal(t, map[string]any{"query": "checkout"}, brain.calls[0], "only declared arguments reach the tool")

	_, err = s.Start(context.Background())
	assert.ErrorIs(t, err, ErrBusy)

	s.Stop("other")
	assert.Equal(t, 0, *left)
	s.Stop("s1")
	assert.Equal(t, 1, *left)
	assert.Contains(t, rw.requests(), "DELETE /v1/realtime_sessions/s1 secret")

	_, err = s.Start(context.Background())
	require.NoError(t, err)
	s.Close()
}

func TestAFailedStartFreesTheCall(t *testing.T) {
	rw := &fakeRunway{fail: true}
	s, _, _ := newTest(t, rw, &fakeBrain{})
	_, err := s.Start(context.Background())
	require.ErrorContains(t, err, "no credits")
	assert.Contains(t, rw.requests(), "DELETE /v1/realtime_sessions/s1 secret")
	rw.fail = false
	_, err = s.Start(context.Background())
	require.NoError(t, err)
	s.Close()
}

func TestALongReplyIsCut(t *testing.T) {
	s, tools, _ := newTest(t, &fakeRunway{}, &fakeBrain{reply: strings.Repeat("é", maxReply)})
	_, err := s.Start(context.Background())
	require.NoError(t, err)
	defer s.Close()
	reply, err := (*tools)["recall_memory"](`{"query":"x"}`)
	require.NoError(t, err)
	assert.LessOrEqual(t, len(reply), maxReply)
	assert.True(t, strings.HasSuffix(reply, truncated))
}

func TestRunwaysLimits(t *testing.T) {
	wide := &jsonschema.Schema{Type: "object", Properties: map[string]*jsonschema.Schema{}, Required: []string{"z"}}
	for i := range 25 {
		wide.Properties[fmt.Sprintf("a%02d", i)] = &jsonschema.Schema{Type: "string", Description: strings.Repeat("é", 2000)}
	}
	wide.Properties["z"] = &jsonschema.Schema{Type: "string"}
	for i := range 30 {
		wide.Properties["z"].Enum = append(wide.Properties["z"].Enum, fmt.Sprint(i))
	}
	decls := []llm.ToolDecl{{Name: "xray_forget"}, {Name: "gh_get_me"}}
	for i := range 30 {
		decls = append(decls, llm.ToolDecl{Name: fmt.Sprintf("k8s_pods_%02d", i), Schema: wide})
	}
	decls = append(decls, llm.ToolDecl{Name: "get_health"}, llm.ToolDecl{Name: "k8s_events_list"})

	got := manifest(decls, []string{"get_*", "*_events_list", "k8s_pods_*"})
	require.Len(t, got, maxTools)
	assert.Equal(t, "get_health", got[0].Name, "in the order of the patterns")
	assert.Equal(t, "k8s_events_list", got[1].Name)
	assert.Equal(t, endCallTool, got[len(got)-1].Name)
	for _, tool := range got {
		assert.NotContains(t, []string{"xray_forget", "gh_get_me"}, tool.Name, "only what is named")
	}
	p := got[2].Parameters
	require.Len(t, p, maxParams)
	assert.Equal(t, "z", p[0].Name, "the required one stays")
	assert.Len(t, p[0].Enum, maxEnum)
	assert.Len(t, []rune(p[1].Description), maxText)

	assert.Len(t, manifest([]llm.ToolDecl{{Name: "forget"}, {Name: "get_issues"}}, DefaultTools), 2)
}

func TestRunwaysArguments(t *testing.T) {
	want := map[string]any{"query": "checkout"}
	for _, payload := range []string{
		`{"query":"checkout"}`,
		`{"tool":"recall_memory","args":{"query":"checkout"}}`,
		`"{\"tool\":\"recall_memory\",\"args\":{\"query\":\"checkout\"}}"`,
	} {
		got, err := decodeArgs(payload)
		require.NoError(t, err, payload)
		assert.Equal(t, want, got, payload)
	}
	for _, payload := range []string{"", `{"args":null}`, `{}`} {
		got, err := decodeArgs(payload)
		require.NoError(t, err, payload)
		assert.NotNil(t, got)
	}
	_, err := decodeArgs("not json")
	assert.Error(t, err)

	brain := &fakeBrain{}
	s, tools, _ := newTest(t, &fakeRunway{}, brain)
	_, err = s.Start(context.Background())
	require.NoError(t, err)
	defer s.Close()
	_, err = (*tools)["recall_memory"](`{"tool":"recall_memory","args":{"query":"checkout"}}`)
	require.NoError(t, err)
	assert.Equal(t, want, brain.calls[0], "the arguments reach the tool")
}

func TestHeardNamesAndOwnPersonality(t *testing.T) {
	rw, brain := &fakeRunway{}, &fakeBrain{}
	s, tools, _ := newTest(t, rw, brain)
	s.o.Avatar = "9fc66a67-a624-4dc4-bfb0-01b65c44f2fa"
	s.o.Names = func(context.Context) []string { return []string{"ego", "kagent-controller", "ax-pool", "axpool"} }
	_, err := s.Start(context.Background())
	require.NoError(t, err)
	defer s.Close()

	assert.True(t, strings.HasPrefix(rw.created.Personality, "You are Mia.\n\n"), "the character keeps its own")
	assert.Contains(t, rw.created.Personality, "kagent-controller")
	assert.Contains(t, rw.created.Personality, "you watch a cluster")

	for heard, want := range map[string]string{"k-agent-controller": "kagent-controller", "K Agent Controller": "kagent-controller", "AxPool": "AxPool", "nothing": "nothing"} {
		args := map[string]any{"name": heard}
		spell(args, s.o.Names(context.Background()))
		assert.Equal(t, want, args["name"], heard)
	}
	_, err = (*tools)["recall_memory"](`{"tool":"recall_memory","args":{"query":"x"}}`)
	require.NoError(t, err)
}

func TestASearchGetsTheServiceMap(t *testing.T) {
	brain := &searchBrain{}
	s, tools, _ := newTest(t, &fakeRunway{}, &fakeBrain{})
	s.o.Brain, s.o.Map = brain, "abox-services"
	_, err := s.Start(context.Background())
	require.NoError(t, err)
	defer s.Close()
	_, err = (*tools)["xray_search_graph"](`{"args":{"query":"kagent"}}`)
	require.NoError(t, err)
	assert.Equal(t, map[string]any{"query": "kagent", "map": "abox-services"}, brain.calls[0])
}

type searchBrain struct{ fakeBrain }

func (*searchBrain) ToolDecls() []llm.ToolDecl {
	return []llm.ToolDecl{{Name: "xray_search_graph", Schema: &jsonschema.Schema{Type: "object", Properties: map[string]*jsonschema.Schema{
		"query": {Type: "string"}, "map": {Type: "string"},
	}}}}
}
