package ui

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"github.com/triageagent-dev/alwayson/internal/chat"
	"github.com/triageagent-dev/alwayson/internal/filter"
	"github.com/triageagent-dev/alwayson/internal/issue"
	"github.com/triageagent-dev/alwayson/internal/llm"
	mcpserver "github.com/triageagent-dev/alwayson/internal/mcp/server"
	"github.com/triageagent-dev/alwayson/internal/observe"
	"github.com/triageagent-dev/alwayson/internal/usage"
	"google.golang.org/genai"
)

type fakeTools struct {
	mu   sync.Mutex
	args map[string]any
	name string
}

func (f *fakeTools) Call(_ context.Context, name string, args map[string]any) (map[string]any, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.name, f.args = name, args
	if name == "get_health" {
		return map[string]any{"health": []map[string]any{{"workspace": "trial", "summary": "ok"}}}, nil
	}
	return map[string]any{"issues": []map[string]any{}, "total": 0}, nil
}

type services []observe.ServiceRecord

func (s services) ListCached() []observe.ServiceRecord { return s }

type issues []issue.Issue

func (s issues) List() []issue.Issue { return s }

func TestStaticAndCSP(t *testing.T) {
	srv := httptest.NewServer(Handler(Options{}))
	defer srv.Close()
	for _, path := range []string{"/", "/app.js", "/pcm-worklet.js", "/style.css"} {
		res, err := http.Get(srv.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
		if res.StatusCode != 200 {
			t.Fatalf("%s: %d", path, res.StatusCode)
		}
		if !strings.Contains(res.Header.Get("Content-Security-Policy"), "default-src 'self'") {
			t.Fatalf("%s: missing CSP", path)
		}
		if strings.HasSuffix(path, ".js") && !strings.Contains(res.Header.Get("Content-Type"), "javascript") {
			t.Fatalf("%s: content-type %q", path, res.Header.Get("Content-Type"))
		}
	}
}

func TestToolEndpointTypesArgs(t *testing.T) {
	tools := &fakeTools{}
	srv := httptest.NewServer(Handler(Options{Tools: tools}))
	defer srv.Close()
	res, err := http.Get(srv.URL + "/api/issues?status=open&status=closed&limit=5&has_open_issues=true&service=a,b")
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	if res.StatusCode != 200 || tools.name != "get_issues" {
		t.Fatalf("status %d tool %q", res.StatusCode, tools.name)
	}
	if tools.args["limit"] != 5.0 || tools.args["has_open_issues"] != true || tools.args["service"] != "a,b" {
		t.Fatalf("args = %#v", tools.args)
	}
	if st, ok := tools.args["status"].([]string); !ok || len(st) != 2 {
		t.Fatalf("status = %#v", tools.args["status"])
	}
	res, _ = http.Get(srv.URL + "/api/events?limit=abc")
	res.Body.Close()
	if res.StatusCode != 400 {
		t.Fatalf("bad limit: %d", res.StatusCode)
	}
}

func TestGraph(t *testing.T) {
	svcs := services{
		{Name: "checkout", Tier: 1, TierKnown: true, Downstream: []string{"payments", "db"}, Upstream: []string{"web"}},
		{Name: "payments"},
	}
	iss := issues{
		{ID: "i1", Key: issue.Key{Service: "payments"}, Severity: issue.Critical, Status: issue.StatusOpen},
		{ID: "i2", Key: issue.Key{Service: "payments"}, Severity: issue.Warning, Status: issue.StatusOpen},
		{ID: "i3", Key: issue.Key{Service: "checkout"}, Severity: issue.Critical, Status: issue.StatusClosed},
	}
	srv := httptest.NewServer(Handler(Options{Services: svcs, Issues: iss}))
	defer srv.Close()
	res, err := http.Get(srv.URL + "/api/graph")
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	var g struct {
		Nodes []GraphNode `json:"nodes"`
		Edges []GraphEdge `json:"edges"`
	}
	if err := json.NewDecoder(res.Body).Decode(&g); err != nil {
		t.Fatal(err)
	}
	byID := map[string]GraphNode{}
	for _, n := range g.Nodes {
		byID[n.ID] = n
	}
	if len(g.Nodes) != 4 || len(g.Edges) != 3 {
		t.Fatalf("nodes %d edges %d: %+v %+v", len(g.Nodes), len(g.Edges), g.Nodes, g.Edges)
	}
	if p := byID["payments"]; p.Severity != "critical" || p.OpenIssues != 2 || p.External {
		t.Fatalf("payments = %+v", p)
	}
	if c := byID["checkout"]; c.Severity != "" || c.OpenIssues != 0 || c.Tier == nil || *c.Tier != 1 {
		t.Fatalf("checkout = %+v (closed issues must not colour)", c)
	}
	if !byID["db"].External || !byID["web"].External {
		t.Fatal("neighbours only seen in edges must be external")
	}
	want := map[GraphEdge]bool{{"checkout", "db"}: true, {"checkout", "payments"}: true, {"web", "checkout"}: true}
	for _, e := range g.Edges {
		if !want[e] {
			t.Fatalf("unexpected edge %+v", e)
		}
	}
}

type scriptLLM struct{ n int }

func (s *scriptLLM) Generate(context.Context, llm.Request) (llm.Response, error) {
	s.n++
	if s.n == 1 {
		return llm.Response{Calls: []llm.ToolCall{{ID: "1", Name: "get_issues"}}}, nil
	}
	return llm.Response{Text: "No open issues."}, nil
}

func TestChatSSE(t *testing.T) {
	tools := &fakeTools{}
	eng := &chat.Engine{LLM: &scriptLLM{}, Tools: chatTools{tools}}
	srv := httptest.NewServer(Handler(Options{Tools: tools, Chat: eng}))
	defer srv.Close()
	res, err := http.Post(srv.URL+"/api/chat", "application/json", strings.NewReader(`{"messages":[{"role":"user","text":"open issues?"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	if ct := res.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Fatalf("content-type %q", ct)
	}
	var kinds []string
	var text string
	sc := bufio.NewScanner(res.Body)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "event: ") {
			kinds = append(kinds, strings.TrimPrefix(line, "event: "))
		}
		if strings.HasPrefix(line, "data: ") {
			var ev chat.Event
			_ = json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &ev)
			if ev.Type == "text" {
				text = ev.Text
			}
		}
	}
	if strings.Join(kinds, ",") != "tool,text,done" || text != "No open issues." {
		t.Fatalf("events %v text %q", kinds, text)
	}
}

func TestChatDisabled(t *testing.T) {
	srv := httptest.NewServer(Handler(Options{}))
	defer srv.Close()
	res, _ := http.Post(srv.URL+"/api/chat", "application/json", strings.NewReader(`{"messages":[]}`))
	res.Body.Close()
	if res.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status %d", res.StatusCode)
	}
	res, _ = http.Get(srv.URL + "/api/config")
	b, _ := io.ReadAll(res.Body)
	res.Body.Close()
	if !strings.Contains(string(b), `"chat":false`) || !strings.Contains(string(b), `"voice":false`) {
		t.Fatalf("config = %s", b)
	}
}

// chatTools adapts fakeTools to chat.Tools.
type chatTools struct{ *fakeTools }

func (chatTools) Specs() []mcpserver.ToolSpec { return nil }

type fakeLive struct {
	mu        sync.Mutex
	audio     [][]byte
	toolResps []*genai.FunctionResponse
	in        chan *genai.LiveServerMessage
	closed    chan struct{}
	once      sync.Once
	cfg       *genai.LiveConnectConfig
}

func (f *fakeLive) SendAudio(b []byte) error {
	f.mu.Lock()
	f.audio = append(f.audio, append([]byte(nil), b...))
	f.mu.Unlock()
	return nil
}
func (f *fakeLive) SendAudioEnd() error           { return nil }
func (f *fakeLive) SendRealtimeText(string) error { return nil }
func (f *fakeLive) SendToolResponse(r []*genai.FunctionResponse) error {
	f.mu.Lock()
	f.toolResps = append(f.toolResps, r...)
	f.mu.Unlock()
	return nil
}
func (f *fakeLive) Receive() (*genai.LiveServerMessage, error) {
	select {
	case m := <-f.in:
		return m, nil
	case <-f.closed:
		return nil, errors.New("closed")
	}
}
func (f *fakeLive) Close() error { f.once.Do(func() { close(f.closed) }); return nil }

func TestVoiceProxy(t *testing.T) {
	tools := &fakeTools{}
	live := &fakeLive{in: make(chan *genai.LiveServerMessage, 4), closed: make(chan struct{})}
	eng := &chat.Engine{LLM: &scriptLLM{}, Tools: chatTools{tools}, Prompt: promptText("VOICE PROMPT")}
	h := Handler(Options{Tools: tools, Chat: eng, VoiceModel: "gemini-3.8-live", Live: func(_ context.Context, cfg *genai.LiveConnectConfig) (LiveSession, error) {
		live.cfg = cfg
		return live, nil
	}})
	srv := httptest.NewServer(h)
	defer srv.Close()
	wsURL := "ws" + strings.TrimPrefix(srv.URL, "http") + "/api/voice"

	// Cross-origin is refused.
	hdr := http.Header{"Origin": {"https://evil.example"}}
	if _, _, err := websocket.DefaultDialer.Dial(wsURL, hdr); err == nil {
		t.Fatal("cross-origin voice must be refused")
	}

	conn, _, err := websocket.DefaultDialer.Dial(wsURL, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	readJSON := func() voiceOut {
		for {
			mt, b, err := conn.ReadMessage()
			if err != nil {
				t.Fatal(err)
			}
			if mt == websocket.TextMessage {
				var v voiceOut
				_ = json.Unmarshal(b, &v)
				return v
			}
		}
	}
	if v := readJSON(); v.Type != "ready" || v.Model != "gemini-3.8-live" {
		t.Fatalf("first frame = %+v", v)
	}
	if !strings.HasPrefix(live.cfg.SystemInstruction.Parts[0].Text, "VOICE PROMPT") {
		t.Fatal("voice must use the x-ray chat prompt")
	}

	// Mic audio goes to Live.
	if err := conn.WriteMessage(websocket.BinaryMessage, []byte{1, 2, 3, 4}); err != nil {
		t.Fatal(err)
	}
	// Live audio comes back as binary; a tool call is answered server-side.
	live.in <- &genai.LiveServerMessage{ServerContent: &genai.LiveServerContent{ModelTurn: &genai.Content{Parts: []*genai.Part{{InlineData: &genai.Blob{MIMEType: "audio/pcm;rate=24000", Data: []byte{9, 9}}}}}}}
	mt, b, err := conn.ReadMessage()
	if err != nil || mt != websocket.BinaryMessage || len(b) != 2 {
		t.Fatalf("audio frame: %v %d %v", mt, len(b), err)
	}
	live.in <- &genai.LiveServerMessage{ToolCall: &genai.LiveServerToolCall{FunctionCalls: []*genai.FunctionCall{{ID: "c1", Name: "get_health"}}}}
	if v := readJSON(); v.Type != "tool" || v.Name != "get_health" {
		t.Fatalf("tool frame = %+v", v)
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		live.mu.Lock()
		n, a := len(live.toolResps), len(live.audio)
		live.mu.Unlock()
		if n == 1 && a == 1 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("tool responses %d audio %d", n, a)
		}
		time.Sleep(10 * time.Millisecond)
	}
	if live.toolResps[0].ID != "c1" || live.toolResps[0].Response["health"] == nil {
		t.Fatalf("tool response = %+v", live.toolResps[0])
	}
}

type promptText string

func (p promptText) Load(context.Context) (string, error) { return string(p), nil }

type fakeCatalog struct {
	cached []observe.ServiceRecord
	out    []observe.ServiceRecord
	note   string
	calls  int
	last   observe.ServiceQuery
}

func (f *fakeCatalog) ListCached() []observe.ServiceRecord { return f.cached }
func (f *fakeCatalog) Query(_ context.Context, q observe.ServiceQuery) ([]observe.ServiceRecord, string) {
	f.calls++
	f.last = q
	return f.out, f.note
}

type evs []observe.EventRecord

func (e evs) List() []observe.EventRecord { return e }

func TestGraphLoadsCatalogWhenCacheEmpty(t *testing.T) {
	cat := &fakeCatalog{
		cached: []observe.ServiceRecord{{Name: "extra"}},
		out: []observe.ServiceRecord{
			{Name: "api", Namespace: "prod", Downstream: []string{"db"}},
			{Name: "db"},
		},
	}
	srv := httptest.NewServer(Handler(Options{Services: cat, Catalog: cat, Events: evs{
		{Service: "api", Count: 3},
	}}))
	defer srv.Close()

	get := func(path string) (nodes []GraphNode, edges []GraphEdge, note string) {
		t.Helper()
		res, err := http.Get(srv.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		defer res.Body.Close()
		if res.StatusCode != 200 {
			t.Fatalf("%s: %d", path, res.StatusCode)
		}
		var g struct {
			Nodes []GraphNode `json:"nodes"`
			Edges []GraphEdge `json:"edges"`
			Note  string      `json:"note"`
		}
		if err := json.NewDecoder(res.Body).Decode(&g); err != nil {
			t.Fatal(err)
		}
		return g.Nodes, g.Edges, g.Note
	}

	nodes, edges, _ := get("/api/graph")
	if cat.calls != 1 {
		t.Fatalf("first load should query x-ray, calls=%d", cat.calls)
	}
	if !cat.last.Refresh || cat.last.Limit != filter.MaxLimit {
		t.Fatalf("query = %+v, want Refresh and Limit=%d", cat.last, filter.MaxLimit)
	}
	byID := map[string]GraphNode{}
	for _, n := range nodes {
		byID[n.ID] = n
	}
	if _, ok := byID["extra"]; !ok {
		t.Fatal("cached service missing after merge")
	}
	if api := byID["api"]; api.EventCount != 3 || api.Namespace != "prod" || api.External {
		t.Fatalf("api = %+v", api)
	}
	want := GraphEdge{Source: "api", Target: "db"}
	found := false
	for _, e := range edges {
		if e == want {
			found = true
		}
	}
	if !found {
		t.Fatalf("missing catalog edge %v in %v", want, edges)
	}

	if _, _, _ = get("/api/graph"); cat.calls != 1 {
		t.Fatalf("within TTL should reuse catalog, calls=%d", cat.calls)
	}
	if _, _, _ = get("/api/graph?refresh=true"); cat.calls != 2 {
		t.Fatalf("refresh=true should query again, calls=%d", cat.calls)
	}
	res, _ := http.Get(srv.URL + "/api/graph?refresh=maybe")
	res.Body.Close()
	if res.StatusCode != 400 {
		t.Fatalf("bad refresh: %d", res.StatusCode)
	}
}

func TestGraphEmptyNote(t *testing.T) {
	cat := &fakeCatalog{note: "x-ray search failed; returned cached services"}
	srv := httptest.NewServer(Handler(Options{Services: cat, Catalog: cat}))
	defer srv.Close()
	res, err := http.Get(srv.URL + "/api/graph")
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	var g struct {
		Nodes []GraphNode `json:"nodes"`
		Note  string      `json:"note"`
	}
	if err := json.NewDecoder(res.Body).Decode(&g); err != nil {
		t.Fatal(err)
	}
	if len(g.Nodes) != 0 || g.Note != cat.note {
		t.Fatalf("nodes=%d note=%q", len(g.Nodes), g.Note)
	}
}

func TestUsageAPI(t *testing.T) {
	srv := httptest.NewServer(Handler(Options{}))
	defer srv.Close()
	res, err := http.Get(srv.URL + "/api/usage")
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		t.Fatalf("status %d", res.StatusCode)
	}
	var snap usage.Snapshot
	if err := json.NewDecoder(res.Body).Decode(&snap); err != nil {
		t.Fatal(err)
	}
	if snap.Models == nil {
		t.Fatal("models should be an array")
	}

	tr := usage.New(usage.Config{
		Defaults: usage.DefaultLimit(),
		Location: time.UTC,
		Now:      func() time.Time { return time.Date(2026, 12, 1, 15, 0, 0, 0, time.UTC) },
	})
	tr.Record(usage.Event{Model: "gemini-3-flash-preview", Component: usage.ComponentChat, Tokens: 4})
	srv2 := httptest.NewServer(Handler(Options{Usage: tr}))
	defer srv2.Close()
	res, err = http.Get(srv2.URL + "/api/usage")
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	if err := json.NewDecoder(res.Body).Decode(&snap); err != nil {
		t.Fatal(err)
	}
	if len(snap.Models) != 1 || snap.Models[0].Model != "gemini-3-flash-preview" {
		t.Fatalf("snap = %+v", snap)
	}
	if snap.Models[0].Windows["day"].Tokens != 4 {
		t.Fatalf("day tokens = %+v", snap.Models[0].Windows["day"])
	}
}

// Upstream holds a service's called_by and Downstream its calls: an edge points
// from the service that calls to the service it calls, the one it depends on.
func TestGraphEdgesPointToTheServiceCalled(t *testing.T) {
	svcs := services{
		{Name: "api", Upstream: []string{"web"}, Downstream: []string{"db"}},
	}
	srv := httptest.NewServer(Handler(Options{Services: svcs}))
	defer srv.Close()
	res, err := http.Get(srv.URL + "/api/graph")
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	var g struct {
		Edges []GraphEdge `json:"edges"`
	}
	if err := json.NewDecoder(res.Body).Decode(&g); err != nil {
		t.Fatal(err)
	}
	want := map[GraphEdge]bool{{"web", "api"}: true, {"api", "db"}: true}
	if len(g.Edges) != 2 {
		t.Fatalf("edges %+v", g.Edges)
	}
	for _, e := range g.Edges {
		if !want[e] {
			t.Fatalf("edge %+v points the wrong way", e)
		}
	}
}
