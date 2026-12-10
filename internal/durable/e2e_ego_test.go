//go:build e2e

// Sends the spans of this code to a running ego and reads back what ego makes
// of them. Everything is made up: a fake model and fake tools.
//
//	EGO_API=http://127.0.0.1:18001 EGO_OTLP=http://127.0.0.1:14318 EGO_TOKEN_FILE=… \
//	  OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY go test -tags e2e -run TestEgoEndToEnd -v ./internal/durable
package durable

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/rs/zerolog"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/attribute"
	"go.temporal.io/googleadk"
	"go.temporal.io/sdk/client"
	"go.temporal.io/sdk/testsuite"
	"go.temporal.io/sdk/workflow"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/genai"

	"github.com/triageagent-dev/alwayson/internal/agentspan"
	"github.com/triageagent-dev/alwayson/internal/chat"
	"github.com/triageagent-dev/alwayson/internal/ego"
	"github.com/triageagent-dev/alwayson/internal/llm"
	mcpserver "github.com/triageagent-dev/alwayson/internal/mcp/server"
)

func get(t *testing.T, url string) string {
	res, err := http.Get(url)
	require.NoError(t, err)
	defer res.Body.Close()
	b, err := io.ReadAll(res.Body)
	require.NoError(t, err)
	return string(b)
}

func summarize(t *testing.T, api, session string) string {
	body := `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"summarize_session","arguments":{"session_id":"` + session + `"}}}`
	req, err := http.NewRequest(http.MethodPost, api+"/mcp", strings.NewReader(body))
	require.NoError(t, err)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	res, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	defer res.Body.Close()
	b, err := io.ReadAll(res.Body)
	require.NoError(t, err)
	return string(b)
}

// spotJob runs one spot task whose repository tool fails.
func spotJob(t *testing.T, id string) {
	var s testsuite.WorkflowTestSuite
	e := s.NewTestWorkflowEnvironment()
	used := func(r *model.LLMResponse) *model.LLMResponse {
		r.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 900, CandidatesTokenCount: 40}
		return r
	}
	fakeLLM := googleadk.NewFakeModel(used(call("get_file_contents", map[string]any{"owner": "mine"})), used(text("I could not read the repository.")))
	gh := googleadk.NewFakeMCPServer("gh").AddTool("get_file_contents", "read a file", &genai.Schema{Type: genai.TypeObject},
		func(map[string]any) (map[string]any, error) { return nil, errors.New("401 Bad credentials") })
	acts, err := googleadk.NewActivities(googleadk.Config{
		Models:      map[string]googleadk.ModelFactory{fake: func(context.Context, string) (model.LLM, error) { return fakeLLM, nil }},
		MCPToolsets: map[string]googleadk.MCPFactory{"gh": func(context.Context) (tool.Toolset, error) { return gh, nil }},
	})
	require.NoError(t, err)
	acts.Register(e)
	e.RegisterWorkflowWithOptions((&spotHost{servers: []string{"gh"}, owners: []string{"mine"}}).Run, workflow.RegisterOptions{Name: SpotWorkflowName})
	e.SetStartWorkflowOptions(client.StartWorkflowOptions{ID: id})
	e.ExecuteWorkflow(SpotWorkflowName, SpotInput{Kind: KindRCA, Model: fake, Goal: "why does demo-web fail to start?"})
	require.NoError(t, e.GetWorkflowError())
}

type answers struct{ n *int }

func (a answers) Generate(ctx context.Context, req llm.Request) (llm.Response, error) {
	*a.n++
	_, end := agentspan.Model(ctx, "gemini-fake", "leader_chat", req.System, []agentspan.Message{{Role: "user", Text: "is demo-web healthy?"}})
	if *a.n == 1 {
		end("calls issues", agentspan.Usage{Input: 100, Output: 10}, nil)
		return llm.Response{Calls: []llm.ToolCall{{ID: "1", Name: "list_issues"}}}, nil
	}
	end("demo-web is healthy.", agentspan.Usage{Input: 150, Output: 12}, nil)
	return llm.Response{Text: "demo-web is healthy."}, nil
}

type noTools struct{}

func (noTools) Specs() []mcpserver.ToolSpec { return nil }
func (noTools) Call(context.Context, string, map[string]any) (map[string]any, error) {
	return map[string]any{"issues": []any{}}, nil
}

func TestEgoEndToEnd(t *testing.T) {
	api := os.Getenv("EGO_API")
	if api == "" {
		t.Skip("EGO_API is not set")
	}
	ctx := context.Background()
	o := Options{OTLPEndpoint: os.Getenv("EGO_OTLP"), OTLPTokenFile: os.Getenv("EGO_TOKEN_FILE"), Tenant: "e2e", Log: zerolog.Nop()}
	tr, err := newTraces(o)
	require.NoError(t, err)
	require.NoError(t, tr.up(ctx))

	// ADK binds to the first provider of a process, so the spot goes first.
	// A spot's process: two jobs.
	flush, err := tr.start(ctx, "alwayson-spot-rca", "e2e", "spot_rca",
		attribute.String("ego.thread", agentspan.ThreadPrefix+"spot_rca"))
	require.NoError(t, err)
	spotJob(t, "ao-rca-one-1")
	spotJob(t, "ao-rca-two-1")
	flush()
	// The leader's process: two chat answers.
	flush, err = tr.start(ctx, "alwayson-leader", "e2e", "")
	require.NoError(t, err)
	for range 2 {
		n := 0
		engine := &chat.Engine{LLM: answers{&n}, Model: "gemini-fake", Log: zerolog.Nop(), Tools: noTools{}}
		_ = engine.Run(ctx, []chat.Message{{Role: "user", Text: "is demo-web healthy?"}}, func(chat.Event) {})
	}
	flush()

	time.Sleep(5 * time.Second)

	// ego must be able to read the conversation of both, or no judge can score them.
	for _, thread := range []string{"spot_rca", "leader_chat"} {
		said := summarize(t, api, "alwayson/"+thread)
		t.Log(thread, " said: ", said)
		require.Contains(t, said, `"response"`, thread)
	}
	for _, agent := range []string{"spot_rca", "leader_chat"} {
		t.Log(agent, " turns: ", get(t, api+"/api/activity/turns?agent="+agent))
	}
	reader := &ego.Client{URL: api + "/mcp"}
	errs, err := reader.Errors(ctx, 24)
	require.NoError(t, err)
	t.Logf("errors: %+v", errs)
	acts := &RSIActivities{ego: reader}
	failures, err := acts.Failures(ctx)
	require.NoError(t, err)
	b, _ := json.MarshalIndent(failures, "", " ")
	t.Log("failures: ", string(b))
	require.NotEmpty(t, failures)

	rule := Rule{ID: "r1", Agent: failures[0].Agent, Tenant: failures[0].Tenant, Source: failures[0].Key, State: RuleActive,
		Text: "If a repository cannot be read, say so and do not retry.", Since: time.Now().UTC()}
	id, err := acts.Register(ctx, rule)
	require.NoError(t, err)
	require.NotEmpty(t, id)
	rule.CorrectionID = id
	corrections, err := reader.Corrections(ctx)
	require.NoError(t, err)
	t.Logf("corrections: %+v", corrections)
	sessions, err := reader.Sessions(ctx, "spot_rca")
	require.NoError(t, err)
	t.Logf("sessions: %+v", sessions)
	verdicts, err := acts.Judge(ctx, []Rule{rule})
	require.NoError(t, err)
	require.Empty(t, verdicts, "nothing ran since the rule: nothing to say yet")
	require.True(t, strings.HasPrefix(failures[0].Key, "error:spot_rca:get_file_contents"))
}
