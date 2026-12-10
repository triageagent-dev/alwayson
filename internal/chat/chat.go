// Package chat is the UI chat and voice assistant: a Gemini model with
// function calling over the agent's internal tools (get_issues, get_events,
// get_services, get_health, get_dependencies, get_usage), x-ray memory search,
// and the upstream MCP tools allowed by --mcp-allow-tools.
// The system prompt is loaded from x-ray memory (prompt:chat-system-prompt)
// with a short built-in fallback, so chat keeps working without it.
package chat

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/rs/zerolog"
	"github.com/triageagent-dev/alwayson/internal/agentspan"
	"github.com/triageagent-dev/alwayson/internal/llm"
	mcpserver "github.com/triageagent-dev/alwayson/internal/mcp/server"
	"github.com/triageagent-dev/alwayson/internal/usage"
	"github.com/triageagent-dev/alwayson/internal/xray"
)

// FallbackPrompt is used when the chat prompt is not in x-ray memory.
const FallbackPrompt = `You are the operations assistant of an always-on Kubernetes agent. Answer questions about the cluster's services, Warning events, issues, health and service dependencies using the tools; check with a tool before stating facts. get_services includes upstream (what a service depends on), downstream (what depends on it), dependents and blast_radius; get_dependencies walks those edges (direction up/down/both, depth 1-3); get_usage shows per-model caps and current usage. You may also use any other tool you are offered, including ones that change things (for example saving a memory note with xray_remember) when the engineer asks; say exactly what you did and what the tool returned. If a tool is not offered or is refused, say so. Be brief and concrete, cite issue ids and service names, and say when data is missing.`

// Tools are the in-process and allowed upstream tools (mcpserver.ToolRunner).
type Tools interface {
	Specs() []mcpserver.ToolSpec
	Call(ctx context.Context, name string, args map[string]any) (map[string]any, error)
}

// Memory is the read-only x-ray surface (*xray.Client).
type Memory interface {
	Recall(ctx context.Context, query string, limit int) ([]xray.Note, error)
	SearchMemory(ctx context.Context, query, attr string, limit int) ([]xray.Note, error)
}

// PromptSource loads the system prompt (*prompt.Loader).
type PromptSource interface {
	Load(ctx context.Context) (string, error)
}

// Message is one chat history entry from the browser.
type Message struct {
	Role string `json:"role"` // user or model
	Text string `json:"text"`
}

// Event is streamed to the browser while a chat request runs.
type Event struct {
	Type  string         `json:"type"` // tool, text, done, error
	Tool  string         `json:"tool,omitempty"`
	Args  map[string]any `json:"args,omitempty"`
	Text  string         `json:"text,omitempty"`
	Model string         `json:"model,omitempty"`
}

// Engine runs chat requests.
type Engine struct {
	LLM    llm.LLM
	Model  string
	Tools  Tools
	Memory Memory
	Prompt PromptSource
	// Rules is what an agent learned from its mistakes; it follows the prompt.
	Rules        func(ctx context.Context, agent string) string
	MaxToolCalls int // per request, default 12
	MaxTurns     int // model turns per request, default 8
	MaxHistory   int // history messages kept, default 20
	Log          zerolog.Logger

	warnMu   sync.Mutex
	warnedAt time.Time
}

// SystemPrompt returns the x-ray prompt, or FallbackPrompt with a warn log
// (at most every 10 minutes) when it is missing.
func (e *Engine) SystemPrompt(ctx context.Context) string {
	if e.Prompt != nil {
		if p, err := e.Prompt.Load(ctx); err == nil && strings.TrimSpace(p) != "" {
			return p
		} else if err != nil {
			e.warnMu.Lock()
			if time.Since(e.warnedAt) > 10*time.Minute {
				e.warnedAt = time.Now()
				e.Log.Warn().Err(err).Str("component", "chat").Msg("chat system prompt not loaded from x-ray; using built-in prompt")
			}
			e.warnMu.Unlock()
		}
	}
	return FallbackPrompt
}

const (
	toolRecall       = "recall_memory"
	toolSearchMemory = "search_memory"
)

type recallArgs struct {
	Query string `json:"query" jsonschema:"what to recall, for example a service name or issue id"`
	Limit int    `json:"limit,omitempty" jsonschema:"max notes, default 10, max 30"`
}

type searchMemoryArgs struct {
	Query string `json:"query"`
	Attr  string `json:"attr,omitempty" jsonschema:"optional exact attr filter key=value, for example type=issue"`
	Limit int    `json:"limit,omitempty" jsonschema:"max notes, default 20, max 50"`
}

// ToolDecls lists the tools offered to the model: internal and allowed upstream tools plus memory recall/search.
func (e *Engine) ToolDecls() []llm.ToolDecl {
	var out []llm.ToolDecl
	if e.Tools != nil {
		for _, s := range e.Tools.Specs() {
			out = append(out, llm.ToolDecl{Name: s.Name, Description: s.Description, Schema: s.InputSchema})
		}
	}
	if e.Memory != nil {
		out = append(out,
			llm.ToolDecl{Name: toolRecall, Description: "Recall x-ray memory notes (events, issues, announcements, reflection items) by free-text query. Read-only.", Schema: schemaOf[recallArgs]()},
			llm.ToolDecl{Name: toolSearchMemory, Description: "Search the x-ray memory map for notes, optionally with an exact attr filter. Read-only.", Schema: schemaOf[searchMemoryArgs]()},
		)
	}
	return out
}

func schemaOf[T any]() *jsonschema.Schema {
	s, err := jsonschema.For[T](nil)
	if err != nil {
		panic(err)
	}
	return s
}

// CallTool runs one tool and returns its result (or an error map).
// Used by chat and by the voice proxy.
func (e *Engine) CallTool(ctx context.Context, name string, args map[string]any) map[string]any {
	out, err := e.dispatch(ctx, name, args)
	if err != nil {
		e.Log.Debug().Err(err).Str("component", "chat").Str("tool", name).Msg("chat tool call failed")
		return map[string]any{"error": err.Error()}
	}
	e.Log.Debug().Str("component", "chat").Str("tool", name).Msg("chat tool call")
	return out
}

func (e *Engine) dispatch(ctx context.Context, name string, args map[string]any) (map[string]any, error) {
	switch name {
	case "get_issues", "get_events", "get_services", "get_health", "get_dependencies", "get_usage":
		if e.Tools == nil {
			return nil, fmt.Errorf("internal tools are not configured")
		}
		return e.Tools.Call(ctx, name, args)
	case toolRecall:
		if e.Memory == nil {
			return nil, fmt.Errorf("x-ray memory is not configured")
		}
		var a recallArgs
		if err := decode(args, &a); err != nil {
			return nil, err
		}
		a.Limit = clampInt(a.Limit, 10, 30)
		notes, err := e.Memory.Recall(ctx, a.Query, a.Limit)
		if err != nil {
			return nil, err
		}
		return map[string]any{"notes": notesOut(notes)}, nil
	case toolSearchMemory:
		if e.Memory == nil {
			return nil, fmt.Errorf("x-ray memory is not configured")
		}
		var a searchMemoryArgs
		if err := decode(args, &a); err != nil {
			return nil, err
		}
		a.Limit = clampInt(a.Limit, 20, 50)
		notes, err := e.Memory.SearchMemory(ctx, a.Query, a.Attr, a.Limit)
		if err != nil {
			return nil, err
		}
		return map[string]any{"notes": notesOut(notes)}, nil
	default:
		if e.Tools == nil {
			return nil, fmt.Errorf("unknown tool %q", name)
		}
		return e.Tools.Call(ctx, name, args)
	}
}

// Run answers the last user message in history, calling tools as needed.
// emit receives tool and text events; the final event is done or error.
// The whole answer is one turn in the traces.
func (e *Engine) Run(ctx context.Context, history []Message, emit func(Event)) error {
	question := ""
	if n := len(history); n > 0 {
		question = history[n-1].Text
	}
	ctx, end := agentspan.Turn(ctx, AgentName, question)
	var answer, failed strings.Builder
	err := e.run(ctx, history, func(ev Event) {
		switch ev.Type {
		case "text":
			answer.WriteString(ev.Text)
		case "error":
			failed.WriteString(ev.Text)
		}
		emit(ev)
	})
	if err == nil && failed.Len() > 0 {
		err = errors.New(failed.String())
	}
	end(answer.String(), err)
	return err
}

// AgentName is the chat's name in the traces and for its rules.
const AgentName = "leader_chat"

func (e *Engine) run(ctx context.Context, history []Message, emit func(Event)) error {
	if e.LLM == nil {
		err := fmt.Errorf("chat model is not configured (start with --gemini)")
		emit(Event{Type: "error", Text: err.Error()})
		return err
	}
	maxCalls := e.MaxToolCalls
	if maxCalls <= 0 {
		maxCalls = 12
	}
	maxTurns := e.MaxTurns
	if maxTurns <= 0 {
		maxTurns = 8
	}
	maxHist := e.MaxHistory
	if maxHist <= 0 {
		maxHist = 20
	}
	turns := historyTurns(history, maxHist)
	if len(turns) == 0 || turns[len(turns)-1].Role != "user" {
		err := fmt.Errorf("the last message must be from the user")
		emit(Event{Type: "error", Text: err.Error()})
		return err
	}
	system := e.SystemPrompt(ctx)
	if e.Rules != nil {
		system += e.Rules(ctx, AgentName)
	}
	decls := e.ToolDecls()
	calls := 0
	force := ""
	for turn := 0; turn < maxTurns; turn++ {
		req := llm.Request{Model: e.Model, System: system, Turns: turns, Tools: decls}
		if force == "none" {
			req.Tools = nil
		}
		resp, err := e.LLM.Generate(ctx, req)
		if err != nil {
			msg := "model error: " + err.Error()
			if errors.Is(err, usage.ErrUsageCapped) {
				msg = usage.UserMessage(err)
			}
			emit(Event{Type: "error", Text: msg})
			return err
		}
		turns = append(turns, llm.Turn{Role: "model", Text: resp.Text, Calls: resp.Calls, Raw: resp.Raw})
		if len(resp.Calls) == 0 {
			if strings.TrimSpace(resp.Text) != "" {
				emit(Event{Type: "text", Text: resp.Text, Model: resp.Model})
			}
			emit(Event{Type: "done", Model: firstNonEmpty(resp.Model, e.Model)})
			return nil
		}
		var results []llm.ToolResult
		for _, c := range resp.Calls {
			calls++
			if calls > maxCalls {
				results = append(results, llm.ToolResult{ID: c.ID, Name: c.Name, Response: map[string]any{"error": "tool budget exhausted; answer now with what you have"}})
				force = "none"
				continue
			}
			emit(Event{Type: "tool", Tool: c.Name, Args: c.Args})
			tctx, done := agentspan.Tool(ctx, c.Name, c.Args)
			out := e.CallTool(tctx, c.Name, c.Args)
			done(out, nil)
			results = append(results, llm.ToolResult{ID: c.ID, Name: c.Name, Response: out})
		}
		turns = append(turns, llm.Turn{Role: "tool", Results: results})
	}
	err := fmt.Errorf("no answer after %d model turns", maxTurns)
	emit(Event{Type: "error", Text: err.Error()})
	return err
}

func historyTurns(history []Message, max int) []llm.Turn {
	if len(history) > max {
		history = history[len(history)-max:]
	}
	var out []llm.Turn
	for _, m := range history {
		text := strings.TrimSpace(m.Text)
		if text == "" {
			continue
		}
		if len(text) > 8000 {
			text = text[:8000]
		}
		role := "user"
		if m.Role == "model" || m.Role == "assistant" {
			role = "model"
		}
		out = append(out, llm.Turn{Role: role, Text: text})
	}
	return out
}

func notesOut(notes []xray.Note) []map[string]any {
	out := []map[string]any{}
	for _, n := range notes {
		out = append(out, map[string]any{"qn": n.QN, "title": n.Title, "text": n.Text, "at": n.At, "attrs": n.Attrs})
	}
	return out
}

func decode(args map[string]any, into any) error {
	if len(args) == 0 {
		return nil
	}
	b, err := json.Marshal(args)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, into)
}

func clampInt(v, def, max int) int {
	if v <= 0 {
		return def
	}
	if v > max {
		return max
	}
	return v
}

func firstNonEmpty(ss ...string) string {
	for _, s := range ss {
		if s != "" {
			return s
		}
	}
	return ""
}
