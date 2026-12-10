package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/rs/zerolog"
	"github.com/triageagent-dev/alwayson/internal/gemini"
	"github.com/triageagent-dev/alwayson/internal/usage"
	"google.golang.org/genai"

	"github.com/triageagent-dev/alwayson/internal/agentspan"
)

// Gemini calls a Gemini model with Models.GenerateContent and function
// calling (reflection: gemini-3.8-flash; UI chat: gemini-3-flash-preview). It works on the Gemini
// Developer API (GEMINI_API_KEY) and on Vertex AI (ADC), whichever the shared
// --gemini-auth client uses. It never touches the decision model or the
// Decisions API.
//
// Each model turn gets its own timeout (Timeout, e.g. --reflection-call-timeout
// or --chat-timeout, default 2m), bounded by the caller's remaining deadline;
// the SDK sends that deadline to the server, so it must not be the shared
// --gemini-timeout (30s, which stays for the decision model). A turn that
// fails with 429, 503, 504 or DEADLINE_EXCEEDED is retried once after a short
// backoff when enough time remains.
type Gemini struct {
	Client  *gemini.Client
	Timeout time.Duration  // per model turn, default 2m
	Retries int            // retries on transient errors, default 1 (negative disables)
	Backoff time.Duration  // before a retry, default 2s
	Log     zerolog.Logger // per-turn latency at debug
	Name    string         // component for logs, e.g. reflection or chat
}

// DefaultCallTimeout is the per-turn timeout when none is set.
const DefaultCallTimeout = 2 * time.Minute

// minRetryBudget is the least time that must remain to retry a turn.
const minRetryBudget = 10 * time.Second

// CallTimeout picks the timeout for one model turn: d (default 2m), but never
// past the parent deadline when there is one.
func CallTimeout(now time.Time, deadline time.Time, hasDeadline bool, d time.Duration) time.Duration {
	if d <= 0 {
		d = DefaultCallTimeout
	}
	if hasDeadline {
		if left := deadline.Sub(now); left < d {
			if left < 0 {
				return 0
			}
			return left
		}
	}
	return d
}

// Retryable reports whether err is a transient model error worth one retry:
// HTTP 429, 503 or 504, or status DEADLINE_EXCEEDED, UNAVAILABLE or
// RESOURCE_EXHAUSTED.
func Retryable(err error) bool {
	if err == nil {
		return false
	}
	var apiErr genai.APIError
	if errors.As(err, &apiErr) {
		switch apiErr.Code {
		case 429, 503, 504:
			return true
		}
		switch apiErr.Status {
		case "DEADLINE_EXCEEDED", "UNAVAILABLE", "RESOURCE_EXHAUSTED":
			return true
		}
	}
	var apiPtr *genai.APIError
	if errors.As(err, &apiPtr) && apiPtr != nil {
		return Retryable(*apiPtr)
	}
	msg := err.Error()
	for _, s := range []string{"Error 429", "Error 503", "Error 504", "DEADLINE_EXCEEDED", "UNAVAILABLE", "RESOURCE_EXHAUSTED"} {
		if strings.Contains(msg, s) {
			return true
		}
	}
	return false
}

// Generate implements LLM.
func (g Gemini) Generate(ctx context.Context, req Request) (Response, error) {
	if g.Client == nil || g.Client.SDK() == nil {
		return Response{}, gemini.ErrDisabled
	}
	model := strings.TrimSpace(req.Model)
	if model == "" {
		return Response{}, fmt.Errorf("model is not set")
	}
	contents := make([]*genai.Content, 0, len(req.Turns))
	for _, t := range req.Turns {
		if c := toContent(t); c != nil {
			contents = append(contents, c)
		}
	}
	decls := make([]*genai.FunctionDeclaration, 0, len(req.Tools))
	for _, d := range req.Tools {
		decls = append(decls, &genai.FunctionDeclaration{
			Name:                 d.Name,
			Description:          d.Description,
			ParametersJsonSchema: GeminiSchema(d.Schema),
		})
	}
	cfg := &genai.GenerateContentConfig{}
	if s := strings.TrimSpace(req.System); s != "" {
		cfg.SystemInstruction = &genai.Content{Parts: []*genai.Part{{Text: s}}}
	}
	if len(decls) > 0 {
		cfg.Tools = []*genai.Tool{{FunctionDeclarations: decls}}
		fc := &genai.FunctionCallingConfig{Mode: genai.FunctionCallingConfigModeAuto}
		if req.ForceTool != "" {
			fc = &genai.FunctionCallingConfig{Mode: genai.FunctionCallingConfigModeAny, AllowedFunctionNames: []string{req.ForceTool}}
		}
		cfg.ToolConfig = &genai.ToolConfig{FunctionCallingConfig: fc}
	}
	ctx, end := agentspan.Model(ctx, model, "leader_"+firstNonEmpty(g.Name, "llm"), req.System, spanMessages(req.Turns))
	resp, err := g.call(ctx, model, contents, cfg)
	end(spanAnswer(resp), spanUsage(resp), err)
	if err != nil {
		return Response{}, err
	}
	out := Response{Model: model}
	if resp == nil || len(resp.Candidates) == 0 || resp.Candidates[0] == nil {
		return out, fmt.Errorf("model returned no candidates")
	}
	cand := resp.Candidates[0]
	out.Raw = cand.Content
	if cand.Content != nil {
		var b strings.Builder
		for _, p := range cand.Content.Parts {
			if p == nil {
				continue
			}
			if p.Text != "" && !p.Thought {
				b.WriteString(p.Text)
			}
			if p.FunctionCall != nil {
				out.Calls = append(out.Calls, ToolCall{ID: p.FunctionCall.ID, Name: p.FunctionCall.Name, Args: p.FunctionCall.Args})
			}
		}
		out.Text = strings.TrimSpace(b.String())
	}
	if resp.ModelVersion != "" {
		out.Model = resp.ModelVersion
	}
	return out, nil
}

func (g Gemini) call(ctx context.Context, model string, contents []*genai.Content, cfg *genai.GenerateContentConfig) (*genai.GenerateContentResponse, error) {
	retries := g.Retries
	if retries == 0 {
		retries = 1
	}
	backoff := g.Backoff
	if backoff <= 0 {
		backoff = 2 * time.Second
	}
	comp := firstNonEmpty(g.Name, "llm")
	if g.Client != nil && g.Client.Tracker != nil {
		if err := g.Client.Tracker.Allow(model, comp); err != nil {
			return nil, err
		}
	}
	for attempt := 0; ; attempt++ {
		deadline, has := ctx.Deadline()
		d := CallTimeout(time.Now(), deadline, has, g.Timeout)
		if d <= 0 {
			return nil, context.DeadlineExceeded
		}
		cctx, cancel := context.WithTimeout(ctx, d)
		start := time.Now()
		resp, err := g.Client.SDK().Models.GenerateContent(cctx, model, contents, cfg)
		cancel()
		latency := time.Since(start)
		ev := g.Log.Debug().Str("component", comp).Str("model", model).Int("attempt", attempt+1).
			Dur("timeout", d).Int64("latency_ms", latency.Milliseconds())
		if err == nil {
			if resp != nil && resp.UsageMetadata != nil {
				ev = ev.Int32("promptTokens", resp.UsageMetadata.PromptTokenCount).Int32("totalTokens", resp.UsageMetadata.TotalTokenCount)
			}
			ev.Msg("model turn")
			recordLLM(g, model, comp, resp, latency, nil)
			return resp, nil
		}
		recordLLM(g, model, comp, nil, latency, err)
		ev.Err(err).Msg("model turn failed")
		if attempt >= retries || !Retryable(err) || ctx.Err() != nil {
			return nil, err
		}
		if dl, ok := ctx.Deadline(); ok && time.Until(dl) < backoff+minRetryBudget {
			return nil, err
		}
		select {
		case <-ctx.Done():
			return nil, err
		case <-time.After(backoff):
		}
	}
}

func recordLLM(g Gemini, model, comp string, resp *genai.GenerateContentResponse, latency time.Duration, callErr error) {
	if g.Client == nil || g.Client.Tracker == nil {
		return
	}
	ev := usage.Event{Model: model, Component: comp, Latency: latency, Err: callErr != nil, Traced: true}
	if resp != nil && resp.UsageMetadata != nil {
		u := resp.UsageMetadata
		ev.Input = int64(u.PromptTokenCount)
		ev.Output = int64(u.CandidatesTokenCount)
		ev.Thinking = int64(u.ThoughtsTokenCount)
		ev.Tokens = int64(u.TotalTokenCount)
	}
	g.Client.Tracker.Record(ev)
}

func firstNonEmpty(ss ...string) string {
	for _, s := range ss {
		if s != "" {
			return s
		}
	}
	return ""
}

func toContent(t Turn) *genai.Content {
	switch t.Role {
	case "model":
		if c, ok := t.Raw.(*genai.Content); ok && c != nil {
			return c
		}
		c := &genai.Content{Role: genai.RoleModel}
		if t.Text != "" {
			c.Parts = append(c.Parts, &genai.Part{Text: t.Text})
		}
		for _, call := range t.Calls {
			c.Parts = append(c.Parts, &genai.Part{FunctionCall: &genai.FunctionCall{ID: call.ID, Name: call.Name, Args: call.Args}})
		}
		if len(c.Parts) == 0 {
			return nil
		}
		return c
	case "tool":
		c := &genai.Content{Role: genai.RoleUser}
		for _, r := range t.Results {
			c.Parts = append(c.Parts, &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: r.ID, Name: r.Name, Response: r.Response}})
		}
		if len(c.Parts) == 0 {
			return nil
		}
		return c
	default:
		if strings.TrimSpace(t.Text) == "" {
			return nil
		}
		return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{Text: t.Text}}}
	}
}

// GeminiSchema converts a JSON schema into a plain map Gemini accepts:
// ["null","array"] style type lists become the single non-null type, and
// $schema, $id and additionalProperties are dropped.
func GeminiSchema(s any) any {
	if s == nil {
		return map[string]any{"type": "object"}
	}
	b, err := json.Marshal(s)
	if err != nil {
		return map[string]any{"type": "object"}
	}
	var m any
	if err := json.Unmarshal(b, &m); err != nil {
		return map[string]any{"type": "object"}
	}
	return cleanSchema(m)
}

func cleanSchema(v any) any {
	switch x := v.(type) {
	case map[string]any:
		out := map[string]any{}
		for k, val := range x {
			switch k {
			case "$schema", "$id", "additionalProperties":
				continue
			case "type":
				if list, ok := val.([]any); ok {
					for _, t := range list {
						if s, ok := t.(string); ok && s != "null" {
							out["type"] = s
							break
						}
					}
					continue
				}
				out[k] = val
			default:
				out[k] = cleanSchema(val)
			}
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, e := range x {
			out[i] = cleanSchema(e)
		}
		return out
	default:
		return v
	}
}
