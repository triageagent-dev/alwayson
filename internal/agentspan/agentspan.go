// Package agentspan writes the spans of the agent work that does not run on
// ADK (chat, reflection, decisions) in the OpenTelemetry GenAI conventions, so
// that ego reads each piece of work as one turn: a root invoke_agent span with
// the model and tool calls under it. ADK writes its own for the spots.
package agentspan

import (
	"context"
	"encoding/json"
	"os"
	"strings"
	"unicode/utf8"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
)

const (
	scope = "alwayson/agent"
	// ThreadPrefix names the thread of an always-on agent for ego: one thread
	// for each agent, however many processes do its work.
	ThreadPrefix = "alwayson/"
	maxContent   = 16000 // bytes of one prompt, answer, argument or result
	// captureEnv is the switch ADK reads for the same question.
	captureEnv = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"
)

// Message is one message of a conversation.
type Message struct {
	Role string
	Text string
}

// Usage is what a model call cost.
type Usage struct {
	Input, Output, CacheRead int64
}

type agentKey struct{}

// Agent is the agent whose turn ctx is in, empty outside a turn.
func Agent(ctx context.Context) string {
	s, _ := ctx.Value(agentKey{}).(string)
	return s
}

// Capture reports whether prompts and answers go on the spans.
func Capture() bool {
	switch strings.ToUpper(strings.TrimSpace(os.Getenv(captureEnv))) {
	case "SPAN_ONLY", "SPAN_AND_EVENT":
		return true
	}
	return false
}

// Turn starts one piece of work of an agent. Call end once, with the answer.
func Turn(ctx context.Context, agent, input string, extra ...attribute.KeyValue) (context.Context, func(output string, err error)) {
	attrs := append([]attribute.KeyValue{
		attribute.String("gen_ai.operation.name", "invoke_agent"),
		attribute.String("gen_ai.agent.name", agent),
		// ego up to 0.10 reads a span's thread from ego.trace_thread, later ones from ego.thread.
		attribute.String("ego.trace_thread", ThreadPrefix+agent),
		attribute.String("ego.thread", ThreadPrefix+agent),
	}, extra...)
	ctx, span := otel.Tracer(scope).Start(ctx, "invoke_agent "+agent, trace.WithNewRoot(), trace.WithAttributes(attrs...))
	if Capture() && input != "" && span.IsRecording() {
		span.SetAttributes(attribute.String("gen_ai.input.messages", messages([]Message{{"user", input}})))
	}
	return context.WithValue(ctx, agentKey{}, agent), func(output string, err error) {
		if Capture() && output != "" && span.IsRecording() {
			span.SetAttributes(attribute.String("gen_ai.output.messages", messages([]Message{{"assistant", output}})))
		}
		finish(span, err)
	}
}

// Model starts one model call. agent names it outside a turn.
func Model(ctx context.Context, model, agent, system string, input []Message) (context.Context, func(output string, u Usage, err error)) {
	if a := Agent(ctx); a != "" {
		agent = a
	}
	ctx, span := otel.Tracer(scope).Start(ctx, "generate_content "+model, trace.WithSpanKind(trace.SpanKindClient), trace.WithAttributes(
		attribute.String("gen_ai.operation.name", "generate_content"),
		attribute.String("gen_ai.provider.name", provider(model)),
		attribute.String("gen_ai.request.model", model),
		attribute.String("gen_ai.agent.name", agent),
	))
	if Capture() && span.IsRecording() {
		if system != "" {
			span.SetAttributes(attribute.String("gen_ai.system_instructions", encode([]part{{Type: "text", Content: clip(system)}})))
		}
		if len(input) > 0 {
			span.SetAttributes(attribute.String("gen_ai.input.messages", messages(input)))
		}
	}
	return ctx, func(output string, u Usage, err error) {
		span.SetAttributes(
			attribute.Int64("gen_ai.usage.input_tokens", u.Input),
			attribute.Int64("gen_ai.usage.output_tokens", u.Output),
			attribute.Int64("gen_ai.usage.cache_read.input_tokens", u.CacheRead),
		)
		if Capture() && output != "" && span.IsRecording() {
			span.SetAttributes(attribute.String("gen_ai.output.messages", messages([]Message{{"assistant", output}})))
		}
		finish(span, err)
	}
}

// Tool starts one tool call. A result that is an {"error": …} map marks it failed.
func Tool(ctx context.Context, name string, args map[string]any) (context.Context, func(result map[string]any, err error)) {
	ctx, span := otel.Tracer(scope).Start(ctx, "execute_tool "+name, trace.WithAttributes(
		attribute.String("gen_ai.operation.name", "execute_tool"),
		attribute.String("gen_ai.tool.name", name),
	))
	if a := Agent(ctx); a != "" {
		span.SetAttributes(attribute.String("gen_ai.agent.name", a))
	}
	if Capture() && span.IsRecording() && args != nil {
		span.SetAttributes(attribute.String("gen_ai.tool.call.arguments", clip(encode(args))))
	}
	return ctx, func(result map[string]any, err error) {
		if Capture() && span.IsRecording() && result != nil {
			span.SetAttributes(attribute.String("gen_ai.tool.call.result", clip(encode(result))))
		}
		if msg, ok := result["error"].(string); ok && err == nil && msg != "" {
			span.SetStatus(codes.Error, clip(msg))
		}
		finish(span, err)
	}
}

// Input puts what was said on a span that was started before it was known.
func Input(ctx context.Context, text string) {
	span := trace.SpanFromContext(ctx)
	if Capture() && text != "" && span.IsRecording() {
		span.SetAttributes(attribute.String("gen_ai.input.messages", messages([]Message{{"user", text}})))
	}
}

// provider is the conventions' name for who serves a model.
func provider(model string) string {
	if strings.HasPrefix(model, "claude") {
		return "anthropic"
	}
	return "gcp.gemini"
}

func finish(span trace.Span, err error) {
	if err != nil {
		span.SetStatus(codes.Error, clip(err.Error()))
		span.SetAttributes(attribute.String("error.type", "_OTHER"))
	}
	span.End()
}

type part struct {
	Type    string `json:"type"`
	Content string `json:"content"`
}

type message struct {
	Role  string `json:"role"`
	Parts []part `json:"parts"`
}

func messages(in []Message) string {
	// The latest messages are the ones that matter; keep the whole within bounds.
	out := make([]message, 0, len(in))
	left := 4 * maxContent
	for i := len(in) - 1; i >= 0 && left > 0; i-- {
		text := clip(in[i].Text)
		if text == "" {
			continue
		}
		left -= len(text)
		out = append([]message{{Role: in[i].Role, Parts: []part{{Type: "text", Content: text}}}}, out...)
	}
	return encode(out)
}

func encode(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		return ""
	}
	return string(b)
}

func clip(s string) string {
	if len(s) <= maxContent {
		return s
	}
	n := maxContent
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:n] + "…"
}
