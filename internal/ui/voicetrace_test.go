package ui

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"
)

type oneTool struct{}

func (oneTool) CallTool(context.Context, string, map[string]any) map[string]any {
	return map[string]any{"ok": true}
}

func TestAVoiceReplyIsOneTurn(t *testing.T) {
	t.Setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY")
	rec := tracetest.NewSpanRecorder()
	before := otel.GetTracerProvider()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(rec)))
	defer otel.SetTracerProvider(before)

	v := newVoiceTurns(context.Background(), "gemini-live")
	v.heard("is demo-web ")
	v.heard("healthy?")
	v.call(context.Background(), oneTool{}, "list_issues", nil)
	v.spoke("It is.")
	v.used(&genai.UsageMetadata{PromptTokenCount: 40, ResponseTokenCount: 7})
	v.complete(true)
	v.complete(true) // nothing under way: nothing more

	spans := rec.Ended()
	require.Len(t, spans, 3)
	attrs := func(name string) string {
		for _, s := range spans {
			if strings.HasPrefix(s.Name(), name) {
				out := ""
				for _, a := range s.Attributes() {
					out += string(a.Key) + "=" + a.Value.Emit() + "\n"
				}
				require.Equal(t, spans[2].SpanContext().TraceID(), s.SpanContext().TraceID())
				return out
			}
		}
		t.Fatalf("no %s span", name)
		return ""
	}
	require.Contains(t, attrs("invoke_agent leader_voice"), "is demo-web healthy?")
	require.Contains(t, attrs("invoke_agent leader_voice"), "gen_ai.conversation.id=voice-")
	require.Contains(t, attrs("generate_content"), "gen_ai.usage.input_tokens=40")
	require.Contains(t, attrs("generate_content"), "gen_ai.provider.name=gcp.gemini")
	require.Contains(t, attrs("execute_tool"), "list_issues")
}
