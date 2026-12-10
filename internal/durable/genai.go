// ADK's spans as ego can read them.
package durable

import (
	"context"
	"strings"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/sdk/instrumentation"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
)

const (
	adkScope  = "gcp.vertex.agent"
	adkPrefix = adkScope + "."
)

// asGenAI hands ADK's spans on as plain GenAI spans. ego reads a trace it knows
// to be ADK's the way adk-python writes one, with the conversation in
// attributes ADK Go does not set, and so finds none: no prompt, no answer,
// nothing for a judge to score. Without ADK's marks it reads the GenAI
// attributes ADK Go does set.
type asGenAI struct{ sdktrace.SpanExporter }

func (e asGenAI) ExportSpans(ctx context.Context, spans []sdktrace.ReadOnlySpan) error {
	out := make([]sdktrace.ReadOnlySpan, len(spans))
	for i, s := range spans {
		out[i] = genaiSpan{s}
	}
	return e.SpanExporter.ExportSpans(ctx, out)
}

type genaiSpan struct{ sdktrace.ReadOnlySpan }

func (s genaiSpan) InstrumentationScope() instrumentation.Scope {
	scope := s.ReadOnlySpan.InstrumentationScope()
	if scope.Name == adkScope {
		scope.Name = "alwayson/adk"
	}
	return scope
}

func (s genaiSpan) Attributes() []attribute.KeyValue {
	var out []attribute.KeyValue
	for _, a := range s.ReadOnlySpan.Attributes() {
		if strings.HasPrefix(string(a.Key), adkPrefix) || a.Key == "gen_ai.system" && a.Value.Emit() == adkScope {
			continue
		}
		out = append(out, a)
	}
	return out
}
