// A voice call in the traces: each reply is one turn, with the words both ways
// as the Live API transcribes them, the tools it used and its tokens. All turns
// of one call share a conversation id. No audio is sent.
package ui

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"strings"
	"sync"

	"go.opentelemetry.io/otel/attribute"
	"google.golang.org/genai"

	"github.com/triageagent-dev/alwayson/internal/agentspan"
)

// voiceAgent is the voice's name in the traces.
const voiceAgent = "leader_voice"

type voiceTool interface {
	CallTool(ctx context.Context, name string, args map[string]any) map[string]any
}

// voiceTurns collects one reply at a time. The browser reader and the Live
// reader both write to it.
type voiceTurns struct {
	call_  context.Context
	model  string
	callID string

	mu     sync.Mutex
	turn   context.Context // nil: no reply is under way
	llm    context.Context
	endT   func(string, error)
	endM   func(string, agentspan.Usage, error)
	said   strings.Builder // what the person said; it may arrive before the reply starts
	answer strings.Builder
	usage  agentspan.Usage
	cut    bool
}

func newVoiceTurns(ctx context.Context, model string) *voiceTurns {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return &voiceTurns{call_: ctx, model: model, callID: "voice-" + hex.EncodeToString(b[:])}
}

// open starts the reply's spans, once. Must be called with mu held.
func (v *voiceTurns) open() {
	if v.turn != nil {
		return
	}
	v.turn, v.endT = agentspan.Turn(v.call_, voiceAgent, "", attribute.String("gen_ai.conversation.id", v.callID))
	v.llm, v.endM = agentspan.Model(v.turn, v.model, voiceAgent, "", nil)
}

func (v *voiceTurns) heard(text string) {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.said.WriteString(text)
}

func (v *voiceTurns) spoke(text string) {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.open()
	v.answer.WriteString(text)
}

func (v *voiceTurns) used(u *genai.UsageMetadata) {
	if u == nil {
		return
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	v.usage.Input += int64(u.PromptTokenCount + u.ToolUsePromptTokenCount)
	v.usage.Output += int64(u.ResponseTokenCount + u.ThoughtsTokenCount)
	v.usage.CacheRead += int64(u.CachedContentTokenCount)
}

func (v *voiceTurns) interrupted() {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.cut = true
}

// call runs a tool of the reply under its span.
func (v *voiceTurns) call(ctx context.Context, tools voiceTool, name string, args map[string]any) map[string]any {
	v.mu.Lock()
	v.open()
	turn := v.turn
	v.mu.Unlock()
	_, done := agentspan.Tool(turn, name, args)
	out := tools.CallTool(ctx, name, args)
	done(out, nil)
	return out
}

// complete ends the reply under way. finished is false when the call ended
// first.
func (v *voiceTurns) complete(finished bool) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.turn == nil {
		return
	}
	said, answer := strings.TrimSpace(v.said.String()), strings.TrimSpace(v.answer.String())
	agentspan.Input(v.llm, said)
	agentspan.Input(v.turn, said)
	if v.cut || !finished {
		answer += " [interrupted]"
	}
	v.endM(answer, v.usage, nil)
	v.endT(answer, nil)
	v.turn, v.llm, v.cut, v.usage = nil, nil, false, agentspan.Usage{}
	v.said.Reset()
	v.answer.Reset()
}
