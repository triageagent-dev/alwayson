package ui

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"
	"github.com/triageagent-dev/alwayson/internal/llm"
	"github.com/triageagent-dev/alwayson/internal/usage"
	"google.golang.org/genai"
)

// LiveSession is the Gemini Live surface the voice proxy needs.
// *gemini.LiveSession implements it; tests use a fake.
type LiveSession interface {
	SendAudio(pcm []byte) error
	SendAudioEnd() error
	SendRealtimeText(text string) error
	SendToolResponse(resps []*genai.FunctionResponse) error
	Receive() (*genai.LiveServerMessage, error)
	Close() error
}

// LiveDialer opens a Live session with cfg.
type LiveDialer func(ctx context.Context, cfg *genai.LiveConnectConfig) (LiveSession, error)

const (
	voiceMaxSession = 15 * time.Minute
	voiceReadLimit  = 1 << 20
	voiceNote       = "\n\nYou are speaking with the user by voice. Keep answers short and conversational; read numbers and ids plainly."
)

var upgrader = websocket.Upgrader{
	ReadBufferSize:  32 << 10,
	WriteBufferSize: 32 << 10,
	CheckOrigin:     sameOrigin,
}

// sameOrigin allows the UI's own origin only (or no Origin header, e.g. tests
// and CLI clients), so another site cannot drive the Live session.
func sameOrigin(r *http.Request) bool {
	origin := r.Header.Get("Origin")
	if origin == "" {
		return true
	}
	u, err := url.Parse(origin)
	if err != nil {
		return false
	}
	return strings.EqualFold(u.Host, r.Host)
}

// voiceIn is a text frame from the browser.
type voiceIn struct {
	Type string `json:"type"` // text, end
	Text string `json:"text,omitempty"`
}

// voiceOut is a text frame to the browser. Audio goes as binary frames
// (16-bit PCM, 24 kHz, mono, little-endian).
type voiceOut struct {
	Type     string `json:"type"` // ready, transcript, text, tool, interrupted, turn_complete, error
	Role     string `json:"role,omitempty"`
	Text     string `json:"text,omitempty"`
	Finished bool   `json:"finished,omitempty"`
	Name     string `json:"name,omitempty"`
	Model    string `json:"model,omitempty"`
}

// voice upgrades to a WebSocket and proxies it to a Gemini Live session.
// Browser to server: binary frames of 16 kHz PCM16 mic audio, or JSON
// {"type":"text"|"end"}. Server to browser: binary 24 kHz PCM16 audio and
// JSON events (transcripts, tool calls, interruptions).
func (o Options) voice(w http.ResponseWriter, r *http.Request) {
	if o.Live == nil || o.Chat == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": "voice is disabled (start with --gemini)"})
		return
	}
	conn, err := upgrader.Upgrade(w, r, nil)
	if err != nil {
		o.Log.Debug().Err(err).Msg("voice upgrade failed")
		return
	}
	defer conn.Close()
	conn.SetReadLimit(voiceReadLimit)

	var wmu sync.Mutex
	send := func(mt int, b []byte) error {
		wmu.Lock()
		defer wmu.Unlock()
		_ = conn.SetWriteDeadline(time.Now().Add(10 * time.Second))
		return conn.WriteMessage(mt, b)
	}
	sendJSON := func(v voiceOut) error {
		b, _ := json.Marshal(v)
		return send(websocket.TextMessage, b)
	}

	if o.Usage != nil {
		if err := o.Usage.AllowVoice(o.VoiceModel, 0); err != nil {
			_ = sendJSON(voiceOut{Type: "error", Text: usage.UserMessage(err)})
			return
		}
	}
	ctx, cancel := context.WithTimeout(r.Context(), voiceMaxSession)
	defer cancel()
	sess, err := o.Live(ctx, o.liveConfig(ctx))
	if err != nil {
		o.Log.Warn().Err(err).Str("model", o.VoiceModel).Msg("voice: live connect failed")
		msg := "live connect failed: " + err.Error()
		if errors.Is(err, usage.ErrUsageCapped) {
			msg = usage.UserMessage(err)
		}
		_ = sendJSON(voiceOut{Type: "error", Text: msg})
		return
	}
	defer sess.Close()
	started := time.Now()
	o.Log.Info().Str("model", o.VoiceModel).Msg("voice session started")
	_ = sendJSON(voiceOut{Type: "ready", Model: o.VoiceModel})

	turns := newVoiceTurns(ctx, o.VoiceModel)
	done := make(chan struct{})
	go func() {
		defer close(done)
		defer cancel()
		defer turns.complete(false)
		o.pumpLive(ctx, sess, turns, send, sendJSON)
	}()
	if o.Usage != nil {
		go func() {
			tick := time.NewTicker(15 * time.Second)
			defer tick.Stop()
			for {
				select {
				case <-ctx.Done():
					return
				case <-tick.C:
					if err := o.Usage.AllowVoice(o.VoiceModel, time.Since(started)); err != nil {
						_ = sendJSON(voiceOut{Type: "error", Text: usage.UserMessage(err)})
						cancel()
						return
					}
				}
			}
		}()
	}

	for {
		mt, data, err := conn.ReadMessage()
		if err != nil {
			break
		}
		switch mt {
		case websocket.BinaryMessage:
			if len(data) == 0 {
				continue
			}
			if err := sess.SendAudio(data); err != nil {
				_ = sendJSON(voiceOut{Type: "error", Text: "send audio: " + err.Error()})
				cancel()
			}
		case websocket.TextMessage:
			var in voiceIn
			if json.Unmarshal(data, &in) != nil {
				continue
			}
			switch in.Type {
			case "end":
				_ = sess.SendAudioEnd()
			case "text":
				if t := strings.TrimSpace(in.Text); t != "" {
					turns.heard(t)
					_ = sess.SendRealtimeText(t)
				}
			}
		}
		if ctx.Err() != nil {
			break
		}
	}
	cancel()
	_ = sess.Close()
	<-done
	o.Log.Info().Msg("voice session ended")
}

func (o Options) liveConfig(ctx context.Context) *genai.LiveConnectConfig {
	system := o.Chat.SystemPrompt(ctx) + voiceNote
	var decls []*genai.FunctionDeclaration
	for _, d := range o.Chat.ToolDecls() {
		decls = append(decls, &genai.FunctionDeclaration{Name: d.Name, Description: d.Description, ParametersJsonSchema: llm.GeminiSchema(d.Schema)})
	}
	cfg := &genai.LiveConnectConfig{
		ResponseModalities:       []genai.Modality{genai.ModalityAudio},
		SystemInstruction:        &genai.Content{Parts: []*genai.Part{{Text: system}}},
		InputAudioTranscription:  &genai.AudioTranscriptionConfig{},
		OutputAudioTranscription: &genai.AudioTranscriptionConfig{},
	}
	if len(decls) > 0 {
		cfg.Tools = []*genai.Tool{{FunctionDeclarations: decls}}
	}
	return cfg
}

// pumpLive forwards Live messages to the browser and answers tool calls.
func (o Options) pumpLive(ctx context.Context, sess LiveSession, turns *voiceTurns, send func(int, []byte) error, sendJSON func(voiceOut) error) {
	for {
		msg, err := sess.Receive()
		if err != nil {
			if ctx.Err() == nil {
				_ = sendJSON(voiceOut{Type: "error", Text: "live: " + err.Error()})
			}
			return
		}
		if msg == nil {
			continue
		}
		turns.used(msg.UsageMetadata)
		if sc := msg.ServerContent; sc != nil {
			if sc.InputTranscription != nil && sc.InputTranscription.Text != "" {
				turns.heard(sc.InputTranscription.Text)
				_ = sendJSON(voiceOut{Type: "transcript", Role: "user", Text: sc.InputTranscription.Text, Finished: sc.InputTranscription.Finished})
			}
			if sc.OutputTranscription != nil && sc.OutputTranscription.Text != "" {
				turns.spoke(sc.OutputTranscription.Text)
				_ = sendJSON(voiceOut{Type: "transcript", Role: "model", Text: sc.OutputTranscription.Text, Finished: sc.OutputTranscription.Finished})
			}
			if sc.ModelTurn != nil {
				for _, p := range sc.ModelTurn.Parts {
					if p == nil {
						continue
					}
					if p.InlineData != nil && len(p.InlineData.Data) > 0 && strings.HasPrefix(p.InlineData.MIMEType, "audio/") {
						if err := send(websocket.BinaryMessage, p.InlineData.Data); err != nil {
							return
						}
					} else if p.Text != "" && !p.Thought {
						_ = sendJSON(voiceOut{Type: "text", Text: p.Text})
					}
				}
			}
			if sc.Interrupted {
				turns.interrupted()
				_ = sendJSON(voiceOut{Type: "interrupted"})
			}
			if sc.TurnComplete {
				turns.complete(true)
				_ = sendJSON(voiceOut{Type: "turn_complete"})
			}
		}
		if tc := msg.ToolCall; tc != nil && len(tc.FunctionCalls) > 0 {
			var resps []*genai.FunctionResponse
			for _, fc := range tc.FunctionCalls {
				if fc == nil {
					continue
				}
				_ = sendJSON(voiceOut{Type: "tool", Name: fc.Name})
				resps = append(resps, &genai.FunctionResponse{ID: fc.ID, Name: fc.Name, Response: turns.call(ctx, o.Chat, fc.Name, fc.Args)})
			}
			if err := sess.SendToolResponse(resps); err != nil {
				_ = sendJSON(voiceOut{Type: "error", Text: "tool response: " + err.Error()})
			}
		}
		if msg.GoAway != nil {
			_ = sendJSON(voiceOut{Type: "error", Text: "live session is ending (server go-away); start voice again"})
		}
	}
}
