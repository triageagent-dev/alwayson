package gemini

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/rs/zerolog"
	"github.com/triageagent-dev/alwayson/internal/agentspan"
	"github.com/triageagent-dev/alwayson/internal/usage"
	"google.golang.org/genai"
	"google.golang.org/genai/interactions/models/decisions"
	"google.golang.org/genai/interactions/models/operations"
)

// ErrDisabled is returned when methods are called on a nil or unconfigured client.
var ErrDisabled = errors.New("gemini client is disabled")

// Client is a thin wrapper around google.golang.org/genai for the three
// model roles used by alwayson.
type Client struct {
	sdk          *genai.Client
	cfg          Config
	log          zerolog.Logger
	auth         string
	models       Models
	decisionsErr error // set at New when the Decisions API cannot be used
	// Tracker, if set, enforces per-model usage caps and records tokens.
	Tracker *usage.Tracker
}

// Models is the resolved set of model IDs.
type Models struct {
	Decision string
	Fast     string
	Live     string
}

// Result is a text or JSON model response plus usage metadata.
type Result struct {
	Model string
	Text  string
	JSON  json.RawMessage
	Usage Usage
}

// Usage is token accounting from the API. Zero for some Decisions calls,
// which are documented as emitting no output tokens.
type Usage struct {
	PromptTokens    int32
	CandidateTokens int32
	ThoughtsTokens  int32
	TotalTokens     int32
}

// New builds a Gemini client. It contacts no models until a method is called,
// but NewClient may resolve credentials (ADC) for the Vertex backend.
func New(ctx context.Context, cfg Config, log zerolog.Logger) (*Client, error) {
	cfg = cfg.withDefaults()
	resolved, err := Resolve(cfg)
	if err != nil {
		return nil, err
	}
	sdk, err := genai.NewClient(ctx, resolved.Config)
	if err != nil {
		return nil, fmt.Errorf("creating gemini client: %w", err)
	}
	c := &Client{
		sdk:  sdk,
		cfg:  cfg,
		log:  log.With().Str("component", "gemini").Logger(),
		auth: resolved.Auth,
		models: Models{
			Decision: cfg.DecisionModel,
			Fast:     cfg.FastModel,
			Live:     cfg.LiveModel,
		},
	}
	evt := c.log.Info().
		Str("auth", resolved.Auth).
		Str("decisionModel", c.models.Decision).
		Str("fastModel", c.models.Fast).
		Str("liveModel", c.models.Live).
		Dur("timeout", cfg.Timeout).
		Str("apiVersion", resolved.Config.HTTPOptions.APIVersion)
	if resolved.Auth == AuthADC {
		evt = evt.Str("project", resolved.Project).Str("location", resolved.Location)
	}
	evt.Msg("gemini client ready")
	c.decisionsErr = c.checkDecisions()
	return c, nil
}

// Auth returns the selected auth mode (apikey or adc), or empty if disabled.
func (c *Client) Auth() string {
	if c == nil {
		return ""
	}
	return c.auth
}

// SDK returns the underlying Gen AI client, or nil if c is disabled.
func (c *Client) SDK() *genai.Client {
	if c == nil {
		return nil
	}
	return c.sdk
}

// Models returns the configured model IDs.
func (c *Client) Models() Models {
	if c == nil {
		return Models{}
	}
	return c.models
}

func (c *Client) enabled() error {
	if c == nil || c.sdk == nil {
		return ErrDisabled
	}
	return nil
}

func (c *Client) withTimeout(ctx context.Context) (context.Context, context.CancelFunc) {
	d := c.cfg.Timeout
	if d <= 0 {
		d = 30 * time.Second
	}
	return context.WithTimeout(ctx, d)
}

// BackendName is a log-friendly name for the active genai backend.
func (c *Client) BackendName() string {
	if c == nil {
		return ""
	}
	if c.auth == AuthADC {
		return "Vertex AI"
	}
	return "Gemini Developer API"
}

// DecisionsAvailable reports whether gemini-decision-1 can be called through
// the Decisions API on the active backend. It does not make a network call.
// Vertex AI is not supported; the model requires the Gemini Developer API on v1beta.
func (c *Client) DecisionsAvailable() error {
	if err := c.enabled(); err != nil {
		return err
	}
	if c.decisionsErr != nil {
		return c.decisionsErr
	}
	return nil
}

func (c *Client) checkDecisions() error {
	if c == nil || c.sdk == nil {
		return ErrDisabled
	}
	if c.sdk.Decisions == nil {
		return fmt.Errorf("decisions API client is not configured")
	}
	backend := c.sdk.ClientConfig().Backend
	if c.auth == AuthADC || backend == genai.BackendVertexAI {
		return fmt.Errorf("decisions API is not available on Vertex AI; gemini-decision-1 requires the Gemini Developer API (v1beta)")
	}
	return nil
}

// Decide asks the decision model to score a prompt through the Decisions API
// (client.Decisions.Create, POST /{api_version}/decisions on v1beta).
// gemini-decision-1 is a decision model and is never sent to generateContent.
// The optional schema is ignored; the Decisions API returns a calibrated
// choice (info, warning, or critical) and a confidence, which this method
// maps onto the same JSON object the analyzer already expects.
func (c *Client) Decide(ctx context.Context, system, prompt string, _ *genai.Schema) (*Result, error) {
	if err := c.enabled(); err != nil {
		return nil, err
	}
	if err := c.DecisionsAvailable(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(prompt) == "" {
		return nil, fmt.Errorf("decide: prompt is required")
	}
	if strings.TrimSpace(system) == "" {
		system = "Score operational issues as info, warning, or critical based on the impact on users and the business."
	}
	model := decisionModelName(c.models.Decision)
	if err := c.checkUsage(c.models.Decision, usage.ComponentDecision); err != nil {
		return nil, err
	}
	req := operations.CreateDecisionRequest{
		Body: decisions.CreateDecisionRequest{
			Input: decisions.NewInput(prompt),
			Model: model,
			Questions: map[string]decisions.Question{
				"severity": decisions.NewQuestion(decisions.ChoiceQuestion{
					Criteria: map[string]string{
						"info":     "No material user or business impact; informational only.",
						"warning":  "Degraded service or limited user impact that needs attention.",
						"critical": "Severe user or business impact; immediate attention required.",
					},
					Instructions: decisions.NewChoiceQuestionInstructions(system),
				}),
			},
		},
	}

	ctx, cancel := c.withTimeout(ctx)
	defer cancel()
	start := time.Now()
	sctx, end := agentspan.Model(ctx, usageModel(c.models.Decision), "leader_"+usage.ComponentDecision, system, []agentspan.Message{{Role: "user", Text: prompt}})
	resp, err := c.sdk.Decisions.Create(sctx, req)
	latency := time.Since(start)
	endDecision(end, resp, err)
	if err != nil {
		c.recordUsage(c.models.Decision, usage.ComponentDecision, Usage{}, latency, err)
		c.log.Warn().Str("method", "decisions").Str("model", model).Dur("latency", latency).Err(err).Msg("decisions failed")
		return nil, err
	}
	out, err := resultFromDecision(model, resp)
	if err != nil {
		c.recordUsage(c.models.Decision, usage.ComponentDecision, Usage{}, latency, err)
		c.log.Warn().Str("method", "decisions").Str("model", model).Dur("latency", latency).Err(err).Msg("decisions failed")
		return nil, err
	}
	c.recordUsage(c.models.Decision, usage.ComponentDecision, out.Usage, latency, nil)
	c.log.Debug().
		Str("method", "decisions").
		Str("model", model).
		Dur("latency", latency).
		Int32("promptTokens", out.Usage.PromptTokens).
		Int32("totalTokens", out.Usage.TotalTokens).
		Msg("decisions")
	return out, nil
}

func decisionModelName(id string) string {
	id = strings.TrimSpace(id)
	if id == "" {
		id = "gemini-decision-1"
	}
	if strings.HasPrefix(id, "models/") {
		return id
	}
	return "models/" + id
}

func resultFromDecision(model string, resp *operations.CreateDecisionResponse) (*Result, error) {
	if resp == nil || resp.CreateDecisionResponse == nil {
		return nil, fmt.Errorf("decide: empty decisions response")
	}
	ans, ok := resp.CreateDecisionResponse.Answers["severity"]
	if !ok || ans.ChoiceAnswer == nil {
		return nil, fmt.Errorf("decide: response missing a choice answer for question %q", "severity")
	}
	ch := ans.ChoiceAnswer
	choice := strings.TrimSpace(ch.Choice)
	if choice == "" {
		return nil, fmt.Errorf("decide: empty choice")
	}
	prob := ch.Confidence
	if ch.Probabilities != nil {
		if p, ok := ch.Probabilities[choice]; ok {
			prob = p
		}
	}
	payload, err := json.Marshal(struct {
		Severity    string  `json:"severity"`
		Reason      string  `json:"reason"`
		Probability float64 `json:"probability"`
	}{
		Severity:    choice,
		Reason:      "decision model selected " + choice,
		Probability: prob,
	})
	if err != nil {
		return nil, err
	}
	out := &Result{Model: model, Text: string(payload), JSON: payload}
	if u := resp.CreateDecisionResponse.Usage; u != nil {
		if u.TotalTokens != nil {
			out.Usage.TotalTokens = int32(*u.TotalTokens)
		}
		if u.TotalInputTokens != nil {
			out.Usage.PromptTokens = int32(*u.TotalInputTokens)
		}
		if u.TotalOutputTokens != nil {
			out.Usage.CandidateTokens = int32(*u.TotalOutputTokens)
		}
	}
	return out, nil
}

// Summarize uses the fast model (gemini-3.5-flash-lite) to summarize text.
func (c *Client) Summarize(ctx context.Context, text string) (*Result, error) {
	if err := c.enabled(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(text) == "" {
		return nil, fmt.Errorf("summarize: text is required")
	}
	prompt := "Summarize the following text concisely.\n\n" + text
	return c.generate(ctx, c.models.Fast, usage.ComponentSummarize, prompt, nil, false)
}

// Classify uses the fast model to label text as structured JSON
// {"label": string, "reason": string}.
func (c *Client) Classify(ctx context.Context, text string) (*Result, error) {
	if err := c.enabled(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(text) == "" {
		return nil, fmt.Errorf("classify: text is required")
	}
	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"label":  {Type: genai.TypeString},
			"reason": {Type: genai.TypeString},
		},
		Required: []string{"label", "reason"},
	}
	cfg := &genai.GenerateContentConfig{
		ResponseMIMEType: "application/json",
		ResponseSchema:   schema,
		SystemInstruction: &genai.Content{Parts: []*genai.Part{{
			Text: "Classify the input. Reply only with JSON object fields label and reason.",
		}}},
	}
	return c.generate(ctx, c.models.Fast, usage.ComponentClassify, text, cfg, true)
}

func (c *Client) generate(ctx context.Context, model, component, prompt string, cfg *genai.GenerateContentConfig, expectJSON bool) (*Result, error) {
	if err := c.checkUsage(model, component); err != nil {
		return nil, err
	}
	ctx, cancel := c.withTimeout(ctx)
	defer cancel()
	start := time.Now()
	sctx, end := agentspan.Model(ctx, usageModel(model), "leader_"+component, "", []agentspan.Message{{Role: "user", Text: prompt}})
	resp, err := c.sdk.Models.GenerateContent(sctx, model, genai.Text(prompt), cfg)
	latency := time.Since(start)
	if err != nil {
		end("", agentspan.Usage{}, err)
		c.recordUsage(model, component, Usage{}, latency, err)
		c.log.Debug().Str("model", model).Dur("latency", latency).Err(err).Msg("generateContent failed")
		return nil, err
	}
	out := &Result{Model: model, Text: strings.TrimSpace(resp.Text()), Usage: usageFrom(resp)}
	end(out.Text, agentspan.Usage{Input: int64(out.Usage.PromptTokens), Output: int64(out.Usage.CandidateTokens) + int64(out.Usage.ThoughtsTokens)}, nil)
	if expectJSON && out.Text != "" {
		out.JSON = json.RawMessage(out.Text)
	}
	c.recordUsage(model, component, out.Usage, latency, nil)
	c.log.Debug().
		Str("model", model).
		Dur("latency", latency).
		Int32("promptTokens", out.Usage.PromptTokens).
		Int32("candidateTokens", out.Usage.CandidateTokens).
		Int32("totalTokens", out.Usage.TotalTokens).
		Msg("generateContent")
	return out, nil
}

func usageFrom(resp *genai.GenerateContentResponse) Usage {
	if resp == nil || resp.UsageMetadata == nil {
		return Usage{}
	}
	u := resp.UsageMetadata
	return Usage{
		PromptTokens:    u.PromptTokenCount,
		CandidateTokens: u.CandidatesTokenCount,
		ThoughtsTokens:  u.ThoughtsTokenCount,
		TotalTokens:     u.TotalTokenCount,
	}
}

// ConnectLive opens a bidirectional Live API session on the live model.
// The underlying client must use API version v1beta (set in Resolve).
func (c *Client) ConnectLive(ctx context.Context, cfg *genai.LiveConnectConfig) (*LiveSession, error) {
	return c.ConnectLiveModel(ctx, "", cfg)
}

// ConnectLiveModel opens a Live API session on model (empty means the
// configured live model, default gemini-3.8-live).
func (c *Client) ConnectLiveModel(ctx context.Context, model string, cfg *genai.LiveConnectConfig) (*LiveSession, error) {
	if err := c.enabled(); err != nil {
		return nil, err
	}
	if strings.TrimSpace(model) == "" {
		model = c.models.Live
	}
	if err := c.checkVoice(model, 0); err != nil {
		return nil, err
	}
	start := time.Now()
	sess, err := c.sdk.Live.Connect(ctx, model, cfg)
	if err != nil {
		c.recordUsage(model, usage.ComponentVoice, Usage{}, time.Since(start), err)
		c.log.Debug().Str("model", model).Dur("latency", time.Since(start)).Err(err).Msg("live connect failed")
		return nil, err
	}
	c.recordUsage(model, usage.ComponentVoice, Usage{}, time.Since(start), nil)
	c.log.Debug().Str("model", model).Dur("latency", time.Since(start)).Msg("live connected")
	return &LiveSession{inner: sess, log: c.log, model: model, client: c, started: start}, nil
}

// LiveSession is a bidirectional Live API connection.
type LiveSession struct {
	inner   *genai.Session
	log     zerolog.Logger
	model   string
	client  *Client
	started time.Time
}

// SendText sends a complete user turn.
func (s *LiveSession) SendText(text string) error {
	if s == nil || s.inner == nil {
		return ErrDisabled
	}
	turnComplete := true
	return s.inner.SendClientContent(genai.LiveClientContentInput{
		Turns:        []*genai.Content{{Parts: []*genai.Part{{Text: text}}}},
		TurnComplete: &turnComplete,
	})
}

// SendAudio streams one chunk of 16-bit little-endian PCM at 16 kHz.
func (s *LiveSession) SendAudio(pcm []byte) error {
	if s == nil || s.inner == nil {
		return ErrDisabled
	}
	return s.inner.SendRealtimeInput(genai.LiveRealtimeInput{Audio: &genai.Blob{MIMEType: "audio/pcm;rate=16000", Data: pcm}})
}

// SendAudioEnd tells the model the audio stream paused (mic off).
func (s *LiveSession) SendAudioEnd() error {
	if s == nil || s.inner == nil {
		return ErrDisabled
	}
	return s.inner.SendRealtimeInput(genai.LiveRealtimeInput{AudioStreamEnd: true})
}

// SendRealtimeText sends typed text as realtime input.
func (s *LiveSession) SendRealtimeText(text string) error {
	if s == nil || s.inner == nil {
		return ErrDisabled
	}
	return s.inner.SendRealtimeInput(genai.LiveRealtimeInput{Text: text})
}

// SendToolResponse answers tool calls from the model.
func (s *LiveSession) SendToolResponse(resps []*genai.FunctionResponse) error {
	if s == nil || s.inner == nil {
		return ErrDisabled
	}
	return s.inner.SendToolResponse(genai.LiveToolResponseInput{FunctionResponses: resps})
}

// Model returns the live model ID of the session.
func (s *LiveSession) Model() string {
	if s == nil {
		return ""
	}
	return s.model
}

// Receive blocks until the next server message.
func (s *LiveSession) Receive() (*genai.LiveServerMessage, error) {
	if s == nil || s.inner == nil {
		return nil, ErrDisabled
	}
	return s.inner.Receive()
}

// Close ends the session.
func (s *LiveSession) Close() error {
	if s == nil || s.inner == nil {
		return nil
	}
	if s.client != nil && !s.started.IsZero() {
		s.client.recordVoice(s.model, time.Since(s.started))
		s.started = time.Time{}
	}
	return s.inner.Close()
}

// TextFromLiveMessage extracts concatenated text parts from a server message.
func TextFromLiveMessage(msg *genai.LiveServerMessage) string {
	if msg == nil || msg.ServerContent == nil || msg.ServerContent.ModelTurn == nil {
		return ""
	}
	var b strings.Builder
	for _, p := range msg.ServerContent.ModelTurn.Parts {
		if p != nil && p.Text != "" {
			b.WriteString(p.Text)
		}
	}
	return b.String()
}

// endDecision closes the span of a decisions call with what it answered.
func endDecision(end func(string, agentspan.Usage, error), resp *operations.CreateDecisionResponse, err error) {
	if err != nil {
		end("", agentspan.Usage{}, err)
		return
	}
	out, rerr := resultFromDecision("", resp)
	if rerr != nil {
		end("", agentspan.Usage{}, rerr)
		return
	}
	end(out.Text, agentspan.Usage{Input: int64(out.Usage.PromptTokens), Output: int64(out.Usage.CandidateTokens)}, nil)
}
