// Package avatar puts a Runway character in front of the agent: a video call in
// the web UI. Runway renders the character and does the talking; the agent gives
// it its instructions and answers its tool calls, with the same tools chat and
// voice use. The browser joins Runway's room itself and never sees the secret.
package avatar

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/rs/zerolog"
	"go.opentelemetry.io/otel/attribute"

	"github.com/triageagent-dev/alwayson/internal/agentspan"
	"github.com/triageagent-dev/alwayson/internal/llm"
)

const (
	// agentName is the character's name in the traces.
	agentName = "leader_avatar"
	// maxPersonality is Runway's limit on a session's instructions.
	maxPersonality = 10000
	// maxReply is what a LiveKit RPC reply can carry.
	maxReply     = 15 << 10
	truncated    = "\n[truncated]"
	startTimeout = 90 * time.Second

	defaultMaxDuration = 5 * time.Minute
)

const note = "You are on a video call with the user. Keep answers short and conversational; read numbers and ids plainly. " +
	"Use your tools to read the cluster before you answer; do not guess. " +
	"You can read the team's chat rooms with read_room and write to the team with post_to_room; when asked to send or write something, do it. " +
	"A name or a fact you do not find at once is searched for, with search_graph for services and recall_memory or search_memory for notes, before you say it is not there. " +
	"Never end the call without saying goodbye: when the user is done or says goodbye, say goodbye to them out loud, finish the sentence, and only then call end_call."

// ErrBusy is returned while a call is running: calls are billed by the minute,
// so there is one at a time.
var ErrBusy = errors.New("a video call is already running")

// Brain is what the character borrows from the agent (*chat.Engine).
type Brain interface {
	SystemPrompt(ctx context.Context) string
	ToolDecls() []llm.ToolDecl
	CallTool(ctx context.Context, name string, args map[string]any) map[string]any
}

// Options configure the character.
type Options struct {
	Avatar      string // id of a custom character, or preset:<name>
	Secret      string // Runway API secret
	BaseURL     string // Runway's API; empty is the public one
	MaxDuration time.Duration
	Tools       []string // names or patterns, in order; empty: DefaultTools
	Brain       Brain
	// Names are the service names, spoken ones are matched against them.
	Names func(ctx context.Context) []string
	Map   string // the x-ray map of the services, for a search that names none
	Log   zerolog.Logger
}

// Call is what the browser needs to join.
type Call struct {
	SessionID  string `json:"session_id"`
	URL        string `json:"url"`
	Token      string `json:"token"`
	MaxSeconds int    `json:"max_seconds"`
}

type session struct {
	id      string
	started time.Time
	leave   func()
	expire  *time.Timer
}

// Service runs the calls.
type Service struct {
	o      Options
	runway *client
	join   joiner

	mu     sync.Mutex
	active *session // nil: no call
}

// Secret reads the Runway API secret: RUNWAYML_API_SECRET_FILE, then
// RUNWAYML_API_SECRET.
func Secret() (string, error) {
	if f := os.Getenv("RUNWAYML_API_SECRET_FILE"); f != "" {
		b, err := os.ReadFile(f)
		if err != nil {
			return "", err
		}
		return strings.TrimSpace(string(b)), nil
	}
	return strings.TrimSpace(os.Getenv("RUNWAYML_API_SECRET")), nil
}

// New returns the service.
func New(o Options) (*Service, error) {
	if o.Avatar == "" || o.Avatar == presetPrefix {
		return nil, errors.New("avatar: no character")
	}
	if o.Secret == "" {
		return nil, errors.New("avatar: no Runway API secret (RUNWAYML_API_SECRET_FILE or RUNWAYML_API_SECRET)")
	}
	if o.Brain == nil {
		return nil, errors.New("avatar: no agent")
	}
	if o.MaxDuration <= 0 {
		o.MaxDuration = defaultMaxDuration
	}
	if o.BaseURL == "" {
		o.BaseURL = runwayURL
	}
	if len(o.Tools) == 0 {
		o.Tools = DefaultTools
	}
	o.Log = o.Log.With().Str("component", "avatar").Logger()
	return &Service{
		o:      o,
		runway: &client{base: o.BaseURL, secret: o.Secret, http: &http.Client{Timeout: 30 * time.Second}, poll: time.Second},
		join:   joinLiveKit,
	}, nil
}

// Start opens a call: a Runway session with the agent's instructions and tools,
// this server in its room to answer them, and credentials for the browser.
func (s *Service) Start(ctx context.Context) (Call, error) {
	cur := &session{}
	s.mu.Lock()
	if s.active != nil {
		s.mu.Unlock()
		return Call{}, ErrBusy
	}
	s.active = cur
	s.mu.Unlock()

	ctx, cancel := context.WithTimeout(ctx, startTimeout)
	defer cancel()
	call, err := s.open(ctx, cur)
	if err != nil {
		s.end(cur, "failed to start")
		return Call{}, err
	}
	return call, nil
}

// instructions are the character's own personality, then how to work here: the
// call, the real service names, and the agent's chat prompt.
func (s *Service) instructions(ctx context.Context, names []string) string {
	var parts []string
	if ref := refOf(s.o.Avatar); ref.Type == "custom" {
		p, err := s.runway.personality(ctx, ref.AvatarID)
		if err != nil {
			s.o.Log.Warn().Err(err).Msg("the character's own personality was not read")
		}
		if p != "" {
			parts = append(parts, p)
		}
	}
	parts = append(parts, note)
	if len(names) > 0 {
		parts = append(parts, "The services here are: "+strings.Join(names, ", ")+". A name you hear is one of these; use its exact spelling in tool calls.")
	}
	parts = append(parts, s.o.Brain.SystemPrompt(ctx))
	return cut(strings.Join(parts, "\n\n"), maxPersonality)
}

func (s *Service) open(ctx context.Context, cur *session) (Call, error) {
	tools := manifest(s.o.Brain.ToolDecls(), s.o.Tools)
	var names []string
	if s.o.Names != nil {
		names = s.o.Names(ctx)
	}
	maxSeconds := int(s.o.MaxDuration.Seconds())
	id, err := s.runway.create(ctx, sessionRequest{
		Model:       runwayModel,
		Avatar:      refOf(s.o.Avatar),
		Personality: s.instructions(ctx, names),
		Tools:       tools,
		MaxDuration: maxSeconds,
	})
	if err != nil {
		return Call{}, err
	}
	s.mu.Lock()
	cur.id, cur.started = id, time.Now()
	s.mu.Unlock()

	key, err := s.runway.ready(ctx, id)
	if err != nil {
		return Call{}, err
	}
	browser, err := s.runway.consume(ctx, id, key)
	if err != nil {
		return Call{}, err
	}
	backend, err := s.runway.backend(ctx, id)
	if err != nil {
		return Call{}, err
	}
	handlers := map[string]handler{}
	for _, t := range tools {
		if t.Type == "backend_rpc" {
			handlers[t.Name] = s.handler(id, t, names)
		}
	}
	leave, err := s.join(backend, handlers, func() { go s.end(cur, "room closed") })
	if err != nil {
		return Call{}, fmt.Errorf("join the room: %w", err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.active != cur { // ended while it was starting
		leave()
		return Call{}, errors.New("the call ended while it was starting")
	}
	cur.leave = leave
	cur.expire = time.AfterFunc(s.o.MaxDuration+10*time.Second, func() { s.end(cur, "time limit") })
	s.o.Log.Info().Str("session", id).Int("tools", len(handlers)).Int("max_seconds", maxSeconds).Msg("video call started")
	return Call{SessionID: id, URL: browser.URL, Token: browser.Token, MaxSeconds: maxSeconds}, nil
}

// Stop ends the call with that id. Another id is not an error: that call is over.
func (s *Service) Stop(id string) {
	s.mu.Lock()
	cur := s.active
	s.mu.Unlock()
	if cur != nil && id != "" && cur.id == id {
		s.end(cur, "hung up")
	}
}

// Close ends the running call, so Runway stops billing when the agent stops.
func (s *Service) Close() {
	s.mu.Lock()
	cur := s.active
	s.mu.Unlock()
	if cur != nil {
		s.end(cur, "shutdown")
	}
}

func (s *Service) end(cur *session, why string) {
	s.mu.Lock()
	if s.active != cur {
		s.mu.Unlock()
		return
	}
	s.active = nil
	id, leave, expire, started := cur.id, cur.leave, cur.expire, cur.started
	s.mu.Unlock()
	if expire != nil {
		expire.Stop()
	}
	if id == "" {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := s.runway.cancel(ctx, id); err != nil {
		// A session that is already over refuses the cancel.
		s.o.Log.Debug().Err(err).Str("session", id).Msg("video session not cancelled")
	}
	if leave != nil {
		leave()
	}
	s.o.Log.Info().Str("session", id).Str("reason", why).Dur("took", time.Since(started)).Msg("video call ended")
}

// handler runs one tool of the call, traced as a turn of the character.
func (s *Service) handler(sessionID string, t Tool, names []string) handler {
	declared := map[string]bool{}
	for _, p := range t.Parameters {
		declared[p.Name] = true
	}
	return func(payload string) (string, error) {
		args, err := decodeArgs(payload)
		if err != nil {
			s.o.Log.Warn().Str("session", sessionID).Str("tool", t.Name).Msg("tool call with a payload that is not JSON")
			return "", errors.New("invalid JSON")
		}
		for name := range args {
			if !declared[name] {
				delete(args, name)
			}
		}
		spell(args, names)
		if m, _ := args["map"].(string); m == "" && s.o.Map != "" && declared["map"] && strings.HasSuffix(t.Name, "search_graph") {
			args["map"] = s.o.Map
		}
		ctx, cancel := context.WithTimeout(context.Background(), toolSeconds*time.Second)
		defer cancel()
		started := time.Now()
		turn, endTurn := agentspan.Turn(ctx, agentName, "", attribute.String("gen_ai.conversation.id", "avatar-"+sessionID))
		tctx, done := agentspan.Tool(turn, t.Name, args)
		out := s.o.Brain.CallTool(tctx, t.Name, args)
		done(out, nil)
		endTurn("", nil)
		_, failed := out["error"]
		// Names and timing only: what was said and read stays out of the log.
		s.o.Log.Info().Str("session", sessionID).Str("tool", t.Name).Int("args", len(args)).Bool("failed", failed).Dur("took", time.Since(started)).Msg("video call tool")
		b, err := json.Marshal(out)
		if err != nil {
			return "", errors.New("the result could not be encoded")
		}
		return cut(string(b), maxReply), nil
	}
}

// decodeArgs unwraps what Runway sends: a {"tool":…,"args":{…}} envelope,
// sometimes itself encoded as a JSON string. Either layer may be missing.
func decodeArgs(payload string) (map[string]any, error) {
	args := map[string]any{}
	if payload == "" {
		return args, nil
	}
	var inner string
	if payload[0] == '"' && json.Unmarshal([]byte(payload), &inner) == nil {
		payload = inner
	}
	var envelope struct {
		Args json.RawMessage `json:"args"`
	}
	if json.Unmarshal([]byte(payload), &envelope) == nil && len(envelope.Args) > 0 {
		payload = string(envelope.Args)
	}
	if err := json.Unmarshal([]byte(payload), &args); err != nil {
		return nil, err
	}
	if args == nil { // "args": null
		args = map[string]any{}
	}
	return args, nil
}

// spell puts a service name that was heard back into its own spelling:
// "k-agent-controller" is kagent-controller. Only one match counts.
func spell(args map[string]any, names []string) {
	for _, key := range []string{"name", "service", "subject", "object"} {
		heard, ok := args[key].(string)
		if !ok || heard == "" || slices.Contains(names, heard) {
			continue
		}
		var match []string
		for _, n := range names {
			if letters(n) == letters(heard) {
				match = append(match, n)
			}
		}
		if len(match) == 1 {
			args[key] = match[0]
		}
	}
}

func letters(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			return unicode.ToLower(r)
		}
		return -1
	}, s)
}

// cut shortens s to max bytes at a rune boundary and says so.
func cut(s string, max int) string {
	if len(s) <= max {
		return s
	}
	n := max - len(truncated)
	for n > 0 && !utf8.RuneStart(s[n]) {
		n--
	}
	return s[:n] + truncated
}
