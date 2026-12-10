package reflection

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"github.com/rs/zerolog"
	"github.com/triageagent-dev/alwayson/internal/agentspan"
	"github.com/triageagent-dev/alwayson/internal/analyzer"
	"github.com/triageagent-dev/alwayson/internal/issue"
	"github.com/triageagent-dev/alwayson/internal/observe"
	"github.com/triageagent-dev/alwayson/internal/rules"
)

// Config configures the loop. Zero values take the documented defaults.
type Config struct {
	Model            string        // default gemini-3.8-flash
	Interval         time.Duration // scheduled pass interval, default 3h
	CheckInterval    time.Duration // change check interval, default 10m
	MinEarlyGap      time.Duration // min gap between early passes, default 30m
	StaleAfter       time.Duration // summary age that needs review, default 6h
	PressureWindow   time.Duration // window for pressure events, default 1h
	PassTimeout      time.Duration // whole pass timeout, default 5m
	StartDelay       time.Duration // first check after start, default 1m
	MaxToolCalls     int           // tool calls per pass, default 16
	MaxTurns         int           // model turns per pass, default 10
	MaxMemoryWrites  int           // add/replace per pass, default and hard max 3
	MaxRetire        int           // expire/reject per pass, default 5
	MaxMessages      int           // team messages per pass, default 3
	IssueActions     bool          // allow open/close/merge/update (default off)
	RulesEnabled     bool          // allow temporary rules (default off)
	DryRun           bool          // log optional actions and rules without applying them
	MaxActions       int           // issue actions per pass, default 3
	MaxRules         int           // rules per pass, default 2
	DefaultRuleTTL   time.Duration // default 1h
	DefaultWorkspace string        // the controller's workspace
	IssueDebounce    time.Duration // debounce for issue-store hooks, default 45s
	CriticalBypass   bool          // new critical/high bypasses MinEarlyGap once
}

func (c Config) withDefaults() Config {
	if c.Model == "" {
		c.Model = "gemini-3.8-flash"
	}
	if c.Interval <= 0 {
		c.Interval = 3 * time.Hour
	}
	if c.CheckInterval <= 0 {
		c.CheckInterval = 10 * time.Minute
	}
	if c.MinEarlyGap <= 0 {
		c.MinEarlyGap = 30 * time.Minute
	}
	if c.StaleAfter <= 0 {
		c.StaleAfter = 6 * time.Hour
	}
	if c.PressureWindow <= 0 {
		c.PressureWindow = time.Hour
	}
	if c.PassTimeout <= 0 {
		c.PassTimeout = 5 * time.Minute
	}
	if c.StartDelay < 0 {
		c.StartDelay = 0
	} else if c.StartDelay == 0 {
		c.StartDelay = time.Minute
	}
	if c.MaxToolCalls <= 0 {
		c.MaxToolCalls = 16
	}
	if c.MaxTurns <= 0 {
		c.MaxTurns = 10
	}
	if c.MaxMemoryWrites <= 0 || c.MaxMemoryWrites > HardMaxMemoryWrites {
		c.MaxMemoryWrites = HardMaxMemoryWrites
	}
	if c.MaxRetire <= 0 {
		c.MaxRetire = 5
	}
	if c.MaxMessages <= 0 {
		c.MaxMessages = 3
	}
	if c.MaxActions <= 0 {
		c.MaxActions = 3
	}
	if c.MaxRules <= 0 {
		c.MaxRules = 2
	}
	if c.DefaultRuleTTL <= 0 {
		c.DefaultRuleTTL = time.Hour
	}
	if c.IssueDebounce <= 0 {
		c.IssueDebounce = 45 * time.Second
	}
	return c
}

// Deps are the loop's collaborators.
type Deps struct {
	LLM         LLM
	Memory      Memory
	Tools       Tools
	Prompt      *PromptLoader
	Issues      *issue.Store
	Events      *observe.EventBuffer
	Predictions PredictionSource
	Announcer   analyzer.MessageAnnouncer
	Rules       *rules.Store
	Health      *HealthStore
	Now         func() time.Time
	// Rules is what an agent learned from its mistakes; it follows the prompt.
	Learned func(ctx context.Context, agent string) string
}

// Runner is the reflection loop.
type Runner struct {
	cfg   Config
	d     Deps
	sched Schedule
	log   zerolog.Logger

	mu        sync.Mutex
	ctx       context.Context
	state     map[string]*wsState
	running   map[string]bool
	announced map[string]bool
}

// New builds a Runner. Call Start to run the schedule, or RunPass directly.
func New(cfg Config, d Deps, log zerolog.Logger) *Runner {
	cfg = cfg.withDefaults()
	if d.Health == nil {
		d.Health = NewHealthStore()
	}
	if d.Predictions == nil {
		d.Predictions = NoPredictions{}
	}
	if d.Now == nil {
		d.Now = time.Now
	}
	return &Runner{
		cfg:       cfg,
		d:         d,
		sched:     Schedule{Interval: cfg.Interval, MinEarlyGap: cfg.MinEarlyGap, StaleAfter: cfg.StaleAfter, CriticalBypass: cfg.CriticalBypass},
		log:       log.With().Str("component", "reflection").Logger(),
		state:     map[string]*wsState{},
		running:   map[string]bool{},
		announced: map[string]bool{},
	}
}

// Config returns the effective configuration.
func (r *Runner) Config() Config { return r.cfg }

// Health returns the health store (get_health).
func (r *Runner) Health() *HealthStore { return r.d.Health }

// Start runs the change check every CheckInterval (first after StartDelay)
// until ctx is done. It returns immediately.
func (r *Runner) Start(ctx context.Context) {
	r.mu.Lock()
	r.ctx = ctx
	r.mu.Unlock()
	go func() {
		t := time.NewTimer(r.cfg.StartDelay)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				r.Tick(ctx)
				t.Reset(r.cfg.CheckInterval)
			}
		}
	}()
}

// Workspaces returns the configured workspace plus any workspace that has
// open issues in the store, sorted.
func (r *Runner) Workspaces() []string {
	seen := map[string]bool{}
	if r.cfg.DefaultWorkspace != "" {
		seen[r.cfg.DefaultWorkspace] = true
	}
	if r.d.Issues != nil {
		for _, iss := range r.d.Issues.List() {
			if issue.StatusOf(iss) != issue.StatusOpen {
				continue
			}
			w := NormalizeWorkspace(iss.Workspace, r.cfg.DefaultWorkspace)
			if w != "" {
				seen[w] = true
			}
		}
	}
	out := make([]string, 0, len(seen))
	for ws := range seen {
		out = append(out, ws)
	}
	sort.Strings(out)
	return out
}

// Tick runs one change check over every workspace and starts the passes
// that are due. Passes run sequentially; Tick blocks until they finish.
func (r *Runner) Tick(ctx context.Context) {
	for _, ws := range r.Workspaces() {
		if ctx.Err() != nil {
			return
		}
		snap := r.snapshot(ctx, ws)
		now := r.d.Now()
		r.mu.Lock()
		st := r.stateLocked(ws)
		d := r.sched.DecideEx(now, *st, snap, DecisionOpts{PendingHigh: HasNewHigh(st.lastHigh, snap)})
		run, trigger := d.Run, d.Trigger
		if run && r.running[ws] {
			run = false
		}
		if run {
			r.running[ws] = true
			st.lastPass = now
			if trigger == TriggerChange || trigger == TriggerIssueChange {
				st.lastEarly = now
			}
			st.lastFP = snap.Fingerprint
			st.lastHigh = highMap(snap)
		} else if st.lastFP == "" && !st.lastPass.IsZero() {
			st.lastFP = snap.Fingerprint
		}
		r.mu.Unlock()
		if !run {
			r.log.Debug().Str("workspace", ws).Str("fingerprint", snap.Fingerprint).Int("open_issues", len(snap.OpenIssues)).Strs("pressure", snap.Pressure).Msg("reflection check: no pass")
			continue
		}
		r.log.Info().Str("workspace", ws).Str("trigger", trigger).Str("fingerprint", snap.Fingerprint).Int("open_issues", len(snap.OpenIssues)).Strs("pressure", snap.Pressure).Msg("reflection pass starting")
		_, _ = r.runPass(ctx, ws, trigger, snap)
		r.mu.Lock()
		r.running[ws] = false
		r.mu.Unlock()
	}
}

func (r *Runner) stateLocked(ws string) *wsState {
	st, ok := r.state[ws]
	if !ok {
		st = &wsState{}
		r.state[ws] = st
	}
	return st
}

func (r *Runner) snapshot(ctx context.Context, ws string) Snapshot {
	var issues []issue.Issue
	if r.d.Issues != nil {
		issues = r.d.Issues.List()
	}
	var events []observe.EventRecord
	if r.d.Events != nil {
		events = r.d.Events.List()
	}
	preds, err := r.d.Predictions.Predictions(ctx, ws)
	if err != nil {
		r.log.Debug().Err(err).Str("workspace", ws).Msg("predictions unavailable")
	}
	return BuildSnapshot(ws, r.cfg.DefaultWorkspace, issues, events, preds, r.d.Now(), r.cfg.PressureWindow)
}

// RunPass runs one pass for ws now (manual trigger), bypassing the schedule.
func (r *Runner) RunPass(ctx context.Context, ws, trigger string) (HealthRecord, error) {
	if trigger == "" {
		trigger = TriggerManual
	}
	return r.runPass(ctx, ws, trigger, r.snapshot(ctx, ws))
}

// AgentName is the reflection's name in the traces and for its rules.
const AgentName = "leader_reflection"

func (r *Runner) runPass(ctx context.Context, ws, trigger string, snap Snapshot) (HealthRecord, error) {
	start := r.d.Now()
	ctx, cancel := context.WithTimeout(ctx, r.cfg.PassTimeout)
	defer cancel()
	ctx, endTurn := agentspan.Turn(ctx, AgentName, "reflection pass over "+ws+" ("+trigger+")")
	rec, err := r.pass(ctx, ws, trigger, snap)
	endTurn(rec.Summary, err)
	if err != nil {
		r.d.Health.Fail(ws, r.d.Now(), err)
		r.log.Error().Err(err).Str("workspace", ws).Str("trigger", trigger).Msg("reflection pass failed")
		return HealthRecord{}, err
	}
	rec.DurationMS = r.d.Now().Sub(start).Milliseconds()
	r.d.Health.Put(rec)
	r.mu.Lock()
	st := r.stateLocked(ws)
	st.summaryAt = rec.At
	st.lastFP = snap.Fingerprint
	st.lastHigh = highMap(snap)
	r.mu.Unlock()
	r.log.Info().
		Str("workspace", ws).
		Str("trigger", trigger).
		Str("model", rec.Model).
		Str("summary", rec.Summary).
		Int("memory_written", rec.MemoryWritten).
		Int("memory_retired", rec.MemoryRetired).
		Int("memory_skipped", rec.MemorySkipped).
		Int("messages", rec.MessagesSent).
		Int("risks", len(rec.Risks)).
		Strs("actions", rec.Actions).
		Strs("rules", rec.Rules).
		Int("tool_calls", rec.ToolCalls).
		Int64("duration_ms", rec.DurationMS).
		Msg("reflection pass done")
	return rec, nil
}

// contract is appended to the prompt loaded from x-ray. It only describes
// the output channel; every limit is also enforced in code.
const contract = `

---
Output contract (enforced by the agent): finish by calling submit_reflection exactly once. health_summary (one or two sentences) is required. At most 3 memory add/replace items per pass; expire or reject only items listed in the current memory. Messages are optional and usually empty. A prediction alone never confirms an issue.`

func (r *Runner) pass(ctx context.Context, ws, trigger string, snap Snapshot) (HealthRecord, error) {
	if r.d.LLM == nil {
		return HealthRecord{}, fmt.Errorf("reflection model is not configured")
	}
	system, err := r.d.Prompt.Load(ctx)
	if err != nil {
		return HealthRecord{}, fmt.Errorf("reflection prompt: %w", err)
	}
	items := r.loadItems(ctx, ws)
	prev, _ := r.d.Health.Get(ws)

	p := &passRun{r: r, ws: ws, snap: snap, items: items, rawMessages: rawEventMessages(r.d.Events)}
	user := r.buildContext(ws, trigger, snap, items, prev)
	rules := ""
	if r.d.Learned != nil {
		rules = r.d.Learned(ctx, AgentName)
	}
	out, model, calls, err := p.converse(ctx, system+contract+rules, user)
	if err != nil {
		return HealthRecord{}, err
	}
	rec := HealthRecord{
		Workspace:     ws,
		Summary:       out.HealthSummary,
		At:            r.d.Now(),
		LastAttemptAt: r.d.Now(),
		Trigger:       trigger,
		Model:         model,
		PromptSource:  r.d.Prompt.Source(),
		Fingerprint:   snap.Fingerprint,
		OpenIssues:    len(snap.OpenIssues),
		Pressure:      snap.Pressure,
		Predictions:   len(snap.Predictions),
		ToolCalls:     calls,
	}
	p.applyMemory(ctx, out.Memory, model, &rec)
	rec.Risks = p.assessRisks(out.Risks)
	rec.MessagesSent = p.sendMessages(ctx, out.Messages)
	rec.Actions = p.applyIssueActions(out.IssueActions, model)
	rec.Rules = p.applyRules(out.Rules)
	r.rememberHealth(ctx, rec)
	return rec, nil
}

// passRun is the state of one pass.
type passRun struct {
	r             *Runner
	ws            string
	snap          Snapshot
	items         map[string]memItem
	rawMessages   []string
	healthyRepair int
}

// converse runs the tool loop until a valid submit_reflection arrives.
func (p *passRun) converse(ctx context.Context, system, user string) (PassOutput, string, int, error) {
	r := p.r
	decls := p.toolDecls()
	turns := []Turn{{Role: "user", Text: user}}
	calls, repairs := 0, 0
	force := ""
	model := r.cfg.Model
	var lastProblem string
	turnsUsed := 0
	for turn := 0; turn < r.cfg.MaxTurns; turn++ {
		// The last turn must submit: a model that keeps exploring with
		// tools would otherwise run out of turns with nothing to show.
		if turn == r.cfg.MaxTurns-1 {
			force = toolSubmit
		}
		turnsUsed++
		resp, err := r.d.LLM.Generate(ctx, LLMRequest{Model: r.cfg.Model, System: system, Turns: turns, Tools: decls, ForceTool: force})
		if err != nil {
			return PassOutput{}, model, calls, fmt.Errorf("reflection model %s: %w", r.cfg.Model, err)
		}
		if resp.Model != "" {
			model = resp.Model
		}
		turns = append(turns, Turn{Role: "model", Text: resp.Text, Calls: resp.Calls, Raw: resp.Raw})
		if len(resp.Calls) == 0 {
			// Accept a JSON answer in text, otherwise ask for the tool.
			if out, ok := parseTextOutput(resp.Text); ok {
				accepted, problem := p.acceptOutput(out)
				if problem == "" {
					return accepted, model, calls, nil
				}
				lastProblem = problem
			}
			repairs++
			if repairs > 2 {
				break
			}
			msg := "Call submit_reflection now with your result."
			if lastProblem != "" {
				msg = "Your result was rejected: " + lastProblem + ". Call submit_reflection again with a corrected result."
			}
			turns = append(turns, Turn{Role: "user", Text: msg})
			force = toolSubmit
			continue
		}
		var results []ToolResult
		var submitted *PassOutput
		rejected := false
		for _, c := range resp.Calls {
			if c.Name == toolSubmit {
				out, problem := decodeOutput(c.Args)
				if problem == "" {
					accepted, problem := p.acceptOutput(out)
					if problem == "" {
						submitted = &accepted
						results = append(results, ToolResult{ID: c.ID, Name: c.Name, Response: map[string]any{"ok": true}})
					} else {
						rejected, lastProblem = true, problem
						results = append(results, ToolResult{ID: c.ID, Name: c.Name, Response: map[string]any{"error": "rejected: " + problem + "; call submit_reflection again with a corrected result"}})
					}
				} else {
					rejected, lastProblem = true, problem
					results = append(results, ToolResult{ID: c.ID, Name: c.Name, Response: map[string]any{"error": "rejected: " + problem + "; call submit_reflection again with a corrected result"}})
				}
				continue
			}
			calls++
			if calls > r.cfg.MaxToolCalls {
				results = append(results, ToolResult{ID: c.ID, Name: c.Name, Response: map[string]any{"error": "tool budget exhausted; call submit_reflection now"}})
				force = toolSubmit
				continue
			}
			results = append(results, ToolResult{ID: c.ID, Name: c.Name, Response: p.callTool(ctx, c)})
		}
		if submitted != nil {
			return *submitted, model, calls, nil
		}
		turns = append(turns, Turn{Role: "tool", Results: results})
		if rejected {
			repairs++
			if repairs > 2 {
				break
			}
			force = toolSubmit
		}
	}
	if lastProblem == "" {
		lastProblem = "no submit_reflection call"
	}
	return PassOutput{}, model, calls, fmt.Errorf("reflection output rejected: %s (model turns %d/%d, tool calls %d)", lastProblem, turnsUsed, r.cfg.MaxTurns, calls)
}

func decodeOutput(args map[string]any) (PassOutput, string) {
	var out PassOutput
	b, err := json.Marshal(args)
	if err != nil {
		return out, "arguments are not JSON"
	}
	if err := json.Unmarshal(b, &out); err != nil {
		return out, "arguments do not match the schema: " + err.Error()
	}
	return out, validateOutput(&out)
}

func parseTextOutput(text string) (PassOutput, bool) {
	s := strings.TrimSpace(text)
	s = strings.TrimPrefix(s, "```json")
	s = strings.TrimPrefix(s, "```")
	s = strings.TrimSuffix(s, "```")
	s = strings.TrimSpace(s)
	if !strings.HasPrefix(s, "{") {
		return PassOutput{}, false
	}
	var out PassOutput
	if err := json.Unmarshal([]byte(s), &out); err != nil {
		return PassOutput{}, false
	}
	return out, true
}

// validateOutput checks and repairs the pass output. It returns a problem
// string when the output must be rejected (a missing health summary).
func validateOutput(out *PassOutput) string {
	sum := strings.Join(strings.Fields(out.HealthSummary), " ")
	if sum == "" {
		return "health_summary is required (one or two sentences)"
	}
	out.HealthSummary = limitSentences(sum, 2, 400)
	return ""
}

// acceptOutput validates the model result and, when the summary claims the
// workspace is healthy despite open critical/high issues, rejects once and
// then replaces the summary with a deterministic one.
func (p *passRun) acceptOutput(out PassOutput) (PassOutput, string) {
	if problem := validateOutput(&out); problem != "" {
		return out, problem
	}
	if problem := checkSummaryAgainstFacts(&out, p.snap); problem != "" {
		if p.healthyRepair == 0 {
			p.healthyRepair++
			return out, problem
		}
		out.HealthSummary = DeterministicSummary(p.snap)
		_ = validateOutput(&out)
	}
	return out, ""
}

// limitSentences keeps at most n sentences and max bytes.
func limitSentences(s string, n, max int) string {
	count := 0
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == '.' || c == '!' || c == '?' {
			if i+1 == len(s) || s[i+1] == ' ' {
				count++
				if count == n && i+1 < len(s) {
					s = s[:i+1]
					break
				}
			}
		}
	}
	if len(s) > max {
		s = strings.TrimSpace(s[:max]) + "…"
	}
	return s
}

const (
	toolSubmit         = "submit_reflection"
	toolRecall         = "recall_memory"
	toolSearchMemory   = "search_memory"
	toolPredictions    = "get_predictions"
	toolReflectionList = "list_reflection_memory"
	toolRules          = "get_rules"
)

type recallArgs struct {
	Query string `json:"query" jsonschema:"what to recall, for example a service name"`
	Limit int    `json:"limit,omitempty" jsonschema:"max notes, default 10, max 30"`
}

type searchMemoryArgs struct {
	Query string `json:"query"`
	Attr  string `json:"attr,omitempty" jsonschema:"optional exact attr filter key=value, for example type=issue or issue_id=iss-1"`
	Limit int    `json:"limit,omitempty" jsonschema:"max notes, default 20, max 50"`
}

type empty struct{}

func (p *passRun) toolDecls() []ToolDecl {
	var out []ToolDecl
	if p.r.d.Tools != nil {
		for _, s := range p.r.d.Tools.Specs() {
			out = append(out, ToolDecl{Name: s.Name, Description: s.Description, Schema: s.InputSchema})
		}
	}
	if p.r.d.Memory != nil {
		out = append(out,
			ToolDecl{Name: toolRecall, Description: "Recall x-ray memory notes (events, issues, announcements, reflection items) by free-text query.", Schema: schemaOf[recallArgs]()},
			ToolDecl{Name: toolSearchMemory, Description: "Search the x-ray memory map for Memory notes, optionally with an exact attr filter. Read-only.", Schema: schemaOf[searchMemoryArgs]()},
		)
	}
	out = append(out,
		ToolDecl{Name: toolReflectionList, Description: "List the current reflection memory items for this workspace (key, kind, statement, verified, check_status).", Schema: schemaOf[empty]()},
		ToolDecl{Name: toolPredictions, Description: "List predicted problems for this workspace. A prediction alone does not confirm an issue.", Schema: schemaOf[empty]()},
		ToolDecl{Name: toolRules, Description: "List active temporary event rules.", Schema: schemaOf[empty]()},
		ToolDecl{Name: toolSubmit, Description: "Submit the pass result. Call exactly once at the end.", Schema: schemaOf[PassOutput]()},
	)
	return out
}

func schemaOf[T any]() *jsonschema.Schema {
	s, err := jsonschema.For[T](nil)
	if err != nil {
		panic(err)
	}
	return s
}

func (p *passRun) callTool(ctx context.Context, c ToolCall) map[string]any {
	r := p.r
	ctx, done := agentspan.Tool(ctx, c.Name, c.Args)
	res, err := p.dispatch(ctx, c)
	done(res, err)
	ev := r.log.Debug().Str("workspace", p.ws).Str("tool", c.Name)
	if err != nil {
		ev.Err(err).Msg("reflection tool call failed")
		return map[string]any{"error": err.Error()}
	}
	ev.Msg("reflection tool call")
	return res
}

func (p *passRun) dispatch(ctx context.Context, c ToolCall) (map[string]any, error) {
	r := p.r
	switch c.Name {
	case "get_issues", "get_events", "get_services", "get_health", "get_dependencies", "get_usage":
		if r.d.Tools == nil {
			return nil, fmt.Errorf("internal tools are not configured")
		}
		out, err := r.d.Tools.Call(ctx, c.Name, c.Args)
		if err != nil {
			return nil, err
		}
		if c.Name == "get_issues" {
			out = scopeIssues(out, p.ws)
		}
		return out, nil
	case toolRecall:
		var a recallArgs
		if err := decodeInto(c.Args, &a); err != nil {
			return nil, err
		}
		if a.Limit <= 0 {
			a.Limit = 10
		}
		if a.Limit > 30 {
			a.Limit = 30
		}
		notes, err := r.d.Memory.Recall(ctx, a.Query, a.Limit)
		if err != nil {
			return nil, err
		}
		return map[string]any{"notes": notesOut(notes)}, nil
	case toolSearchMemory:
		var a searchMemoryArgs
		if err := decodeInto(c.Args, &a); err != nil {
			return nil, err
		}
		if a.Limit <= 0 {
			a.Limit = 20
		}
		if a.Limit > 50 {
			a.Limit = 50
		}
		notes, err := r.d.Memory.SearchMemory(ctx, a.Query, a.Attr, a.Limit)
		if err != nil {
			return nil, err
		}
		return map[string]any{"notes": notesOut(notes)}, nil
	case toolReflectionList:
		return map[string]any{"items": itemsOut(p.items)}, nil
	case toolPredictions:
		return map[string]any{"predictions": toAnyList(p.snap.Predictions)}, nil
	case toolRules:
		var list []rules.Rule
		if r.d.Rules != nil {
			list = r.d.Rules.Active()
		}
		return map[string]any{"rules": toAnyList(list), "enabled": r.cfg.RulesEnabled}, nil
	default:
		if r.d.Tools == nil {
			return nil, fmt.Errorf("unknown tool %q", c.Name)
		}
		return r.d.Tools.Call(ctx, c.Name, c.Args)
	}
}

func scopeIssues(out map[string]any, ws string) map[string]any {
	list, ok := out["issues"].([]any)
	if !ok {
		return out
	}
	kept := []any{}
	for _, it := range list {
		m, ok := it.(map[string]any)
		if ok {
			if w, ok := m["workspace"].(string); ok && w != "" && w != ws {
				continue
			}
		}
		kept = append(kept, it)
	}
	out["issues"] = kept
	return out
}

func decodeInto(args map[string]any, into any) error {
	if len(args) == 0 {
		return nil
	}
	b, err := json.Marshal(args)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, into)
}

func toAnyList(v any) []any {
	out := []any{}
	b, err := json.Marshal(v)
	if err != nil {
		return out
	}
	_ = json.Unmarshal(b, &out)
	if out == nil {
		out = []any{}
	}
	return out
}

func rawEventMessages(buf *observe.EventBuffer) []string {
	if buf == nil {
		return nil
	}
	var out []string
	for _, ev := range buf.List() {
		if m := strings.TrimSpace(ev.Message); len(m) >= 20 {
			out = append(out, strings.ToLower(m))
		}
	}
	return out
}

// buildContext is the first user turn: a compact view of the workspace.
func (r *Runner) buildContext(ws, trigger string, snap Snapshot, items map[string]memItem, prev HealthRecord) string {
	type issueLine struct {
		ID       string `json:"issue_id"`
		Service  string `json:"service"`
		Reason   string `json:"reason"`
		Object   string `json:"object"`
		Severity string `json:"severity"`
		Events   int    `json:"events"`
		Updated  string `json:"last_seen"`
	}
	var lines []issueLine
	for i, iss := range snap.OpenIssues {
		if i >= 30 {
			break
		}
		lines = append(lines, issueLine{
			ID: iss.ID, Service: iss.Key.Service, Reason: iss.Key.Reason,
			Object:   iss.Key.InvolvedKind + " " + iss.Key.InvolvedNamespace + "/" + iss.Key.InvolvedName,
			Severity: string(iss.Severity), Events: len(iss.Events), Updated: iss.Updated.UTC().Format(time.RFC3339),
		})
	}
	facts := OpenIssueFacts(snap.OpenIssues)
	ctxObj := map[string]any{
		"workspace":         ws,
		"trigger":           trigger,
		"now":               r.d.Now().UTC().Format(time.RFC3339),
		"open_issue_count":  len(snap.OpenIssues),
		"open_issues":       lines,
		"facts":             facts,
		"resource_pressure": snap.Pressure,
		"predictions":       snap.Predictions,
		"memory_items":      itemsOut(items),
		"previous_summary":  prev.Summary,
		"issue_actions":     r.cfg.IssueActions,
		"rules_enabled":     r.cfg.RulesEnabled,
		"max_memory_writes": r.cfg.MaxMemoryWrites,
		"max_messages":      r.cfg.MaxMessages,
		"tools_note":        "Use get_issues, get_events, get_services, get_dependencies, get_usage, recall_memory and search_memory to check details before deciding. get_services includes upstream/downstream edges; get_dependencies walks them. get_usage shows model caps. The facts block is authoritative: if it lists open critical or warning issues, do not claim the workspace is healthy or that there are no open issues.",
	}
	if !prev.At.IsZero() {
		ctxObj["previous_summary_at"] = prev.At.UTC().Format(time.RFC3339)
	}
	b, _ := json.MarshalIndent(ctxObj, "", "  ")
	return "Review this workspace and decide what the platform should remember.\n\n" + string(b)
}

func (r *Runner) rememberHealth(ctx context.Context, rec HealthRecord) {
	if r.d.Memory == nil {
		return
	}
	extra := map[string]string{
		"workspace":    rec.Workspace,
		"memory_key":   "health",
		"summary_hash": shortHash(rec.Summary),
		"source":       "reflection",
		"model":        rec.Model,
	}
	if err := r.d.Memory.Remember(ctx, rec.Summary, "health "+rec.Workspace, "health", rec.Workspace, "7d", extra); err != nil {
		r.log.Warn().Err(err).Str("workspace", rec.Workspace).Msg("remember health summary failed")
	}
}
