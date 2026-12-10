// Package analyzer is the EventAnalyzer pipeline: ingest Warning events
// through x-ray's service graph, open issues above blast thresholds, and
// score new issues with the decision model.
package analyzer

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/rs/zerolog"
	"github.com/triageagent-dev/alwayson/internal/agentspan"
	"github.com/triageagent-dev/alwayson/internal/controller"
	"github.com/triageagent-dev/alwayson/internal/issue"
	"github.com/triageagent-dev/alwayson/internal/observe"
	"github.com/triageagent-dev/alwayson/internal/xray"
)

const (
	defaultWarnThreshold = 0.2
	defaultCritThreshold = 0.5
	defaultTimeout       = 20 * time.Second
	ingestQueueSize      = 128
	decisionQueueSize    = 64
	shutdownWait         = 8 * time.Second
)

// Clock provides the current time. Tests inject a manual clock.
type Clock interface {
	Now() time.Time
}

type realClock struct{}

func (realClock) Now() time.Time { return time.Now() }

// Options configure the analyzer.
type Options struct {
	Memory            Memory
	Store             *issue.Store
	Decider           Decider
	Announcer         Announcer
	Reflector         Reflector
	Resolver          ServiceResolver
	Clock             Clock
	Workspace         string
	ThresholdWarning  float64
	ThresholdCritical float64
	DecisionsEnabled  bool
	DecisionTimeout   time.Duration
	Events            *observe.EventBuffer
	Services          *observe.ServiceCache
	// Gate, if set, applies temporary reflection rules to Warning events
	// (--reflection-rules). Nil means every event is handled normally.
	Gate EventGate
}

// EventGate decides whether a temporary rule limits how an event is handled.
// action is "suppress" (skip ingest) or "downgrade" (remember only, never an
// issue). ok is false when no rule matches.
type EventGate interface {
	Gate(workspace string, s controller.Summary, service string) (action, ruleID string, ok bool)
}

// Analyzer consumes first-occurrence Warning events and dedup summaries,
// looks the service up in the graph, and runs the decision loop on new issues.
// HandleWarning never blocks the informer.
type Analyzer struct {
	mem       Memory
	store     *issue.Store
	decider   Decider
	announce  Announcer
	reflect   Reflector
	resolver  ServiceResolver
	clock     Clock
	workspace string
	warnTh    float64
	critTh    float64
	decisions bool
	timeout   time.Duration
	log       zerolog.Logger

	ingest chan controller.Summary
	decide chan string
	stop   chan struct{}
	done   chan struct{}

	events   *observe.EventBuffer
	services *observe.ServiceCache
	gate     EventGate

	// missingBlast tracks services whose search hit had no blast number, so
	// the warning is logged only once per service.
	missingBlast sync.Map
}

// New builds an analyzer. The caller must Start it.
func New(opts Options, log zerolog.Logger) *Analyzer {
	if opts.Store == nil {
		opts.Store = issue.NewStore()
	}
	if opts.Resolver == nil {
		opts.Resolver = HeuristicResolver{}
	}
	if opts.Clock == nil {
		opts.Clock = realClock{}
	}
	if opts.ThresholdWarning <= 0 {
		opts.ThresholdWarning = defaultWarnThreshold
	}
	if opts.ThresholdCritical <= 0 {
		opts.ThresholdCritical = defaultCritThreshold
	}
	if opts.DecisionTimeout <= 0 {
		opts.DecisionTimeout = defaultTimeout
	}
	if opts.Announcer == nil {
		opts.Announcer = LogAnnouncer{Log: log, Memory: opts.Memory, Workspace: opts.Workspace}
	}
	if opts.Reflector == nil {
		opts.Reflector = &QueueReflector{Log: log}
	}
	return &Analyzer{
		mem:       opts.Memory,
		store:     opts.Store,
		decider:   opts.Decider,
		announce:  opts.Announcer,
		reflect:   opts.Reflector,
		resolver:  opts.Resolver,
		clock:     opts.Clock,
		workspace: opts.Workspace,
		warnTh:    opts.ThresholdWarning,
		critTh:    opts.ThresholdCritical,
		decisions: opts.DecisionsEnabled,
		timeout:   opts.DecisionTimeout,
		log:       log.With().Str("component", "analyzer").Logger(),
		events:    opts.Events,
		services:  opts.Services,
		gate:      opts.Gate,
		ingest:    make(chan controller.Summary, ingestQueueSize),
		decide:    make(chan string, decisionQueueSize),
		stop:      make(chan struct{}),
		done:      make(chan struct{}),
	}
}

// Store returns the issue store.
func (a *Analyzer) Store() *issue.Store { return a.store }

func (a *Analyzer) markEvent(s controller.Summary, outcome, service string) {
	if a == nil || a.events == nil {
		return
	}
	a.events.SetOutcome(observe.EventRecord{
		EventName:           s.EventName,
		EventUID:            s.EventUID,
		EventNamespace:      s.EventNamespace,
		Type:                s.Type,
		Reason:              s.Reason,
		Message:             s.Message,
		InvolvedKind:        s.InvolvedKind,
		InvolvedNamespace:   s.InvolvedNamespace,
		InvolvedName:        s.InvolvedName,
		ReportingController: s.ReportingController,
		Count:               s.Count,
	}, outcome, service)
}

func (a *Analyzer) rememberService(svc xray.Service) {
	if a == nil || a.services == nil {
		return
	}
	a.services.Put(svc, a.clock.Now())
}

// Reflector returns the configured reflector (tests inspect the stub queue).
func (a *Analyzer) Reflector() Reflector { return a.reflect }

// Start launches the ingest and decision loops. It returns immediately.
func (a *Analyzer) Start(ctx context.Context) {
	if a == nil {
		return
	}
	go a.loops(ctx)
}

func (a *Analyzer) loops(ctx context.Context) {
	defer close(a.done)
	ingestDone := make(chan struct{})
	go func() {
		defer close(ingestDone)
		for {
			select {
			case <-ctx.Done():
				return
			case <-a.stop:
				return
			case s, ok := <-a.ingest:
				if !ok {
					return
				}
				a.ingestOne(ctx, s)
			}
		}
	}()
	for {
		select {
		case <-ctx.Done():
			return
		case <-a.stop:
			return
		case id, ok := <-a.decide:
			if !ok {
				return
			}
			a.decideOne(ctx, id)
		}
	}
}

// Stop signals the loops to exit and waits briefly for in-flight work.
func (a *Analyzer) Stop() {
	if a == nil {
		return
	}
	select {
	case <-a.stop:
	default:
		close(a.stop)
	}
	select {
	case <-a.done:
	case <-time.After(shutdownWait):
		a.log.Warn().Msg("analyzer shutdown timed out")
	}
}

// HandleWarning implements controller.WarningHandler. It is non-blocking.
func (a *Analyzer) HandleWarning(s controller.Summary) {
	if a == nil {
		return
	}
	if s.Type != "Warning" || s.Op == "delete" {
		return
	}
	select {
	case a.ingest <- s:
	default:
		a.log.Warn().
			Str("event.name", s.EventName).
			Str("involved.name", s.InvolvedName).
			Msg("ingest queue full, dropping warning")
	}
}

func (a *Analyzer) ingestOne(ctx context.Context, s controller.Summary) {
	if a.mem == nil {
		return
	}
	ref := a.resolver.Resolve(s)
	svc, err := a.mem.FindService(ctx, ref.Name, ref.Namespace, ref.Candidates)
	if err != nil {
		a.log.Warn().Err(err).Str("service", ref.Name).Str("namespace", ref.Namespace).Msg("x-ray service lookup failed")
		return
	}
	if svc == nil {
		a.log.Debug().
			Str("service", ref.Name).
			Str("namespace", ref.Namespace).
			Str("involved.kind", s.InvolvedKind).
			Str("involved.name", s.InvolvedName).
			Msg("service not found, dropping as noise")
		a.markEvent(s, "dropped_noise", "")
		return
	}
	a.rememberService(*svc)

	downgrade := false
	if a.gate != nil {
		if action, ruleID, ok := a.gate.Gate(a.workspace, s, svc.Name); ok {
			a.log.Info().
				Str("component", "rules").
				Str("rule.id", ruleID).
				Str("action", action).
				Str("service", svc.Name).
				Str("reason", s.Reason).
				Str("involved.name", s.InvolvedName).
				Msg("reflection rule matched event")
			switch action {
			case "suppress":
				a.markEvent(s, "suppressed:"+ruleID, svc.Name)
				return
			case "downgrade":
				downgrade = true
			}
		}
	}

	text, title, extra := eventNote(s)
	if extra == nil {
		extra = map[string]string{}
	}
	extra["workspace"] = a.workspace
	extra = withGraphAttrs(extra, serviceInfo(svc))
	if err := a.mem.Remember(ctx, text, title, "event", svc.Name, "7d", extra); err != nil {
		a.log.Warn().Err(err).Str("service", svc.Name).Msg("remember event failed")
	}

	if downgrade {
		a.markEvent(s, "remembered", svc.Name)
		return
	}

	if !svc.BlastKnown {
		a.warnUnknownBlast(svc.Name)
		a.log.Info().
			Str("component", "xray").
			Str("service", svc.Name).
			Float64("blast", 0).
			Bool("blast_known", false).
			Str("qn", svc.QN).
			Msg("remembered event, blast unknown (treated as 0)")
		a.markEvent(s, "remembered", svc.Name)
		return
	}

	sev := issue.FromBlast(svc.Blast, a.warnTh, a.critTh)
	if sev == issue.Info {
		a.log.Info().
			Str("service", svc.Name).
			Float64("blast", svc.Blast).
			Str("qn", svc.QN).
			Msg("remembered event, blast below warning threshold")
		a.markEvent(s, "remembered", svc.Name)
		return
	}

	key := issue.Key{
		Service:           svc.Name,
		Reason:            s.Reason,
		InvolvedKind:      s.InvolvedKind,
		InvolvedNamespace: s.InvolvedNamespace,
		InvolvedName:      s.InvolvedName,
	}
	ev := issue.EventRef{
		EventNamespace: s.EventNamespace,
		EventName:      s.EventName,
		Reason:         s.Reason,
		Note:           s.Message,
		Count:          s.Count,
		At:             a.clock.Now(),
	}
	iss, isNew := a.store.OpenOrAppend(key, a.workspace, serviceInfo(svc), ev, sev, a.clock.Now())
	itext, ititle, iextra := issueNote(iss)
	iextra = withGraphAttrs(iextra, iss.Service)
	if err := a.mem.Remember(ctx, itext, ititle, "issue", svc.Name, "30d", iextra); err != nil {
		a.log.Warn().Err(err).Str("issue.id", iss.ID).Msg("remember issue failed")
	}
	a.log.Info().
		Str("issue.id", iss.ID).
		Bool("new", isNew).
		Str("service", svc.Name).
		Str("severity", string(iss.Severity)).
		Float64("blast", svc.Blast).
		Msg("issue remembered")
	a.markEvent(s, "issue:"+iss.ID, svc.Name)
	if !isNew {
		return
	}
	select {
	case a.decide <- iss.ID:
	default:
		a.finishDecision(ctx, iss, iss.StartingSeverity, "", 0, "", "decision queue full", "decision queue full", false, 0)
	}
}

func (a *Analyzer) decideOne(ctx context.Context, id string) {
	iss, ok := a.store.Get(id)
	if !ok {
		return
	}
	start := time.Now()
	if !a.decisions || a.decider == nil {
		a.finishDecision(ctx, iss, iss.StartingSeverity, "", 0, "", "decisions.severity disabled", "decisions.severity disabled", false, 0)
		return
	}

	dctx, cancel := context.WithTimeout(ctx, a.timeout)
	defer cancel()
	in, err := a.buildInput(dctx, iss)
	if err != nil {
		a.log.Debug().Err(err).Str("component", "decision").Str("issue.id", id).Msg("decision context partial")
	}
	a.log.Trace().
		Str("component", "decision").
		Str("issue.id", id).
		Str("prompt", trim(FormatDecisionPrompt(in), 512)).
		Msg("decision prompt")
	tctx, endTurn := agentspan.Turn(dctx, "leader_decision", FormatDecisionPrompt(in))
	dec, err := a.decider.Decide(tctx, in)
	latency := time.Since(start)
	endTurn(string(dec.Severity), err)
	if err != nil {
		reason := "decision error"
		if errors.Is(err, context.DeadlineExceeded) || errors.Is(dctx.Err(), context.DeadlineExceeded) || strings.Contains(strings.ToLower(err.Error()), "deadline exceeded") {
			reason = "decision timeout"
		} else {
			reason = "decision error: " + err.Error()
		}
		a.finishDecision(ctx, iss, iss.StartingSeverity, "", 0, "", reason, reason, false, latency)
		return
	}
	final := issue.Clamp(iss.StartingSeverity, dec.Severity)
	changed := final != iss.StartingSeverity
	reason := dec.Reason
	if changed && final != dec.Severity {
		reason = fmt.Sprintf("%s (clamped from %s to %s)", dec.Reason, dec.Severity, final)
	}
	a.finishDecision(ctx, iss, final, dec.Severity, dec.Probability, dec.Model, reason, "", changed, latency)
}

func (a *Analyzer) finishDecision(ctx context.Context, iss issue.Issue, final, verdict issue.Severity, probability float64, model, reason, fallback string, changed bool, latency time.Duration) {
	a.logDecision(iss, iss.StartingSeverity, verdict, final, probability, model, fallback, changed, latency)
	a.finalize(ctx, iss, final, firstNonEmpty(reason, fallback), model, probability, changed)
}

func (a *Analyzer) finalize(ctx context.Context, iss issue.Issue, final issue.Severity, reason, model string, probability float64, changed bool) {
	if changed {
		updated, ok := a.store.RecordChange(iss.ID, final, reason, model, probability, a.clock.Now())
		if ok {
			iss = updated
			itext, ititle, iextra := issueNote(iss)
			iextra = withGraphAttrs(iextra, iss.Service)
			iextra["change"] = string(updated.History[len(updated.History)-1].From) + "->" + string(final)
			if model != "" {
				iextra["model"] = model
			}
			if err := a.mem.Remember(ctx, itext+" Severity changed: "+reason, ititle, "issue", iss.Key.Service, "30d", iextra); err != nil {
				a.log.Warn().Err(err).Str("issue.id", iss.ID).Msg("remember issue change failed")
			}
		}
	} else {
		// Re-read in case something else updated it; severity stays starting.
		if cur, ok := a.store.Get(iss.ID); ok {
			iss = cur
		}
	}
	if iss.Severity == issue.Critical {
		if err := a.announce.Announce(ctx, iss); err != nil {
			a.log.Warn().Err(err).Str("issue.id", iss.ID).Msg("announce failed")
		}
		return
	}
	a.reflect.Enqueue(iss)
}

func (a *Analyzer) buildInput(ctx context.Context, iss issue.Issue) (DecisionInput, error) {
	in := DecisionInput{
		Workspace:          iss.Workspace,
		ServiceName:        iss.Service.Name,
		ServiceDescription: iss.Service.Description,
		Upstream:           append([]string(nil), iss.Service.Upstream...),
		Downstream:         append([]string(nil), iss.Service.Downstream...),
		Team:               iss.Service.Team,
		Domain:             iss.Service.Domain,
		CurrentState:       fmt.Sprintf("%s %s/%s", iss.Key.InvolvedKind, iss.Key.InvolvedNamespace, iss.Key.InvolvedName),
	}
	if iss.Service.TierKnown {
		in.Tier = iss.Service.Tier
	}
	if iss.Service.DependentsKnown {
		in.Dependents = iss.Service.Dependents
	}
	for _, ev := range iss.Events {
		in.Events = append(in.Events, EventSnippet{
			Reason: ev.Reason,
			Note:   ev.Note,
			Count:  ev.Count,
			Object: iss.Key.InvolvedKind + " " + iss.Key.InvolvedNamespace + "/" + iss.Key.InvolvedName,
		})
		if ev.Note != "" {
			in.RecentErrors = append(in.RecentErrors, ev.Note)
		}
	}
	for _, prev := range a.store.RecentForService(iss.Key.Service, 8) {
		if prev.ID == iss.ID {
			continue
		}
		notes := ""
		if len(prev.Events) > 0 {
			notes = prev.Events[len(prev.Events)-1].Note
		}
		in.IssueHistory = append(in.IssueHistory, HistoryNote{
			IssueID: prev.ID,
			Reason:  prev.Key.Reason,
			When:    prev.Updated.UTC().Format(time.RFC3339),
			Notes:   notes,
		})
	}

	var firstErr error
	remember := func(err error) {
		if err != nil && firstErr == nil {
			firstErr = err
		}
	}

	if a.mem != nil {
		notes, err := a.mem.Recall(ctx, iss.Key.Service, 20)
		remember(err)
		cutoff := a.clock.Now().Add(-24 * time.Hour)
		for _, n := range notes {
			if n.Attrs["issue_id"] == iss.ID {
				continue // do not leak this issue's stored starting severity
			}
			typ := n.Attrs["type"]
			if typ == "announcement" || strings.Contains(strings.ToLower(n.Title+" "+n.Text), "announced") {
				if noteAfter(n.At, cutoff) {
					in.Announcements = append(in.Announcements, firstNonEmpty(n.Text, n.Title))
				}
				continue
			}
			if typ == "event" || typ == "" {
				if n.Text != "" {
					in.RecentErrors = append(in.RecentErrors, n.Text)
				}
			}
			if typ == "issue" && n.Attrs["issue_id"] != iss.ID {
				in.IssueHistory = append(in.IssueHistory, HistoryNote{
					IssueID: n.Attrs["issue_id"],
					Reason:  n.Attrs["reason"],
					When:    n.At,
					Notes:   stripSeverityWords(n.Text),
				})
			}
		}

		// Explicit announcement recall so last-day lookup works even if the
		// service-name query missed them.
		more, err := a.mem.Recall(ctx, "announcement", 10)
		remember(err)
		seen := map[string]bool{}
		for _, atext := range in.Announcements {
			seen[atext] = true
		}
		for _, n := range more {
			if n.Attrs["issue_id"] == iss.ID {
				continue
			}
			if !noteAfter(n.At, cutoff) {
				continue
			}
			text := firstNonEmpty(n.Text, n.Title)
			if text == "" || seen[text] {
				continue
			}
			seen[text] = true
			in.Announcements = append(in.Announcements, text)
		}

		skills, err := a.mem.ListSkills(ctx)
		remember(err)
		for _, sk := range skills {
			in.KnownPatterns = append(in.KnownPatterns, firstNonEmpty(sk.Name+": "+sk.Description, sk.Name, sk.Description))
			// Cheap: only fetch a skill whose name or description looks relevant.
			blob := strings.ToLower(sk.Name + " " + sk.Description)
			if strings.Contains(blob, "incident") || strings.Contains(blob, "severity") || strings.Contains(blob, "debug") {
				full, err := a.mem.GetSkill(ctx, sk.Name)
				remember(err)
				if full != nil && full.Markdown != "" {
					in.KnownPatterns = append(in.KnownPatterns, trim(full.Markdown, 800))
				}
			}
		}
		docs, err := a.mem.SearchDocs(ctx, iss.Key.Service+" "+iss.Key.Reason, 3)
		remember(err)
		in.KnownPatterns = append(in.KnownPatterns, docs...)
	}
	return in, firstErr
}

func (a *Analyzer) warnUnknownBlast(service string) {
	if _, loaded := a.missingBlast.LoadOrStore(service, struct{}{}); loaded {
		return
	}
	a.log.Warn().
		Str("component", "xray").
		Str("service", service).
		Msg("search hit has no blast number; treating as 0")
}

func (a *Analyzer) logDecision(iss issue.Issue, start, verdict, final issue.Severity, probability float64, model, fallback string, changed bool, latency time.Duration) {
	level := zerolog.InfoLevel
	if (changed && issue.Rank(final) > issue.Rank(start)) || final == issue.Critical {
		level = zerolog.WarnLevel
	}
	ev := a.log.WithLevel(level).
		Str("component", "decision").
		Str("issue.id", iss.ID).
		Str("service", iss.Key.Service).
		Str("starting_severity", string(start)).
		Str("verdict", string(verdict)).
		Float64("probability", probability).
		Str("severity", string(final)).
		Bool("changed", changed).
		Int64("latency_ms", latency.Milliseconds()).
		Str("model", model)
	if fallback != "" {
		ev = ev.Str("fallback", fallback)
	}
	ev.Msg("decision")
}

func serviceInfo(svc *xray.Service) issue.ServiceInfo {
	if svc == nil {
		return issue.ServiceInfo{}
	}
	return issue.ServiceInfo{
		Name:            svc.Name,
		Namespace:       svc.Namespace,
		QN:              svc.QN,
		Description:     svc.Description,
		Blast:           svc.Blast,
		Team:            svc.Team,
		Domain:          svc.Domain,
		Tier:            svc.Tier,
		TierKnown:       svc.TierKnown,
		Dependents:      svc.Dependents,
		DependentsKnown: svc.DependentsKnown,
		Upstream:        append([]string(nil), svc.Upstream...),
		Downstream:      append([]string(nil), svc.Downstream...),
	}
}

func noteAfter(at string, cutoff time.Time) bool {
	if at == "" {
		return true // keep undated notes rather than drop announcements
	}
	t, err := time.Parse(time.RFC3339, at)
	if err != nil {
		t, err = time.Parse(time.RFC3339Nano, at)
	}
	if err != nil {
		return true
	}
	return !t.Before(cutoff)
}

func stripSeverityWords(s string) string {
	// History notes may have been remembered with a severity attr in the
	// prose; drop obvious "starting severity" phrases so they cannot leak
	// into the decision prompt.
	low := strings.ToLower(s)
	for _, p := range []string{"starting severity", "blast radius", "blast_radius"} {
		if i := strings.Index(low, p); i >= 0 {
			return strings.TrimSpace(s[:i])
		}
	}
	return s
}

func trim(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

func firstNonEmpty(ss ...string) string {
	for _, s := range ss {
		if strings.TrimSpace(s) != "" {
			return s
		}
	}
	return ""
}
