package server

import (
	"context"
	"time"

	"github.com/triageagent-dev/alwayson/internal/filter"
	"github.com/triageagent-dev/alwayson/internal/issue"
	"github.com/triageagent-dev/alwayson/internal/observe"
	"github.com/triageagent-dev/alwayson/internal/usage"
)

// Sources are the read-only data the MCP tools expose. Any nil Issues/Events/
// Services field makes that tool return an empty list and a note, not an error.
type Sources struct {
	Issues   IssueSource
	Events   EventSource
	Services ServiceSource
	// Health is the latest reflection health summary per workspace (get_health).
	Health HealthSource
	// Usage is per-model usage vs caps (get_usage).
	Usage UsageSource
	// Cache is used to join tier, team, domain and blast onto issues and events.
	Cache *observe.ServiceCache
	// Now, if set, is used to resolve relative since/until (tests inject a clock).
	Now func() time.Time
	// Location is the default tz for date (the controller's local zone).
	Location *time.Location
}

// HealthSource lists the latest reflection pass per workspace, newest first.
// Each item is a JSON object (workspace, summary, at, trigger, model, risks, ...).
type HealthSource interface {
	ListHealth() []map[string]any
}

// UsageSource is the usage tracker snapshot (get_usage).
type UsageSource interface {
	Snapshot() usage.Snapshot
}

type getUsageArgs struct {
	Model string `json:"model,omitempty" jsonschema:"exact model name; empty returns every tracked model"`
}

type getUsageOut struct {
	StartedAt            string            `json:"started_at,omitempty"`
	Now                  string            `json:"now,omitempty"`
	Note                 string            `json:"note,omitempty"`
	Workspace            string            `json:"workspace,omitempty"`
	DailyCostEstimateUSD float64           `json:"daily_cost_estimate_usd"`
	DailyCostLimitUSD    float64           `json:"daily_cost_limit_usd,omitempty"`
	Models               []usage.ModelSnap `json:"models" jsonschema:"per-model usage versus caps"`
	Capped               []usage.CapEvent  `json:"capped" jsonschema:"recent cap rejections"`
}

type getHealthArgs struct {
	Workspace filter.Strings `json:"workspace,omitempty" jsonschema:"exact workspace, or a list (OR); empty returns every workspace"`
	Limit     int            `json:"limit,omitempty" jsonschema:"max results, default 50"`
}

type getHealthOut struct {
	Health []map[string]any `json:"health" jsonschema:"latest reflection health record per workspace; each item is an object"`
	Total  int              `json:"total"`
	Note   string           `json:"note,omitempty"`
}

// IssueSource is the in-process issue store.
type IssueSource interface {
	List() []issue.Issue
	Get(id string) (issue.Issue, bool)
}

// EventSource is the in-memory Warning event buffer.
type EventSource interface {
	Query(q observe.EventQuery) []observe.EventRecord
	List() []observe.EventRecord
}

// ServiceSource is the resolved-service catalog (cache + optional live x-ray).
type ServiceSource interface {
	Query(ctx context.Context, q observe.ServiceQuery) ([]observe.ServiceRecord, string)
	ListCached() []observe.ServiceRecord
}

type getIssuesArgs struct {
	IssueID        string         `json:"issue_id,omitempty" jsonschema:"exact issue id, for example iss-1; ignores list filters"`
	Status         filter.Strings `json:"status,omitempty" jsonschema:"open, closed, or any (list = OR). Default open. The agent does not close issues; closed is set by another flow."`
	Service        filter.Strings `json:"service,omitempty" jsonschema:"exact service name, or a list (OR)"`
	Tier           filter.Strings `json:"tier,omitempty" jsonschema:"exact tier or list of tiers, for example 1 or [1,2]"`
	MinTier        *int           `json:"min_tier,omitempty" jsonschema:"minimum numeric tier (inclusive)"`
	MaxTier        *int           `json:"max_tier,omitempty" jsonschema:"maximum numeric tier (inclusive)"`
	Team           filter.Strings `json:"team,omitempty" jsonschema:"exact team, or a list (OR); joined from the issue or the service cache"`
	Domain         filter.Strings `json:"domain,omitempty" jsonschema:"exact domain, or a list (OR)"`
	Severity       filter.Strings `json:"severity,omitempty" jsonschema:"exact severity or list: info, warning, critical (OR)"`
	MinSeverity    string         `json:"min_severity,omitempty" jsonschema:"minimum severity: info, warning, or critical"`
	Since          string         `json:"since,omitempty" jsonschema:"lower time bound: RFC3339 or a relative duration like 15m, 24h, or 7d (now minus that duration)"`
	Until          string         `json:"until,omitempty" jsonschema:"upper time bound: RFC3339 or a relative duration like 15m (now minus that duration, inclusive)"`
	Date           string         `json:"date,omitempty" jsonschema:"calendar day YYYY-MM-DD in tz; intersected with since/until when both are set"`
	TZ             string         `json:"tz,omitempty" jsonschema:"IANA timezone for date and naive times, default the controller's local zone"`
	TimeField      string         `json:"time_field,omitempty" jsonschema:"timestamp the time range applies to: opened, last_seen, or closed (default last_seen)"`
	MinBlastRadius *float64       `json:"min_blast_radius,omitempty" jsonschema:"minimum blast radius from cached service info (inclusive); unknown blast is excluded"`
	MaxBlastRadius *float64       `json:"max_blast_radius,omitempty" jsonschema:"maximum blast radius from cached service info (inclusive)"`
	Sort           string         `json:"sort,omitempty" jsonschema:"sort as field:order, comma-separated, for example last_seen:desc or severity:desc,last_seen:desc"`
	Limit          int            `json:"limit,omitempty" jsonschema:"max results, default 50, max 1000"`
	Offset         int            `json:"offset,omitempty" jsonschema:"paging offset; the response includes total and next_offset"`
	Fields         filter.Strings `json:"fields,omitempty" jsonschema:"optional projection: only these field names are returned"`
}

type getIssuesOut struct {
	Issues     []map[string]any `json:"issues" jsonschema:"matched issues; each item is an object, trimmed to fields when set"`
	Total      int              `json:"total"`
	NextOffset int              `json:"next_offset,omitempty"`
	Note       string           `json:"note,omitempty"`
}

type IssueView struct {
	IssueID          string         `json:"issue_id,omitempty"`
	Service          string         `json:"service,omitempty"`
	Severity         string         `json:"severity,omitempty"`
	StartingSeverity string         `json:"starting_severity,omitempty"`
	Status           string         `json:"status,omitempty"`
	Count            int32          `json:"count,omitempty"`
	EventCount       int            `json:"event_count,omitempty"`
	FirstSeen        string         `json:"first_seen,omitempty"`
	LastSeen         string         `json:"last_seen,omitempty"`
	ClosedAt         string         `json:"closed_at,omitempty"`
	Workspace        string         `json:"workspace,omitempty"`
	Tier             int            `json:"tier,omitempty"`
	Team             string         `json:"team,omitempty"`
	Domain           string         `json:"domain,omitempty"`
	BlastRadius      float64        `json:"blast_radius,omitempty"`
	LastDecision     *DecisionView  `json:"last_decision,omitempty"`
	Events           []EventRefView `json:"events,omitempty"`
}

type DecisionView struct {
	Verdict     string  `json:"verdict,omitempty"`
	Reason      string  `json:"reason,omitempty"`
	Model       string  `json:"model,omitempty"`
	From        string  `json:"from,omitempty"`
	Probability float64 `json:"probability,omitempty"`
	At          string  `json:"at,omitempty"`
}

type EventRefView struct {
	EventName string `json:"event_name,omitempty"`
	Reason    string `json:"reason,omitempty"`
	Count     int32  `json:"count,omitempty"`
	Note      string `json:"note,omitempty"`
}

type getEventsArgs struct {
	EventName         string         `json:"event_name,omitempty" jsonschema:"exact Kubernetes event name; ignores list filters"`
	UID               string         `json:"uid,omitempty" jsonschema:"exact Kubernetes event UID; ignores list filters"`
	InvolvedNamespace string         `json:"involved_namespace,omitempty" jsonschema:"exact involved object namespace; with kind and name, looks up that object"`
	InvolvedKind      string         `json:"involved_kind,omitempty" jsonschema:"exact involved object kind"`
	InvolvedName      string         `json:"involved_name,omitempty" jsonschema:"exact involved object name"`
	Namespace         filter.Strings `json:"namespace,omitempty" jsonschema:"exact event namespace, or a list (OR)"`
	Reason            filter.Strings `json:"reason,omitempty" jsonschema:"exact event reason, or a list (OR)"`
	Kind              filter.Strings `json:"kind,omitempty" jsonschema:"exact involved kind, or a list (OR)"`
	Outcome           filter.Strings `json:"outcome,omitempty" jsonschema:"exact pipeline outcome, or a list (OR): dropped_noise, remembered, or issue:<id>"`
	Service           filter.Strings `json:"service,omitempty" jsonschema:"exact matched service name, or a list (OR)"`
	Tier              filter.Strings `json:"tier,omitempty" jsonschema:"exact tier or list of tiers, joined from the service cache"`
	MinTier           *int           `json:"min_tier,omitempty" jsonschema:"minimum numeric tier (inclusive)"`
	MaxTier           *int           `json:"max_tier,omitempty" jsonschema:"maximum numeric tier (inclusive)"`
	Team              filter.Strings `json:"team,omitempty" jsonschema:"exact team, or a list (OR), joined from the service cache"`
	Domain            filter.Strings `json:"domain,omitempty" jsonschema:"exact domain, or a list (OR)"`
	Since             string         `json:"since,omitempty" jsonschema:"lower time bound: RFC3339 or a relative duration like 15m, 24h, or 7d"`
	Until             string         `json:"until,omitempty" jsonschema:"upper time bound: RFC3339 or a relative duration like 15m"`
	Date              string         `json:"date,omitempty" jsonschema:"calendar day YYYY-MM-DD in tz; intersected with since/until when both are set"`
	TZ                string         `json:"tz,omitempty" jsonschema:"IANA timezone for date, default the controller's local zone"`
	TimeField         string         `json:"time_field,omitempty" jsonschema:"timestamp the time range applies to: first_seen or last_seen (default last_seen)"`
	MinBlastRadius    *float64       `json:"min_blast_radius,omitempty" jsonschema:"minimum blast radius of the matched service (inclusive)"`
	MaxBlastRadius    *float64       `json:"max_blast_radius,omitempty" jsonschema:"maximum blast radius of the matched service (inclusive)"`
	Sort              string         `json:"sort,omitempty" jsonschema:"sort as field:order, for example last_seen:desc or count:desc"`
	Limit             int            `json:"limit,omitempty" jsonschema:"max results, default 50, max 1000"`
	Offset            int            `json:"offset,omitempty" jsonschema:"paging offset; the response includes total and next_offset"`
	Fields            filter.Strings `json:"fields,omitempty" jsonschema:"optional projection: only these field names are returned"`
}

type getEventsOut struct {
	Events     []map[string]any `json:"events" jsonschema:"matched events; each item is an object, trimmed to fields when set"`
	Total      int              `json:"total"`
	NextOffset int              `json:"next_offset,omitempty"`
	Note       string           `json:"note,omitempty"`
}

type EventView struct {
	EventName         string  `json:"event_name,omitempty"`
	EventUID          string  `json:"uid,omitempty"`
	EventNamespace    string  `json:"namespace,omitempty"`
	Type              string  `json:"type,omitempty"`
	Reason            string  `json:"reason,omitempty"`
	Message           string  `json:"message,omitempty"`
	InvolvedKind      string  `json:"involved_kind,omitempty"`
	InvolvedNamespace string  `json:"involved_namespace,omitempty"`
	InvolvedName      string  `json:"involved_name,omitempty"`
	Count             int32   `json:"count,omitempty"`
	FirstSeen         string  `json:"first_seen,omitempty"`
	LastSeen          string  `json:"last_seen,omitempty"`
	Outcome           string  `json:"outcome,omitempty"`
	Service           string  `json:"service,omitempty"`
	Tier              int     `json:"tier,omitempty"`
	Team              string  `json:"team,omitempty"`
	Domain            string  `json:"domain,omitempty"`
	BlastRadius       float64 `json:"blast_radius,omitempty"`
}

type getServicesArgs struct {
	Name           string         `json:"name,omitempty" jsonschema:"exact service name; ignores list filters"`
	QN             string         `json:"qn,omitempty" jsonschema:"exact qualified name from x-ray; ignores list filters"`
	Refresh        bool           `json:"refresh,omitempty" jsonschema:"look up live from x-ray instead of only the cache"`
	Query          string         `json:"query,omitempty" jsonschema:"search_graph query when refresh is set, default services"`
	Order          string         `json:"order,omitempty" jsonschema:"search_graph order when refresh is set, for example blast_radius:desc"`
	Service        filter.Strings `json:"service,omitempty" jsonschema:"exact service name, or a list (OR); same as name when a single value"`
	Tier           filter.Strings `json:"tier,omitempty" jsonschema:"exact tier or list of tiers"`
	MinTier        *int           `json:"min_tier,omitempty" jsonschema:"minimum numeric tier (inclusive)"`
	MaxTier        *int           `json:"max_tier,omitempty" jsonschema:"maximum numeric tier (inclusive)"`
	Team           filter.Strings `json:"team,omitempty" jsonschema:"exact team, or a list (OR)"`
	Domain         filter.Strings `json:"domain,omitempty" jsonschema:"exact domain, or a list (OR)"`
	MinBlastRadius *float64       `json:"min_blast_radius,omitempty" jsonschema:"minimum blast radius (inclusive)"`
	MaxBlastRadius *float64       `json:"max_blast_radius,omitempty" jsonschema:"maximum blast radius (inclusive)"`
	HasOpenIssues  *bool          `json:"has_open_issues,omitempty" jsonschema:"if true, only services with at least one open issue; if false, only those with none"`
	Since          string         `json:"since,omitempty" jsonschema:"lower last_looked_up bound: RFC3339 or a relative duration"`
	Until          string         `json:"until,omitempty" jsonschema:"upper last_looked_up bound: RFC3339 or a relative duration"`
	Date           string         `json:"date,omitempty" jsonschema:"calendar day YYYY-MM-DD in tz"`
	TZ             string         `json:"tz,omitempty" jsonschema:"IANA timezone for date, default the controller's local zone"`
	TimeField      string         `json:"time_field,omitempty" jsonschema:"timestamp the time range applies to: last_looked_up (the only field, and the default)"`
	Sort           string         `json:"sort,omitempty" jsonschema:"local sort as field:order, for example blast_radius:desc; independent of refresh order"`
	Limit          int            `json:"limit,omitempty" jsonschema:"max results, default 50, max 1000"`
	Offset         int            `json:"offset,omitempty" jsonschema:"paging offset; the response includes total and next_offset"`
	Fields         filter.Strings `json:"fields,omitempty" jsonschema:"optional projection: only these field names are returned"`
}

type getServicesOut struct {
	Services   []map[string]any `json:"services" jsonschema:"matched services; each item is an object, trimmed to fields when set"`
	Total      int              `json:"total"`
	NextOffset int              `json:"next_offset,omitempty"`
	Note       string           `json:"note,omitempty"`
}

type ServiceView struct {
	Name         string   `json:"name,omitempty" jsonschema:"service name"`
	QN           string   `json:"qn,omitempty" jsonschema:"qualified name in the x-ray service map"`
	BlastRadius  float64  `json:"blast_radius,omitempty" jsonschema:"blast radius when known (omitted if unknown)"`
	Tier         int      `json:"tier,omitempty" jsonschema:"tier when known"`
	Team         string   `json:"team,omitempty"`
	Domain       string   `json:"domain,omitempty"`
	Dependents   int      `json:"dependents,omitempty" jsonschema:"count of the services that depend on this one (called_by, directly or through others) when known"`
	Severity     string   `json:"severity,omitempty"`
	LastLookedUp string   `json:"last_looked_up,omitempty"`
	OpenIssues   int      `json:"open_issue_count,omitempty"`
	Upstream     []string `json:"upstream" jsonschema:"called_by: service names that call this one"`
	Downstream   []string `json:"downstream" jsonschema:"calls: service names this one calls, so depends on"`
}

type getDependenciesArgs struct {
	Name      string `json:"name,omitempty" jsonschema:"service name; provide name or qn"`
	QN        string `json:"qn,omitempty" jsonschema:"exact qualified name from x-ray; provide name or qn"`
	Direction string `json:"direction,omitempty" jsonschema:"up (called_by: what calls this service), down (calls: what this service calls, so depends on), or both (default)"`
	Depth     int    `json:"depth,omitempty" jsonschema:"hops to walk, 1-3, default 1"`
}

type getDependenciesOut struct {
	Service    string          `json:"service"`
	QN         string          `json:"qn,omitempty"`
	Direction  string          `json:"direction"`
	Depth      int             `json:"depth"`
	Upstream   []DependencyHop `json:"upstream" jsonschema:"called_by out to depth: services that call this one, directly or through others; empty when direction=down"`
	Downstream []DependencyHop `json:"downstream" jsonschema:"calls out to depth: services this one calls, directly or through others; empty when direction=up"`
	Note       string          `json:"note,omitempty"`
}

// DependencyHop is one service reached in a get_dependencies walk.
type DependencyHop struct {
	Name     string `json:"name"`
	QN       string `json:"qn,omitempty"`
	Distance int    `json:"distance" jsonschema:"hops from the starting service, 1 is a direct neighbour"`
	Via      string `json:"via,omitempty" jsonschema:"previous service on the path, empty at distance 1 from the start when not needed; the immediate predecessor"`
}

func rfc3339(t time.Time) string {
	if t.IsZero() {
		return ""
	}
	return t.UTC().Format(time.RFC3339)
}
