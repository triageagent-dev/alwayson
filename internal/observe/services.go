package observe

import (
	"context"
	"strings"
	"sync"
	"time"

	"github.com/triageagent-dev/alwayson/internal/issue"
	"github.com/triageagent-dev/alwayson/internal/xray"
)

// ServiceRecord is a service the agent has resolved from x-ray.
type ServiceRecord struct {
	Name            string
	QN              string
	Namespace       string
	Blast           float64
	BlastKnown      bool
	Tier            int
	TierKnown       bool
	Team            string
	Domain          string
	Dependents      int
	DependentsKnown bool
	GraphSeverity   string
	LastLookedUp    time.Time
	OpenIssues      int
	Upstream        []string // called_by: services that call this one
	Downstream      []string // calls: services this one calls, so depends on
}

// ServiceQuery filters the service cache or triggers a live x-ray lookup.
// Name and QN are exact string matches and return at most one service.
type ServiceQuery struct {
	Name    string
	QN      string
	Refresh bool
	Query   string
	Order   string
	Limit   int
}

// ServiceFinder is the live x-ray surface used when refresh is set.
type ServiceFinder interface {
	FindService(ctx context.Context, name, namespace string, candidates []string) (*xray.Service, error)
	SearchServices(ctx context.Context, query, order string, limit int) ([]xray.Service, error)
	GetServiceByQN(ctx context.Context, qn string) (*xray.Service, error)
}

// IssueCounter supplies open-issue counts per service name.
type IssueCounter interface {
	CountOpenByService() map[string]int
}

// ServiceCache is a thread-safe map of services keyed by name and qn.
type ServiceCache struct {
	mu     sync.Mutex
	byName map[string]ServiceRecord
	byQN   map[string]ServiceRecord
}

// NewServiceCache returns an empty cache.
func NewServiceCache() *ServiceCache {
	return &ServiceCache{
		byName: map[string]ServiceRecord{},
		byQN:   map[string]ServiceRecord{},
	}
}

// Put stores a service looked up at at.
func (c *ServiceCache) Put(svc xray.Service, at time.Time) ServiceRecord {
	if c == nil {
		return FromXRay(svc, at)
	}
	rec := FromXRay(svc, at)
	c.mu.Lock()
	defer c.mu.Unlock()
	if rec.Name != "" {
		c.byName[rec.Name] = rec
	}
	if rec.QN != "" {
		c.byQN[rec.QN] = rec
	}
	return rec
}

// GetByName returns a cached service with an exact name match.
func (c *ServiceCache) GetByName(name string) (ServiceRecord, bool) {
	if c == nil || name == "" {
		return ServiceRecord{}, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	rec, ok := c.byName[name]
	return rec, ok
}

// GetByQN returns a cached service with an exact qn match.
func (c *ServiceCache) GetByQN(qn string) (ServiceRecord, bool) {
	if c == nil || qn == "" {
		return ServiceRecord{}, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	rec, ok := c.byQN[qn]
	return rec, ok
}

// List returns all cached services.
func (c *ServiceCache) List() []ServiceRecord {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]ServiceRecord, 0, len(c.byName))
	seen := map[string]bool{}
	for _, rec := range c.byName {
		key := rec.QN
		if key == "" {
			key = rec.Name
		}
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, rec)
	}
	for qn, rec := range c.byQN {
		if seen[qn] || (rec.Name != "" && seen[rec.Name]) {
			continue
		}
		seen[qn] = true
		out = append(out, rec)
	}
	return out
}

// FromXRay maps an x-ray service onto a cache record.
func FromXRay(svc xray.Service, at time.Time) ServiceRecord {
	if at.IsZero() {
		at = time.Now().UTC()
	}
	return ServiceRecord{
		Name:            svc.Name,
		QN:              svc.QN,
		Namespace:       svc.Namespace,
		Blast:           svc.Blast,
		BlastKnown:      svc.BlastKnown,
		Tier:            svc.Tier,
		TierKnown:       svc.TierKnown,
		Team:            svc.Team,
		Domain:          svc.Domain,
		Dependents:      svc.Dependents,
		DependentsKnown: svc.DependentsKnown,
		GraphSeverity:   svc.GraphSeverity,
		LastLookedUp:    at,
		Upstream:        append([]string(nil), svc.Upstream...),
		Downstream:      append([]string(nil), svc.Downstream...),
	}
}

// Catalog answers service queries from the cache, with optional live refresh.
type Catalog struct {
	Cache  *ServiceCache
	Finder ServiceFinder
	Issues IssueCounter
	Now    func() time.Time
}

// ListCached returns every cached service with open-issue counts, unsorted.
func (c *Catalog) ListCached() []ServiceRecord {
	if c == nil {
		return nil
	}
	return c.withCounts(c.Cache.List())
}

// Query returns matching services and an optional note (never an error).
func (c *Catalog) Query(ctx context.Context, q ServiceQuery) (recs []ServiceRecord, note string) {
	if c == nil {
		return nil, "service catalog is not configured"
	}
	now := time.Now().UTC()
	if c.Now != nil {
		now = c.Now()
	}
	limit := q.Limit
	if limit <= 0 {
		limit = 50
	}

	if name := strings.TrimSpace(q.Name); name != "" || strings.TrimSpace(q.QN) != "" {
		return c.exact(ctx, strings.TrimSpace(q.Name), strings.TrimSpace(q.QN), q.Refresh, now)
	}

	if q.Refresh && c.Finder != nil {
		query := strings.TrimSpace(q.Query)
		if query == "" {
			query = "services"
		}
		found, err := c.Finder.SearchServices(ctx, query, strings.TrimSpace(q.Order), limit)
		if err != nil {
			recs = c.withCounts(c.Cache.List())
			sortServices(recs, q.Order)
			if len(recs) > limit {
				recs = recs[:limit]
			}
			return recs, "x-ray search failed; returned cached services"
		}
		var out []ServiceRecord
		for _, svc := range found {
			out = append(out, c.Cache.Put(svc, now))
		}
		out = c.withCounts(out)
		sortServices(out, q.Order)
		if len(out) > limit {
			out = out[:limit]
		}
		return out, ""
	}

	if q.Refresh && c.Finder == nil {
		note = "x-ray is not configured; returned cached services"
	}
	recs = c.withCounts(c.Cache.List())
	sortServices(recs, q.Order)
	if len(recs) > limit {
		recs = recs[:limit]
	}
	return recs, note
}

func (c *Catalog) exact(ctx context.Context, name, qn string, refresh bool, now time.Time) ([]ServiceRecord, string) {
	if refresh && c.Finder != nil {
		var (
			svc *xray.Service
			err error
		)
		if qn != "" {
			svc, err = c.Finder.GetServiceByQN(ctx, qn)
		} else {
			svc, err = c.Finder.FindService(ctx, name, "", nil)
		}
		if err != nil {
			if rec, ok := c.cachedExact(name, qn); ok {
				return []ServiceRecord{c.withCount(rec)}, "x-ray lookup failed; returned cached service"
			}
			return nil, "x-ray lookup failed"
		}
		if svc == nil {
			return nil, exactMissNote(name, qn)
		}
		rec := c.Cache.Put(*svc, now)
		return []ServiceRecord{c.withCount(rec)}, ""
	}
	if rec, ok := c.cachedExact(name, qn); ok {
		return []ServiceRecord{c.withCount(rec)}, ""
	}
	return nil, exactMissNote(name, qn)
}

func (c *Catalog) cachedExact(name, qn string) (ServiceRecord, bool) {
	if c.Cache == nil {
		return ServiceRecord{}, false
	}
	if qn != "" {
		if rec, ok := c.Cache.GetByQN(qn); ok {
			if name == "" || rec.Name == name {
				return rec, true
			}
			return ServiceRecord{}, false
		}
		if name == "" {
			return ServiceRecord{}, false
		}
	}
	if name != "" {
		return c.Cache.GetByName(name)
	}
	return ServiceRecord{}, false
}

func exactMissNote(name, qn string) string {
	if qn != "" {
		return "no service with qn=" + qn
	}
	return "no service with name=" + name
}

func (c *Catalog) withCounts(in []ServiceRecord) []ServiceRecord {
	counts := map[string]int{}
	if c != nil && c.Issues != nil {
		counts = c.Issues.CountOpenByService()
	}
	out := make([]ServiceRecord, len(in))
	for i, rec := range in {
		rec.OpenIssues = counts[rec.Name]
		out[i] = rec
	}
	return out
}

func (c *Catalog) withCount(rec ServiceRecord) ServiceRecord {
	got := c.withCounts([]ServiceRecord{rec})
	return got[0]
}

func sortServices(out []ServiceRecord, order string) {
	byBlast := strings.EqualFold(strings.TrimSpace(order), "blast_radius:desc")
	for i := 0; i < len(out); i++ {
		for j := i + 1; j < len(out); j++ {
			swap := false
			if byBlast {
				if out[j].Blast > out[i].Blast {
					swap = true
				} else if out[j].Blast == out[i].Blast && out[j].Name < out[i].Name {
					swap = true
				}
			} else if out[j].LastLookedUp.After(out[i].LastLookedUp) {
				swap = true
			} else if out[j].LastLookedUp.Equal(out[i].LastLookedUp) && out[j].Name < out[i].Name {
				swap = true
			}
			if swap {
				out[i], out[j] = out[j], out[i]
			}
		}
	}
}

// CountOpenByService is implemented by *issue.Store.
var _ IssueCounter = (*issue.Store)(nil)
