// Package xray is a thin, defensive client for the x-ray MCP tools
// (agentic memory and the service/code graph).
//
// Tool names and argument keys were taken from triageagent-dev/x-ray
// (internal/codegraph/mcpserver/{remember,recall,skills,readonly}.go):
//
//	search_graph       query (required), map, project, repo, limit, kind, attr, order, cutoff
//	search_graph_docs  query, map, project, repo, limit, kind, attr, order, cutoff
//	get_graph_node     qn (required)
//	get_graph_impact   seeds (required, array), depth, max_nodes
//	get_graph_risk     qn (required), depth, max_nodes
//	get_graph_stats    map, project, repo, query
//	remember           text (required), title, attrs (key=value,key=value), ttl
//	recall             query, limit
//	list_skills        (no args)
//	get_skill          name (required)
//
// update_code_graph is never called. forget is used only after a successful
// remember, to drop superseded notes of the same issue_id/event_name +
// workspace + type.
//
// Response shapes (also from x-ray):
//
//	search_graph: {query, count, results:[{qn,kind,title,file,line,score,preview,repo,parent,blast,...}], note}
//	get_graph_node: {qn,repo,kind,title,content,attrs,calls,called_by,imports,...}
//	  calls are downstream; called_by are upstream (what depends on this node).
//	get_graph_impact: {seeds, depth, count, impacted:[{QN,Depth}], unknown, note}
//	remember: {map, qn, at, expires, notes, note}
//	recall: {map, count, query, notes:[{qn,at,text,title,expires,attrs}], note}
//
// A service search hit carries blast as a number. The field is read as `blast`
// (also `blast_radius`, `blastRadius`, `radius`, or the same keys under
// `attrs`). Official x-ray briefHit on main (index.Hit / briefHit in
// mcpserver.go) does not yet document this field, but that is where the
// service map publishes the value. get_graph_node and get_graph_impact are
// used only for description and edges, never for blast. A hit with no blast
// number leaves BlastKnown false; the analyzer treats that as 0 (remember
// only) and warns once per service. There is no derivation from impact count.
package xray

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/rs/zerolog"
	mcpclient "github.com/triageagent-dev/alwayson/internal/mcp/client"
)

// Tools this client will never invoke.
const (
	ToolForget          = "forget"
	ToolUpdateCodeGraph = "update_code_graph"
)

// Caller is the MCP surface the client needs. *mcpclient.Manager satisfies
// it; tests use a fake.
type Caller interface {
	CallTool(ctx context.Context, server, tool string, args map[string]any) (*mcp.CallToolResult, error)
	ListTools(ctx context.Context, server string) ([]mcpclient.ToolInfo, error)
}

// Client talks to one named MCP server that exposes the x-ray tools.
type Client struct {
	caller    Caller
	server    string
	graphMap  string
	memoryMap string
	log       zerolog.Logger
	// schemas is tool name → set of known argument keys, filled from ListTools
	// when available. Calls still use the documented names and drop keys the
	// schema does not list (when a schema was discovered).
	schemas map[string]map[string]bool

	mu      sync.Mutex
	savedFP map[string]string // last-saved change fingerprint per memory identity
}

// New wraps a caller bound to a server name (the --xray-server value).
func New(caller Caller, server string, log zerolog.Logger) *Client {
	return &Client{
		caller:    caller,
		server:    server,
		memoryMap: defaultMemoryMap,
		log:       log.With().Str("component", "xray").Logger(),
		schemas:   map[string]map[string]bool{},
		savedFP:   map[string]string{},
	}
}

// Server returns the configured MCP server name.
func (c *Client) Server() string {
	if c == nil {
		return ""
	}
	return c.server
}

// WithMap sets the search_graph/search_graph_docs map parameter (the x-ray
// router that holds the service catalog). An empty value omits map from calls.
// get_graph_node is not given map; the qn already starts with the map name.
func (c *Client) WithMap(m string) *Client {
	if c == nil {
		return c
	}
	c.graphMap = strings.TrimSpace(m)
	return c
}

// Map returns the configured graph map, or empty if unset.
func (c *Client) Map() string {
	if c == nil {
		return ""
	}
	return c.graphMap
}

// DiscoverTools loads input schemas from the server. A failure is returned
// but is not fatal: calls still use documented argument names.
func (c *Client) DiscoverTools(ctx context.Context) error {
	if c == nil || c.caller == nil {
		return fmt.Errorf("x-ray client is not configured")
	}
	tools, err := c.caller.ListTools(ctx, c.server)
	if err != nil {
		return err
	}
	schemas := make(map[string]map[string]bool, len(tools))
	for _, t := range tools {
		if keys := schemaKeys(t.InputSchema); len(keys) > 0 {
			schemas[t.Name] = keys
		}
	}
	c.schemas = schemas
	return nil
}

// Hit is one search_graph result.
type Hit struct {
	QN              string            `json:"qn"`
	Kind            string            `json:"kind"`
	Title           string            `json:"title"`
	Preview         string            `json:"preview"`
	Repo            string            `json:"repo"`
	Score           float64           `json:"score"`
	Parent          string            `json:"parent"`
	Blast           float64           `json:"blast"`
	BlastKnown      bool              `json:"-"`
	GraphSeverity   string            `json:"-"`
	Tier            int               `json:"-"`
	TierKnown       bool              `json:"-"`
	Dependents      int               `json:"-"`
	DependentsKnown bool              `json:"-"`
	Team            string            `json:"-"`
	Domain          string            `json:"-"`
	Description     string            `json:"-"`
	Attrs           map[string]string `json:"-"`
}

// Service is the graph view of a service used by ingest.
type Service struct {
	Name        string
	Namespace   string
	QN          string
	Kind        string
	Description string
	Blast       float64
	// BlastKnown is true when get_graph_node attrs or the search preview
	// carried a numeric blast_radius. Unknown blast is treated as 0
	// (remember only, no issue).
	BlastKnown      bool
	GraphSeverity   string
	Tier            int
	TierKnown       bool
	Dependents      int
	DependentsKnown bool
	Team            string
	Domain          string
	Upstream        []string
	Downstream      []string
}

// Note is one recall item.
type Note struct {
	QN    string
	At    string
	Text  string
	Title string
	Attrs map[string]string
}

// Skill is a list_skills / get_skill item.
type Skill struct {
	Name        string
	Description string
	QN          string
	Markdown    string
}

// FindService searches the graph for a service and loads description and
// edges. Blast is taken only from the search hit. It returns (nil, nil) when
// no matching service is found.
func (c *Client) FindService(ctx context.Context, name, namespace string, candidates []string) (*Service, error) {
	if name == "" && len(candidates) == 0 {
		return nil, nil
	}
	seen := map[string]bool{}
	queries := []string{}
	for _, cand := range append([]string{name}, candidates...) {
		cand = strings.TrimSpace(cand)
		if cand == "" || seen[strings.ToLower(cand)] {
			continue
		}
		seen[strings.ToLower(cand)] = true
		q := cand
		if namespace != "" {
			q = cand + " in namespace " + namespace
		}
		queries = append(queries, q)
		queries = append(queries, cand)
	}

	var hits []Hit
	for _, q := range queries {
		// Always ask the server for kind=service. Fall back without kind only
		// if that call itself fails (for example an older schema).
		got, err := c.search(ctx, q, "service", 8)
		if err != nil {
			got, err = c.search(ctx, q, "", 8)
		}
		if err != nil {
			return nil, err
		}
		got = filterHitsByMap(got, c.graphMap)
		hits = append(hits, got...)
		if hit := pickServiceHit(got, name, namespace, candidates); hit != nil {
			return c.loadService(ctx, *hit, name, namespace)
		}
	}
	if hit := pickServiceHit(filterHitsByMap(hits, c.graphMap), name, namespace, candidates); hit != nil {
		return c.loadService(ctx, *hit, name, namespace)
	}
	return nil, nil
}

func (c *Client) search(ctx context.Context, query, kind string, limit int) ([]Hit, error) {
	return c.searchOrdered(ctx, query, kind, "", limit)
}

func (c *Client) searchOrdered(ctx context.Context, query, kind, order string, limit int) ([]Hit, error) {
	args := c.searchArgs(query, kind, limit)
	if o := strings.TrimSpace(order); o != "" {
		args["order"] = o
	}
	body, err := c.call(ctx, "search_graph", args)
	if err != nil {
		return nil, err
	}
	return parseHits(body), nil
}

// SearchServices lists kind=service hits, optionally ordered (for example
// blast_radius:desc), and loads each into a Service via get_graph_node.
func (c *Client) SearchServices(ctx context.Context, query, order string, limit int) ([]Service, error) {
	if query == "" {
		query = "services"
	}
	if limit <= 0 {
		limit = 50
	}
	hits, err := c.searchOrdered(ctx, query, "service", order, limit)
	if err != nil {
		return nil, err
	}
	hits = filterHitsByMap(hits, c.graphMap)
	var out []Service
	for _, h := range hits {
		if !isServiceKind(h.Kind) {
			continue
		}
		name := firstNonEmpty(h.Title, qnSuffix(h.QN))
		svc, err := c.loadService(ctx, h, name, "")
		if err != nil || svc == nil {
			continue
		}
		out = append(out, *svc)
	}
	return out, nil
}

// GetServiceByQN loads one service from get_graph_node. The qn already
// includes the map name, so map is not sent.
func (c *Client) GetServiceByQN(ctx context.Context, qn string) (*Service, error) {
	qn = strings.TrimSpace(qn)
	if qn == "" {
		return nil, nil
	}
	hit := Hit{QN: qn, Kind: "service", Title: qnSuffix(qn)}
	return c.loadService(ctx, hit, hit.Title, "")
}

func (c *Client) searchArgs(query, kind string, limit int) map[string]any {
	mapName := ""
	if c != nil {
		mapName = c.graphMap
	}
	return c.searchArgsOn(mapName, query, kind, "", limit)
}

func (c *Client) searchArgsOn(mapName, query, kind, attr string, limit int) map[string]any {
	args := map[string]any{"query": query}
	if limit > 0 {
		args["limit"] = limit
	}
	if kind != "" {
		args["kind"] = kind
	}
	if m := strings.TrimSpace(mapName); m != "" {
		args["map"] = m
	}
	if a := strings.TrimSpace(attr); a != "" {
		args["attr"] = a
	}
	return args
}

func (c *Client) loadService(ctx context.Context, hit Hit, name, namespace string) (*Service, error) {
	svc := &Service{
		Name:      name,
		Namespace: namespace,
		QN:        hit.QN,
		Kind:      hit.Kind,
	}
	if hit.Title != "" && looksLikeName(hit.Title, name) {
		svc.Name = hit.Title
	}
	// Preview tokens (and any search-hit fields) are the fallback. Node attrs
	// overlay them and win when present, including blast_radius.
	meta := metaFromHit(hit)

	node, err := c.getNode(ctx, hit.QN)
	if err != nil {
		// Still try impact for edges so a node failure does not drop a found service.
		c.fillEdges(ctx, svc)
		meta.applyService(svc)
		svc.Description = firstNonEmpty(meta.Description, hit.Description, hit.Title, hit.Preview, name)
		return svc, nil
	}
	meta = overlayMeta(metaFromNode(node), meta)
	if node.Title != "" && looksLikeName(node.Title, name) {
		svc.Name = node.Title
	}
	svc.Kind = firstNonEmpty(node.Kind, svc.Kind)
	svc.Upstream = node.Upstream
	svc.Downstream = node.Downstream
	c.fillEdges(ctx, svc)
	meta.applyService(svc)
	svc.Description = firstNonEmpty(meta.Description, hit.Description, hit.Title, name)
	return svc, nil
}

func (c *Client) getNode(ctx context.Context, qn string) (*nodeView, error) {
	body, err := c.call(ctx, "get_graph_node", map[string]any{"qn": qn})
	if err != nil {
		return nil, err
	}
	return parseNode(body), nil
}

func (c *Client) fillEdges(ctx context.Context, svc *Service) {
	// A node that names any link is complete: an entry service has calls and no
	// called_by, a leaf has called_by and no calls. get_graph_impact (every node a
	// failure reaches, in both directions) is only a fallback for a node that names
	// none; filling an entry's empty Upstream from it put the services it calls
	// into its called_by.
	if len(svc.Upstream) > 0 || len(svc.Downstream) > 0 {
		return
	}
	body, err := c.call(ctx, "get_graph_impact", map[string]any{"seeds": []string{svc.QN}})
	if err != nil || body == nil {
		return
	}
	up, down := parseImpact(body, svc.QN)
	if len(svc.Upstream) == 0 {
		svc.Upstream = up
	}
	if len(svc.Downstream) == 0 {
		svc.Downstream = down
	}
}

// Remember writes a note. typ is stored as attrs type=<typ>; about names the
// service. extra is merged into attrs. ttl is a duration like "7d" or "never".
// Recall reads notes. An empty query returns the newest notes.
func (c *Client) Recall(ctx context.Context, query string, limit int) ([]Note, error) {
	args := map[string]any{}
	if query != "" {
		args["query"] = query
	}
	if limit > 0 {
		args["limit"] = limit
	}
	body, err := c.call(ctx, "recall", args)
	if err != nil {
		return nil, err
	}
	return parseNotes(body), nil
}

// ListSkills lists operating procedures. Missing tool → empty, not error.
func (c *Client) ListSkills(ctx context.Context) ([]Skill, error) {
	body, err := c.call(ctx, "list_skills", map[string]any{})
	if err != nil {
		if isToolMissing(err) {
			return nil, nil
		}
		return nil, err
	}
	return parseSkills(body), nil
}

// GetSkill returns one skill's markdown. Missing tool or name → nil, nil.
func (c *Client) GetSkill(ctx context.Context, name string) (*Skill, error) {
	body, err := c.call(ctx, "get_skill", map[string]any{"name": name})
	if err != nil {
		if isToolMissing(err) {
			return nil, nil
		}
		return nil, err
	}
	sk := parseSkill(body)
	if sk.Name == "" && sk.Markdown == "" {
		return nil, nil
	}
	return &sk, nil
}

// SearchDocs runs search_graph_docs and returns previews.
func (c *Client) SearchDocs(ctx context.Context, query string, limit int) ([]string, error) {
	args := c.searchArgs(query, "", limit)
	body, err := c.call(ctx, "search_graph_docs", args)
	if err != nil {
		if isToolMissing(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []string
	for _, h := range parseHits(body) {
		s := firstNonEmpty(h.Preview, h.Title, h.QN)
		if s != "" {
			out = append(out, s)
		}
	}
	return out, nil
}

func (c *Client) call(ctx context.Context, tool string, args map[string]any) (map[string]any, error) {
	return c.callTool(ctx, tool, args, false)
}

func (c *Client) callTool(ctx context.Context, tool string, args map[string]any, allowForget bool) (map[string]any, error) {
	if c == nil || c.caller == nil {
		return nil, fmt.Errorf("x-ray client is not configured")
	}
	if tool == ToolUpdateCodeGraph {
		return nil, fmt.Errorf("refusing to call mutating tool %q", tool)
	}
	if tool == ToolForget && !allowForget {
		return nil, fmt.Errorf("refusing to call destructive tool %q", tool)
	}
	args = c.filterArgs(tool, args)
	start := time.Now()
	res, err := c.caller.CallTool(ctx, c.server, tool, args)
	latency := time.Since(start)
	if err != nil {
		c.logCall(tool, args, nil, latency, err)
		return nil, err
	}
	body, err := decodeResult(res)
	c.logCall(tool, args, body, latency, err)
	if err != nil {
		return nil, err
	}
	return body, nil
}

func (c *Client) logCall(tool string, args, body map[string]any, latency time.Duration, err error) {
	if c == nil {
		return
	}
	ev := c.log.Debug()
	if err != nil {
		ev = c.log.Warn()
	}
	ev = ev.
		Str("component", "xray").
		Str("tool", tool).
		Str("server", c.server).
		Int64("latency_ms", latency.Milliseconds())
	for _, k := range []string{"query", "qn", "title", "name", "map", "kind", "attr"} {
		if v, ok := args[k].(string); ok && v != "" {
			ev = ev.Str(k, v)
		}
	}
	if seeds, ok := args["seeds"]; ok {
		switch t := seeds.(type) {
		case []string:
			ev = ev.Int("seeds", len(t))
			if len(t) > 0 {
				ev = ev.Str("qn", t[0])
			}
		case []any:
			ev = ev.Int("seeds", len(t))
		}
	}
	if n := resultHits(body); n >= 0 {
		ev = ev.Int("hits", n)
	}
	if n := resultBytes(body); n >= 0 {
		ev = ev.Int("result_bytes", n)
	}
	if tool == "search_graph" && body != nil {
		for _, h := range parseHits(body) {
			if !isServiceKind(h.Kind) {
				continue
			}
			ev = logCatalogFields(ev, metaFromHit(h))
			break
		}
	}
	if tool == "get_graph_node" && body != nil {
		ev = logCatalogFields(ev, metaFromNode(parseNode(body)))
	}
	if err != nil {
		ev.Err(err).Msg("x-ray call failed")
		return
	}
	ev.Msg("x-ray call")
}

func logCatalogFields(ev *zerolog.Event, m catalogMeta) *zerolog.Event {
	if ev == nil {
		return ev
	}
	if m.BlastKnown {
		ev = ev.Float64("blast_radius", m.Blast)
	}
	if m.TierKnown {
		ev = ev.Int("tier", m.Tier)
	}
	if m.DependentsKnown {
		ev = ev.Int("dependents", m.Dependents)
	}
	return ev
}

func resultHits(body map[string]any) int {
	if body == nil {
		return -1
	}
	if v, ok := body["count"]; ok {
		switch t := v.(type) {
		case float64:
			return int(t)
		case int:
			return t
		}
	}
	if arr, ok := asSlice(body["results"]); ok {
		return len(arr)
	}
	if arr, ok := asSlice(body["notes"]); ok {
		return len(arr)
	}
	if arr, ok := asSlice(body["skills"]); ok {
		return len(arr)
	}
	return -1
}

func resultBytes(body map[string]any) int {
	if body == nil {
		return -1
	}
	b, err := json.Marshal(body)
	if err != nil {
		return -1
	}
	return len(b)
}

func (c *Client) filterArgs(tool string, args map[string]any) map[string]any {
	keys, ok := c.schemas[tool]
	if !ok || len(keys) == 0 {
		return args
	}
	out := make(map[string]any, len(args))
	for k, v := range args {
		if keys[k] {
			out[k] = v
		}
	}
	return out
}

func isToolMissing(err error) bool {
	if err == nil {
		return false
	}
	s := strings.ToLower(err.Error())
	return strings.Contains(s, "unknown tool") || strings.Contains(s, "not found") || strings.Contains(s, "does not exist")
}
