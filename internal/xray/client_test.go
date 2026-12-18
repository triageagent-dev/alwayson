package xray

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/rs/zerolog"
	mcpclient "github.com/triageagent-dev/alwayson/internal/mcp/client"
)

type fakeCaller struct {
	tools map[string]any // tool -> StructuredContent or error
}

func (f fakeCaller) ListTools(context.Context, string) ([]mcpclient.ToolInfo, error) {
	return nil, nil
}

func (f fakeCaller) CallTool(_ context.Context, _, tool string, _ map[string]any) (*mcp.CallToolResult, error) {
	v, ok := f.tools[tool]
	if !ok {
		return nil, errors.New("unknown tool " + tool)
	}
	if err, ok := v.(error); ok {
		return nil, err
	}
	return &mcp.CallToolResult{StructuredContent: v}, nil
}

func testLog() (*bytes.Buffer, zerolog.Logger) {
	var buf bytes.Buffer
	return &buf, zerolog.New(&buf)
}

func logLines(t *testing.T, buf *bytes.Buffer) []map[string]any {
	t.Helper()
	var out []map[string]any
	for _, line := range strings.Split(strings.TrimSpace(buf.String()), "\n") {
		if line == "" {
			continue
		}
		var m map[string]any
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			t.Fatalf("decode log %q: %v", line, err)
		}
		out = append(out, m)
	}
	return out
}

func TestFindServiceBlastFromSearchHitOnly(t *testing.T) {
	caller := fakeCaller{tools: map[string]any{
		"search_graph": map[string]any{
			"count": 1,
			"results": []any{
				map[string]any{"qn": "map//svc/api", "kind": "Service", "title": "api", "preview": "frontend API", "blast": 0.4},
			},
		},
		"get_graph_node": map[string]any{
			"qn":        "map//svc/api",
			"title":     "api",
			"content":   "the api",
			"blast":     0.9, // must be ignored
			"calls":     []any{"map//svc/db"},
			"called_by": []any{"map//svc/web"},
		},
		"get_graph_impact": map[string]any{
			"count": 20, // must not become blast=1 or 20/10
			"impacted": []any{
				map[string]any{"QN": "map//svc/api"},
				map[string]any{"QN": "map//svc/web"},
			},
		},
	}}
	c := New(caller, "xray", zerolog.Nop())
	svc, err := c.FindService(context.Background(), "api", "ns", nil)
	if err != nil || svc == nil {
		t.Fatalf("FindService: %v %v", svc, err)
	}
	if !svc.BlastKnown || svc.Blast != 0.4 {
		t.Fatalf("blast = %v known=%v, want 0.4 from search hit", svc.Blast, svc.BlastKnown)
	}
	if svc.Description != "the api" {
		t.Fatalf("description = %q", svc.Description)
	}
	if len(svc.Downstream) != 1 || svc.Downstream[0] != "map//svc/db" {
		t.Fatalf("downstream = %v", svc.Downstream)
	}
}

func TestFindServiceMissingBlastStaysUnknown(t *testing.T) {
	caller := fakeCaller{tools: map[string]any{
		"search_graph": map[string]any{
			"results": []any{map[string]any{"qn": "map//svc/api", "kind": "Service", "title": "api", "preview": "frontend API"}},
		},
		"get_graph_node": map[string]any{
			"qn": "map//svc/api", "title": "api", "content": "the api", "blast_radius": 0.8,
		},
		"get_graph_impact": map[string]any{
			"count":    5,
			"impacted": []any{map[string]any{"QN": "a"}, map[string]any{"QN": "b"}},
		},
	}}
	c := New(caller, "xray", zerolog.Nop())
	svc, err := c.FindService(context.Background(), "api", "", nil)
	if err != nil || svc == nil {
		t.Fatalf("FindService: %v %v", svc, err)
	}
	if svc.BlastKnown || svc.Blast != 0 {
		t.Fatalf("missing search blast must stay unknown/0, got %+v", svc)
	}
}

func TestXRayCallLogging(t *testing.T) {
	buf, log := testLog()
	caller := fakeCaller{tools: map[string]any{
		"search_graph": map[string]any{
			"count":   2,
			"results": []any{map[string]any{"qn": "a", "title": "a"}, map[string]any{"qn": "b", "title": "b"}},
		},
	}}
	c := New(caller, "xray", log)
	_, err := c.search(context.Background(), "api", "Service", 8)
	if err != nil {
		t.Fatal(err)
	}
	lines := logLines(t, buf)
	var found map[string]any
	for _, m := range lines {
		if m["message"] == "x-ray call" && m["tool"] == "search_graph" {
			found = m
			break
		}
	}
	if found == nil {
		t.Fatalf("no x-ray call log in %v", lines)
	}
	if found["component"] != "xray" || found["server"] != "xray" {
		t.Fatalf("component/server: %v", found)
	}
	if found["query"] != "api" {
		t.Fatalf("query = %v", found["query"])
	}
	if found["hits"] != float64(2) {
		t.Fatalf("hits = %v", found["hits"])
	}
	if _, ok := found["latency_ms"]; !ok {
		t.Fatal("missing latency_ms")
	}
	if _, ok := found["result_bytes"]; !ok {
		t.Fatal("missing result_bytes")
	}
	if _, ok := found["text"]; ok {
		t.Fatal("must not log full text")
	}
	raw := buf.String()
	if strings.Contains(raw, "GEMINI") || strings.Contains(raw, "Bearer") {
		t.Fatal("secrets leaked")
	}
}

func TestXRayCallErrorLogging(t *testing.T) {
	buf, log := testLog()
	c := New(fakeCaller{tools: map[string]any{"search_graph": errors.New("connection refused")}}, "xray", log)
	_, err := c.search(context.Background(), "api", "", 5)
	if err == nil {
		t.Fatal("expected error")
	}
	lines := logLines(t, buf)
	found := false
	for _, m := range lines {
		if m["message"] == "x-ray call failed" && m["component"] == "xray" && m["level"] == "warn" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected warn failure log, got %v", lines)
	}
}

func officialNodeAttrs() map[string]any {
	return map[string]any{
		"blast_radius": "0.156",
		"dependents":   "5",
		"domain":       "edge",
		"severity":     "info",
		"team":         "edge",
		"tier":         "1",
	}
}

func TestFindServiceAttrsPrimaryOverPreview(t *testing.T) {
	caller := fakeCaller{tools: map[string]any{
		"search_graph": map[string]any{
			"results": []any{
				map[string]any{
					"file":    "otel-demo-services.catalog.json",
					"kind":    "service",
					"title":   "frontend",
					"qn":      "otel-demo-services//otel-demo-services.catalog.json::frontend",
					"preview": "frontend blast_radius:0.9 severity:critical tier:4 dependents:99 team:wrong domain:wrong Service src/frontend truncated…",
					"score":   0.52764016,
				},
			},
		},
		"get_graph_node": map[string]any{
			"qn":        "otel-demo-services//otel-demo-services.catalog.json::frontend",
			"title":     "frontend",
			"kind":      "service",
			"content":   "Service src/frontend (compose service frontend). Full description.",
			"attrs":     officialNodeAttrs(),
			"calls":     []any{"ad", "cart"},
			"called_by": []any{"load-generator"},
		},
		"get_graph_impact": map[string]any{"count": 0, "impacted": []any{}},
	}}
	c := New(caller, "xray", zerolog.Nop())
	svc, err := c.FindService(context.Background(), "frontend", "", nil)
	if err != nil || svc == nil {
		t.Fatalf("FindService: %v %v", svc, err)
	}
	if !svc.BlastKnown || svc.Blast != 0.156 {
		t.Fatalf("attrs must win over preview: blast=%v known=%v", svc.Blast, svc.BlastKnown)
	}
	if svc.GraphSeverity != "info" || !svc.TierKnown || svc.Tier != 1 || !svc.DependentsKnown || svc.Dependents != 5 || svc.Team != "edge" || svc.Domain != "edge" {
		t.Fatalf("attrs catalog fields: %+v", svc)
	}
	if svc.Description != "Service src/frontend (compose service frontend). Full description." {
		t.Fatalf("description should come from node content, got %q", svc.Description)
	}
	if len(svc.Downstream) != 2 || svc.Downstream[0] != "ad" {
		t.Fatalf("downstream = %v", svc.Downstream)
	}
}

func TestFindServiceFallsBackToPreviewWhenNodeFails(t *testing.T) {
	caller := fakeCaller{tools: map[string]any{
		"search_graph": map[string]any{
			"results": []any{
				map[string]any{
					"kind":    "service",
					"title":   "frontend",
					"qn":      "otel-demo-services//otel-demo-services.catalog.json::frontend",
					"preview": "frontend blast_radius:0.156 severity:info tier:1 dependents:5 team:edge domain:edge Service src/frontend (compose service frontend).",
					"score":   0.5,
				},
			},
		},
		"get_graph_node":   errors.New("node unavailable"),
		"get_graph_impact": map[string]any{"count": 0, "impacted": []any{}},
	}}
	c := New(caller, "xray", zerolog.Nop())
	svc, err := c.FindService(context.Background(), "frontend", "", nil)
	if err != nil || svc == nil {
		t.Fatalf("FindService: %v %v", svc, err)
	}
	if !svc.BlastKnown || svc.Blast != 0.156 {
		t.Fatalf("preview fallback blast = %v known=%v", svc.Blast, svc.BlastKnown)
	}
	if svc.Team != "edge" || svc.Domain != "edge" || svc.Tier != 1 || svc.Dependents != 5 {
		t.Fatalf("preview fallback catalog: %+v", svc)
	}
	if !strings.HasPrefix(svc.Description, "Service src/frontend") {
		t.Fatalf("description = %q", svc.Description)
	}
}

func TestFindServiceFallsBackToPreviewWhenAttrsLackBlast(t *testing.T) {
	caller := fakeCaller{tools: map[string]any{
		"search_graph": map[string]any{
			"results": []any{
				map[string]any{
					"kind":    "service",
					"title":   "frontend",
					"qn":      "otel-demo-services//otel-demo-services.catalog.json::frontend",
					"preview": "frontend blast_radius:0.156 severity:info team:preview domain:preview Service src/frontend",
					"score":   0.5,
				},
			},
		},
		"get_graph_node": map[string]any{
			"qn":           "otel-demo-services//otel-demo-services.catalog.json::frontend",
			"title":        "frontend",
			"content":      "Service src/frontend full text",
			"blast_radius": 0.9, // top-level, not attrs — must not win
			"attrs":        map[string]any{"team": "edge", "domain": "edge", "tier": "1"},
		},
		"get_graph_impact": map[string]any{"count": 0, "impacted": []any{}},
	}}
	c := New(caller, "xray", zerolog.Nop())
	svc, err := c.FindService(context.Background(), "frontend", "", nil)
	if err != nil || svc == nil {
		t.Fatalf("FindService: %v %v", svc, err)
	}
	if !svc.BlastKnown || svc.Blast != 0.156 {
		t.Fatalf("missing attrs blast_radius should fall back to preview, got %v known=%v", svc.Blast, svc.BlastKnown)
	}
	if svc.Team != "edge" || svc.Domain != "edge" || svc.Tier != 1 {
		t.Fatalf("present attrs should still win: %+v", svc)
	}
	if svc.Description != "Service src/frontend full text" {
		t.Fatalf("description = %q", svc.Description)
	}
}

func TestFindServiceNumericNodeAttrs(t *testing.T) {
	caller := fakeCaller{tools: map[string]any{
		"search_graph": map[string]any{
			"results": []any{
				map[string]any{
					"kind":    "service",
					"title":   "frontend",
					"qn":      "otel-demo-services//otel-demo-services.catalog.json::frontend",
					"preview": "frontend Service src/frontend",
					"score":   0.5,
				},
			},
		},
		"get_graph_node": map[string]any{
			"qn":      "otel-demo-services//otel-demo-services.catalog.json::frontend",
			"title":   "frontend",
			"content": "Service src/frontend",
			"attrs": map[string]any{
				"blast_radius": 0.156,
				"dependents":   5,
				"tier":         1,
				"team":         "edge",
				"domain":       "edge",
				"severity":     "info",
			},
		},
		"get_graph_impact": map[string]any{"count": 0, "impacted": []any{}},
	}}
	c := New(caller, "xray", zerolog.Nop())
	svc, err := c.FindService(context.Background(), "frontend", "", nil)
	if err != nil || svc == nil {
		t.Fatalf("FindService: %v %v", svc, err)
	}
	if !svc.BlastKnown || svc.Blast != 0.156 || svc.Dependents != 5 || svc.Tier != 1 {
		t.Fatalf("numeric attrs: %+v", svc)
	}
}

func TestSearchAndNodeLogCatalogFields(t *testing.T) {
	buf, log := testLog()
	caller := fakeCaller{tools: map[string]any{
		"search_graph": map[string]any{
			"results": []any{
				map[string]any{
					"kind":    "service",
					"title":   "frontend",
					"qn":      "otel-demo-services//otel-demo-services.catalog.json::frontend",
					"preview": "frontend blast_radius:0.156 severity:info tier:1 dependents:5 team:edge domain:edge Service src/frontend",
					"score":   0.5,
				},
			},
		},
		"get_graph_node": map[string]any{
			"qn":    "otel-demo-services//otel-demo-services.catalog.json::frontend",
			"title": "frontend",
			"attrs": officialNodeAttrs(),
		},
		"get_graph_impact": map[string]any{"count": 0, "impacted": []any{}},
	}}
	c := New(caller, "xray", log)
	if _, err := c.FindService(context.Background(), "frontend", "", nil); err != nil {
		t.Fatal(err)
	}
	lines := logLines(t, buf)
	var search, node map[string]any
	for _, m := range lines {
		if m["message"] != "x-ray call" {
			continue
		}
		switch m["tool"] {
		case "search_graph":
			search = m
		case "get_graph_node":
			node = m
		}
	}
	if search == nil || search["blast_radius"] != 0.156 || search["tier"] != float64(1) || search["dependents"] != float64(5) {
		t.Fatalf("search log catalog fields: %v", search)
	}
	if node == nil || node["blast_radius"] != 0.156 || node["tier"] != float64(1) || node["dependents"] != float64(5) {
		t.Fatalf("node log catalog fields: %v", node)
	}
}

type recordedCall struct {
	Tool string
	Args map[string]any
}

type recordingCaller struct {
	fakeCaller
	calls []recordedCall
}

func (r *recordingCaller) CallTool(ctx context.Context, server, tool string, args map[string]any) (*mcp.CallToolResult, error) {
	cp := map[string]any{}
	for k, v := range args {
		cp[k] = v
	}
	r.calls = append(r.calls, recordedCall{Tool: tool, Args: cp})
	return r.fakeCaller.CallTool(ctx, server, tool, args)
}

func (r *recordingCaller) callsNamed(tool string) []recordedCall {
	var out []recordedCall
	for _, c := range r.calls {
		if c.Tool == tool {
			out = append(out, c)
		}
	}
	return out
}

func postgresSearchTools() map[string]any {
	return map[string]any{
		"search_graph": map[string]any{
			"results": []any{
				map[string]any{
					"kind":    "service",
					"title":   "postgres",
					"qn":      "trial-triage-services//trial-triage-services.catalog.json::postgres",
					"preview": "postgres blast_radius:0.4 severity:warning tier:2 dependents:3 team:data domain:data Service postgres",
					"score":   0.8,
				},
			},
		},
		"get_graph_node": map[string]any{
			"qn":    "trial-triage-services//trial-triage-services.catalog.json::postgres",
			"title": "postgres",
			"kind":  "service",
			"attrs": map[string]any{"blast_radius": "0.4", "tier": "2", "dependents": "3", "team": "data", "domain": "data", "severity": "warning"},
		},
		"get_graph_impact": map[string]any{"count": 0, "impacted": []any{}},
	}
}

func TestSearchArgsIncludeMapAndKindWhenSet(t *testing.T) {
	rec := &recordingCaller{fakeCaller: fakeCaller{tools: postgresSearchTools()}}
	c := New(rec, "xray", zerolog.Nop()).WithMap("trial-triage-services")
	svc, err := c.FindService(context.Background(), "postgres", "", nil)
	if err != nil || svc == nil {
		t.Fatalf("FindService: %v %v", svc, err)
	}
	if svc.QN != "trial-triage-services//trial-triage-services.catalog.json::postgres" {
		t.Fatalf("qn = %q", svc.QN)
	}

	searches := rec.callsNamed("search_graph")
	if len(searches) == 0 {
		t.Fatalf("no search_graph calls: %+v", rec.calls)
	}
	for _, call := range searches {
		if call.Args["map"] != "trial-triage-services" {
			t.Fatalf("search_graph args missing map: %+v", call.Args)
		}
		if call.Args["kind"] != "service" {
			t.Fatalf("search_graph args missing kind=service: %+v", call.Args)
		}
		if call.Args["query"] == nil || call.Args["query"] == "" {
			t.Fatalf("search_graph args missing query: %+v", call.Args)
		}
	}

	nodes := rec.callsNamed("get_graph_node")
	if len(nodes) == 0 {
		t.Fatal("expected get_graph_node call")
	}
	for _, call := range nodes {
		if _, ok := call.Args["map"]; ok {
			t.Fatalf("get_graph_node must not send map: %+v", call.Args)
		}
		if call.Args["qn"] != "trial-triage-services//trial-triage-services.catalog.json::postgres" {
			t.Fatalf("get_graph_node qn = %v", call.Args["qn"])
		}
		if len(call.Args) != 1 {
			t.Fatalf("get_graph_node should send only qn, got %+v", call.Args)
		}
	}
}

func TestSearchArgsOmitMapWhenUnset(t *testing.T) {
	rec := &recordingCaller{fakeCaller: fakeCaller{tools: postgresSearchTools()}}
	c := New(rec, "xray", zerolog.Nop())
	if _, err := c.FindService(context.Background(), "postgres", "", nil); err != nil {
		t.Fatal(err)
	}
	searches := rec.callsNamed("search_graph")
	if len(searches) == 0 {
		t.Fatal("no search_graph calls")
	}
	for _, call := range searches {
		if _, ok := call.Args["map"]; ok {
			t.Fatalf("map should be omitted when unset: %+v", call.Args)
		}
		if call.Args["kind"] != "service" {
			t.Fatalf("kind=service still required when map is unset: %+v", call.Args)
		}
	}
	for _, call := range rec.callsNamed("get_graph_node") {
		if _, ok := call.Args["map"]; ok {
			t.Fatalf("get_graph_node must not send map: %+v", call.Args)
		}
	}
}

func TestFindServiceIgnoresHitsOutsideConfiguredMap(t *testing.T) {
	rec := &recordingCaller{fakeCaller: fakeCaller{tools: map[string]any{
		"search_graph": map[string]any{
			"results": []any{
				map[string]any{
					"kind":  "service",
					"title": "postgres",
					"qn":    "other-map//catalog.json::postgres",
					"score": 0.99,
				},
				map[string]any{
					"kind":  "service",
					"title": "postgres",
					"qn":    "trial-triage-services//trial-triage-services.catalog.json::postgres",
					"score": 0.2,
				},
			},
		},
		"get_graph_node": map[string]any{
			"qn":    "trial-triage-services//trial-triage-services.catalog.json::postgres",
			"title": "postgres",
			"kind":  "service",
		},
		"get_graph_impact": map[string]any{"count": 0, "impacted": []any{}},
	}}}
	c := New(rec, "xray", zerolog.Nop()).WithMap("trial-triage-services")
	svc, err := c.FindService(context.Background(), "postgres", "", nil)
	if err != nil || svc == nil {
		t.Fatalf("FindService: %v %v", svc, err)
	}
	if svc.QN != "trial-triage-services//trial-triage-services.catalog.json::postgres" {
		t.Fatalf("should prefer the hit in the configured map, got %q", svc.QN)
	}
}

func TestSearchLogIncludesMap(t *testing.T) {
	buf, log := testLog()
	rec := &recordingCaller{fakeCaller: fakeCaller{tools: postgresSearchTools()}}
	c := New(rec, "xray", log).WithMap("trial-triage-services")
	if _, err := c.FindService(context.Background(), "postgres", "", nil); err != nil {
		t.Fatal(err)
	}
	var found map[string]any
	for _, m := range logLines(t, buf) {
		if m["message"] == "x-ray call" && m["tool"] == "search_graph" {
			found = m
			break
		}
	}
	if found == nil {
		t.Fatal("no search_graph log line")
	}
	if found["map"] != "trial-triage-services" {
		t.Fatalf("log map = %v", found["map"])
	}
}

// An entry service has calls and no called_by: get_graph_impact (what its failure
// reaches, both ways) must not become its called_by.
func TestAnEntryServiceGetsNoCalledByFromImpact(t *testing.T) {
	caller := fakeCaller{tools: map[string]any{
		"search_graph": map[string]any{
			"results": []any{map[string]any{"qn": "map//svc/frontend", "kind": "Service", "title": "frontend"}},
		},
		"get_graph_node": map[string]any{
			"qn": "map//svc/frontend", "title": "frontend", "calls": []any{"map//svc/api"},
		},
		"get_graph_impact": map[string]any{
			"impacted": []any{map[string]any{"QN": "map//svc/api"}, map[string]any{"QN": "map//svc/db"}},
		},
	}}
	c := New(caller, "xray", zerolog.Nop())
	svc, err := c.FindService(context.Background(), "frontend", "", nil)
	if err != nil || svc == nil {
		t.Fatalf("FindService: %v %v", svc, err)
	}
	if len(svc.Upstream) != 0 || len(svc.Downstream) != 1 {
		t.Fatalf("upstream = %v, downstream = %v", svc.Upstream, svc.Downstream)
	}
}
