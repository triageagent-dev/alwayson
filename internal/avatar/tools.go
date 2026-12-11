package avatar

import (
	"encoding/json"
	"path"
	"regexp"
	"slices"
	"strings"

	"github.com/triageagent-dev/alwayson/internal/llm"
)

const (
	// endCallTool hangs up. The browser holds the call, so it is a client event.
	endCallTool = "end_call"
	// toolSeconds is the longest Runway waits for a tool.
	toolSeconds = 8
	// What Runway accepts in one session; it refuses the whole session for one
	// thing over (the limits are those of github.com/den-vasyliev/avatar).
	maxTools  = 20
	maxParams = 20   // of one tool or object
	maxEnum   = 20   // values of one parameter
	maxText   = 1024 // characters of a description
)

// DefaultTools are what the character is offered, in this order, when no list
// is given: the agent's own tools, then a few reads of the cluster. The agent
// has more than Runway takes.
var DefaultTools = []string{
	"get_*", "*_search_graph", "recall_memory", "search_memory", "read_room", "post_to_room",
	"start_rca", "control_watch", "run_reasoning", "run_self_check", "list_learned_rules",
	"*_pods_list_in_namespace", "*_pods_log", "*_pods_get", "*_resources_get", "*_events_list",
}

var toolName = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]{0,63}$`)

// Tool is a tool as Runway declares it.
type Tool struct {
	Type           string  `json:"type"` // backend_rpc, client_event
	Name           string  `json:"name"`
	Description    string  `json:"description"`
	Parameters     []Param `json:"parameters"`
	TimeoutSeconds int     `json:"timeoutSeconds,omitempty"`
}

// Param is one argument of a tool. Runway takes this list, not a JSON schema.
type Param struct {
	Type        string   `json:"type"`
	Name        string   `json:"name"`
	Description string   `json:"description"`
	Required    bool     `json:"required"` // always sent: Runway reads a missing one as true
	Enum        []string `json:"enum,omitempty"`
	Items       *Item    `json:"items,omitempty"`
	Properties  *[]Param `json:"properties,omitempty"`
}

// Item is the element type of an array parameter.
type Item struct {
	Type string `json:"type"`
}

type schema struct {
	Type        any               `json:"type"` // a name, or a list with "null"
	Types       []string          `json:"types"`
	Description string            `json:"description"`
	Enum        []any             `json:"enum"`
	Items       *schema           `json:"items"`
	Properties  map[string]schema `json:"properties"`
	Required    []string          `json:"required"`
}

func (s schema) kind() string {
	var names []string
	switch t := s.Type.(type) {
	case string:
		names = []string{t}
	case []any:
		for _, v := range t {
			if n, ok := v.(string); ok {
				names = append(names, n)
			}
		}
	}
	for _, n := range append(names, s.Types...) {
		switch n {
		case "string", "integer", "number", "boolean", "array", "object":
			return n
		}
	}
	return "string"
}

func params(s schema) []Param {
	names := make([]string, 0, len(s.Properties))
	for n := range s.Properties {
		if toolName.MatchString(n) {
			names = append(names, n)
		}
	}
	slices.Sort(names)
	out := make([]Param, 0, len(names))
	for _, name := range names {
		p := s.Properties[name]
		rp := Param{Type: p.kind(), Name: name, Description: short(p.Description, name), Required: slices.Contains(s.Required, name)}
		switch rp.Type {
		case "string":
			for _, v := range p.Enum {
				if str, ok := v.(string); ok && len(rp.Enum) < maxEnum {
					rp.Enum = append(rp.Enum, str)
				}
			}
		case "array":
			rp.Items = &Item{Type: "string"}
			if p.Items != nil {
				if k := p.Items.kind(); k == "integer" || k == "number" || k == "boolean" {
					rp.Items.Type = k
				}
			}
		case "object":
			nested := params(p)
			rp.Properties = &nested
		}
		out = append(out, rp)
	}
	if len(out) > maxParams { // the required ones stay
		slices.SortStableFunc(out, func(a, b Param) int {
			switch {
			case a.Required == b.Required:
				return 0
			case a.Required:
				return -1
			}
			return 1
		})
		out = out[:maxParams]
	}
	return out
}

// short is a description Runway takes; an empty one becomes the name.
func short(s, name string) string {
	if s == "" {
		return name
	}
	if r := []rune(s); len(r) > maxText {
		return string(r[:maxText])
	}
	return s
}

// pick orders the tools as the patterns (exact names or path.Match) name them;
// a tool no pattern names is left out.
func pick(decls []llm.ToolDecl, patterns []string) []llm.ToolDecl {
	var out []llm.ToolDecl
	taken := map[string]bool{}
	for _, p := range patterns {
		for _, d := range decls {
			if ok, _ := path.Match(strings.TrimSpace(p), d.Name); ok && !taken[d.Name] {
				taken[d.Name] = true
				out = append(out, d)
			}
		}
	}
	return out
}

// manifest declares the picked tools, and end_call, to the character. A tool
// whose name or schema Runway cannot take is left out, as are those past its
// limit.
func manifest(decls []llm.ToolDecl, patterns []string) []Tool {
	var out []Tool
	for _, d := range pick(decls, patterns) {
		if len(out) == maxTools-1 { // end_call is the last
			break
		}
		if !toolName.MatchString(d.Name) || d.Name == endCallTool {
			continue
		}
		var s schema
		if d.Schema != nil {
			b, err := json.Marshal(d.Schema)
			if err != nil || json.Unmarshal(b, &s) != nil {
				continue
			}
		}
		out = append(out, Tool{Type: "backend_rpc", Name: d.Name, Description: short(d.Description, d.Name), Parameters: params(s), TimeoutSeconds: toolSeconds})
	}
	return append(out, Tool{
		Type: "client_event", Name: endCallTool, Parameters: []Param{},
		Description: "Hang up. Use it once the person has said goodbye. Say goodbye out loud and finish saying it before you call this: the call ends a moment after.",
	})
}
