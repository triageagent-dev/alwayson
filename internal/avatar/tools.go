package avatar

import (
	"encoding/json"
	"regexp"
	"slices"

	"github.com/triageagent-dev/alwayson/internal/llm"
)

const (
	// endCallTool hangs up. The browser holds the call, so it is a client event.
	endCallTool = "end_call"
	// toolSeconds is the longest Runway waits for a tool.
	toolSeconds = 8
)

var toolName = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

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
		names = append(names, n)
	}
	slices.Sort(names)
	out := make([]Param, 0, len(names))
	for _, name := range names {
		p := s.Properties[name]
		rp := Param{Type: p.kind(), Name: name, Description: p.Description, Required: slices.Contains(s.Required, name)}
		if rp.Description == "" {
			rp.Description = name
		}
		switch rp.Type {
		case "string":
			for _, v := range p.Enum {
				if str, ok := v.(string); ok {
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
	return out
}

// manifest declares the agent's tools, and end_call, to the character. A tool
// whose name or schema Runway cannot take is left out.
func manifest(decls []llm.ToolDecl) []Tool {
	var out []Tool
	for _, d := range decls {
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
		desc := d.Description
		if desc == "" {
			desc = d.Name
		}
		out = append(out, Tool{Type: "backend_rpc", Name: d.Name, Description: desc, Parameters: params(s), TimeoutSeconds: toolSeconds})
	}
	return append(out, Tool{
		Type: "client_event", Name: endCallTool, Parameters: []Param{},
		Description: "Hang up. Use it once the person has said goodbye. Say your goodbye first: the call ends a moment after this.",
	})
}
