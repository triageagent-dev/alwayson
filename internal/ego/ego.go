// Package ego reads an agent's verdicts from ego and reports what it changed,
// over ego's MCP endpoint (docs/rsi.md of ego). ego never changes an agent.
package ego

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/triageagent-dev/alwayson/internal/version"
)

// Client calls ego's MCP tools. Each call is its own session: ego is stateless
// and the loop calls it a few times in many minutes.
type Client struct {
	URL   string // …/mcp
	Token string // a sender token; empty when ego has no sign-in
}

// Finding is a diagnosis ego wrote of low scores. The suggested correction is
// left out on purpose: it is not read until a person has approved it in ego.
type Finding struct {
	ID        string `json:"finding_id"`
	Tenant    string `json:"tenant"`
	Kind      string `json:"kind"`
	Metric    string `json:"metric"`
	State     string `json:"state"`
	Diagnosis struct {
		FailureMode string `json:"failure_mode"`
		Summary     string `json:"summary"`
		Evidence    []struct {
			Excerpt string `json:"excerpt"`
			Why     string `json:"why"`
		} `json:"evidence"`
	} `json:"diagnosis"`
}

// Correction is a change registered in ego, with ego's verdict on it.
type Correction struct {
	ID        string `json:"correction_id"`
	FindingID string `json:"finding_id"`
	Kind      string `json:"kind"`
	State     string `json:"state"` // pending, verified, failed
}

// ErrorGroup is one kind of failed tool call of one agent.
type ErrorGroup struct {
	Agent   string
	Tenant  string
	Tool    string `json:"tool"`
	Server  string `json:"server"`
	Message string `json:"message"`
	Count   int    `json:"count"`
	LastAt  string `json:"last_at"`
}

// Turns is the work of one session of an agent.
type Turns struct {
	From   string `json:"from"`
	Turns  int    `json:"turns"`
	Failed int    `json:"failed_tool_calls"`
}

// Findings lists the open findings.
func (c *Client) Findings(ctx context.Context) ([]Finding, error) {
	var out []Finding
	err := c.call(ctx, "get_findings", map[string]any{"state": "open"}, &out)
	return out, err
}

// Corrections lists the registered corrections.
func (c *Client) Corrections(ctx context.Context) ([]Correction, error) {
	var out []Correction
	err := c.call(ctx, "list_corrections", map[string]any{}, &out)
	return out, err
}

// Register records a change and returns its id.
func (c *Client) Register(ctx context.Context, kind, tenant, findingID, what, by string) (string, error) {
	args := map[string]any{"kind": kind, "what": what, "by": by}
	if findingID != "" {
		args["finding_id"] = findingID
	}
	if tenant != "" {
		args["tenant"] = tenant
	}
	var out Correction
	if err := c.call(ctx, "register_correction", args, &out); err != nil {
		return "", err
	}
	return out.ID, nil
}

// Errors lists the failed tool calls of the last hours, for every agent.
func (c *Client) Errors(ctx context.Context, hours int) ([]ErrorGroup, error) {
	var rows []struct {
		Agent  string       `json:"agent"`
		Tenant string       `json:"tenant"`
		Errors []ErrorGroup `json:"errors"`
	}
	if err := c.call(ctx, "get_ego_errors", map[string]any{"hours": hours}, &rows); err != nil {
		return nil, err
	}
	var out []ErrorGroup
	for _, r := range rows {
		for _, e := range r.Errors {
			e.Agent, e.Tenant = r.Agent, r.Tenant
			out = append(out, e)
		}
	}
	return out, nil
}

// Sessions lists the newest sessions of an agent with their turns.
func (c *Client) Sessions(ctx context.Context, agent string) ([]Turns, error) {
	var rows []struct {
		Agent string `json:"agent"`
		Turns
	}
	if err := c.call(ctx, "get_ego_score", map[string]any{"by": "session", "limit": 200}, &rows); err != nil {
		return nil, err
	}
	var out []Turns
	for _, r := range rows {
		if r.Agent == agent {
			out = append(out, r.Turns)
		}
	}
	return out, nil
}

type bearer struct{ token string }

func (b bearer) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	r.Header.Set("Authorization", "Bearer "+b.token)
	return http.DefaultTransport.RoundTrip(r)
}

// call runs one tool and decodes its structured answer into out.
func (c *Client) call(ctx context.Context, tool string, args map[string]any, out any) error {
	if c == nil || c.URL == "" {
		return errors.New("ego is not configured (--ego-mcp-url)")
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	transport := &mcp.StreamableClientTransport{Endpoint: c.URL, DisableStandaloneSSE: true}
	if c.Token != "" {
		transport.HTTPClient = &http.Client{Transport: bearer{c.Token}}
	}
	session, err := mcp.NewClient(&mcp.Implementation{Name: "alwayson", Version: version.Version}, nil).Connect(ctx, transport, nil)
	if err != nil {
		return fmt.Errorf("ego: %w", err)
	}
	defer session.Close()
	res, err := session.CallTool(ctx, &mcp.CallToolParams{Name: tool, Arguments: args})
	if err != nil {
		return fmt.Errorf("ego %s: %w", tool, err)
	}
	var text strings.Builder
	for _, content := range res.Content {
		if t, ok := content.(*mcp.TextContent); ok {
			text.WriteString(t.Text)
		}
	}
	if res.IsError {
		return fmt.Errorf("ego %s: %s", tool, text.String())
	}
	raw := []byte(text.String())
	if res.StructuredContent != nil {
		if raw, err = json.Marshal(res.StructuredContent); err != nil {
			return err
		}
	}
	// A list comes wrapped: structured content has to be an object.
	var wrapped struct {
		Items json.RawMessage `json:"items"`
	}
	if json.Unmarshal(raw, &wrapped) == nil && len(wrapped.Items) > 0 {
		raw = wrapped.Items
	}
	if err := json.Unmarshal(raw, out); err != nil {
		return fmt.Errorf("ego %s: answer not understood: %w", tool, err)
	}
	return nil
}
