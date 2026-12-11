package avatar

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

const (
	runwayURL     = "https://api.dev.runwayml.com"
	runwayVersion = "2024-11-06"
	runwayModel   = "gwm1_avatars"
	// presetPrefix marks one of Runway's own characters, for example
	// preset:cat-character; anything else is the id of a custom one.
	presetPrefix = "preset:"
	maxErrorBody = 2 << 10
)

type avatarRef struct {
	Type     string `json:"type"` // custom, runway-preset
	AvatarID string `json:"avatarId,omitempty"`
	PresetID string `json:"presetId,omitempty"`
}

func refOf(id string) avatarRef {
	if p, ok := strings.CutPrefix(id, presetPrefix); ok {
		return avatarRef{Type: "runway-preset", PresetID: p}
	}
	return avatarRef{Type: "custom", AvatarID: id}
}

type sessionRequest struct {
	Model       string    `json:"model"`
	Avatar      avatarRef `json:"avatar"`
	Personality string    `json:"personality,omitempty"`
	Tools       []Tool    `json:"tools,omitempty"`
	MaxDuration int       `json:"maxDuration,omitempty"`
}

type roomCreds struct {
	URL   string `json:"url"`
	Token string `json:"token"`
}

type client struct {
	base, secret string
	http         *http.Client
	poll         time.Duration
}

// do sends one request, signed with key, and decodes the answer into out.
func (c *client) do(ctx context.Context, method, path, key string, in, out any) error {
	var body io.Reader
	if in != nil {
		b, err := json.Marshal(in)
		if err != nil {
			return err
		}
		body = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.base+path, body)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set("X-Runway-Version", runwayVersion)
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBody))
		return fmt.Errorf("runway %s %s: HTTP %d: %s", method, path, resp.StatusCode, strings.TrimSpace(string(b)))
	}
	if out == nil {
		return nil
	}
	return json.NewDecoder(resp.Body).Decode(out)
}

func (c *client) create(ctx context.Context, req sessionRequest) (string, error) {
	var out struct {
		ID string `json:"id"`
	}
	if err := c.do(ctx, http.MethodPost, "/v1/realtime_sessions", c.secret, req, &out); err != nil {
		return "", err
	}
	if out.ID == "" {
		return "", errors.New("runway: no session id")
	}
	return out.ID, nil
}

// personality is what the character was set up with in Runway.
func (c *client) personality(ctx context.Context, id string) (string, error) {
	var out struct {
		Personality string `json:"personality"`
	}
	err := c.do(ctx, http.MethodGet, "/v1/avatars/"+id, c.secret, nil, &out)
	return out.Personality, err
}

// ready waits until the session can be joined and returns its key.
func (c *client) ready(ctx context.Context, id string) (string, error) {
	for {
		var s struct {
			Status     string `json:"status"`
			SessionKey string `json:"sessionKey"`
			Failure    string `json:"failure"`
		}
		if err := c.do(ctx, http.MethodGet, "/v1/realtime_sessions/"+id, c.secret, nil, &s); err != nil {
			return "", err
		}
		switch s.Status {
		case "READY":
			return s.SessionKey, nil
		case "FAILED", "CANCELLED", "COMPLETED":
			return "", fmt.Errorf("runway session %s: %s", strings.ToLower(s.Status), s.Failure)
		}
		select {
		case <-ctx.Done():
			return "", fmt.Errorf("runway session not ready: %w", ctx.Err())
		case <-time.After(c.poll):
		}
	}
}

// consume gives the credentials the browser joins the room with.
func (c *client) consume(ctx context.Context, id, key string) (roomCreds, error) {
	var out roomCreds
	err := c.do(ctx, http.MethodPost, "/v1/realtime_sessions/"+id+"/consume", key, nil, &out)
	return out, err
}

// backend gives the credentials this server joins the room with, to answer tools.
func (c *client) backend(ctx context.Context, id string) (roomCreds, error) {
	var out roomCreds
	err := c.do(ctx, http.MethodPost, "/v1/realtime_sessions/"+id+"/connect_backend", c.secret, nil, &out)
	return out, err
}

func (c *client) cancel(ctx context.Context, id string) error {
	return c.do(ctx, http.MethodDelete, "/v1/realtime_sessions/"+id, c.secret, nil, nil)
}
