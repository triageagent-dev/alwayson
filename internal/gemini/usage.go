package gemini

import (
	"strings"
	"time"

	"github.com/triageagent-dev/alwayson/internal/usage"
)

func usageModel(name string) string {
	return strings.TrimPrefix(strings.TrimSpace(name), "models/")
}

func (c *Client) checkUsage(model, component string) error {
	if c == nil || c.Tracker == nil {
		return nil
	}
	return c.Tracker.Allow(usageModel(model), component)
}

func (c *Client) checkVoice(model string, already time.Duration) error {
	if c == nil || c.Tracker == nil {
		return nil
	}
	if err := c.Tracker.Allow(usageModel(model), usage.ComponentVoice); err != nil {
		return err
	}
	return c.Tracker.AllowVoice(usageModel(model), already)
}

func (c *Client) recordUsage(model, component string, u Usage, latency time.Duration, callErr error) {
	if c == nil || c.Tracker == nil {
		return
	}
	c.Tracker.Record(usage.Event{
		Model:     usageModel(model),
		Component: component,
		Input:     int64(u.PromptTokens),
		Output:    int64(u.CandidateTokens),
		Thinking:  int64(u.ThoughtsTokens),
		Tokens:    int64(u.TotalTokens),
		Latency:   latency,
		Err:       callErr != nil,
		Traced:    component != usage.ComponentVoice,
	})
}

func (c *Client) recordVoice(model string, d time.Duration) {
	if c == nil || c.Tracker == nil || d <= 0 {
		return
	}
	c.Tracker.RecordVoice(usageModel(model), usage.ComponentVoice, d)
}
