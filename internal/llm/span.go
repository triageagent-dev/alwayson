package llm

import (
	"encoding/json"
	"strings"

	"google.golang.org/genai"

	"github.com/triageagent-dev/alwayson/internal/agentspan"
)

// spanMessages is the conversation as a span carries it.
func spanMessages(turns []Turn) []agentspan.Message {
	out := make([]agentspan.Message, 0, len(turns))
	for _, t := range turns {
		text := t.Text
		for _, c := range t.Calls {
			text = strings.TrimSpace(text + "\ncalled " + c.Name)
		}
		role := t.Role
		switch t.Role {
		case "model":
			role = "assistant"
		case "tool":
			var b strings.Builder
			for _, r := range t.Results {
				j, _ := json.Marshal(r.Response)
				b.WriteString(r.Name + ": " + string(j) + "\n")
			}
			text = b.String()
		}
		out = append(out, agentspan.Message{Role: role, Text: text})
	}
	return out
}

// spanAnswer is what the model said: its text, else the tools it asked for.
func spanAnswer(resp *genai.GenerateContentResponse) string {
	if resp == nil || len(resp.Candidates) == 0 || resp.Candidates[0] == nil || resp.Candidates[0].Content == nil {
		return ""
	}
	var text, calls []string
	for _, p := range resp.Candidates[0].Content.Parts {
		switch {
		case p == nil:
		case p.FunctionCall != nil:
			calls = append(calls, p.FunctionCall.Name)
		case p.Text != "" && !p.Thought:
			text = append(text, p.Text)
		}
	}
	if len(text) > 0 {
		return strings.Join(text, "")
	}
	if len(calls) > 0 {
		return "calls " + strings.Join(calls, ", ")
	}
	return ""
}

func spanUsage(resp *genai.GenerateContentResponse) agentspan.Usage {
	if resp == nil || resp.UsageMetadata == nil {
		return agentspan.Usage{}
	}
	u := resp.UsageMetadata
	return agentspan.Usage{
		Input:     int64(u.PromptTokenCount),
		Output:    int64(u.CandidatesTokenCount + u.ThoughtsTokenCount),
		CacheRead: int64(u.CachedContentTokenCount),
	}
}
