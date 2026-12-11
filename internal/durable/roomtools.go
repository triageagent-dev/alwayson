// The team's chat rooms as tools of chat, voice and the video call.
package durable

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/triageagent-dev/alwayson/internal/matrix"
)

const (
	toolReadRoom = "read_room"
	toolPostRoom = "post_to_room"
)

type readRoomArgs struct {
	Room  string `json:"room,omitempty" jsonschema:"team (default: the operator and the agent, the web chat), reflection, reasoning, rca or rsi (what spots reported)"`
	Limit int    `json:"limit,omitempty" jsonschema:"latest messages, default 15, max 40"`
}

type postRoomArgs struct {
	Text string `json:"text" jsonschema:"the message"`
}

// rooms are the rooms that can be read, by the name asked for.
var rooms = map[string]string{
	"": teamRoom, "team": teamRoom, "alwayson": teamRoom,
	"reflection": reflectionRoom, "reasoning": reasoningRoom, "rca": rcaRoom, "rsi": rsiRoom,
}

// ReadRoom returns the latest messages of a room.
func (l *Leader) ReadRoom(ctx context.Context, name string, limit int) (map[string]any, error) {
	alias, ok := rooms[strings.TrimPrefix(strings.ToLower(strings.TrimSpace(name)), busRoomPrefix)]
	if !ok {
		return nil, fmt.Errorf("no room %q: team, reflection, reasoning, rca or rsi", name)
	}
	if limit <= 0 {
		limit = 15
	}
	limit = min(limit, 40)
	m, _, err := l.teamRoom(ctx)
	if err != nil {
		return nil, err
	}
	room, err := m.EnsureRoom(ctx, leaderUser, alias, alias, alias, l.o.MatrixOperator)
	if err != nil {
		return nil, err
	}
	msgs, err := m.History(ctx, leaderUser, room, limit)
	if err != nil {
		return nil, err
	}
	out := make([]map[string]any, 0, len(msgs))
	for _, msg := range msgs {
		out = append(out, map[string]any{"from": matrix.Localpart(msg.Sender), "text": truncate(msg.Body, 600)})
	}
	return map[string]any{"room": alias, "messages": out}, nil
}

// PostRoom writes in the team room, where the operator reads it.
func (l *Leader) PostRoom(ctx context.Context, text string) error {
	if text = strings.TrimSpace(text); text == "" {
		return errors.New("text is required")
	}
	m, room, err := l.teamRoom(ctx)
	if err != nil {
		return err
	}
	return m.Send(ctx, room, leaderUser, "tool-"+shortHash(text+time.Now().String()), truncate(text, 4000))
}
