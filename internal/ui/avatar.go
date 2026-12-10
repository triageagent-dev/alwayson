package ui

import (
	"context"
	"errors"
	"net/http"

	"github.com/triageagent-dev/alwayson/internal/avatar"
)

// Avatar runs the video calls with the character (*avatar.Service).
type Avatar interface {
	Start(ctx context.Context) (avatar.Call, error)
	Stop(id string)
}

// startAvatar opens a call. It costs money, so another site cannot ask for one.
func (o Options) startAvatar(w http.ResponseWriter, r *http.Request) {
	if o.Avatar == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": "the avatar is off (start with --avatar)"})
		return
	}
	if !sameOrigin(r) {
		writeJSON(w, http.StatusForbidden, map[string]any{"error": "wrong origin"})
		return
	}
	call, err := o.Avatar.Start(r.Context())
	switch {
	case errors.Is(err, avatar.ErrBusy):
		writeJSON(w, http.StatusConflict, map[string]any{"error": err.Error()})
	case err != nil:
		o.Log.Warn().Err(err).Msg("video call not started")
		writeJSON(w, http.StatusBadGateway, map[string]any{"error": "the video call could not be started; see the agent's log"})
	case r.Context().Err() != nil: // the page left while it was starting
		o.Avatar.Stop(call.SessionID)
	default:
		writeJSON(w, http.StatusOK, call)
	}
}

func (o Options) stopAvatar(w http.ResponseWriter, r *http.Request) {
	if o.Avatar == nil || !sameOrigin(r) {
		writeJSON(w, http.StatusForbidden, map[string]any{"error": "not allowed"})
		return
	}
	o.Avatar.Stop(r.PathValue("id"))
	w.WriteHeader(http.StatusNoContent)
}
