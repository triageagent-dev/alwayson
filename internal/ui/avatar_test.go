package ui

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/rs/zerolog"
	"github.com/stretchr/testify/assert"

	"github.com/triageagent-dev/alwayson/internal/avatar"
)

type fakeAvatar struct {
	err     error
	stopped string
}

func (f *fakeAvatar) Start(context.Context) (avatar.Call, error) {
	return avatar.Call{SessionID: "s1", URL: "wss://room", Token: "t"}, f.err
}
func (f *fakeAvatar) Stop(id string) { f.stopped = id }

func TestAvatarRoutes(t *testing.T) {
	f := &fakeAvatar{}
	h := Handler(Options{Avatar: f, Log: zerolog.Nop()})
	do := func(method, path, origin string) *httptest.ResponseRecorder {
		r := httptest.NewRequest(method, "http://alwayson.test"+path, nil)
		if origin != "" {
			r.Header.Set("Origin", origin)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		return w
	}

	w := do(http.MethodPost, "/api/avatar", "http://alwayson.test")
	assert.Equal(t, http.StatusOK, w.Code)
	assert.Contains(t, w.Body.String(), `"session_id":"s1"`)
	assert.Equal(t, http.StatusForbidden, do(http.MethodPost, "/api/avatar", "http://evil.test").Code)

	assert.Equal(t, http.StatusNoContent, do(http.MethodDelete, "/api/avatar/s1", "").Code)
	assert.Equal(t, "s1", f.stopped)

	f.err = avatar.ErrBusy
	assert.Equal(t, http.StatusConflict, do(http.MethodPost, "/api/avatar", "").Code)

	assert.Contains(t, do(http.MethodGet, "/api/config", "").Body.String(), `"avatar":true`)
	assert.Contains(t, do(http.MethodGet, "/", "").Header().Get("Content-Security-Policy"), "https:")
	w = do(http.MethodGet, "/vendor/livekit-client.js", "")
	assert.Equal(t, http.StatusOK, w.Code)
	assert.True(t, strings.HasPrefix(w.Header().Get("Content-Type"), "text/javascript"))

	off := Handler(Options{Log: zerolog.Nop()})
	w = httptest.NewRecorder()
	off.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/", nil))
	assert.NotContains(t, w.Header().Get("Content-Security-Policy"), "https:")
}
