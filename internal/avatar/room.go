package avatar

import (
	protoLogger "github.com/livekit/protocol/logger"
	lksdk "github.com/livekit/server-sdk-go/v2"
)

// The SDK and its WebRTC stack log every connection step in their own format;
// what matters about a call is logged by the Service.
func init() { lksdk.SetLogger(protoLogger.GetDiscardLogger()) }

// handler answers one tool call: the arguments as JSON in, the result out.
type handler func(payload string) (string, error)

// joiner joins the session's room as the backend and serves the tools there.
// gone is called when the room ends.
type joiner func(creds roomCreds, tools map[string]handler, gone func()) (leave func(), err error)

func joinLiveKit(creds roomCreds, tools map[string]handler, gone func()) (func(), error) {
	room, err := lksdk.ConnectToRoomWithToken(creds.URL, creds.Token, &lksdk.RoomCallback{
		OnDisconnected: gone,
	})
	if err != nil {
		return nil, err
	}
	for name, h := range tools {
		if err := room.RegisterRpcMethod(name, func(data lksdk.RpcInvocationData) (string, error) {
			return h(data.Payload)
		}); err != nil {
			room.Disconnect()
			return nil, err
		}
	}
	return room.Disconnect, nil
}
