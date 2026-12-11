// A video call with the agent's character. The server opens a Runway session
// and answers its tools; the browser joins Runway's room with the token it is
// given, sends the microphone and shows the character. The Runway secret never
// leaves the server.
// The character says goodbye and then asks to hang up. The model has finished
// writing the farewell long before the speaker has finished playing it, so
// hanging up on the request cuts it off: wait until the speaking stops, with
// farewellStartMs for it to begin and maxWaitMs at most.
// (The same as in github.com/den-vasyliev/avatar, ui/components/avatar-view.tsx.)
export const farewellStartMs = 6000;
export const quietMs = 1500;
export const maxWaitMs = 20000;

export function afterFarewell(participant, speakingChanged, done) {
  let quiet;
  let spoke = false; // until it has, silence means the farewell is still coming
  let finished = false;
  const finish = () => {
    if (finished) return;
    cancel();
    done();
  };
  const changed = () => {
    clearTimeout(quiet);
    if (participant?.isSpeaking) {
      spoke = true;
      return;
    }
    quiet = setTimeout(finish, spoke ? quietMs : farewellStartMs);
  };
  const cap = setTimeout(finish, maxWaitMs);
  const cancel = () => {
    finished = true;
    clearTimeout(quiet);
    clearTimeout(cap);
    participant?.off(speakingChanged, changed);
  };
  participant?.on(speakingChanged, changed);
  changed();
  return cancel;
}

export class AvatarCall {
  constructor(handlers) {
    this.h = handlers;
  }

  async start(stage) {
    this.stage = stage;
    // Ask for the microphone first: a refusal then costs nothing.
    const mic = await navigator.mediaDevices.getUserMedia({ audio: true });
    mic.getTracks().forEach((t) => t.stop());
    const lk = await import('./vendor/livekit-client.js');
    if (this.stopped) return;

    const res = await fetch('/api/avatar', { method: 'POST' });
    const call = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(call.error || `HTTP ${res.status}`);
    this.id = call.session_id;
    if (this.stopped) { this.release(); return; }

    const room = new lk.Room({ adaptiveStream: false, dynacast: false });
    this.room = room;
    let character; // the participant who is seen
    room.on(lk.RoomEvent.TrackSubscribed, (track, publication, participant) => {
      if (track.kind !== lk.Track.Kind.Video && track.kind !== lk.Track.Kind.Audio) return;
      const node = track.attach();
      this.stage.append(node);
      if (track.kind === lk.Track.Kind.Video) {
        character = participant;
        this.h.onLive?.();
      }
    });
    room.on(lk.RoomEvent.TrackUnsubscribed, (track) => track.detach().forEach((n) => n.remove()));
    room.on(lk.RoomEvent.DataReceived, (payload) => {
      let m;
      try { m = JSON.parse(new TextDecoder().decode(payload)); } catch { return; }
      if (m?.type === 'client_event' && m.tool === 'end_call' && !this.farewell) {
        this.farewell = afterFarewell(character, lk.ParticipantEvent.IsSpeakingChanged, () => this.stop());
      }
    });
    room.on(lk.RoomEvent.TranscriptionReceived, (segments, participant) => {
      const role = participant?.identity === room.localParticipant.identity ? 'user' : 'model';
      for (const s of segments) if (s.final && s.text) this.h.onTranscript?.(role, s.text);
    });
    room.on(lk.RoomEvent.Disconnected, () => this.stop());
    await room.connect(call.url, call.token);
    if (this.stopped) { room.disconnect(); return; }
    // A browser may hold the sound back until a click.
    await room.startAudio().catch(() => {});
    this.stage.onclick = () => room.startAudio();
    await room.localParticipant.setMicrophoneEnabled(true);
  }

  // release tells the server the call is over, even while the page closes.
  release() {
    if (this.id) fetch(`/api/avatar/${encodeURIComponent(this.id)}`, { method: 'DELETE', keepalive: true }).catch(() => {});
    this.id = null;
  }

  async stop() {
    if (this.stopped) return;
    this.stopped = true;
    this.farewell?.();
    this.release();
    if (this.room) {
      try {
        await this.room.localParticipant.publishData(new TextEncoder().encode(JSON.stringify({ type: 'END_CALL' })), { reliable: true });
      } catch { /* already gone */ }
      this.room.disconnect();
    }
    this.stage.replaceChildren();
    this.h.onClose?.();
  }
}
