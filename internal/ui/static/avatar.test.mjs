import { test, mock } from 'node:test';
import assert from 'node:assert/strict';
import { afterFarewell, farewellStartMs, quietMs, maxWaitMs } from './avatar.js';

function speaker() {
  let handler;
  return {
    isSpeaking: false,
    on: (_, h) => { handler = h; },
    off: () => { handler = undefined; },
    say(on) { this.isSpeaking = on; handler?.(); },
  };
}

test('hangs up after the goodbye has been heard, not while it plays', () => {
  mock.timers.enable({ apis: ['setTimeout'] });
  const p = speaker();
  let ended = 0;
  afterFarewell(p, 'speaking', () => ended++);
  mock.timers.tick(farewellStartMs - 100); // still to be said
  p.say(true);
  mock.timers.tick(8000); // a long goodbye
  assert.equal(ended, 0);
  p.say(false);
  mock.timers.tick(quietMs - 100);
  p.say(true); // a pause, not the end
  p.say(false);
  mock.timers.tick(quietMs);
  assert.equal(ended, 1);
  mock.timers.tick(maxWaitMs);
  assert.equal(ended, 1);
  mock.timers.reset();
});

test('hangs up if nothing is said, and never waits past the limit', () => {
  mock.timers.enable({ apis: ['setTimeout'] });
  let ended = 0;
  afterFarewell(speaker(), 'speaking', () => ended++);
  mock.timers.tick(farewellStartMs);
  assert.equal(ended, 1);
  const p = speaker();
  p.isSpeaking = true;
  afterFarewell(p, 'speaking', () => ended++);
  mock.timers.tick(maxWaitMs);
  assert.equal(ended, 2);
  mock.timers.reset();
});
