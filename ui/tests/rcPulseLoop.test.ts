import { test } from "node:test";
import assert from "node:assert/strict";
import { createPulseLoop } from "../src/lib/rcPulseLoop.ts";
import type { EmergencyAction, LoopState } from "../src/lib/rcPulseLoop.ts";

const flush = async () => {
  await Promise.resolve();
  await Promise.resolve();
};

function setup(initial: string | null = "a") {
  let t = 0;
  let nextId = 1;
  let timers: { id: number; at: number; fn: () => void }[] = [];
  let command: string | null = initial;
  const sent: (string | null)[] = [];
  const pending: ((ok: boolean) => void)[] = [];
  const reasserts: EmergencyAction[] = [];
  const states: LoopState[] = [];
  const loop = createPulseLoop<string>({
    getCommand: () => command,
    send: (cmd) => {
      sent.push(cmd);
      return new Promise<boolean>((resolve) => pending.push(resolve));
    },
    reassertEmergency: (a) => reasserts.push(a),
    intervalMs: 300,
    now: () => t,
    setTimer: (fn, ms) => {
      const id = nextId++;
      timers.push({ id, at: t + ms, fn });
      return id;
    },
    clearTimer: (h) => {
      timers = timers.filter((x) => x.id !== h);
    },
    onState: (s) => states.push(s),
  });
  const advance = async (ms: number) => {
    const target = t + ms;
    for (;;) {
      const due = timers.filter((x) => x.at <= target).sort((a, b) => a.at - b.at)[0];
      if (!due) break;
      timers = timers.filter((x) => x !== due);
      t = Math.max(t, due.at);
      due.fn();
      await flush();
    }
    t = target;
  };
  const resolve = async (ok = true) => {
    pending.shift()!(ok);
    await flush();
  };
  return {
    loop, sent, reasserts, states, advance, resolve,
    setCommand: (c: string | null) => { command = c; },
    clock: () => t,
  };
}

test("sends immediately when a stick leaves centre", () => {
  const h = setup();
  h.loop.update(false);
  assert.equal(h.sent.length, 1);
  assert.equal(h.loop.state(), "active");
});

test("never more than one request in flight", async () => {
  const h = setup();
  h.loop.update(false);
  await h.advance(2000);
  assert.equal(h.sent.length, 1);
});

test("waits the interval after a fast reply", async () => {
  const h = setup();
  h.loop.update(false);
  await h.advance(50);
  await h.resolve();
  await h.advance(249);
  assert.equal(h.sent.length, 1);
  await h.advance(1);
  assert.equal(h.clock(), 300);
  assert.equal(h.sent.length, 2);
});

test("uses the command at send time", async () => {
  const h = setup("a");
  h.loop.update(false);
  await h.resolve();
  h.setCommand("b");
  await h.advance(300);
  assert.deepEqual(h.sent, ["a", "b"]);
});

test("release stops pulses", async () => {
  const h = setup();
  h.loop.update(false);
  await h.resolve();
  h.loop.update(true);
  await h.advance(1000);
  assert.equal(h.sent.length, 1);
  assert.equal(h.loop.state(), "idle");
});

test("null command sends nothing", async () => {
  const h = setup(null);
  h.loop.update(false);
  await h.advance(900);
  assert.equal(h.sent.length, 0);
  assert.equal(h.loop.state(), "active");
});

test("failed send disarms until sticks recentre", async () => {
  const h = setup();
  h.loop.update(false);
  await h.resolve(false);
  assert.equal(h.loop.state(), "disarmed");
  h.loop.update(false);
  await h.advance(1000);
  assert.equal(h.sent.length, 1);
  h.loop.update(true);
  assert.equal(h.loop.state(), "idle");
  h.loop.update(false);
  assert.equal(h.sent.length, 2);
});

test("a rejected send is treated as a failure", async () => {
  let rejectIt: (e: Error) => void = () => {};
  const loop = createPulseLoop<string>({
    getCommand: () => "a",
    send: () => new Promise<boolean>((_, rej) => { rejectIt = rej; }),
    reassertEmergency: () => {},
    intervalMs: 300,
    now: () => 0,
    setTimer: () => 1,
    clearTimer: () => {},
  });
  loop.update(false);
  rejectIt(new Error("boom"));
  await flush();
  assert.equal(loop.state(), "disarmed");
});

test("emergency stops pulses", async () => {
  const h = setup();
  h.loop.update(false);
  await h.resolve();
  h.loop.emergency("hold");
  assert.equal(h.loop.state(), "disarmed");
  await h.advance(1000);
  assert.equal(h.sent.length, 1);
  assert.equal(h.reasserts.length, 0);
});

test("emergency while in flight re-sends the emergency after the pulse settles", async () => {
  const h = setup();
  h.loop.update(false);
  h.loop.emergency("land");
  assert.equal(h.reasserts.length, 0);
  await h.resolve();
  assert.deepEqual(h.reasserts, ["land"]);
  await h.advance(1000);
  assert.equal(h.sent.length, 1);
});

test("latest emergency wins", async () => {
  const h = setup();
  h.loop.update(false);
  h.loop.emergency("hold");
  h.loop.emergency("rth");
  await h.resolve();
  assert.deepEqual(h.reasserts, ["rth"]);
});

test("stop halts without disarming", async () => {
  const h = setup();
  h.loop.update(false);
  await h.resolve();
  h.loop.stop();
  assert.equal(h.loop.state(), "idle");
  await h.advance(1000);
  assert.equal(h.sent.length, 1);
  h.loop.update(false);
  assert.equal(h.sent.length, 2);
});

test("stop while in flight schedules nothing after the send settles", async () => {
  const h = setup();
  h.loop.update(false);
  h.loop.stop();
  await h.resolve();
  await h.advance(1000);
  assert.equal(h.sent.length, 1);
  assert.equal(h.loop.state(), "idle");
});

test("stop while in flight keeps a pending emergency re-assert", async () => {
  const h = setup();
  h.loop.update(false);
  h.loop.emergency("hold");
  h.loop.stop();
  await h.resolve();
  assert.deepEqual(h.reasserts, ["hold"]);
});

test("onState reports transitions", async () => {
  const h = setup();
  h.loop.update(false);
  await h.resolve();
  h.loop.update(true);
  assert.deepEqual(h.states, ["active", "idle"]);
});

test("emergency while idle does not disarm", () => {
  const h = setup();
  h.loop.emergency("hold");
  assert.equal(h.loop.state(), "idle");
  h.loop.update(false);
  assert.equal(h.sent.length, 1);
});

test("emergency while released with pulse in flight re-asserts and stays idle", async () => {
  const h = setup();
  h.loop.update(false);
  h.loop.update(true);
  h.loop.emergency("land");
  await h.resolve();
  assert.deepEqual(h.reasserts, ["land"]);
  assert.equal(h.loop.state(), "idle");
});

test("reassert survives a throwing onState", async () => {
  const reasserts: EmergencyAction[] = [];
  let resolveSend: (ok: boolean) => void = () => {};
  const loop = createPulseLoop<string>({
    getCommand: () => "a",
    send: () => new Promise<boolean>((r) => { resolveSend = r; }),
    reassertEmergency: (a) => reasserts.push(a),
    intervalMs: 300,
    now: () => 0,
    setTimer: () => 1,
    clearTimer: () => {},
    onState: (s) => { if (s === "disarmed") throw new Error("ui"); },
  });
  loop.update(false);
  try { loop.emergency("hold"); } catch { /* ignored: UI callback threw */ }
  resolveSend(false);
  await flush();
  assert.deepEqual(reasserts, ["hold"]);
});
