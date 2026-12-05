import { test } from "node:test";
import assert from "node:assert/strict";
import {
  CENTER,
  applyDeadZone,
  describeCommand,
  isCentered,
  keysToSticks,
  mergeStick,
  rotateToBody,
  sticksToCommand,
} from "../src/lib/rcSticks.ts";

const close = (a: number, b: number, eps = 1e-9) =>
  assert.ok(Math.abs(a - b) <= eps, `${a} not close to ${b}`);

test("dead zone", () => {
  assert.equal(applyDeadZone(0.15), 0);
  assert.equal(applyDeadZone(-0.1), 0);
  assert.equal(applyDeadZone(1), 1);
  assert.equal(applyDeadZone(-1), -1);
  close(applyDeadZone(0.575), 0.5);
  assert.equal(applyDeadZone(2), 1);
});

test("centred sticks send nothing", () => {
  assert.equal(sticksToCommand(CENTER, CENTER, "medium", null, true), null);
  const s = { x: 0.1, y: -0.1 };
  assert.equal(sticksToCommand(s, s, "medium", null, true), null);
  assert.ok(isCentered(s));
  assert.ok(!isCentered({ x: 0, y: 0.5 }));
});

test("full forward at medium", () => {
  assert.deepEqual(sticksToCommand(CENTER, { x: 0, y: 1 }, "medium", null, true), {
    action: "move",
    params: { forward_m: 0.8 },
  });
});

test("speed scales with deflection", () => {
  const cmd = sticksToCommand(CENTER, { x: 0, y: 0.575 }, "full", null, true);
  assert.ok(cmd && cmd.action === "move");
  close((cmd.params as { forward_m: number }).forward_m, 0.6);
});

test("throttle", () => {
  assert.deepEqual(sticksToCommand({ x: 0, y: -1 }, CENTER, "slow", null, true), {
    action: "move",
    params: { up_m: -0.2 },
  });
});

test("combined move", () => {
  assert.deepEqual(
    sticksToCommand({ x: 0, y: 1 }, { x: 1, y: 1 }, "full", null, true),
    { action: "move", params: { forward_m: 1.2, right_m: 1.2, up_m: 0.5 } },
  );
});

test("yaw wins when largest", () => {
  assert.deepEqual(
    sticksToCommand({ x: 1, y: 0 }, { x: 0, y: 0.5 }, "medium", null, true),
    { action: "turn", params: { by_deg: 10 } },
  );
  assert.deepEqual(sticksToCommand({ x: -1, y: 0 }, CENTER, "slow", null, true), {
    action: "turn",
    params: { by_deg: -5 },
  });
});

test("yaw loses to a larger axis", () => {
  const cmd = sticksToCommand({ x: 0.5, y: 0 }, { x: 0, y: 1 }, "medium", null, true);
  assert.ok(cmd && cmd.action === "move");
  assert.equal((cmd.params as { forward_m: number }).forward_m, 0.8);
});

test("camera-aligned rotation", () => {
  let r = rotateToBody(1, 0, 90, 0);
  close(r.forward_m, 0);
  close(r.right_m, 1);
  r = rotateToBody(1, 0, 10, 10);
  close(r.forward_m, 1);
  close(r.right_m, 0);
  r = rotateToBody(0, 1, 180, 0);
  close(r.forward_m, 0);
  close(r.right_m, -1);
});

test("frame applied to right stick", () => {
  const cmd = sticksToCommand(
    CENTER,
    { x: 0, y: 1 },
    "full",
    { cameraHeadingDeg: 90, droneHeadingDeg: 0 },
    true,
  );
  assert.ok(cmd && cmd.action === "move");
  const p = cmd.params;
  close(p.right_m ?? NaN, 1.2);
  assert.equal(p.forward_m, undefined);
});

test("right stick disabled contributes nothing", () => {
  assert.equal(sticksToCommand(CENTER, { x: 0, y: 1 }, "medium", null, false), null);
  assert.deepEqual(
    sticksToCommand({ x: 0, y: 1 }, { x: 0, y: 1 }, "medium", null, false),
    { action: "move", params: { up_m: 0.35 } },
  );
});

test("describe", () => {
  assert.equal(describeCommand(null), "Idle");
  assert.equal(describeCommand({ action: "turn", params: { by_deg: 10 } }), "TURN +10°");
  assert.equal(describeCommand({ action: "turn", params: { by_deg: -5 } }), "TURN -5°");
  assert.equal(
    describeCommand({ action: "move", params: { forward_m: 0.8, right_m: -0.4 } }),
    "MOVE fwd 0.80 right -0.40 up 0.00",
  );
});

test("keys", () => {
  assert.deepEqual(keysToSticks(new Set(["KeyW", "ArrowLeft"])), {
    left: { x: 0, y: 1 },
    right: { x: -1, y: 0 },
  });
  assert.deepEqual(keysToSticks(new Set(["KeyA", "KeyD"])).left, { x: 0, y: 0 });
});

test("merge", () => {
  assert.deepEqual(mergeStick({ x: 0.8, y: 0 }, { x: 1, y: 0 }), { x: 1, y: 0 });
});
