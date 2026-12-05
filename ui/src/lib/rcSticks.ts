// Stick logic for the RC-style controller. Pure functions, erasable TypeScript only
// (Node runs the tests on this file directly).

export type StickPos = { x: number; y: number };
export const CENTER: StickPos = { x: 0, y: 0 };

export type SpeedSetting = "slow" | "medium" | "full";
export const SPEEDS: Record<
  SpeedSetting,
  { horizontalMps: number; verticalMps: number; yawDegPerPulse: number }
> = {
  slow: { horizontalMps: 0.4, verticalMps: 0.2, yawDegPerPulse: 5 },
  medium: { horizontalMps: 0.8, verticalMps: 0.35, yawDegPerPulse: 10 },
  full: { horizontalMps: 1.2, verticalMps: 0.5, yawDegPerPulse: 15 },
};

export const DEAD_ZONE = 0.15;
export const PULSE_MS = 300;

/** Steps below this many metres are left out of a command. */
const MIN_STEP_M = 0.01;

export function applyDeadZone(v: number): number {
  const c = Math.max(-1, Math.min(1, v));
  const a = Math.abs(c);
  if (a <= DEAD_ZONE) return 0;
  return Math.sign(c) * (a - DEAD_ZONE) / (1 - DEAD_ZONE);
}

export function rotateToBody(
  forward: number,
  right: number,
  cameraHeadingDeg: number,
  droneHeadingDeg: number,
): { forward_m: number; right_m: number } {
  const rel = ((cameraHeadingDeg - droneHeadingDeg) * Math.PI) / 180;
  return {
    forward_m: forward * Math.cos(rel) - right * Math.sin(rel),
    right_m: forward * Math.sin(rel) + right * Math.cos(rel),
  };
}

/** null = body frame. */
export type Frame = { cameraHeadingDeg: number; droneHeadingDeg: number } | null;

export type RcCommand =
  | { action: "move"; params: { forward_m?: number; right_m?: number; up_m?: number } }
  | { action: "turn"; params: { by_deg: number } };

export function sticksToCommand(
  left: StickPos,
  right: StickPos,
  speed: SpeedSetting,
  frame: Frame,
  rightEnabled: boolean,
): RcCommand | null {
  const s = SPEEDS[speed];
  const yaw = applyDeadZone(left.x);
  const throttle = applyDeadZone(left.y);
  const fwd = rightEnabled ? applyDeadZone(right.y) : 0;
  const side = rightEnabled ? applyDeadZone(right.x) : 0;

  const yawAbs = Math.abs(yaw);
  if (yawAbs > 0 && yawAbs >= Math.max(Math.abs(throttle), Math.abs(fwd), Math.abs(side))) {
    return { action: "turn", params: { by_deg: yaw * s.yawDegPerPulse } };
  }

  let forward = fwd * s.horizontalMps;
  let rightM = side * s.horizontalMps;
  if (frame) {
    ({ forward_m: forward, right_m: rightM } = rotateToBody(
      forward,
      rightM,
      frame.cameraHeadingDeg,
      frame.droneHeadingDeg,
    ));
  }
  const up = throttle * s.verticalMps;

  const params: { forward_m?: number; right_m?: number; up_m?: number } = {};
  if (Math.abs(forward) >= MIN_STEP_M) params.forward_m = forward;
  if (Math.abs(rightM) >= MIN_STEP_M) params.right_m = rightM;
  if (Math.abs(up) >= MIN_STEP_M) params.up_m = up;
  if (Object.keys(params).length === 0) return null;
  return { action: "move", params };
}

export function describeCommand(cmd: RcCommand | null): string {
  if (!cmd) return "Idle";
  if (cmd.action === "turn") {
    const d = Math.round(cmd.params.by_deg);
    return `TURN ${d >= 0 ? "+" : ""}${d}°`;
  }
  const p = cmd.params;
  const f = (v: number | undefined) => (v ?? 0).toFixed(2);
  return `MOVE fwd ${f(p.forward_m)} right ${f(p.right_m)} up ${f(p.up_m)}`;
}

export function isCentered(p: StickPos): boolean {
  return applyDeadZone(p.x) === 0 && applyDeadZone(p.y) === 0;
}

export function keysToSticks(pressed: ReadonlySet<string>): { left: StickPos; right: StickPos } {
  const axis = (pos: string, neg: string) => (pressed.has(pos) ? 1 : 0) - (pressed.has(neg) ? 1 : 0);
  return {
    left: { x: axis("KeyD", "KeyA"), y: axis("KeyW", "KeyS") },
    right: { x: axis("ArrowRight", "ArrowLeft"), y: axis("ArrowUp", "ArrowDown") },
  };
}

export function mergeStick(pointer: StickPos, keys: StickPos): StickPos {
  const c = (v: number) => Math.max(-1, Math.min(1, v));
  return { x: c(pointer.x + keys.x), y: c(pointer.y + keys.y) };
}
