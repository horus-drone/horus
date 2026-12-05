# RC Controller for the Manual Tab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Manual tab's 3×3 button grid with a two-stick RC controller (desktop and a
new phone Fly tab), move the gimbal pad into it, and keep every emergency action as strong as today.

**Architecture:** Pure TypeScript logic (`rcSticks.ts`: stick positions → one `move` or `turn`;
`rcPulseLoop.ts`: at most one request in flight, disarm on emergency or error), tested with Node's
built-in test runner. Thin React components on top (`VirtualStick`, `GimbalPad`, `RcController`),
used by `ManualFlightPanel` and `PhoneView`. No backend change: commands go through the existing
`POST /api/studio/manual-move` via `App.tsx` `manualMove`.

**Tech Stack:** React 19, TypeScript 5.7, Tailwind 4, Vite 6 (`ui/`); Node 26 `node --test`
(native type stripping) for the pure logic.

**Spec:** `docs/superpowers/specs/2026-12-05-rc-controller-design.md`

## Global Constraints

- No new npm dependencies. Tests use `node --test` only (built into Node, not a dependency).
- Files under `ui/src/lib/` that tests load (`rcSticks.ts`, `rcPulseLoop.ts`) must use erasable
  TypeScript only (no `enum`, no `namespace`, no parameter properties) and may import siblings with
  `import type` only, because Node strips types and does not resolve extension-less imports.
- Tests live in `ui/tests/` (outside `tsconfig` `include: ["src"]`, so `tsc` never sees `node:test`)
  and import with the `.ts` extension, e.g. `import { ... } from "../src/lib/rcSticks.ts"`.
- Dead zone `0.15` per axis. Pulse interval `300` ms. Step ≈ deflection × top speed × `1` s.
- Speeds (exact): slow `{ horizontalMps: 0.4, verticalMps: 0.2, yawDegPerPulse: 5 }`, medium
  (default) `{ 0.8, 0.35, 10 }`, full `{ 1.2, 0.5, 15 }`.
- Yaw wins when `|left.x|` ≥ every other axis's deflection (after dead zone); otherwise one `move`.
- Axes whose step is below `0.01` m are omitted; an all-zero command is `null` (nothing sent).
- Gimbal limits: pitch −90…45°, pan −160…160°; nudges pitch ±15°, pan ±25°; presets Look Down
  `(-90, 0)` and Center `(-15, 0)`.
- Take Off sends `take_off { altitude_m: 2.0, ttl_s: 90 }`. Hold/Land use `sendEmergency("hold"|"land")`.
- Keys (desktop, Manual tab shown, focus not in an input/textarea/select/contenteditable):
  `KeyW`/`KeyS` throttle, `KeyA`/`KeyD` yaw, `ArrowUp`/`ArrowDown` forward/back,
  `ArrowLeft`/`ArrowRight` strafe, `Space` Hold, `KeyT` Take Off.
- Work on branch `feat/issue-8-rc-controller`. Never touch `docs/course/`, `docs/paf/`, `models/`,
  `data/`, `runs/`.
- Use the diagram's names in docs: Control app, Drone board, Flight moves.

## Review Focus

1. **Emergency during a held stick.** Hold/Land/Home (top bar, phone bar, controller, Space) while a
   stick is held: no further pulse, and if a pulse was in flight, the same emergency is sent again
   once it settles (that pulse's `operator_release` would otherwise clear the lock). Test: Task 2
   `emergency while in flight re-sends the emergency after the pulse settles`.
2. **Slow link.** A 2 s round trip must not build a backlog: one request in flight, the next uses
   stick positions at send time. Test: Task 2 `never more than one request in flight`, `uses the
   command at send time`.
3. **Failed command.** A 503 must give one error toast per gesture, not one per 300 ms. Test: Task 2
   `failed send disarms until sticks recentre`.
4. **Lost pointer / hidden tab / window blur / session stop.** Sticks recentre and the loop stops.
   Test: Task 2 `stop halts without disarming`; the component wiring is checked in Task 5 Step 6.
5. **Camera-aligned without a heading.** Right stick input gives no horizontal motion (and no
   silent body-frame fallback). Test: Task 1 `right stick disabled contributes nothing`.

---

### Task 1: Stick logic (`rcSticks.ts`)

**Files:**
- Create: `ui/src/lib/rcSticks.ts`
- Create: `ui/tests/rcSticks.test.ts`
- Modify: `ui/package.json` (add script `"test": "node --test tests/"`)
- Modify: `ui/src/lib/cameraAlignedMove.ts` (delegate to `rotateToBody`, keep its export; it is still
  imported by `ManualFlightPanel.tsx` until Task 5 removes that import)

**Interfaces:**
- Produces:
  - `export type StickPos = { x: number; y: number }` (−1…1, right/up positive)
  - `export const CENTER: StickPos`
  - `export type SpeedSetting = "slow" | "medium" | "full"`
  - `export const SPEEDS: Record<SpeedSetting, { horizontalMps: number; verticalMps: number; yawDegPerPulse: number }>`
  - `export const DEAD_ZONE = 0.15`, `export const PULSE_MS = 300`
  - `export function applyDeadZone(v: number): number` → 0 when `|v| <= 0.15`, else
    `sign(v) * (|v| - 0.15) / 0.85`, input clamped to ±1.
  - `export function rotateToBody(forward: number, right: number, cameraHeadingDeg: number, droneHeadingDeg: number): { forward_m: number; right_m: number }`
    with `rel = camera − drone`: `forward_m = f·cos(rel) − r·sin(rel)`, `right_m = f·sin(rel) + r·cos(rel)`.
  - `export type Frame = { cameraHeadingDeg: number; droneHeadingDeg: number } | null` (null = body frame)
  - `export type RcCommand = { action: "move"; params: { forward_m?: number; right_m?: number; up_m?: number } } | { action: "turn"; params: { by_deg: number } }`
  - `export function sticksToCommand(left: StickPos, right: StickPos, speed: SpeedSetting, frame: Frame, rightEnabled: boolean): RcCommand | null`
  - `export function describeCommand(cmd: RcCommand | null): string` → `"Idle"`,
    `"TURN +10°"` / `"TURN -5°"`, `"MOVE fwd 0.80 right -0.40 up 0.00"` (2 decimals, all three
    fields shown, missing = 0).
  - `export function isCentered(p: StickPos): boolean` (both axes inside the dead zone)
  - `export function keysToSticks(pressed: ReadonlySet<string>): { left: StickPos; right: StickPos }`
    (`KeyW` → left.y +1, `KeyS` −1, `KeyD` left.x +1, `KeyA` −1, arrows on right; opposite keys cancel)
  - `export function mergeStick(pointer: StickPos, keys: StickPos): StickPos` (sum, each axis clamped ±1)

- [ ] **Step 1: Write the failing tests** in `ui/tests/rcSticks.test.ts` (`node:test` + `node:assert/strict`, compare floats with a `close(a, b, 1e-9)` helper):
  - `dead zone`: `applyDeadZone(0.15) === 0`, `applyDeadZone(-0.1) === 0`, `applyDeadZone(1) === 1`, `applyDeadZone(-1) === -1`, `close(applyDeadZone(0.575), 0.5)`, `applyDeadZone(2) === 1`.
  - `centred sticks send nothing`: `sticksToCommand(CENTER, CENTER, "medium", null, true) === null`; and `{x: 0.1, y: -0.1}` on both is also `null`.
  - `full forward at medium`: right `{x:0, y:1}` → `{ action: "move", params: { forward_m: 0.8 } }` (no `right_m`, no `up_m` keys).
  - `speed scales with deflection`: right `{x:0, y:0.575}` at `"full"` → `forward_m` close to `0.6`.
  - `throttle`: left `{x:0, y:-1}` at `"slow"` → `{ action: "move", params: { up_m: -0.2 } }`.
  - `combined move`: left `{x:0, y:1}`, right `{x:1, y:1}` at `"full"` → params `{ forward_m: 1.2, right_m: 1.2, up_m: 0.5 }`.
  - `yaw wins when largest`: left `{x:1, y:0}`, right `{x:0, y:0.5}` at `"medium"` → `{ action: "turn", params: { by_deg: 10 } }`; left `{x:-1, y:0}` at `"slow"` → `by_deg: -5`.
  - `yaw loses to a larger axis`: left `{x:0.5, y:0}`, right `{x:0, y:1}` → action `"move"` with `forward_m: 0.8`.
  - `camera-aligned rotation`: `rotateToBody(1, 0, 90, 0)` close to `{ forward_m: 0, right_m: 1 }`; `rotateToBody(1, 0, 10, 10)` close to `{1, 0}`; `rotateToBody(0, 1, 180, 0)` close to `{0, -1}`.
  - `frame applied to right stick`: right `{x:0, y:1}`, frame `{cameraHeadingDeg: 90, droneHeadingDeg: 0}`, `"full"` → `right_m` close to `1.2`, `forward_m` omitted (below 0.01 m).
  - `right stick disabled contributes nothing`: left center, right `{x:0, y:1}`, `rightEnabled=false` → `null`; with left `{x:0, y:1}` → only `up_m`.
  - `describe`: `describeCommand(null) === "Idle"`, `describeCommand({action:"turn", params:{by_deg:10}}) === "TURN +10°"`, `describeCommand({action:"move", params:{forward_m:0.8, right_m:-0.4}}) === "MOVE fwd 0.80 right -0.40 up 0.00"`.
  - `keys`: `keysToSticks(new Set(["KeyW","ArrowLeft"]))` → `{ left: {x:0, y:1}, right: {x:-1, y:0} }`; `new Set(["KeyA","KeyD"])` → left `{x:0, y:0}`.
  - `merge`: `mergeStick({x:0.8, y:0}, {x:1, y:0})` → `{x:1, y:0}`.
  - `cameraAlignedMove still works`: not tested here (it is not loadable by Node); covered by `tsc` in Step 4.

- [ ] **Step 2: Run the tests to verify they fail**
  Run (in `ui/`): `npm test`
  Expected: FAIL, cannot find module `../src/lib/rcSticks.ts`.

- [ ] **Step 3: Implement `ui/src/lib/rcSticks.ts`** with the interfaces above. Apply the dead zone to each axis first. Yaw step = `left.x × yawDegPerPulse`. Move steps = axis × speed (× `1` s). Rotate the right stick through `rotateToBody` when `frame` is non-null. Round nothing except in `describeCommand`. Then make `cameraAlignedMove(direction, d, cam, drone)` return `rotateToBody(d·cos(offset), d·sin(offset), cam, drone)`. This uses a normal `import`: `cameraAlignedMove.ts` is not loaded by Node tests.

- [ ] **Step 4: Run the tests and the type check**
  Run: `npm test` → all pass. Run: `npm run typecheck` → exit 0.

- [ ] **Step 5: Commit**
  ```bash
  git add ui/src/lib/rcSticks.ts ui/src/lib/cameraAlignedMove.ts ui/tests/rcSticks.test.ts ui/package.json
  git commit -m "ui: RC stick logic for the Manual tab (#8)"
  ```

---

### Task 2: Pulse loop with emergency disarm (`rcPulseLoop.ts`)

**Files:**
- Create: `ui/src/lib/rcPulseLoop.ts`
- Create: `ui/tests/rcPulseLoop.test.ts`

**Interfaces:**
- Consumes: nothing at runtime (generic over the command type).
- Produces:
  ```ts
  export type EmergencyAction = "hold" | "land" | "rth";
  export type LoopState = "idle" | "active" | "disarmed";
  export interface PulseLoopOptions<C> {
    getCommand: () => C | null;                 // read at send time
    send: (cmd: C) => Promise<boolean>;         // false = failed (App already toasted)
    reassertEmergency: (action: EmergencyAction) => void;
    intervalMs: number;
    now: () => number;
    setTimer: (fn: () => void, ms: number) => unknown;
    clearTimer: (handle: unknown) => void;
    onState?: (s: LoopState) => void;
  }
  export interface PulseLoop {
    update(centered: boolean): void; // call on every stick change
    emergency(action: EmergencyAction): void;
    stop(): void;                    // session stop / blur / unmount: halt, state "idle", no disarm
    state(): LoopState;
  }
  export function createPulseLoop<C>(opts: PulseLoopOptions<C>): PulseLoop;
  ```
  Rules:
  - `update(false)` from `idle` → `active` and pulse now.
  - `update(true)` → `active` → `idle` (stop scheduling).
  - `disarmed` + `update(true)` → `idle`.
  - `disarmed` + `update(false)` → stays `disarmed`.
  - A pulse is sent only if `active`, nothing is in flight, and `now − lastSentAt ≥ intervalMs`;
    otherwise a timer is set for the remainder.
  - A `null` command sends nothing and re-checks after `intervalMs`.
  - When a send resolves `false` → `disarmed`.
  - `emergency(a)` → `disarmed` and clears the timer. If a send is in flight, remember `a` and call
    `reassertEmergency(a)` once after it settles (with the latest action if several emergencies came).

- [ ] **Step 1: Write the failing tests** in `ui/tests/rcPulseLoop.test.ts` with a fake clock (an array of `{at, fn}` timers, `advance(ms)`) and `send` returning promises the test resolves by hand (flush with `await Promise.resolve()` twice):
  - `sends immediately when a stick leaves centre`: `update(false)` → `send` called once; `state() === "active"`.
  - `never more than one request in flight`: `update(false)`, `advance(2000)` without resolving → `send` called once.
  - `waits the interval after a fast reply`: resolve at t=50 → no second send until `advance` reaches t=300; then exactly 2 sends.
  - `uses the command at send time`: `getCommand` returns `"a"` then the test switches it to `"b"` before the second pulse → second send receives `"b"`.
  - `release stops pulses`: after the first send resolves, `update(true)`, `advance(1000)` → still 1 send, `state() === "idle"`.
  - `null command sends nothing`: `getCommand` returns `null` → `send` not called after `advance(900)`, loop still `active`.
  - `failed send disarms until sticks recentre`: resolve `false` → `state() === "disarmed"`; `update(false)` + `advance(1000)` → no new send; `update(true)` → `"idle"`; `update(false)` → a new send.
  - `emergency stops pulses`: active, nothing in flight, `emergency("hold")` → `state() === "disarmed"`, `advance(1000)` → no send, `reassertEmergency` not called.
  - `emergency while in flight re-sends the emergency after the pulse settles`: send pending, `emergency("land")` → `reassertEmergency` not yet called; resolve → called once with `"land"`; no further `send`.
  - `latest emergency wins`: in flight, `emergency("hold")` then `emergency("rth")`, resolve → `reassertEmergency` called once with `"rth"`.
  - `stop halts without disarming`: active, `stop()` → `"idle"`, `advance(1000)` → no send; `update(false)` → sends again.
  - `onState reports transitions`: collects `["active", "idle"]` for `update(false)`, resolve, `update(true)`.

- [ ] **Step 2: Run the tests to verify they fail**
  Run: `npm test` → FAIL, cannot find module `../src/lib/rcPulseLoop.ts`.

- [ ] **Step 3: Implement `createPulseLoop`** in `ui/src/lib/rcPulseLoop.ts` per the rules above (plain closures, no classes with parameter properties).

- [ ] **Step 4: Run tests and type check**
  Run: `npm test` → all pass (both files). Run: `npm run typecheck` → exit 0.

- [ ] **Step 5: Commit**
  ```bash
  git add ui/src/lib/rcPulseLoop.ts ui/tests/rcPulseLoop.test.ts
  git commit -m "ui: RC pulse loop with one request in flight and emergency disarm (#8)"
  ```

---

### Task 3: Virtual stick component

**Files:**
- Create: `ui/src/components/rc/VirtualStick.tsx`
- Modify: `ui/src/styles/tokens.css` only if a needed colour/shadow token is missing

**Interfaces:**
- Consumes: `StickPos`, `CENTER` from `../../lib/rcSticks`.
- Produces:
  ```ts
  export interface VirtualStickProps {
    label: string;                                   // "Throttle / Yaw", "Pitch / Roll"
    axisLabels: { up: string; down: string; left: string; right: string };
    value: StickPos;                                 // drawn knob position (pointer ∪ keys)
    onChange: (p: StickPos) => void;                 // pointer-driven position only
    disabled?: boolean;
    disabledReason?: string;                         // shown over the base when disabled
  }
  export function VirtualStick(props: VirtualStickProps): JSX.Element;
  ```

- [ ] **Step 1: Build the component.**
  - Round base: `w-[min(38vw,160px)] lg:w-[140px] aspect-square`, `touch-action: none`, `select-none`.
  - Faint dead-zone cross; the four axis labels on the rim; the knob is translated by
    `value × radius`.
  - Pointer: on `pointerdown`, if no pointer is captured, store its `pointerId` and call
    `setPointerCapture`. Ignore other pointer ids. `pointermove` → position from the base centre,
    normalised by the radius, clamped to the unit circle, `y` inverted (up positive), then
    `onChange`.
  - `pointerup`, `pointercancel` and `lostpointercapture` → `onChange(CENTER)` and clear the stored id.
  - When `disabled`: ignore pointers, call `onChange(CENTER)` if a pointer was held, render at 50%
    opacity with `disabledReason`.
  - `aria-label={label}`, `role="group"`.

- [ ] **Step 2: Type check and build**
  Run (in `ui/`): `npm run build` → exit 0.

- [ ] **Step 3: Commit**
  ```bash
  git add ui/src/components/rc/VirtualStick.tsx ui/src/styles/tokens.css
  git commit -m "ui: multi-touch virtual stick component (#8)"
  ```

---

### Task 4: Gimbal pad in its own component; remove it from the Visual Stage (#7)

**Files:**
- Create: `ui/src/components/rc/GimbalPad.tsx`
- Modify: `ui/src/components/VisualStage.tsx` (delete the bottom gimbal bar, its `pitch`/`yaw`
  state and `nudgeGimbal`; drop `onManualMove` and `controlsDisabled` from `Props` if nothing else
  uses them)
- Modify: `ui/src/App.tsx` (stop passing the removed props to `VisualStage`)

**Interfaces:**
- Produces:
  ```ts
  export interface GimbalPadProps {
    running: boolean;
    reportedPitchDeg?: number;   // droneState.camera_pitch_deg
    reportedYawDeg?: number;     // droneState.camera_yaw_deg
    onLook: (pitchDeg: number, yawDeg: number) => void;
    compact?: boolean;           // phone layout
  }
  export function GimbalPad(props: GimbalPadProps): JSX.Element;
  ```
  The current angle is the reported value when finite, else the local value (initially `-15, 0`).
  After a nudge, keep the local value until a newer reported value arrives. Nudges and presets as
  in Global Constraints, clamped. The pad shows `"{pitch}° pitch · {yaw}° pan"`.

- [ ] **Step 1: Check where the drone state carries the angles.** Run: `grep -n "camera_pitch_deg\|camera_yaw_deg" ui/src/types.ts`. If the fields are missing, add `camera_pitch_deg?: number; camera_yaw_deg?: number;` to the `DroneState` type (the Drone board sends them, `horus/executor/core.py:246`).
- [ ] **Step 2: Build `GimbalPad`** (buttons from `./common/Button` with the same `aria-label`s as the old bar: "Pitch gimbal up/down", "Pan gimbal left/right"; plus "Look Down" and "Center").
- [ ] **Step 3: Remove the bar from `VisualStage.tsx`** and update `App.tsx`.
- [ ] **Step 4: Build.** Run: `npm run build` → exit 0. Run: `grep -n "nudgeGimbal\|Gimbal:" ui/src/components/VisualStage.tsx` → no output.
- [ ] **Step 5: Commit**
  ```bash
  git add ui/src/components/rc/GimbalPad.tsx ui/src/components/VisualStage.tsx ui/src/App.tsx ui/src/types.ts
  git commit -m "ui: gimbal pad component; remove the Visual Stage gimbal bar (#7)"
  ```
  (The pad is mounted in Task 5. Between this commit and Task 5 the desktop briefly has no gimbal
  controls on the branch. That is acceptable on a feature branch.)

---

### Task 5: RC controller in the desktop Manual tab

**Files:**
- Create: `ui/src/components/rc/RcController.tsx`
- Modify: `ui/src/components/ManualFlightPanel.tsx` (replace the Takeoff & Altitude box, the 3×3
  grid and the Heading box with `<RcController>` and `<GimbalPad>`; keep the labels and Visual
  Grounder box unchanged below; remove the `cameraAlignedMove`/`bodyMoves` code)
- Modify: `ui/src/App.tsx`

**Interfaces:**
- Consumes: Task 1 (`sticksToCommand`, `describeCommand`, `keysToSticks`, `mergeStick`,
  `isCentered`, `SPEEDS`, `PULSE_MS`, `SpeedSetting`, `Frame`, `RcCommand`), Task 2
  (`createPulseLoop`, `EmergencyAction`, `LoopState`), Task 3 (`VirtualStick`), Task 4 (`GimbalPad`).
- Produces:
  ```ts
  export interface EmergencySignal { seq: number; action: EmergencyAction }
  export interface RcControllerProps {
    running: boolean;
    active: boolean;            // tab visible; false stops the loop and ignores keys
    keyboard: boolean;          // desktop true, phone false
    frame: Frame;               // null = body frame
    rightBlockedReason?: string; // e.g. "Waiting for 3D view heading"
    emergency: EmergencySignal;
    onCommand: (cmd: RcCommand) => Promise<boolean>;
    onTakeOff: () => void;
    onEmergency: (action: EmergencyAction) => void;
    showCameraAligned?: { checked: boolean; disabled: boolean; onChange: (v: boolean) => void };
  }
  export function RcController(props: RcControllerProps): JSX.Element;
  ```
  App changes:
  - `manualMove(action, params, opts?: { quiet?: boolean })`: with `quiet`, no success toast
    (error toasts unchanged).
  - `const [emergency, setEmergency] = useState<EmergencySignal>({ seq: 0, action: "hold" })`.
  - The first line of `sendEmergency` bumps it: `setEmergency((p) => ({ seq: p.seq + 1, action }))`.
  - Pass `emergency` and `onEmergency={(a) => void sendEmergency(a)}` to `ManualFlightPanel`.
  - `ManualFlightPanel` gets new props `emergency`, `onEmergency` and `droneState` (for the gimbal
    angles); `onHold` is replaced by `onEmergency`.

- [ ] **Step 1: App changes** (`manualMove` quiet option, `emergency` state and bump, new props).
- [ ] **Step 2: `RcController`.**
  - Stick positions live in refs (pointer and keys separately) and in state for drawing.
  - `getCommand` = `sticksToCommand(mergeStick(...) left, ... right, speed, frame, !rightBlockedReason)`.
  - Create one loop per mount with `createPulseLoop`: `window.setTimeout`/`clearTimeout`,
    `performance.now`, `intervalMs: PULSE_MS`, `send: onCommand`,
    `reassertEmergency: onEmergency`.
  - Call `loop.update(isCentered(left) && isCentered(right))` on every change.
  - A `useEffect` on `emergency.seq` (skip the first run) calls `loop.emergency(emergency.action)`.
  - On `!running || !active`, on `window` `blur` and on `document` `visibilitychange` to hidden:
    clear keys and pointer refs, then `loop.stop()`. Also on unmount.
  - Keyboard (`keyboard && active` only): `keydown`/`keyup` on `window`. Skip events whose target
    is an input, textarea, select or contentEditable. Add/remove `e.code` in a Set, `preventDefault`
    for arrows and Space. `Space` (not `e.repeat`) → `onEmergency("hold")`; `KeyT` (not repeat) →
    `onTakeOff()`.
- [ ] **Step 3: Layout** per the spec mockup:
  - Top row: Take Off (primary), Hold, Land (danger), and a Slow/Medium/Full segmented control
    (default Medium).
  - The two sticks side by side, with left axis labels Climb/Descend/Yaw L/Yaw R and right axis
    labels Fwd/Back/Left/Right.
  - A readout line `Sending: {describeCommand(cmd)}`. When `loop.state() === "disarmed"` it reads
    `"Stopped: release both sticks to fly again"`.
  - The optional Camera-aligned checkbox and, when `keyboard`, the hint `Keys: W/S climb · A/D yaw · arrows move · Space hold · T take off`.
- [ ] **Step 4: Wire into `ManualFlightPanel`.**
  - `frame` = camera-aligned (spectator active and checkbox on) **and** heading ready and drone
    heading finite → `{ cameraHeadingDeg: getSpectatorHeading()!, droneHeadingDeg }`. Read it per
    pulse: pass a getter, or rebuild `frame` on every render (the heading ref changes without a
    render). Pick the getter: add `getFrame: () => Frame` instead of `frame` in the props above if
    you choose it, and keep the change in this task.
  - Camera-aligned on but not ready → `frame = null` **and**
    `rightBlockedReason = "Waiting for 3D view heading"`.
  - `active` = the Manual tab is shown (the component only mounts then, so `true`).
  - `onCommand = (c) => onManualMove(c.action, c.params, { quiet: true })`.
  - `onTakeOff` → `onManualMove("take_off", { altitude_m: 2.0, ttl_s: 90 })`.
  - Mount `<GimbalPad onLook={(p, y) => void onManualMove("look", { pitch_deg: p, yaw_deg: y })} …>`
    below the controller, with the header "Gimbal".
- [ ] **Step 5: Build.** Run: `npm run build` → exit 0. Run: `npm test` → pass.
- [ ] **Step 6: Desktop check in the browser** (a running Studio session in the Built-in 3D Test world: on the laptop with `horus`, or the user's usual setup; ask the user if a live session is not available). Check each:
  - Mouse drag on the right stick → the drone moves; the readout updates; no toast per pulse.
  - Release → the drone stops within about 1 m.
  - Keys move the sticks; typing in the labels box does not fly.
  - Hold the right stick with one hand and press Space → the drone stops and stays stopped; the
    readout says Stopped; it flies again only after release and a new push.
  - Tab switch / window blur while holding → pulses stop.
  - Gimbal buttons move the camera.
- [ ] **Step 7: Commit**
  ```bash
  git add ui/src/components/rc/RcController.tsx ui/src/components/ManualFlightPanel.tsx ui/src/App.tsx
  git commit -m "ui: RC controller replaces the Manual tab button grid (#8)"
  ```

---

### Task 6: Phone Fly tab

**Files:**
- Modify: `ui/src/components/PhoneView.tsx`
- Modify: `ui/src/App.tsx` (pass the new props to `PhoneView`)

**Interfaces:**
- Consumes: `RcController`, `EmergencySignal` (Task 5); `GimbalPad` (Task 4).
- New `PhoneView` props: `running: boolean`,
  `onManualMove: (action: string, params: Record<string, unknown>, opts?: { quiet?: boolean }) => Promise<boolean>`,
  `emergency: EmergencySignal`.
- The phone's top-bar HOLD/LAND/HOME already call `onEmergency` = `sendEmergency`, so they bump the
  signal.

- [ ] **Step 1: Add a `"fly"` tab** to the tab union and bottom tab bar (icon `Gamepad2` from `lucide-react`, label "Fly").
- [ ] **Step 2: Fly tab content:**
  - `<RcController keyboard={false} active={tab === "fly"} frame={null} …>` (no camera-aligned on
    the phone).
  - Take Off and the speed selector above the sticks, the sticks across the full width, and
    `<GimbalPad compact …>` below.
  - Mount the Fly tab only while `tab === "fly"`, so leaving the tab unmounts it and stops the loop.
  - The content must fit a 390×844 viewport without vertical scroll (header, emergency row, tab
    bar included).
- [ ] **Step 3: Build.** Run: `npm run build` → exit 0.
- [ ] **Step 4: Phone check.**
  - Browser device emulation at 390×844 with `?view=phone`: no vertical scroll on the Fly tab.
  - Two-finger input (dev-tools touch emulation, or a real phone over the Studio's phone QR link):
    both sticks move at once, and the page neither scrolls nor zooms.
  - HOLD in the top bar while a stick is held → stops and stays stopped.
- [ ] **Step 5: Commit**
  ```bash
  git add ui/src/components/PhoneView.tsx ui/src/App.tsx
  git commit -m "ui: Fly tab with the RC controller on the phone view (#8)"
  ```

---

### Task 7: Built output, docs and full verification

**Files:**
- Modify: `horus/commander/web/` (rebuilt by `npm run build`)
- Modify: `README.md`: the "Manual flight" bullet (around line 158). Add the two-stick controller,
  the speed limiter, the keys, the phone Fly tab and the rule that an emergency stops the sticks.
  In the Control app bullet (line 156), change "Manual Flight Pad" to "RC-style Manual controller".
- Modify: `HORUS — Design Document v2.md`, "Built and planned" table, Control app row (line 70).
  Replace "gimbal pad" in the Flight Deck list with "two-stick RC Manual controller with gimbal pad
  (issues #8, #7), also on the phone".
- Modify: `PLAN.md`, Phase 12 status row (line 61). Add: "RC-style two-stick Manual controller with
  speed limiter and emergency disarm, gimbal pad moved into the Manual tab, phone Fly tab (issues
  #8, #7)."

- [ ] **Step 1: Clean build.** Run (in `ui/`): `npm run build` → exit 0. Run: `npm test` → all pass. Check: `git status --short horus/commander/web` lists the regenerated assets.
- [ ] **Step 2: Python unit suite, file by file** (no Python changed, run as the team rule requires). From the repo root, in Git Bash:
  ```bash
  for f in tests/test_*.py; do timeout 900 docker run --rm -v "$PWD":/horus -w /horus --entrypoint /opt/horus-venv/bin/python horus-sim:local-s1s2-gui -m pytest -q "$f" || echo "FAILED $f"; done
  ```
  Expected: no `FAILED` lines.
- [ ] **Step 3: Docs edits** as listed above.
- [ ] **Step 4: Commit**
  ```bash
  git add horus/commander/web README.md "HORUS — Design Document v2.md" PLAN.md
  git commit -m "docs, web: RC Manual controller and phone Fly tab (#8, #7)"
  ```
- [ ] **Step 5: Live tuning note.** If the first Built-in 3D fly shows stop-start motion, adjust only the `SPEEDS` factors or `PULSE_MS` in `rcSticks.ts`, update the Task 1 test values and the spec table together, and commit `ui: tune RC speeds after first fly (#8)`.
