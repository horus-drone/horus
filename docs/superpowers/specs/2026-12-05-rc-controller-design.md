# RC controller for the Manual tab (issue #8, closes #7)

Date: 2026-12-05. Status: design, awaiting approval (builder check done).

## Intent

The Flight Deck **Manual** tab flies the drone with a 3×3 grid of buttons. Each press is a fixed
1.5 m step, and turning and climbing sit in separate boxes. Issue #8 asks for a two-stick, RC-style
controller instead. Someone who has flown a toy drone or played a game should understand it at a
glance, and it should work with two thumbs on a phone and with mouse or keys on desktop. The gimbal
pad moves out of the Visual Stage into the same tab (issue #7), so all manual flying and camera
pointing sit in one place.

## Goals

- Two virtual sticks in a Mode-2 layout:
  - **Left stick:** throttle (up/down) and yaw (turn left/right).
  - **Right stick:** pitch (forward/back) and roll (strafe left/right).
- How far a stick is pushed sets the speed (by sizing each step), so the sticks are not
  on/off buttons.
- Clear labels on each stick axis, plus a live readout of what is being sent.
- Quick actions next to the sticks: Take Off, Hold, Land, and a top-speed selector.
- A gimbal pitch/pan pad in the same tab. The gimbal bar under the Visual Stage goes away (#7).
- Multi-touch on the phone: both thumbs at once, no page scroll while a stick is held.
- Mouse drag and keyboard on desktop.
- A new Manual screen in the phone view with the same controller.

## Non-goals

- **True velocity control.** It needs a new operator command on the Drone board and a new arrow in
  the diagram, and is a possible follow-up issue. This design sends the existing discrete `move` and
  `turn` commands.
- No change to the backend, the Drone board, Flight moves or the safety contracts (#5: the latest
  operator command wins; Hold, Land and Home stay on `/emergency`).
- No new npm dependencies, and no UI test runner added in this change.
- The open-vocabulary labels box and the Visual Grounder bar stay in the Manual tab as they are,
  below the controller.

## Anti-goals (a failure even if it works)

- Commands pile up or arrive late: holding a stick must never build a backlog of stale moves.
- The drone keeps flying noticeably after the stick is released.
- The page scrolls or zooms while a thumb is on a stick.
- The toast area floods with one toast per step.
- Any emergency action (Hold, Land, Home) gets weaker or slower.

## Constraints found in the code

- `POST /api/studio/manual-move` (`horus/studio/supervisor.py` `manual_move`) accepts `take_off`,
  `move` (`forward_m`, `right_m`, `up_m` in **one** command), `turn` (`by_deg`), `goto`, `look`
  (`pitch_deg`, `yaw_deg`), `set_vocabulary` and `point`. Each base move first sends
  `operator_release`, then replaces all queued and running Flight moves (#5).
- `move` and `turn` are separate commands, and each replaces the other. **The drone cannot turn and
  translate in the same command.**
- Every call opens an MCP session to the Drone board, so one round trip can take hundreds of ms.
- `App.tsx` `manualMove` shows a success toast for every command.
- `cameraAlignedMove` (`ui/src/lib/cameraAlignedMove.ts`, #6) only handles the four screen
  directions. The right stick needs any angle.
- Gimbal limits in `VisualStage.tsx`: pitch −90…45°, pan −160…160°. Its pitch/pan state is local to
  that component.
- The UI is React 19 + Tailwind 4 + Vite (`ui/`), and the build lands in `horus/commander/web/`.
  `npm run build` runs `tsc --noEmit` and must pass.

## Approaches considered

- **A. Our own virtual-stick component (chosen).** Pointer events, one pointer per stick (so
  multi-touch works), a pulse loop that turns stick positions into commands, and keyboard input that
  drives the same stick state. No dependency, and it is styled with the existing tokens.
- B. A joystick library (e.g. nipplejs). Multi-touch comes ready-made, but it adds a dependency,
  brings its own look to restyle, and we would still write the command loop. Rejected.
- C. Stick-shaped 8-way pads with no analog deflection. Simplest, but it is the current grid in a
  circle and does not meet "realistic". Rejected.
- Stick behaviour: **repeated short steps (chosen by the user)** rather than true velocity control
  (see Non-goals).

## Design

### Stick state to commands (pure logic, `ui/src/lib/rcSticks.ts`)

Each stick reports `x, y` in −1…1 (right and up positive). A dead zone of 0.15 per axis maps to 0,
and the rest is rescaled so that just past the dead zone is near 0 and the rim is 1.

On each pulse the four axes become **one** command:

- **Yaw wins when it is the largest deflection** of the four axes (|left.x| ≥ every other axis). It
  sends `turn { by_deg: left.x × yawStep }`.
- Otherwise it sends one `move` that combines the rest:
  - `up_m = left.y × verticalStep`
  - right stick (`forward = right.y`, `right = right.x`) × `horizontalStep`
  - Camera-aligned on (the 3D view is open and its heading is known, the checkbox as today): rotate
    the `(forward, right)` vector by `cameraHeading − droneHeading`, a general-angle version of
    `cameraAlignedMove`. The four-direction function stays as a thin wrapper or is replaced; the
    builder decides.
  - Camera-aligned on but the 3D view's heading or the drone's heading is not known yet: the right
    stick is greyed out, with the reason shown ("Waiting for 3D view heading"). Climb and yaw still
    work. There is no silent fallback to the body frame (my call).
  - Axes below 0.01 m are left out, and if everything is zero nothing is sent.

**The selector is a speed limiter (user decision 2026-12-05).** A held stick never finishes its
step: each pulse replaces the running move, and the new target is set from the pose at that moment.
The Flight moves fly at min(top speed, distance left) (`_goto_step`, `horus/executor/core.py`). The
top speeds are horizontal `flight_speed_m_s`, default 1.2 m/s; vertical 0.5 m/s; turn 30°/s. So
the step length sets the speed, as long as it stays under the cap.

- Step per pulse ≈ deflection × top speed × 1 s, for each axis.
- How far the stick is pushed sets the speed, up to the selector's top speed.
- Because the steps stay small, the overshoot after release is under about 1 m.
- Speeds above the Flight settings caps are out of scope: raising them is a backend change.

| Setting | Horizontal top | Vertical top | Yaw per pulse (full) |
|---------|---------------:|-------------:|---------------------:|
| Slow    | 0.4 m/s | 0.2 m/s | 5° |
| Medium (default) | 0.8 m/s | 0.35 m/s | 10° |
| Full    | 1.2 m/s | 0.5 m/s | 15° |

The exact factors are my call. They will be tuned in the first Built-in 3D fly, with this goal:
holding the stick gives steady motion without stop-start, and the speed rises with how far the
stick is pushed.

### Pulse loop (in the controller component)

- While any stick is off-centre, a loop sends the current command. **At most one request is in
  flight.** The next pulse goes out when the previous one has resolved and at least 300 ms have
  passed since it was sent, and it always uses the stick positions *at send time*. This is what
  prevents a backlog over a slow link.
- On release (both sticks back to centre) the loop stops. **Nothing extra is sent.** The last step
  finishes, so the overshoot is at most one step: under about 1 m. Sending
  Hold on release was rejected: `/emergency` hold engages OPERATOR LOCK, which locks the AI's flight
  tools.
- Pulses go through `manualMove` with a new `{ quiet: true }` option: no success toast. On error,
  show one toast per stick gesture, not per pulse.
- **Emergency stops the sticks (my call).** Every `move`, `turn` and `look` first sends
  `operator_release`, which clears the OPERATOR LOCK that Hold sets. A pulse after Hold, Land or
  Home would therefore cancel the emergency.
  - When any emergency action fires, from any button or key on desktop or phone, the loop stops
    at once and no new pulse is sent. If a pulse was already in flight, its
    `operator_release` could land after the emergency, so the same emergency is sent once more
    when that pulse settles.
  - The controller then stays **disarmed** until both sticks are back at centre (keys released, or
    fingers lifted) and touched again.
  - `App.tsx` passes an emergency counter, bumped inside `sendEmergency`, to the desktop and phone
    controllers. The "Sending" line shows "Stopped: emergency" while disarmed.
- The loop stops and the sticks recentre when the session stops (`running` false), the tab is
  hidden, the window loses focus, or the component unmounts.

### Stick component (`ui/src/components/rc/VirtualStick.tsx`)

- A round base (≈140 px desktop, ≈38 vw capped at 160 px on phone) with a thumb knob, axis labels
  on the rim (e.g. left: ▲ Climb / ▼ Descend / ⟲ Yaw L / ⟳ Yaw R; right: ▲ Fwd / ▼ Back / ◀ Left /
  ▶ Right), and a faint cross showing the dead zone.
- Pointer events with `setPointerCapture`. The stick claims the first pointer that lands on it and
  ignores others, so two sticks work with two thumbs. `touch-action: none` on the base stops
  scroll and zoom.
- Springs back to centre on release, `pointercancel` or lost capture.
- Accessible: `role="slider"`-style labelling per stick, and it follows the existing focus ring.
  Arrow keys on a focused stick are not needed, because global keys exist (below).

### Keyboard (desktop)

Active only while the Manual tab is shown and focus is not in a text field:

- **W/S** throttle, **A/D** yaw (left stick).
- **↑/↓** forward/back, **←/→** strafe (right stick).
- A held key is full deflection (at the selected top speed) on that axis, and keys combine.
- **Space** = Hold, **T** = Take Off. The existing emergency shortcuts, if any, keep priority.

The key map is shown in a small "Keys" hint under the sticks (desktop only).

### Layout: desktop Manual tab

```
┌──────────────── Manual ─────────────────┐
│ [Take Off] [Hold] [Land]  Speed: S M F │
│                                         │
│   ( LEFT )            ( RIGHT )         │
│  Climb/Yaw           Fwd/Strafe         │
│                                         │
│  Sending: MOVE fwd 1.2 right 0.4 up 0   │
│  ☑ Camera-aligned      Keys: WASD ↑↓←→  │
├─────────────── Gimbal ──────────────────┤
│  −45° pitch · 0° pan   [▲][▼][◀][▶]     │
│                        [Look down][Ctr] │
├─────────────────────────────────────────┤
│ Tracked labels …   Visual Grounder …    │
└─────────────────────────────────────────┘
```

- Land uses the existing `sendEmergency("land")`, and Hold uses `sendEmergency("hold")`.
- Take Off sends `take_off { altitude_m: 2.0, ttl_s: 90 }`, as today.
- The "Sending" line shows MOVE or TURN with its values, or "Idle", so the yaw-wins rule is visible.
- The separate Takeoff & Altitude and Heading boxes and the 3×3 grid are removed.

### Gimbal (`ui/src/components/rc/GimbalPad.tsx`, #7)

- The same commands and limits as the current Visual Stage bar: `look` with pitch ±15° and pan ±25°
  nudges, Look Down (−90, 0) and the existing −15° "Center" preset. It shows the current pitch/pan.
- It reads the current angles from the drone state (`camera_pitch_deg` and `camera_yaw_deg`, from
  `horus/executor/core.py`). Each nudge starts from the real camera angle, so the first press never
  jumps from a guessed start value (the GTA camera rests at −45°). It uses a local value only until
  the state arrives (my call).
- `VisualStage.tsx` loses its bottom gimbal bar, and its `onManualMove` prop is removed if nothing
  else uses it.

### Phone view

- `PhoneView.tsx` gets a fourth tab, **Fly**, next to Feed, Map and Camera. It shows the sticks side
  by side across the full width (thumb positions), Take Off and the speed selector above them, and
  the gimbal pad below. HOLD, LAND and HOME stay in the always-visible top bar.
- The phone has no spectator heading, so its moves are in the drone's body frame (no
  camera-aligned option).
- `App.tsx` passes `manualMove` and `running` to `PhoneView`.
- The Fly tab content must fit without vertical scrolling on a 390×844 viewport.

### Files

- New: `ui/src/lib/rcSticks.ts`, `ui/src/components/rc/VirtualStick.tsx`,
  `ui/src/components/rc/RcController.tsx` (sticks, pulse loop, quick actions, readout),
  `ui/src/components/rc/GimbalPad.tsx`.
- Changed: `ManualFlightPanel.tsx`, `VisualStage.tsx`, `PhoneView.tsx`, `App.tsx` (`manualMove`
  quiet option, props), `ui/src/styles/tokens.css` if new tokens are needed, and the rebuilt
  `horus/commander/web/`.
- Docs in the same change: `README.md` (Manual tab and phone section), the design document's "Built
  and planned" table, and `PLAN.md` Phase 12 status (issues #8 and #7).

## Verification

- `npm run build` in `ui/` passes.
- The unit suite runs file by file (CLAUDE.md), though no Python changes are expected.
- Live check in a Built-in 3D session: take off; hold the right stick forward and the drone moves
  forward smoothly with no backlog; release and it stops within about 1 m; the speed rises with stick deflection; Hold pressed with a stick held stops the drone and it stays stopped; yaw turns; climb and
  descend work; camera-aligned matches the 3D view; the gimbal pad moves the camera; Hold and Land
  work. The phone layout is checked in browser device emulation (390×844, two-touch with dev tools,
  or on a real phone over the QR link).

## Left to the builder

- Exact visual styling of the stick (sizes, colours from tokens, knob shading).
- Whether `cameraAlignedMove` is generalised in place or a new function sits beside it.
- Error-toast throttling details, beyond "one toast per gesture".
- Splitting of components, beyond the files listed.
