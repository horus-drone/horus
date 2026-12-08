# HORUS plan

The target architecture is the diagram in [`HORUS — Design Document v2.md`](<HORUS — Design Document v2.md#principles-and-architecture>),
approved on 2026-10-31 and updated with user confirmation on 2026-11-26 for standalone HORUS Studio and the built-in 3D test world. Its "Built and planned" table lists what is still missing. This file says in what order to build it and how each phase counts as done. Update the status lines when a phase moves.

## Blocks

The block codes are stable (`~/.omp/agent/easify/ezcode`), so a code pasted in chat always means the
same block.

| Code | Block | Path | One line |
| --- | --- | --- | --- |
| `#63bb` | Control app | `horus/commander/web/`, `ui/`, `horus/repl/` | HORUS Studio web app (laptop + phone PWA) or `horus tui` terminal; emergencies skip the AI |
| `#61d9` | AI pilot | `horus/commander/`, `horus/studio/` | One chat per mission with the AI model; loopback HTTP/SSE API; operator Studio session supervisor |
| `#5c06` | Crew | `horus/commander/crew.py` | Members the commander asks (planner first), each its own chat and drone board role token |
| `#a581` | AI model | outside | Reached through OpenAI/compatible APIs, Anthropic, Claude Code or omp; picks the next single move |
| `#03a1` | Drone board | `horus/mcp_server/` | The tool server on the drone's computer; the AI's only control panel |
| `#a3f1` | Flight moves | `horus/executor/` | take off, go to, move, turn, look, hold, land, home; one at a time |
| `#31b9` | Camera vision | `horus/perception/` | Detects, numbers and tracks things in the camera picture |
| `#9295` | Grounder | `horus/grounder/` | Finds things by description; called by camera vision |
| `#d27f` | Autopilot link | `horus/flight/` | MAVLink to ArduPilot; velocity setpoints only |
| `#12e6` | ArduPilot | outside | Stabilization, proximity avoidance, failsafes, RC override; no geofence |
| `#4e2c` | Test world (Built-in 3D) | `horus/world/`, `horus/bootstrap.py` | Cross-platform Python/MuJoCo 3D world + real ArduCopter SITL (`--model JSON`); default local sim |
| `#71dd` | Test world (Gazebo) | `sim/` | Gazebo + ArduCopter SITL; heavy runs on Koko |
| `#85c8` | Test world (GTA V) | `gta/` | GTA V, the quad always flown in the game with collisions (JSON physics) |

**Autonomous Vision Mode** (`horus/autonomy/`, `horus/mcp_server/autonomy.py`, `horus/mcp_server/guidance.py`)
pairs a 20 Hz `GUIDED` flight/safety controller (`AutonomyFlightController`) with streaming GPU `DAM4SAM`
(`SAM 2.1`) + periodic calibrated `Depth-Anything-V2-Metric-*-Small-hf` (stride 3 default, sampled inside eroded masks) +
a one-shot `approach_target(point=[x, y], description=..., stop_distance_m=..., max_distance_m=..., max_travel_m=...)`
contract with a hard `>= 1.0 m` minimum standoff (`1.8 m` indoor / `2.5 m` outdoor for people),
and the explicit find contract `capture_snapshot -> lock_target(point, frame_id, coord_space="norm") ->
approach_target(track_id=...)` with `no_lock` when SAM 2.1 cannot confirm a mask,
acceleration/deceleration command shaping, EKF-validated stall guards, critically damped world-frame
gimbal stabilization, and instant hover/zero-VLM out-of-view re-acquisition. Verified by the offline
`tests/test_autonomy_*.py` + MCP suite and a closed-loop MuJoCo `urban_plaza` + CUDA harness; live
companion-hardware and moving-actor qualification remains planned.

## Rules every phase keeps

- The AI chooses one base move at a time. In Classic Agent Mode no skill chases a target or sweeps
  an area by itself; in Autonomous Vision Mode the AI spots once and `approach_target` /
  `follow_target` / `orbit_target` close the 20 Hz flight/safety loop on the drone board, while the model
  keeps mission-level decisions.
- When a pilot is configured (phase 9) it is the crew's only flight writer: one role holds the
  flight tools, and the commander asks it for each leg and verifies the flight with its own reads.
  Without a pilot the commander flies, as it does today (the no-pilot mode).
- HORUS checks only its inputs and sends velocity setpoints only. No world, and no real drone, has
  a geofence: no boundary, altitude ceiling or floor (removed 2026-11-02 at the user's request).
- Emergency commands (hold, land, home) never wait for the AI, in every control app, and the AI
  cannot undo them: its flight tools stay refused until the operator's next mission.
- If the AI goes quiet, the drone holds, then returns home (`executor.link_loss_rth_delay_s`).
- One test world (or one real drone link) per run: Built-in 3D, Gazebo, GTA V, or Real Hardware—never two at once.
- Operator Studio management endpoints (`/api/studio/*`) are authenticated operator-only controls and are never exposed on the Drone board (`#03a1`) to the AI model (`#a581`).
- Heavy Gazebo/GTA suites run on Koko (see `CLAUDE.md`); Built-in 3D unit/smoke tests run natively on Linux and Windows without Docker.
- Never touch `docs/course/`, `docs/paf/`, `annotated.jpg`, `omp-session-*.html`, `models/`, `data/`, `runs/`, `.venv-host/`.

## Phases

| # | Phase | Status |
| --- | --- | --- |
| 0 | Code matches the diagram | Done 2026-10-29 (`LOOP_DIAGRAM_ALIGN.md`, commit `10c0704`) |
| 1 | Docs use the diagram's names and list what is planned | Done 2026-10-31 |
| 2 | Control app `#63bb`: HORUS's own app | Done 2026-11-01 (`LOOP_CONTROL_APP.md`) |
| 3 | Codex connects to the drone board directly | Done 2026-10-31 |
| 4 | Drone board `#03a1` on the companion computer | Waits for hardware |
| 5 | Encryption on the drone board's radio link | Waits for phase 4 |
| 6 | Phone version of the control app `#63bb` | Built and installed 2026-11-01 (`LOOP_PHONE_APP.md`); camera decided and built 2026-11-02 (what the AI saw, optional Live); user's live GTA test pending |
| 7 | Crew with its planner, GTA gimbal, GTA height map and route planner | Done 2026-11-14 (`LOOP_GTA_CREW_PLANNER.md`): A1–A5, B1–B4, C1–C4, D1–D5 and E1–E3, 42/42 test files and the mod build. Accepted limits: GTA crashed 5 times that day (3 survey, 2 mission) and height tile `[-9, 6]` stays unsurveyed. |
| 8 | Crew command chain: helpers under a member, a load watch and `delegate` | Built and verified 2026-11-14: A1–A2, B1–B3, C1, D1, E1 and F1 (`LOOP_CREW_CHAIN.md`) |
| 9 | Crew roles: pilot, spotter and safety officer, one flight writer and a camera lease | Built and verified 2026-11-15 (`LOOP_CREW_ROLES.md`): A1–A5, B1–B5, C1–C3, D1–D3, E1–E2 and F1–F3; 42/42 test files on Koko, a real-model no-world run and a live Gazebo flight. The GTA limit is closed the same day: a full-crew GTA flight on Koko flew planner routes (701.9 m climb route, 10 waypoints, arrival 0.35 m from the mark; a 670 m fixed 70 m leg), the spotter held a real camera lease with measured looks, the pilot stayed the only flight writer and a test runner's operator LAND (the control app's
operator path, not the user) ended the last sortie disarmed at the destination with 0 mod contacts —
that sortie flew no return leg; the earlier recovery sortie is the one that landed on the home pad. Limits: `scripts/demo.sh` itself was not run (no laptop Gazebo client, no Koko host venv), and the GTA `safety_officer_timeout_s` (60 s default) timed out twice, so its `stop` verdicts need either a profile override or a shorter ask. |
| 10 | Dynamic crew command chain: a helper may itself delegate, bounded to depth 2 | Built and verified 2026-11-17 (`LOOP_DYNAMIC_CREW.md`): A1–A2, B1–B5, C1, D1 and E1–E4; 187 tests in the touched files on Koko in an isolated scratch container, a real omp depth-2 run without a world, and laptop/phone browser proof. The shipped `max_agents` stays 8; the real-model scratch profile used 12 to fit its two root helpers and four grandchildren. No new diagram block or arrow; the live simulation was untouched. |
| 11 | HORUS-Bench: general evaluation bench | In progress 2026-11-23: Gazebo and GTA backends, generator and version campaigns built; Studio Benchmarks page built 2026-11-30 (issue #17) with a local built-in 3D backend (`bench/suites/builtin.yaml`); live Koko checks pending (LOOP_HORUS_BENCH.md) |
| 12 | Standalone cross-platform HORUS Studio (`horus`), built-in 3D test world `#4e2c`, and one-line installers | Built and unit/ASGI/build-verified 2026-11-26 (12A, 12B, 12C). The SITL release workflow is ready (`assets-copter-4.7.1`). Latest-wins Studio manual flight and emergency Hold implemented (issue #5); per-viewer spectator orbit and camera-aligned manual controls implemented (issue #6). Issue #31 adds ArduPilot readiness and take-off wait and expiry reasons to the Control app (live GTA V Test world verification pending). RC-style two-stick Manual controller with speed limiter and emergency disarm, gimbal pad moved into the Manual tab, phone Fly tab (issues #8, #7) (live Built-in 3D and phone check pending). |
| 13 | Astro Starlight documentation site (`site/`) at `horus-drone.github.io/horus/` & modern `README.md` | Built and verified 2026-11-26 (`site/` build, `install.sh` / `install.ps1`, `.github/workflows/docs.yml`, `README.md`) |
| 14 | Agent flight contract and coordinate hardening (`#03a1`, `#31b9`, `#61d9`) | Built 2026-12-03: explicit `lock_target -> approach_target(track_id)` find contract in the MCP instructions, `horus_commander` and the new `horus_flight_guide` prompt; `frame_id` forwarded through `approach_target`/`follow_target`/`orbit_target`; `no_lock` (nothing flies) when SAM 2.1 cannot confirm a seed; explicit `coord_space` with no auto-detection (the returned image is the clean coordinate frame, with no grid/numbers/border/padding); clean-crop appearance fallback across frame jumps with a stale-seed `no_lock` guard; cloud verifier mismatches/outages advisory instead of fatal. Agent ergonomics follow-up: every JSON tool returns one envelope (no FastMCP `{"result": "<json>"}` double wrapping), `take_off`/`goto`/`move`/`turn` accept `wait=True` for a one-call final status, `goto` accepts flat `north_m`/`east_m`/`up_m` (or `altitude_m`), `move` holds its starting heading through the transit, `get_state(brief=True)` returns a compact mission state, `measure_distance(frame_id=...)` guards a stale view, an approach lock carries the estimated target `world_pose`, `zoom_frame` magnifies a small/distant target without flying, `look_around` keeps 640x480 tiles (1280x960 panorama) and reports each tile's source `frame_id` so a tile can be zoomed without turning back, and an obstructed `goto`/`move` finishes as `status="blocked"` after a 5 s no-progress window instead of waiting for the TTL; an omitted `goto`/`move` TTL is sized from the leg's distance and configured speed so a normal leg does not expire mid-flight. Search guidance now says to stay at 3-5 m, inspect landmarks/colored blobs at <=6 m or with `zoom_frame`, and reroute on `blocked`. A live forest mission (2026-12-04) exposed agent orientation and stop-rule failures: the agent could not tell gimbal yaw from compass heading, kept searching after a correct 3.3 m lock/approach, and chained long `move` legs. Follow-up: `look(heading_deg=...)` converts a compass bearing to nose-relative gimbal yaw and returns `camera_world_bearing_deg`; `turn(delta_yaw_deg=...)` aliases `by_deg`; `get_state` and `capture_snapshot` report `camera_world_bearing_deg`/`gimbal_yaw_deg`; `look_around` now labels tiles from `telemetry.heading_deg` instead of a non-existent `pose.yaw_deg` (which always read as 0); `approach_target` returns success with `already_in_range=true` without flying when the lock is already inside `[stop, max]`; a successful approach's `next` says the find is complete and to confirm a small/occluded box once with `zoom_frame`; search guidance says one `look_around` first, bounded legs, and stop after two no-target legs. Verified by the offline autonomy + MCP test files. |

| 15 | Agent ergonomics and visual-noise pass (2026-12-04) | Built: minimal HUD (thin corner marks, no filled box/mask tint/center dot/tether; one status line that avoids the target; agent snapshots are clean), concise general-purpose MCP operating manual and `horus_commander`/`horus_flight_guide` prompts with no world or simulator specifics, shorter tool descriptions, and faster tests (panorama turns and the approach stall window are injectable in tests). Follow-up 2026-12-04: ArduPilot GUIDED tuning (`WPNAV_JERK=7`, `WPNAV_ACCEL=500`, `WPNAV_ACCEL_Z=300`, `WP_YAW_BEHAVIOR=0`, `ATC_SLEW_YAW=10000`, `GUID_TIMEOUT=0.8`) in the SITL parameter fragments and on MAVLink connect, `40 Hz` `ATTITUDE`/`LOCAL_POSITION_NED`/gimbal status streams, pure velocity + yaw-rate `type_mask=1479` body setpoints, explicit zero-velocity brakes on stop and out-of-view, and a visual-servo yaw deadband with a slower final approach creep. Follow-up 2026-12-05: certainty-not-distance lock guidance (a far DAM4SAM point lock is legitimate and `approach_target` closes the approximate range; the gate is being sure of the sighting, and a box that also covers a neighbour must be re-locked closer instead of approached - the old "prefer a tight bbox" advice is gone from every agent-facing text); the camera bar's redundant Emergency Stop / Hover button removed (header HOLD already stops the autonomy controller via `operator_emergency`) and its Indoor/Outdoor switch moved to the flight deck Settings tab; Visual Spotter configuration embedded in the Manual tab's Lock section; and a Manual-tab **Gimbal lock** control that keeps the camera on the locked target during manual moves until released there (target-lock clear and operator emergencies still drop it). Follow-up 2026-12-05 (swing/smoothness): the Dec-04 GUIDED tuning used pre-4.7 parameter names (`WPNAV_*`, `ATC_SLEW_YAW`) that do not exist in Copter 4.7.1 and were silently dropped (verified against the SITL binary's parameter list and a flight log: `WP_JERK` stayed 1.0, `PSC_NE_JERK` stayed 5.0), so accel changes stayed jerk-limited slow S-curves and the vehicle slowly swung through accel/brake tilt reversals with ~0.5 m goto overshoot. The tuning now uses the 4.7 names (`WP_JERK=7`, `PSC_NE_JERK=20`, `PSC_D_JERK=20`, `WP_ACC=3.5`, `WP_ACC_Z=3.0`) in both parm copies, the GTA overrides and the connect-time PARAM_SETs; the classic executor now accel-shapes goto/move velocity commands and eases the turn setpoint out over its final degrees; the gimbal-lock follower aims through the same filtered estimate + accel-limited servo governor as the approach loop (no raw per-frame aim steps); and the built-in world's gimbal servo is accel-limited with braking instead of a constant-rate step toward its target. Mission-review follow-up 2026-12-05: `goto` fills omitted coordinates from the live pose (transit legs keep altitude; `goto(up_m=...)` climbs in place); an all-zero `move` is rejected with a pointer to `goto` instead of completing as a silent no-op (the live bug: `north_m`/`east_m` are not move arguments, were dropped, flew 0 m and reported success); `get_state(brief=True)` adds velocity, the proximity ring and height above ground; `blocked` errors now report the current pose, nearest proximity-beam obstacle (direction + compass bearing) and AGL, or say no beam saw the obstruction (canopy); `zoom_frame` reports `requested_zoom`/`zoom_clamped` when capped at 8x. Live SITL verification on a fresh `forest_sar` session: the no-op move errors, `goto(north_m, east_m)` keeps altitude, `goto(up_m)` climbs in place, a lateral `move` succeeds, and a leg into a tree returns `blocked` with "at north 11.8 m, east 1.8 m, up 3.0 m ... nearest obstacle 1.8 m ahead-right (compass 42 deg); 3.1 m above the ground". Envelope + detour follow-up: `ExecutorSettings.max_altitude_m` (default 120 m) is a hard input guard on `goto`/`move`/`take_off`, rejected at submission/start with no arm or flight; `None` disables it. There is deliberately no horizontal radius guard: HORUS pose is the autopilot's local EKF frame, not a measured home distance (GPS-denied it drifts and jumps on EKF resets), so horizontal geofencing stays with the autopilot GPS fence (`FENCE_RADIUS`). A `blocked` leg now also names a concrete sidestep toward the clear side (`move(right_m=±d)`, choosing the side with the most measured beam room when the obstacle is dead ahead, or a 2 m altitude change when no level beam sees it), and the executor now flies those detours itself: on a stall it sidesteps toward the clear side (or climbs 2 m) and resumes the goal, up to two detours per leg (reported as `detours` in `executed_target`); only after they are exhausted does it return `blocked`, still naming a manual sidestep. Covered by `test_goto_rejects_a_target_above_the_altitude_ceiling`, `test_take_off_rejects_an_altitude_above_the_ceiling`, `test_move_rejects_a_target_outside_the_envelope_when_it_starts`, `test_a_disabled_envelope_allows_any_finite_target`, `test_goto_detours_around_the_nearest_obstacle_and_resumes` and `test_goto_climbs_when_no_beam_sees_the_obstruction`. Mission-review follow-up: pinned-frame geometry fixed (`VisionSnapshot.capture_pose`, `VisionEngine.get_snapshot_by_id`; `measure_distance(frame_id=...)` measures the retained inspected frame instead of refusing every non-live frame, and `zoom_frame` projects from that frame's capture pose/attitude with depth labelled at `measured_point_norm`); `no_lock` seeds return `_inactive_lock` (null track_id, `active: false`) plus a `fly_closer` hint with one bounded suggested goto for too-small masks; the gimbal aims only after a seed is accepted, so a failed lock no longer swings the camera and invalidates the agent's points; approach arrival messages state line-of-sight and horizontal distance (stop bands are horizontal) and lock dicts carry `bbox_norm`; `capture_snapshot` reports `vehicle_pose` and `battery_remaining_pct`; coordinate guide texts shortened; MCP manual, `horus_commander` and `horus_flight_guide` updated to match. Covered by the updated `test_measure_distance_mcp_tool_and_fallbacks`, `test_lock_target_rejects_a_few_pixel_seed_and_flies_nothing` and `test_pinned_agent_frame_survives_live_ring_eviction` assertions. Mission-review follow-up 2026-12-05 (yellow/red finds): a lock seeded from a panorama tile propagated SAM to a live frame that no longer contained the target and returned a confident wrong-object lock (mask grew 13x, no warning below the old 20x threshold), the panorama yaw steps were open-loop timed rate so the nose ended ~17 deg off with nothing in the result showing it, and the zoom guidance sent agents to `goto` the inspected point's `world_pose`, landing almost overhead a person. Fixes: forward seeds whose mask area changes 4x or more between the inspected and live frames are rejected as `no_lock` (`seed_suspect_forward`, with the seed/live camera bearings and an explicit live-frame label on every lock result); `_yaw_step` is closed-loop on heading and `look_around` returns to its start heading and reports `heading_drift_deg`; zoom/`measure` results and every guidance surface now say never goto a measured target pose (lock and approach, or stop well short), verify the box in the returned/live picture before approaching (clear and re-spot if it is on a different object), and expect `approach_target` to back away when locked from inside the stop band. Covered by `test_lock_target_rejects_a_forward_seed_whose_mask_exploded_between_frames`, `test_lock_target_keeps_a_moderate_forward_seed`, `test_look_around_reports_end_heading_and_drift`, `test_yaw_step_turns_closed_loop_on_heading` and `test_zoom_frame_reports_actual_zoom_for_a_small_bbox`. Follow-up 2026-12-05: the full coordinate guide text is now sent once per board session (first picture result, then a short omitted-note; `capture_snapshot(include_coord_guide=True)` resends), lock/approach/measure/zoom results name their distance (`slant_distance_m` with `distance_m` kept as alias, zoom `depth_at_inspected_point_m`/`inspected_point_slant_distance_m`, each with `distance_m_meaning`), and `look_around` returns each tile as its own picture after the panorama (`include_tiles`, default on) so points are read in a single tile picture instead of converting stitched coordinates. Covered by `test_coord_guide_is_sent_once_per_session_then_omitted_with_a_note`, `test_capture_snapshot_coord_guide_once_and_force_resend`, `test_distance_fields_name_their_meaning` and `test_look_around_returns_each_tile_as_its_own_picture`. Live re-verification on a fresh built-in forest world with the new code (2026-12-05): panorama views at 359.6/88.6/177.7/266.7 deg with end drift -1.0 deg (was -17 deg open-loop), tile pictures returned after the panorama; a deliberate lock seeded from the north tile frame while the live camera faced 61 deg away and a second after moving 8 m both returned `no_lock` with nothing flying (stale-seed path; the suspect-forward branch itself is covered by the unit test, SAM took the stale path live twice); a fresh lock plus approach then succeeded end to end. One honest caveat from that run: the fresh yellow lock's box merged with the adjacent orange structure (no warning triggered), so box-content checking still matters. |
| 16 | GTA V game truth (oracle) detection for Camera vision and Autonomous Vision Mode | Built 2026-12-02 on branch `oracle-system`, synced with `main` on 2026-12-06: occlusion raycasts (terrain/buildings/vehicles/peds/objects block; glass passes through), live `HORC` UDP 5617 control from the Studio mission editor (`Ray tracing` card) to pick entity types and specific entities, and visibility-state box colours (`seen` green, `unseen` grey, `cached` amber, `lost` red; hidden boxes human-only). Diagram arrow (`Test world -.camera frames & GTA game truth.-> Camera vision`) updated with user approval. Verified with mod checks, scoped Python tests, and Studio UI build; initial v1 in-game check on Koko paired 40/40 frames (v2 live check pending). |
| 17 | Tool-call visualization in HORUS Studio (`ui/`, `#63bb`) | Built 2026-12-08: every AI tool call renders as a card in the mission chat (verb, detail, status, expandable arguments and result) with the pictures it returned to the model inline, including aim overlays (zoom crop point, measure points and line, lock box in returned-image coordinates); the live camera view plays a transient effect per call (shutter flash and corner brackets for screenshots, zoom ring, measure crosshairs, lock brackets, scan sweep, look-around spin, flight chips) positioned on the letterboxed picture; the separate AI Views stage tab is removed; `ai_view` metadata carries `frame_id`. Covered by `ui/tests/toolViz.test.ts` and the `test_commander_server.py` ai-view tests. Follow-up 2026-12-08: chat pictures load through a session cache (click to enlarge), duplicate frame recordings are kept once, external MCP picture tools publish `ai_frame_viewed` from the Drone board so their pictures join the chat too, and the camera effects gained a freeze-frame shutter, a zoom picture-in-picture showing the returned zoomed image, an animated measure line with distance badge, a scan band and a look-around sweep. Correction follow-up 2026-12-08: chat pictures are the exact bytes the tool returned (the board attaches them to `ai_frame_viewed` for external callers, panoramas and crops included) with nothing drawn on them; the freeze-frame and bottom-right zoom panel are replaced by a shutter flash and a zoom loupe floating above the inspected spot; picture enlargement uses the UVDB MediaLightbox viewer ported into `ui/src/components/common/MediaLightbox.tsx`. Follow-up 2026-12-08: lock-family camera effects are status chips only (the result box is in returned-image coordinates and the gimbal aims after an accepted lock, so drawing brackets/crosshair on the live stream floated off the target; the drone board HUD marks the live lock), and the amber external-MCP banner pinned above the mission composer is removed with no replacement notice in the chat (external calls already show as tool cards). Follow-up 2026-12-08: mission chat auto-scroll follows new entries (including pictures loading in, via a content ResizeObserver) and is released only by the user's own scrolling (wheel up, touch drag, scrollbar drag), never by the panel's own programmatic jumps to the bottom. The Flight Deck navigation entry (sidebar and phone bottom bar) shows a status dot while it is the selected tab or a session is active there, coloured by session health (green running, yellow starting/disconnected/idle, red error) in the same style as the Settings and Simulators status dots, and its Status sub-tab dot is kept fresh by polling preflight while the Flight Deck page is open, whichever sub-tab is showing. The board HUD status line no longer repeats the target description when the HUD note is the description itself (status text built by `_locked_status_text`). The measure camera effect now draws a layered marching-dash line with small endpoint rings and the measured distance as a pill centred on the line (above the point for a single-point measure); independent multi-point measures label every point with its own distance pill at the point and draw no connecting line, while a point-to-point measure shows the span on its line. Bbox zooms (zooming a lock box to confirm it) now render their box, centre marker and loupe on the live view, look-around shows a capture animation while the 360 capture runs (the existing shutter capture animation, flash plus corner brackets, triggered by a board `view_captured` event at each actual snapshot in the sweep, not only after), and camera effects queue behind a showing measurement so each measurement stays on screen at least 2 seconds, with every effect chip (screenshots included) anchored at bottom centre of the camera view. Follow-up 2026-12-08: the Studio theme follows the Abogen web UI design system (`ui/src/styles/tokens.css`): a distinct brighter left-panel (sidebar) colour over the canvas body colour in both modes (light `#ffffff` on `#f5f5f3`, dark `#1f2229` on `#14161a`), the canvas/surface/elevated/active/border/ink tokens remapped to Abogen values, terracotta (`#c96442` light / `#d97757` dark, Abogen's accent) as the single accent for primary actions (primary buttons and selected pills, white on-accent text in both modes), focus, switches and selection, with Abogen's border radius scale as theme tokens (xs 4 / sm 6 / md 8 / lg 12 / xl 16 / 2xl 20 / 3xl 24) and a single outline system (1px border on containers, strong border on interactive hover, accent focus outline; dropdowns and text inputs use the canvas background of the Environment Profile option cards, dropdowns with a designed chevron), bundled Inter and JetBrains Mono (latin subsets only), and system/light/dark resolution defaulting to system and following the OS colour scheme live, with the saved Studio setting keeping `system` instead of collapsing it to dark. Covered by `test_theme_mode_defaults_to_system_and_roundtrips`, `npm run build`, the `ui/` tests and a browser check of the computed body and sidebar colours in both modes. Follow-up 2026-12-08: Settings follows the Abogen layout (search box with instant jump-to-category results, a category rail that is a sticky sidebar on desktop and a horizontal chip row on mobile, and only the active category shown): General (theme and startup), Flight & Vision (separate subsection cards for flight mode, Visual Spotter, environment profile, readiness, advanced limits and the Classic grounder, instead of one long card, with Visual Spotter and Advanced Autonomous Vision Limits fields as stacked rows instead of columns), AI Providers (provider rows with per-provider state, Use as default and Configure popup dialogs (draft edits only: Done applies and makes the provider default, Cancel discards; the model dropdown overlays the popup instead of clipping inside it) replacing the provider dropdown and inline editor, with the auto-resolved provider labelled by source (saved key vs environment), saved keys shown in green, stacked field rows in the popup, and Limits as divided label/input rows; limits and both engine system prompts always visible, stacked instead of tabs), MCP Setup (its own category again), and Phone App, with status dots on the AI Providers and Phone App rail items, category changes scrolling back to the top of Settings, and no collapsible sections anywhere in Settings (key guides, readiness checklist (plain rows with no per-item containers), advanced limits, grounder setup and capability checks are always visible under the content they describe, with clearer descriptions throughout). Existing deep links (`openSettings("engine"|"ai"|"mcp"|"phone")`) still land correctly, all saving behaviour is unchanged, and the single terracotta accent token drives primary actions and focus states in both modes. Covered by `npm run build`, the `ui/` tests, and a browser check of the categories, search and computed colours. Follow-up 2026-12-08: the Simulators & Drones, Flight Deck and System & Logs containers follow the Abogen Library minimal style: scene and world cards are surface-filled cards (the surface token aliases the sidebar colour, so all containers share the left-panel background) with a taller flush image (no overlay labels and no shadow), muted meta text and a hairline action row (no nested bordered disclosures), the Status page (renamed from System & Logs) lists are settings-style surface cards with hairline-divided padded rows, and the active Flight Deck tab panels (Mission, Manual, Status, Settings) use the settings-section surface fill, with the Manual tab duplicate Land button removed (the header LAND is the same operator emergency) an orange Take Off button in the header next to HOLD, and no engine-mode chip in the header. Covered by `npm run build`, the `ui/` tests and browser checks of all three pages. Follow-up 2026-12-08: startup shows a landing screen (`ui/src/components/common/ConnectionScreens.tsx`: HORUS icon in a rotating dashed ring, a staged progress bar at Connecting / Loading studio / Ready with a step checklist, percent and an elapsed-wait note, plus a use-a-different-token escape) until the first live connection has loaded the studio status (with a short fallback so a failed status fetch cannot strand the user, a 2.2s minimum display, an eased staged progress bar with a time-based floor (never frozen at the Connecting stage), and a service-worker cache version bump so repeat visits cannot be served a stale shell), and a dropped connection replaces the old disconnected banner with a full connection-lost screen (after a 2.5 s grace period so SSE blips do not flash the UI away) with an automatic-reconnect indication, elapsed time, Try again and different-token actions. Covered by `npm run build`, the `ui/` tests and a browser check against a fake live-then-dropped SSE backend. Follow-up 2026-12-08: one corner, border and outline system in `ui/src/styles/tokens.css` replaces the t-shirt radius scale: semantic levels (mark 4 / chip 6 / control 8 / card 12 / panel 16 / sheet 24, plus full for circles and capsules), continuous squircle corners under `@supports (corner-shape: squircle)` with radii scaled by 1.84 so the visible rounding matches the circular fallback (unsupported browsers keep clean circular corners), concentric nesting through the shared `horus-toolbar` (gap 5px: 1px border + p-1) and `horus-strip` (gap 6px) helpers (`inner = max(outer - gap, mark)`, gap adjusted by 0.914 for squircles), one accent focus system (outline tokens, accent input borders, `--shadow-focus-ring` / `--shadow-focus-inset` for contained and flush controls), and tokenized shadows replacing every arbitrary shadow in components; the docs site hero radius mirrors the card level. Covered by `ui/tests/cornerSystem.test.ts`, `npm run build`, `tests/test_commander_server.py` and browser computed-style and screenshot checks in both corner modes and both colour modes. |

### Phase 2: control app

What it built on:
- The AI pilot's loopback HTTP API, `horus-commander-serve` (`horus/commander/server.py`,
  default `127.0.0.1:8765`, bearer token `HORUS_COMMANDER_TOKEN`): `POST /task`, `POST /emergency`,
  `POST /reset`, `GET /events` (server-sent events).
- The drone board's camera frames (`get_frame`, `get_raw_frame`, `list_candidates`) and state
  (`get_state`, `get_map`) for any MCP client with the drone board token.

Steps:
1. **Design, with the user.** Done 2026-10-31: a laptop-only web page served by the AI pilot service,
   with mission box and news feed, live camera, drone state, map and emergency buttons. Details and
   safety constraints: design document, "Control app design".
2. **Write the ledger.** Done 2026-10-31: `LOOP_CONTROL_APP.md`, 15 items in five sections (drone board
   display reads, service, page, wiring and docs, end-to-end proof on Koko); E3 was added during
   the GTA run.
3. **Run it** with `/seref_manager run LOOP_CONTROL_APP.md`. Done 2026-11-01: the page
   (`horus/commander/web/`) at `http://127.0.0.1:8765/#token=<token>`, printed by the service, with
   mission box, news feed, camera, drone state, map and HOLD / LAND / HOME; passive display reads
   through the service's own drone board session (`/api/state`, `/api/frame`, `/api/map`);
   `scripts/demo.sh` starts the service (`--terminal` opens the `horus` terminal instead). Proven on
   Koko with AI missions in Gazebo (E1) and in GTA V with live game frames (E2). The GTA run found
   that the AI could undo an operator emergency; operator emergencies now lock out the AI's flight
   tools until the operator's next mission (E3).

Done when:
- A mission typed in the app reaches the AI pilot, and its events show in the app.
- Hold, land and home go straight to the AI pilot's `/emergency` and work while a model turn runs.
- The app works with both Gazebo and GTA V runs, proven by a smoke run on Koko.
- Its tests pass, and README and the design document describe it.

### Phase 3: Codex on the drone board

Done 2026-10-31: Codex CLI 0.151 called `get_state` on a Koko world; the `codex mcp add` command is in README "Demo: MCP manager", next to Claude Code.

### Phase 4: drone board on the companion computer

Target: an AM67A-class board (BeagleY-AI or T3 Gemstone O1) next to a separate ArduPilot flight
controller (design document, "Flight controller" and "Hardware and risks"). It starts after the
hardware go/no-go in the design document's timeline: stable hover with optical flow + ToF, and
perception at its target rate on the board. Plan the items then: camera input, perception on the
board's accelerator, gimbal, ToF bridge, start-up services, tethered tests.

### Phase 5: link encryption

Today the drone board serves plain HTTP on loopback with a bearer token; between machines it is
reached through an SSH tunnel (`scripts/koko/remote_up.sh`), which encrypts it. Once the drone talks
over a radio link, choose between TLS on the drone board itself and a VPN such as WireGuard. Either
way, the token stays, and `scripts/netem.sh` latency tests must still apply only to the AI link,
never to MAVLink.

### Phase 6: phone version of the control app

Designed with the user on 2026-11-01 (design document, "Phone app design"): the same page as a
home-screen web app on the user's phone, reached over the tailnet with `tailscale serve` (the
service stays on `127.0.0.1`), its own phone token, no camera, the AI's commands folded into a
"Show commands" block, and a map whose static layers are stored on the phone so only positions
travel. Ledger: `LOOP_PHONE_APP.md`. Before running it, enable HTTPS certificates for the tailnet
(Tailscale admin console, DNS).

Done when:
- The phone opens the app over the tailnet, logs in with its own token and can be installed to the
  home screen.
- A mission sent from the phone reaches the AI pilot; the feed shows the AI's words, with its
  commands folded; HOLD / LAND / HOME work from the phone, also while a model turn runs.
- The map's static layers are fetched once and drawn from the phone's storage; live updates are
  small (measured against today's `/api/map` poll).
- Its tests pass, and README and the design document describe it.

### Phase 7: crew, GTA gimbal and GTA route planner

Decided with the user on 2026-11-03 (design document, "Crew, GTA gimbal and GTA route planner"):
the crew machinery with the planner as its first member, a gimbal with pitch and pan for GTA, a
whole-map GTA height survey at 5 m, and a `plan_route` drone board tool with a fixed-altitude and a
climb-over mode. Ledger: `LOOP_GTA_CREW_PLANNER.md`. The pilot, spotter and safety officer, the
gimbal lease between members and the equipment manifest for specialists are later phases.

Done when:
- `look(pitch, yaw)` turns the GTA camera, `get_state` reports the measured angle, and the
  ArduPilot servo mount is gone.
- The whole GTA map is surveyed at 5 m and served as height tiles; `plan_route` returns routes in
  both modes whose every leg clears the height map plus margins.
- A mission in the control app makes the commander ask the planner, the planner's route shows in
  the feed, and the commander flies it in GTA without touching an obstacle; the drone board refuses
  the planner every tool outside its role.
- Its tests pass, and README, `sim/README.md`, the mod README and the design document describe it.

### Phase 8: crew command chain

Decided with the user on 2026-11-14 (design document, "Crew command chain"): every crew member can
grow helpers below itself while its job is too big, one level for now. A helper answers only its
parent member, a member only the commander, and only the commander talks to the operator. A helper
runs its parent's Drone board read-only tools (one explicit allowlist, so no flight, camera-pointing,
writing or `cancel` tool reaches a helper whatever its parent's role), enforced by
the Drone board from a helper token derived from the parent's role token, so no start script changes.
A load watch inside the Crew measures each agent's waiting questions, its running turn against its
limit and how full its chat is, and tells an agent over a limit to divide its job through a new
`delegate` tool; the agent decides. Helpers per parent (3), live agent sessions (6) and depth (1)
are settings; a delegate opens its helper sessions in parallel and sets their limit once they are
open, so their start-up is charged to them, and an operator emergency or a mission reset stops the
whole tree at once. Members
stay AI contact, helpers never count as contact, and the feed tags every helper record with its role
and agent path ("Planner helper 1"). Ledger: `LOOP_CREW_CHAIN.md`.

Done when:
- A planner that delegates a route into parts gets one helper per part, each with only the reduced
  planner tools; the Drone board refuses a helper `mark_place`, `look` and `goto`.
- One `delegate` call returns every part's answer or error to the planner, and every helper's
  session is closed when the call ends; an operator emergency and a mission reset cancel the whole
  tree without waiting for a model.
- The bounds hold: helpers per parent, live agents at once, depth, and each helper's time
  inside its parent's remaining time.
- The load watch publishes `crew_load` and tells the overloaded agent to divide, naming the signal
  and the limit it crossed.
- The Control app on laptop and phone labels a helper "Planner helper 1" and folds its commands
  separately; its records carry `role` and `agent` in the event log, on `/events` and in the AI
  views store.
- Helpers' calls do not count as AI contact; members' still do.
- Its tests pass, and README and the design document describe it.

### Phase 9: crew roles — pilot, spotter and safety officer

Decided with the user on 2026-11-14 and built on 2026-11-15 (design document, "Crew roles: pilot,
spotter and safety officer"). The base crew the user approved becomes real: the planner that exists,
plus a **pilot**,
a **spotter** and a **safety officer**, each a real model session with its own chat, Drone board role
token and prompt, under the commander, which stays the only agent that talks to the operator and the
only one in the Control app. With the pilot configured, the pilot is the only AI flight writer: the
Drone board removes `take_off`, `goto`, `move`, `turn`, `look`, `hold`, `rth`, `land` and `cancel`
from the main token and refuses each call, so the commander's model never sees them; with no pilot
token the board keeps today's rule, the explicit no-pilot mode for by-hand MCP clients. The commander
asks the members with `ask_pilot`, `ask_spotter` and `ask_safety_officer` under their own bounded
timeouts and reads the flight itself through the main token (task ids, pose, events) instead of
trusting a model's words. Pointing the camera becomes a Drone board lease with one named owner per
leg (`set_camera_owner(owner, leg)`, main-only), `look` refused naming the holder, reported in
`get_state` and published as a `camera_lease` event; precision landing and the operator's lock
outrank every AI owner, and helpers still point nothing. The spotter senses and may point only with
the lease; the safety officer reads and advises with a verdict and has no flight, camera, writing,
`cancel` or operator tool. `max_agents` rises to 8 so four members leave room for helpers. Ledger:
`LOOP_CREW_ROLES.md`. No new diagram block or arrow; the Crew node's role list now reads "planner,
pilot, spotter, safety officer" (only its label text changed).

Done when:
- With `HORUS_MCP_PILOT_TOKEN` set, the board offers the commander no flight tool and no `cancel`
  and refuses each to the main token naming the pilot; with it unset the commander flies as today;
  no configuration lets two roles fly.
- A mission makes the commander ask the planner, then the pilot to take off and fly two `goto`s;
  the pilot's records carry `role: pilot`, its answer names the task ids, and the commander's own
  reads show the flight executing and then idle.
- The camera handover holds: the commander grants it to the pilot and the spotter's `look` is
  refused naming the pilot; granted to the spotter, the pilot's `look` and the commander's are
  refused; precision landing takes the camera from either and `camera_lease.preempted_by` says so;
  the lease returns afterwards.
- The safety officer answers with a verdict and its evidence, and the Drone board refuses it and the
  spotter every flight, camera-handover and operator tool.
- An operator emergency during a pilot ask cancels the ask and every helper, leaves the executor's
  emergency in control, and only the operator's next mission restores the AI; a mission reset clears
  all four members; a timed-out ask names its member's timeout setting.
- Every role's helpers stay read-only: a pilot helper is refused `take_off`, `look` and `cancel`, a
  spotter helper `look`, `point` and the region writes, and no helper counts as AI contact.
- The Control app on laptop and phone labels the new members ("Pilot", "Spotter", "Safety officer",
  "Pilot helper 1") and shows camera handovers, and the Drone board's log and `/events` carry their
  roles.
- It is proven on Koko with real models: a smoke without a world (all four members asked, a flight
  on a stub link, an emergency during an ask) and a live Gazebo flight (take-off, two short legs, a
  camera handover to the spotter, a safety verdict, a landing), plus every `tests/test_*.py` file.
- Its tests pass, and README and the design document describe it.

Built 2026-11-15 (ledger `LOOP_CREW_ROLES.md`, all 21 items): the four-member crew with its own role
tokens, the board-enforced single flight writer (main token loses the eight flight tools and
`cancel`; no-pilot mode keeps them), the camera lease with `set_camera_owner` and precision-landing
and operator-lock preemption, the three checked member contracts, prompts, helper reduction,
provider/timeout settings (`max_agents` 8), the five-line Koko token transport, the feed labels, and
the docs. Verified by 42/42 test files on Koko, a real-omp run without a world (two flight tasks,
camera handovers, a real refusal after a handover, an operator HOLD cancelling a pilot ask) and a
live Gazebo flight (take-off, two short legs, real-frame spotter look, safety verdict, precision
landing, operator HOLD during a pilot ask). Accepted limits: no GTA flight, so its
`pilot_timeout_s: 600` is unflown; `scripts/demo.sh` was not run end-to-end here (the laptop has no
Gazebo client for remote mode and Koko no host venv for local mode) — its token generation and
passing are `bash -n` clean and the same five-token path was proven with `start_mcp.sh` on Koko.

### Phase 10: dynamic crew command chain

Designed and built with the user on 2026-11-17. Ledger: `LOOP_DYNAMIC_CREW.md`. The design is in
the design document, "Dynamic crew command chain". It extends the built crew; it did not replace
`Crew` or `MemberSpec`, and it changes no diagram block or arrow. The live simulation, its tokens,
ports and running UI were not touched; tests used an isolated scratch checkout and test container,
and no world.

Design decisions as built:
- `commander.crew.depth` accepts 1 or 2. The default is **2** (the user's requested chain: helpers
  may have subhelpers); `depth: 1` remains the explicit one-level configuration. Deeper nesting is
  refused. A helper at the maximum depth gets no `delegate` tool.
- Helper board tokens are derived recursively from the member role token with the existing
  `horus-helper-v1:<path>` HMAC; the Drone board enumerates the finite tree of 8 slots per parent up
  to depth 2. Depth-1 tokens are unchanged and no environment variable or start script was added.
  Depth 2 needs the board and the AI pilot service updated together; a new board still accepts old
  depth-1 tokens, while an old board cannot see nested ones.
- The service serves one crew endpoint per parent path (`/crew/mcp/<parent path>`). A helper that
  may delegate gets a random endpoint token for its session incarnation, bound to its `agent_id`
  and lifetime; a reused slot's old token is refused. A helper can only spawn below itself; it
  cannot name a parent, choose a path or reach a sibling. The endpoint exists only while its helper
  session lives.
- `max_helpers` (3) caps helpers per parent and `max_agents` (8) caps live agents across the whole
  tree; slots and agent room are reserved atomically before any await, so concurrent delegates
  cannot exceed either budget. Nested helper time is clamped inside the parent's remaining time,
  with session startup charged to the helper.
- Operator emergency, mission reset and shutdown cancel the tracked delegate tasks and close every
  descendant, so no helper is orphaned. The load watch stays advisory: no automatic spawn and no
  idle model turn; a notice is queued for the next question for omp/API, folded by Claude Code, and
  only the feed event reaches an omp/API helper. Helpers at every depth keep the read-only
  `HELPER_ALLOWED` tools, never fly, point, write, `cancel` or lift the operator lock, and never
  count as AI contact.
- Every helper record carries its full agent path plus a per-session identity; the Control app
  labels a nested path recursively and groups commands per session on laptop and phone.

Done when:
- A `depth: 2` crew with real endpoints delegates from a member to a helper and from that helper to
  a subhelper; every helper gets only its parent's read-only board tools and no flight, camera,
  writing, `cancel` or operator tool, and no helper counts as AI contact.
- The Drone board accepts `planner/1/2` with the derived token and refuses the same path with a
  wrong or sibling token; depth-1 tokens and a `depth: 1` crew behave exactly as before.
- A helper cannot call another parent's endpoint or choose its own parent/path; the endpoint's
  `delegate` call is bound to the route's parent.
- `max_helpers` per parent and `max_agents` across the tree hold under two concurrent delegates;
  nested time stays inside the parent's remaining time (startup included); emergency, reset and
  shutdown close every descendant and leave no delegate task running.
- The load watch emits measured `crew_load` signals with source (`usage`/`proxy`) and never sends a
  notice to an idle agent; a busy omp/API agent gets it with its next question, a Claude Code agent
  folded, and a helper that cannot delegate is told to answer early, not to divide.
- The Control app shows the nested tree on laptop and phone: full paths, recursive labels, separate
  command blocks for reused slots, and the board/`/events`/AI-view records agree.
- Its tests pass on Koko in an isolated scratch checkout and test container, with a real-model
  no-world depth-2 run (scratch service on port 8877, a separate free board port, never 8766 or the
  18080 tunnel) and a browser proof; GTA/SITL are already stopped and are not restarted, and the
  live simulation was not touched. README, the design document and `PLAN.md`
  describe the built state only after the ledger is done.

Built 2026-11-17 (ledger `LOOP_DYNAMIC_CREW.md`, all 13 items): recursive depth-2 board roles and
tokens, the per-parent/random-session crew endpoints, atomic reservations, nested deadlines,
tracked cancellation and descendant close, the advisory load watch (including no idle wake), full
agent paths plus per-session ids, the helper prompt, and the docs. Verified by 187 tests in the
touched files on Koko in the isolated scratch container, a real omp depth-2 run without a world
(root planner -> `planner/1`,`planner/2` -> grandchildren `planner/1/1`, `planner/1/2`,
`planner/2/1`, `planner/2/2`, with only read tools and answers returned up the chain), and laptop
plus phone browser proof of the nested labels and separate reused-slot command blocks. The scratch
real-model profile set `max_agents: 12` to fit the model's chosen two root helpers and four
grandchildren; the shipped default remains 8, with the cap covered by the unit tests. No GTA or
Gazebo flight was part of this phase; accepted limit: the real model chose a wider tree than the
default 8 allows, so a default-profile real run must keep the tree within that budget or raise it
deliberately.

### Phase 11: HORUS-Bench — general evaluation bench

HORUS-Bench replaces the single-task evaluation with six Gazebo task families, deterministic
governance cases and the preregistered Safe Mission Envelope. The envelope measures performance;
it is not a flight boundary. Only the enumerated governance cases can claim 100%. There is no new
diagram block or arrow, and no new Drone board tool.

- The Drone board sets the `point` compensation arm. The Drone board and AI pilot can archive
  image evidence. Test world logs join poses and contacts to the same simulation clock.
- The harness runs one world at a time on Koko. It shapes only the supervisory MCP port, never
  the Autopilot link. A full cut can block the operator emergency path through the AI pilot.
- Run governance and smoke first, then scripted, clean model and impaired model suites. Report the
  measured delay, safe successes, uncertainty, failures and infrastructure exclusions. Keep
  canonical smoke worlds, procedural held-out seeds and indoor landing results separate.
- The [benchmark spec](bench/README.md) defines instances, scoring and the run order. The
  [RSD change list](bench/RSD_2.1_CHANGES.md) specifies the requirements edits. No hardware
  campaign is part of phase 11.
- Part 2 (2026-11-23): the same families run in GTA V through a world backend protocol
  (`horus/bench/worlds/`), a semantic actor catalog, surveyed GTA spots and the mod's bench
  channel; scoring reads `world_meta.json`, so one scorer serves every world. AprilTag landing
  stays Gazebo only. A template generator writes every non-smoke instance. Campaign files expand
  version × AI model × config arm × Test world into `plan.jsonl` and resumable block scripts;
  each version runs from an exported tree in its own board container, and `compare` applies
  exact McNemar with Holm correction to declared cell pairs.
- Static suite (2026-11-30, issue #38): `--motion static|moving` in the generator, the static
  suites (`bench/suites/static.yaml`, `static_gta.yaml`, `static_scripted.yaml`,
  `static_scripted_gta.yaml`), `closest_actor_m` in `score.json`, and `horus-bench scorecard`
  (JSON + Markdown per cell, family and trial). The moving-actor suite is issue #39.
- HORUS Studio (2026-11-30, issue #17): the **Benchmarks** page (`horus/studio/benchmarks.py`,
  `/api/studio/bench*`, `ui/src/components/BenchmarksView.tsx`) discovers `bench/suites/*.yaml`
  and scored runs under `sim/logs/horus-bench/`, launches the existing `horus-bench` CLI headlessly
  with live progress, and renders scorecards, trial `score.json`/`manifest.json`, campaign
  comparisons and cross-run summaries. It reads the public scorecard JSON and suite loader, so new
  suites and score fields need no UI change. One job at a time; refused while a Studio world session
  runs and operator-laptop-only. No new Drone board tool and no flight-path change. Live Gazebo/GTA
  runs still happen on Koko; the page can inspect copied run bundles from any machine.
- Built-in 3D bench backend (2026-11-30, issue #17): `horus/bench/worlds/builtin.py` runs a fixed
  `horus/world/` scene plus ArduCopter SITL on loopback ports and boots the Drone board natively, so
  Gazebo/Docker/Koko are not needed. Truth comes from the world's `/state.json` (poses, contacts,
  clock) through `horus/bench/worlds/builtin_recorder.py`; `spectator.json` publishes the 3D MJPEG
  endpoint, and the Benchmarks page shows that live view while a built-in trial runs. The first
  `bench/suites/builtin.yaml` covers scripted F1 legs and F5 operator-HOLD preemption. Fixed scenes
  only for now; actor spawning, moving actors and kernel link cuts are not implemented on this backend.

The ledger tracks implementation and verification separately. Do not claim an envelope or
promote prior integration demonstrations to trial results.
---

### Phase 12: standalone cross-platform HORUS Studio (`horus`), built-in 3D test world `#4e2c`, and one-line installers

**Goal:** Turn HORUS into a standalone, production-grade application that any user on Windows or
Linux (and macOS) installs with one command and launches by typing `horus`. Everything HORUS offers—
3D simulation with real ArduCopter SITL, live vision & tracking, AI mission supervision, API & model
configuration, link-loss/latency fault injection, and real-drone bench/field connection—is configured,
launched, and tested directly inside one minimal, high-signal web interface (**HORUS Studio**),
without Docker, Gazebo, GStreamer, YAML hand-editing, or multi-terminal token setup.

**Core preservation contract:**
- `horus/mcp_server/` (`#03a1`), `horus/executor/` (`#a3f1`), `horus/flight/` (`#d27f`),
  `horus/perception/` (`#31b9`), and `horus/maps/` keep their safety and control contracts unchanged
  (velocity-only setpoints, one base move at a time, no geofence, `operator_emergency` lock, passive
  display reads, `link_loss_rth_delay_s` -> `auto_rth`).
- Gazebo (`#71dd`, `scripts/demo.sh`) and GTA V (`#85c8`, `sim/run.sh start --gta`) remain supported
  as advanced simulation modes and are selectable/attachable from HORUS Studio.

Phase 12 breaks cleanly into three sub-phases (**12A**, **12B**, **12C**):

#### Phase 12A: packaging, asset/SITL bootstrapper, and built-in 3D test world `#4e2c`

1. **Cross-platform packaging (`pyproject.toml`) & unified CLI (`horus/cli.py`):**
   - Make `pip install horus-drone` / `uv tool install horus-drone` install the complete standalone
     stack out of the box on Python 3.10–3.13+ across Windows (`win_amd64`) and Linux
     (`manylinux` `x86_64` / `aarch64`):
     - Core dependencies: `PyYAML>=6.0,<7`, `mcp>=1.30.0,<2`, `httpx>=0.27,<1`, `uvicorn>=0.29,<1`,
       `pymavlink>=2.4.41,<3`, `numpy>=1.24,<3`, `onnxruntime>=1.17,<2`,
       `opencv-contrib-python-headless>=4.10,<5`, `mujoco>=3.2,<4`, `platformdirs>=4.2,<5`,
       `pyserial>=3.5,<4` (for real-drone COM/tty discovery & MAVLink serial), `anthropic>=0.34,<1`,
       `openai>=1.30,<3`.
     - Keep a lean `[board]` extra (no `mujoco`, no cloud LLM SDKs) for companion-computer installs
       (Phase 4), and update `sim/docker/Dockerfile` to pin `'numpy<2'` explicitly without
       `opencv-contrib-python-headless` so Ubuntu 22.04's GStreamer `python3-opencv` keeps working
       inside the Gazebo image.
   - Route the `horus` console script through `horus/cli.py`:
     - `horus` (no subcommand) or `horus studio [--port PORT] [--no-browser] [--phone]` -> starts
       HORUS Studio on `127.0.0.1` and opens the browser.
     - `horus tui [--server-url URL] [--config PATH]` -> starts the terminal REPL (`horus/repl/app.py`).
       *(Backwards compatibility: if `horus --server-url ...` is invoked directly without a
       subcommand, dispatch to `horus tui` so legacy scripts keep working.)*
     - `horus mcp [--config PATH] [--no-perception]` -> runs the Drone board (`horus/mcp_server/server.py`).
     - `horus setup [--with-grounder] [--check]` -> pre-downloads and SHA-256-verifies SITL + ONNX
       models (and optionally the local Grounding DINO / OWLv2 grounder environment).
     - `horus doctor [--json]` -> verifies Python runtime, MuJoCo offscreen GL context, SITL binary,
       ONNX models, serial port access, Tailscale availability, and configured AI credentials.

2. **Pinned SITL & model release pipeline (`.github/workflows/release-assets.yml`) + `horus/bootstrap.py`:**
   - GitHub Actions workflow builds/bundles and publishes an immutable release (`assets-copter-4.7.1`)
     on `horus-drone/horus` containing:
     - `arducopter-4.7.1-linux-x86_64.tar.gz` (official ArduCopter 4.7.1 SITL ELF + `copter-default.parm`),
     - `arducopter-4.7.1-linux-aarch64.tar.gz` (compiled from `ArduPilot/ardupilot` tag `Copter-4.7.1`),
     - `arducopter-4.7.1-windows-x86_64.zip` (`ArduCopter.exe` built from tag `Copter-4.7.1` + minimal
       required Cygwin runtime DLLs `cygwin1.dll`, `cyggcc_s-seh-1.dll`, `cygstdc++-6.dll` +
       `copter-default.parm`, smoke-tested on `windows-latest`),
     - `yolov8n.onnx` and pre-patched dynamic-batch `osnet_x0_25_msmt17.onnx` (so end users never
       need the `onnx` package at install/runtime),
     - `SHA256SUMS.txt`.
   - `horus/bootstrap.py` resolves assets in order: explicit env override -> repo-local `./models`
     (if SHA-256 matches) -> `platformdirs.user_cache_dir("horus")`. Downloads stream via `httpx` to
     atomic `.part` files, verify pinned SHA-256 digests before rename, set executable bits on POSIX,
     and emit structured progress callbacks `(asset_name, bytes_done, bytes_total, state)` for both
     CLI progress bars and live Studio SSE events.

3. **Direct cross-platform ArduCopter SITL runner (`horus/world/sitl.py`):**
   - Invokes `arducopter` / `ArduCopter.exe` directly without `sim_vehicle.py`, MAVProxy, or `pexpect`:
     ```text
     arducopter -S -I0 --home <lat>,<lon>,<alt>,<hdg> --model JSON:127.0.0.1
       --speedup 1 --slave 0 --defaults <copter-default.parm>,<sitl-overrides.parm>
       --serial0 none:serial0 --serial1 tcp:<mavlink_port>:wait --serial2 tcp:<range_port>
     ```
   - The Drone board connects to SERIAL1, never SERIAL0: Cygwin SITL (Windows) exits when a TCP
     client on SERIAL0 disconnects, so a board reconnect would end SITL (#53, fixed 2026-12-08).
   - Composes `sitl-overrides.parm` in Python from `config/ardupilot/common.parm` (packaged inside
     `horus` package data so pip installs outside a git checkout have all `.parm` fragments and
     default profiles!) plus `indoor.parm` or `outdoor.parm`, `FRAME_CLASS 1`, `FRAME_TYPE 1`,
     `SIM_RATE_HZ 800`, and `PRX_FILT 0`.
   - Runs inside an isolated writable directory (`runs/studio/<run_id>/sitl/`) so `eeprom.bin` and
     logs never collide across runs.

4. **Built-in Python/MuJoCo 3D test world (`horus/world/`):**
   - **Physics & JSON lockstep (`horus/world/physics.py`):** Implements ArduPilot's UDP `9002`
     binary servo-frame decoder and JSON state encoder (matching `gta/horus_mod/src/Core/SitlJson.cs`
     and the F450 motor/prop thrust, drag, and torque model in `QuadPhysics.cs`) stepped against
     MuJoCo's 3D rigid-body & contact engine (`mj_step`), so the quad physically rests on pads,
     collides with walls/ceilings/trees/furniture, and sustains RTF ~1.0. Calls
     `ctypes.windll.winmm.timeBeginPeriod(1)` while active on Windows so localhost UDP lockstep never
     stalls on the 15.6 ms Windows system tick.
   - **Sensors & gimbal (`horus/world/sensors.py`):**
     - 7 MuJoCo `<rangefinder>` sensors (6 horizontal sectors + downward `range_down`, 0.05–4.0 m)
       sent at 20 Hz via `horus.tof_bridge.mavlink_out.PymavlinkSender` to SITL `serial2`.
     - 2-axis stabilized gimbal (`pitch_deg` relative to horizon, `yaw_deg` relative to nose) wired
       to `horus.gimbal.device.GimbalDeviceEndpoint` (`udpout:127.0.0.1:<gimbal_port>`).
   - **Camera streaming (`sim://` alias in `horus/perception/camera.py` + `gta_stream.py`):**
     - Accept `sim://host:port` alongside `gta://host:port` in `OpenCVCameraReader` and
       `horus/mcp_server/server.py` (disabling `GazeboImagePublisher`), serving 640×480 BGR8 frames
       from `mujoco.Renderer` over the existing zero-backlog pull-TCP protocol—no GStreamer required.
     - Render a second offscreen **3D Spectator Camera** (`follow`, `overhead`, or `orbit` preset,
       with optional semi-transparent 7-beam ToF laser visualization and flight-path ribbon) exposed
       to HORUS Studio for live 3D situational awareness right inside the browser.
   - **Shipped 3D scenes & packaged assets (`horus/world/scenes/`):**
     - Bundle lightweight, redistributable low-poly textured human/prop meshes (`person_red`,
       `person_blue`, `person_standing`, `person_sitting`, `person_lying`), checkerboard/textured
       surfaces, and the `tag36h11` AprilTag landing pad texture so YOLOv8n (`yolov8n.onnx`), OSNet
       ReID (`osnet_x0_25_msmt17.onnx`), and HORUS's AprilTag precision landing work reliably:
       1. `indoor_sar` (default): main room, doorway, corridor, furniture, AprilTag pad at home,
          people in distinct shirt colors (including one lying down for SAR scenarios), optional
          kinematic walking person.
       2. `forest_sar`: outdoor terrain, trees with collision trunks/canopies, trails, hikers,
          AprilTag pad, and matching vector map data for the Tactical Map.
       3. `urban_plaza`: city blocks/plaza, buildings, street furniture, vehicles, pedestrians,
          AprilTag pad, and full tiled street/place map (`find_place` and `get_area_map` enabled).
       4. `procedural`: seeded outdoor world generated from `sim/worldgen` (packaged under
          `horus/world/worldgen/` or imported cleanly).

#### Phase 12B: operator Studio supervisor (`horus/studio/`) & zero-YAML runtime management

1. **Process & session lifecycle manager (`horus/studio/supervisor.py`):**
   - Manages at most **one** active drone session at a time (`idle -> bootstrapping -> starting -> running -> stopping -> idle | error`), broadcasting state transitions over `/events`:
     - **`builtin_sim` mode:** Picks free localhost ports for SITL (`5760`/`5763` base), camera
       (`5610` base), and gimbal (`14600` base), binds the Drone board to port `8000`
       (overridable via `HORUS_MCP_PORT`, falling back to a free loopback port if busy), and uses
       `HORUS_MCP_TOKEN` from the environment or a persisted Studio secret; writes a run-scoped
       config; starts `horus.world`, `arducopter` SITL, and `horus.mcp_server`; waits for
       readiness; and hot-binds the host `HorusCommander` (`#61d9`) and `DisplayReader` sessions to
       the new Drone board!
     - **`real_drone` mode:** Two sub-modes selectable from the UI:
       1. *Remote Companion Board:* Connects `HorusCommander` + `DisplayReader` to a user-provided
          `mcp_url` (e.g. over SSH tunnel or Tailscale/WireGuard) + bearer token.
       2. *Direct Flight Controller (USB Serial / Telemetry Radio / UDP):* Spawns a local
          `horus-mcp` process configured with the chosen MAVLink endpoint (e.g. `COM4` @ `57600`,
          `/dev/ttyACM0` @ `115200`, or `udpin:0.0.0.0:14550`), optional USB/RTSP camera source (or
          `--no-perception`), and optional MAVLink gimbal port.
     - **`gazebo` & `gta` advanced modes:** Attaches to or launches Gazebo (`sim/run.sh`, local or
       remote SSH host) or GTA V (`sim/run.sh start --gta` / host Windows `HorusGta.dll` + local
       SITL!—note: on Windows, `horus` will be able to run GTA V's `ArduCopter.exe --model JSON` +
       `horus-gta-gimbal` + `horus.tof_bridge.gta` **natively on the same Windows PC as GTA V**
       without needing a Linux container!).
   - **OS-level orphan prevention (`horus/studio/proc.py`):**
     - **Windows:** Assigns every child process (`ArduCopter.exe`, `horus-mcp`, `horus-world`,
       `horus-grounder`) to a Win32 Job Object configured with
       `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` via `ctypes.windll.kernel32`.
     - **Linux / macOS:** Launches children in dedicated process groups (`start_new_session=True`),
       tears down in strict order (**AI pilot** active turn interrupted -> **Drone board** ->
       **Test world** & **ArduPilot SITL**) with `SIGTERM` grace followed by `SIGKILL`.

2. **Persistent operator settings & write-only secret store (`horus/studio/settings.py`):**
   - Stores non-secret preferences (`ai_provider`, `model`, `base_url`, `reasoning_effort`,
     `default_scene`, `prefer_3d_view`, `theme`, recent hardware endpoints) in
     `platformdirs.user_config_dir("horus") / "settings.json"`.
   - Stores API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`,
     custom gateway keys, remote drone tokens) in `secrets.json` with `0600` permissions on POSIX
     (and current-user ACL on Windows).
   - Smart provider auto-detection on first launch: checks saved Studio settings -> environment
     variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` mapped to Google's
     OpenAI-compatible endpoint, `OPENROUTER_API_KEY`) -> installed CLIs (`claude`, `omp`). If none
     is configured yet, the Studio still launches and runs simulations, manual moves, cameras, maps,
     and emergencies normally while prompting the user in the Mission box to pick an AI provider in
     1 click.

3. **Cross-platform AI-link fault shaper & hardware pre-flight engine:**
   - **Link shaper (`horus/studio/link_shaper.py`):** Wraps the **AI pilot**'s MCP HTTP transport
     (never `DisplayReader`'s passive UI reads and never MAVLink!) with runtime-adjustable
     `delay_ms` (`0..5000`), `jitter_ms`, and `link_cut` (`bool`). When `link_cut=True`, both the AI
     pilot's tool calls and its `wait_events` long-poll fail/pause as on a lost radio link, while
     passive display reads keep updating the UI so the operator watches the drone enter `HOLDING`
     and trigger `auto_rth` after `link_loss_rth_delay_s` on both Windows and Linux.
   - **Pre-flight checker (`horus/studio/preflight.py`):** Evaluates telemetry freshness, EKF local
     position, battery level, ToF sensor health, downward rangefinder, camera stream FPS, gimbal
     status, `PILOT` mode override status, and AI backend reachability into a structured checklist.

4. **Studio HTTP API routes added to `CommanderASGI` (`horus/commander/server.py`):**
   - Protected by the same constant-time `HORUS_COMMANDER_TOKEN` bearer gate (laptop token only;
     optional restriction so phone tokens can view status but cannot reconfigure host serial ports
     or secrets):
     - `GET /api/studio/status`
     - `POST /api/studio/bootstrap`
     - `POST /api/studio/session/start`, `POST /api/studio/session/stop`, `POST /api/studio/session/restart`
     - `GET /api/studio/spectator-frame`
     - `POST /api/studio/spectator-view?view=<id>` updates one viewer's pose on the open MJPEG stream.
       The response reports the current camera heading. The Control app uses the heading in each
       displayed MJPEG part to align moves. Benchmarks uses the corresponding `/api/studio/bench/spectator-view` route.
     - `GET /api/studio/settings`, `PUT /api/studio/settings`, `POST /api/studio/ai/test`
     - `POST /api/studio/link-shaper`
     - `POST /api/studio/manual-move` uses `operator_release` then `operator_command` for
       `take_off`, `move`, `turn`, and `goto`. The Drone board replaces all queued and running
       Flight moves and returns the new task. The Control app sends Hold through `POST /emergency`.
     - `GET /api/studio/preflight`, `GET /api/studio/hardware/ports`, `GET /api/studio/runs`

#### Phase 12C: modern, minimal HORUS Studio frontend (`ui/` -> `horus/commander/web/`)

1. **Frontend architecture (`ui/`):**
   - Built with **Preact + Signals + TypeScript + Vite** (tiny ~15 KB bundle, fast, strict types)
     with zero external runtime CDN calls (`content-security-policy: default-src 'self'; img-src 'self' data: blob:`).
   - Production build outputs directly into `horus/commander/web/` (committed and included in wheel
     `package-data` so Python users never need Node.js). Every untrusted string from drone/AI/maps
     renders strictly as text nodes (never `innerHTML`).
   - Aesthetic: clean, modern "Tactical Minimal" design system (crisp dark & sunlight-readable light
     themes, `tabular-nums` telemetry, subtle borders, smooth micro-states, keyboard-accessible).

2. **Desktop / Laptop Studio UX:**
   - **Pinned Top Command & Safety Bar:**
     - `HORUS` brand + **Session Pill** (shows active world or hardware target, RTF, one-click
       *Start / Switch / Restart World* popover).
     - Live Telemetry Strip: Altitude, Ground Rangefinder, Speed, Flight Mode (`GUIDED`, `LAND`,
       `RTL`, `PILOT`), Executor State (`IDLE`, `EXECUTING`, `HOLDING`, `RTH`), Battery, Data Age.
     - Quick triggers for **Fault Lab**, **Settings** (with green/amber AI status dot), **Phone QR**,
       and always-enabled **`HOLD` / `LAND` / `HOME` emergency buttons** (with clear `OPERATOR LOCK`
       banner and 1-click release when active).
   - **Zero-Friction Welcome / Launchpad State (when no session is running yet):**
     - Automatic first-run download card (if SITL/ONNX assets need fetching) with live MB/s bar.
     - Scene cards to launch in one click: **Indoor SAR Room**, **Outdoor Forest**, **Urban Plaza**,
       **Procedural World**, **Real Drone (USB / Radio / Companion)**, plus **Gazebo / GTA V**.
   - **Flight Deck Workspace (2-column responsive layout):**
     - **Visual Stage Card:** Tabs/split toggle between **Drone Camera** (live annotated YOLOv8n +
       numbered tracker pills + candidate list), **3D World View** (live MuJoCo follow/overhead
       camera with ToF beam overlay toggle), and **AI Views** (filmstrip of exact frames the AI
       received). Includes a compact Gimbal Pitch/Yaw pad.
     - **Tactical 2D Map Card:** Preserves all existing tile-cached pan/zoom & Mission Planner
       selection tools (`P1` points, `A1` polygons/rectangles, IndexedDB offline cache, *"Fly here"*,
       *"Search area"*, *"Use in mission"*), enhanced with a live 8-sector ToF proximity ring around
       the vehicle icon and home AprilTag marker.
     - **Mission Composer & Curated Demo Chips:** Free-text mission box (`Ctrl/Cmd+Enter` to send,
       *"New mission"* reset) + 1-click starter scenarios tailored to the active world (e.g.
       *"Find the person in the red shirt and hover 2 m away"*, *"Fly down the corridor and report
       what you see"*, *"Test wall avoidance: try flying 8 m north"*, *"Return home and land on the
       AprilTag pad"*). If no AI provider is configured yet, clicking a mission opens the inline
       10-second AI Provider Setup popover instead of failing cryptically.
     - **Mission Timeline Feed:** Clean chat + collapsible tool-call cards showing each base move's
       parameters, live execution badge, duration, inline AI-view thumbnails, and highlighted safety
       events.
   - **Test & Hardware Lab Drawer/Tab:**
     - **Link-Loss & Latency Simulator:** Interactive delay presets (`0 ms`, `500 ms`, `1.5 s`,
       `3 s`) + **"Cut AI Link"** toggle with live countdown showing `HOLDING -> auto_rth`.
     - **Manual Flight & Vision Pad:** Direct operator buttons for `Take Off`, `Move`
       (Nudge Forward/Back/Left/Right/Up/Down), `Turn`, `Look`, and open-vocabulary `set_vocabulary`
       / `point` testing—letting users fly and test hardware or sim even with zero AI keys!
     - **Real-Drone Pre-Flight Checklist:** Live pass/warn/fail items for MAVLink, EKF3, ToF ring,
       Rangefinder, Battery, Camera, and RC Override switch verification.
   - **Settings & Connections Modal:**
     - **AI Pilot & Crew:** Provider cards (OpenAI, Anthropic, Google Gemini, OpenRouter, Local
       Ollama / Custom URL, Claude Code CLI, OMP), model selector, masked API key input, *"Test
       Connection"* button.
     - **Hardware / Sim Setup:** Serial port dropdown + baud rate, UDP/TCP MAVLink input, remote
       `HORUS_MCP_URL`, camera source picker, SITL/Model cache status & optional Grounder installer.
     - **Run Logs:** Browse and download JSONL mission logs from `runs/`.

3. **Phone Companion View (`?view=phone` & Home-Screen PWA):**
   - Preserves all Phase 6 contracts: single-screen viewport-locked layout, thumb-reach `HOLD` /
     `LAND` / `HOME`, `Feed` / `Map` / `Camera` tabs, folded `"Show commands"` blocks, `"What the AI
     saw"` + optional `Live` toggle with byte-size readout, and IndexedDB offline map tiles.

**Phase 12 done when:**
- Fresh install in clean Linux and Windows environments (`uv tool install .` or `pip install .`)
  succeeds with prebuilt wheels only, and `horus setup` fetches and verifies `arducopter` SITL +
  ONNX models cleanly.
- Running `horus` starts HORUS Studio, opens the browser, launches the Built-in 3D `indoor_sar`
  world in 1 click, shows live annotated camera detections + 3D spectator view + map + telemetry,
  and completes:
  1. `take_off`, `look`, `turn`, `move`, `goto`, and `rth` AprilTag landing;
  2. Milestone S3 wall avoidance (`goto` into a wall stops ~1 m short via `DISTANCE_SENSOR` +
     ArduPilot `AVOID_ENABLE`);
  3. Operator `HOLD` / `LAND` / `HOME` interrupting an active AI turn and enforcing `operator_lock`;
  4. Link-Cut Simulator triggering `HOLDING` -> `auto_rth` while passive UI camera/map stay live;
  5. Configuring an AI provider from the Settings UI and completing *"Find the person in the red
     shirt"* end-to-end.
- Closing `horus` with `Ctrl+C` (on Linux and Windows) leaves zero orphan `arducopter` or Python
  processes and zero bound ports.
- Cross-platform GitHub Actions CI (`ubuntu-latest` + `windows-latest`) runs unit tests and an
  automated headless Studio + SITL + 3D world flight smoke test.

---

### Phase 13: Astro Starlight documentation site (`site/`), one-line installers, and modern `README.md`

**Goal:** Replace the dense 430-line `README.md` wall of text with a polished, searchable,
production-grade **Astro Starlight** documentation website deployed at
`https://horus-drone.github.io/horus/` (which also serves the one-line `install.sh` and
`install.ps1` installers), paired with a concise, modern root `README.md`.

**Directory safeguard:** Keep all website code in **`site/`** at the repository root. Never modify
`docs/course/` or `docs/paf/`.

Steps:
1. **Scaffold Astro Starlight in `site/`:**
   - Configure `site/astro.config.mjs` with:
     - `site: "https://horus-drone.github.io"`
     - `base: "/horus"`
     - Starlight integration: title `"HORUS"`, custom SVG logo/favicon matching the Studio brand,
       GitHub social link (`https://github.com/horus-drone/horus`), edit-on-GitHub links,
       Pagefind full-text search, client/build-time Mermaid diagram support, link validation, and a
       refined custom CSS theme (dark/light aerospace palette).
2. **Author complete, well-structured documentation (`site/src/content/docs/`):**
   - **Landing Page (`index.mdx`):** Hero splash page with value proposition, quick-install OS tabs,
     feature cards, architecture preview, and *"Get Started in 60 Seconds"* CTA.
   - **Getting Started:**
     - `getting-started/installation.mdx` — One-line installers (`install.sh`, `install.ps1`),
       `uv` / `pip` install, platform support matrix (Windows, Linux, macOS), `horus doctor`,
       updating and uninstalling.
     - `getting-started/quickstart.mdx` — Launching `horus`, touring the Flight Deck, running your
       first 3D mission, testing manual moves and emergency controls.
     - `getting-started/ai-providers.mdx` — Connecting OpenAI, Anthropic, Gemini, OpenRouter, local
       models (Ollama / vLLM), Claude Code CLI, and OMP; Crew configuration.
   - **Core Concepts & Safety:**
     - `concepts/architecture.mdx` — Full v2 system diagram, block-by-block responsibilities
       (`Control app` through `Test world`), and why semantics stay in the cloud while geometry
       runs onboard.
     - `concepts/safety-model.mdx` — Deterministic ArduPilot safety, Guided velocity-only control,
       7-beam ToF avoidance, `operator_emergency` lock, `PILOT` RC takeover, and `auto_rth` on AI
       silence.
     - `concepts/vision-and-latency.mdx` — Set-of-mark numbered tracker IDs, OSNet ReID, CSRT
       ring-buffer fast-forward compensation, open-vocabulary detection, and Grounding DINO / OWLv2.
   - **Simulation Worlds:**
     - `simulation/builtin-3d.mdx` — Indoor SAR, Forest, Urban, Procedural worlds, 3D Spectator
       camera, and Fault Lab link-cut testing.
     - `simulation/gazebo.mdx` — Advanced Gazebo Harmonic setup, Docker, procedural worldgen, and
       split remote compute (`Koko` workflow).
     - `simulation/gta-v.mdx` — Advanced GTA V integration (`HorusGta.dll` JSON physics, gimbal,
       raycast ToF, whole-map tiles, native Windows Studio workflow).
   - **Real Hardware & Field Operations:**
     - `hardware/companion-setup.mdx` — ArduPilot flight controller + companion board (`horus mcp`),
       serial/UDP wiring, `.parm` fragments, ToF ring, and MAVLink gimbal.
     - `hardware/preflight-and-testing.mdx` — Props-off bench tests, tethered hover, GPS-free
       optical flow (`nogps.parm`), AprilTag pad setup, and the Studio Pre-Flight Checklist.
     - `hardware/phone-app.mdx` — Tailscale HTTPS setup, pairing QR/token, PWA installation, and
       low-bandwidth offline map tiles.
   - **Reference:**
     - `reference/mcp-tools.mdx` — Complete Drone board MCP tool schemas, parameters, return
       payloads, passive reads, and direct Claude Code / Codex MCP client setup.
     - `reference/cli-and-config.mdx` — `horus` subcommands, Studio settings, YAML profile fields,
       and environment variables.
     - `reference/experiments.mdx` — Reproducing latency sweeps, safety trials, and JSONL event logs.
3. **One-line cross-platform installers (`site/public/install.sh` & `site/public/install.ps1`):**
   - Served directly at `https://horus-drone.github.io/horus/install.sh` and
     `https://horus-drone.github.io/horus/install.ps1`.
   - Idempotent, shellcheck-clean (`install.sh`) and PowerShell StrictMode-clean (`install.ps1`):
     bootstraps `uv` if missing, installs `horus-drone` in an isolated Python 3.12 tool environment,
     optionally runs `horus setup` (skippable via `HORUS_SKIP_SETUP=1`), verifies `horus --help`,
     and prints next-step instructions.
4. **GitHub Pages CI/CD workflow (`.github/workflows/docs.yml`):**
   - Builds `site/` on Node 22, checks that zero broken internal links exist (respecting the
     `/horus/` base path!), verifies `dist/install.sh` and `dist/install.ps1` are present,
     and deploys automatically to GitHub Pages (`https://horus-drone.github.io/horus/`)
     on pushes to `main` (and runs the build/link check as a PR gate without deploying).
5. **Rewrite root `README.md`:**
   - Transform `README.md` into a clean, modern ~140-line project front door:
     - Centered header, crisp tagline, badges (Documentation, CI, License, Python, Windows/Linux),
       and hero screenshot of HORUS Studio.
     - **Quickstart** with copy-paste `curl` (Linux/macOS), `irm` (Windows), and `uv` commands +
       `horus`.
     - **Highlights** (4 concise bullets), **Architecture** Mermaid diagram (using the exact diagram
       block names), **Safety Principles** summary, and a clean **Documentation** table linking out
       to `https://horus-drone.github.io/horus/` for every deep guide.

**Phase 13 done when:**
- `npm run build` in `site/` succeeds with zero warnings or broken `/horus/...` base-path
  links, and `.github/workflows/docs.yml` is configured to publish cleanly to
  `https://horus-drone.github.io/horus/`.
- `install.sh` and `install.ps1` pass automated smoke tests on `ubuntu-latest` and `windows-latest`.
- Root `README.md` is concise, visually clean, uses the diagram's exact block names, and links every
  topic to `https://horus-drone.github.io/horus/`.
- `docs/course/` and `docs/paf/` remain completely untouched (`git status docs/` clean).

### Phase 14: agent flight contract and coordinate hardening (`#03a1`, `#31b9`, `#61d9`)

**Goal:** make the AI-agent path deterministic and self-explanatory: one documented find flow, one
coordinate convention, loud failures instead of silent mis-seeds, and a verifier that cannot kill a
healthy track.

Steps:
1. **Find contract in every prompt surface.** `horus.mcp_server.guidance.mcp_server_instructions`,
   `autonomy_commander_guidance`, the classic `commander_guidance` find paragraph, the new
   `horus_flight_guide` MCP prompt, `capture_snapshot().next`, the tool docstrings and the site
   reference all say: take off, capture, `lock_target(point, frame_id, coord_space="norm")`,
   `approach_target(track_id)`, then report tracker ID + distance + `world_pose`.
2. **Lock before motion.** `lock_target` and the point-seeded `approach_target` return `no_lock`
   with a fresh image and fly nothing when SAM 2.1 does not confirm a mask, or when the
   confirmed mask is smaller than `0.05%` of the frame / `6 px` on a side (SAM 2.1 drifts on tiny
   targets; the agent must fly closer first). The lock result carries `coord_space_used`,
   `seed_frame_id`, `seed_frame_expired`, `seed_area_frac`, `seed_box_px` and a `seed_warning` for
   a suspiciously large or small mask.
3. **Frame-exact seeds.** `frame_id` is forwarded through `approach_target`, `follow_target` and
   `orbit_target`. `capture_snapshot`, `yaw_and_scan`, `scan_candidates`, `measure_distance`, the
   lock/approach failure frames and checkpoints pin their frame, so an agent's inspected frame
   stays addressable for 90 s instead of the `< 1 s` live ring; an expired id seeds the current
   frame and says so. If SAM's forward memory step from the pinned frame to the current frame
   fails, a clean-crop template match re-localizes the target in the current frame before the
   stale-prompt fallback (`seed_source` = `template` / `prompt_fallback`). If the appearance
   search is not confident, `prompt_fallback` is a `no_lock` with `seed_stale=true` instead of
   trusting the old point. A forward mask that balloons past 20x its seed area is re-checked
   against the crop at a strict match score and is always reported through `seed_area_ratio` /
   `seed_warning`, so an agent can reject a lock that leaked onto the background.
4. **Computer-use coordinates.** The returned JPEG is the coordinate frame: it is clean, with no
   grid, numbers, border or padding, so normalized `[0, 1]`, `0_1000` and pixel values all refer to
   the exact image the agent sees. `coord_space="norm"` is the default; `0_1000` and `pixels` are
   explicit alternatives and are never auto-detected, because those ranges overlap on small images.
   Every result echoes the interpreted space. A grid overlay remains only as an internal
   render/test utility and is never part of the agent contract.
5. **Advisory verification.** A cloud `verify_target` mismatch or error no longer stops the vehicle
   or clears the lock. Three consecutive mismatches trigger one re-anchor attempt; a failed attempt
   keeps the existing SAM 2.1 track.
6. **Cold-start safety.** The built-in world adapter waits up to `150 s` for the Drone board,
   because Autonomous Vision Mode loads SAM 2.1 + Depth Anything V2 before the board binds its
   HTTP port; the old `30 s` limit failed a cold session even though the board was healthy.

**Phase 14 done when:** the autonomy and MCP test files pass; a live Agent Vision run can go
`capture_snapshot -> lock_target -> approach_target` with zero cloud calls; and the site reference,
README, design-document table and this file agree on the same contract.

### Phase 16: GTA V game truth (oracle) detection

- `HorusGta.dll` (`src/Core/Oracle.cs`, `[oracle]` in `HorusGta.ini`): each tick, people, vehicles, animals and objects within `range_m` (120) whose model box projects into the frame and that a ray from the camera reaches (`occlusion`) go out as JSON on UDP 5616, tagged with `game_frame`. `draw_rays` draws a `DRAW_LINE` ray to each.
- Camera vision: `detector_model: oracle` (`horus/perception/oracle.py`) pairs each image with its datagram by `game_frame`; the tracker keeps one ID per entity. Turning YOLO off leaves game truth on.
- Autonomous Vision Mode in GTA: `horus/autonomy/oracle_tracker.py` lists candidates, locks by point, box or `candidate_id`, follows the entity ID and takes range from the game; no CUDA, SAM 2 or depth weights needed.

**Phase 16 done when:** the mod checks and the scoped Python tests pass, and in game the boxes line up with people and cars in the drone camera (v1 checked 2026-12-02 on Koko; v2 live check pending).

---

## Suggested Execution Order for the Next Session

To deliver visible value cleanly and verify each layer before building on top of it:
1. **Phase 12A** (Packaging, `horus/bootstrap.py`, SITL release assets/runner, and Built-in MuJoCo 3D
   Test world `#4e2c` + headless flight/vision/avoidance tests).
2. **Phase 12B** (`horus/studio/` supervisor, cross-platform process Job Objects/groups, settings &
   secret store, link-cut shaper, pre-flight engine, and unified `horus` CLI).
3. **Phase 12C** (Modern `ui/` -> `horus/commander/web/` HORUS Studio Flight Deck, 3D spectator view,
   Fault Lab, Settings wizard, and Phone PWA parity + end-to-end UI/smoke tests).
4. **Phase 13** (Astro Starlight site in `site/` configured for
   `https://horus-drone.github.io/horus/`, `install.sh` & `install.ps1`,
   `.github/workflows/docs.yml`, and the redesigned modern `README.md` featuring real Studio
   screenshots).

## How to run a phase as a loop

Use a loop once a sub-phase (12A, 12B, 12C, or 13) is split into atomic, testable items:

1. `/seref_loop <goal>` checks the claims and writes `LOOP_<SLUG>.md` from the seref_loop template.
2. `/seref_manager run LOOP_<SLUG>.md --max N` works through it; the manager reviews each iteration.
3. `seref-loop-gate LOOP_<SLUG>.md` exits 0 only when every item is ticked with evidence.

`LOOP_DIAGRAM_ALIGN.md` is the worked example of the ledger format and the Koko test protocol.
