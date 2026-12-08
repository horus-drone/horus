# HORUS — Design Document v2

Sep 24, 2026 · HORUS team · Current-state alignment: Nov 22, 2026

## Summary

HORUS lets an AI pilot direct an ArduPilot drone through one base move at a time. The Control app accepts missions and independent emergency commands; the AI pilot and its Crew use the Drone board's role-scoped tools; Flight moves execute locally through the Autopilot link. Indoor search and rescue is the intended application, not a demonstrated deployment. The current platform is simulation-tested in Gazebo and GTA V; real companion-computer deployment and real flight remain pending.

**Research question:** how can a slow, remote AI model reliably direct a fast physical system over a delayed or intermittent link, while staying task-general?

**Method in one line:** separate model-paced mission decisions from local closed-loop Flight moves, with numbered camera observations, board-enforced actuator ownership and operator preemption.

### Current implementation and evidence

- **Built:** laptop/phone Control app; provider-agnostic MCP Drone board; commander with planner, pilot, spotter and advisory safety officer; bounded read-only helpers; a single AI flight writer and a camera lease; velocity-only Flight moves; camera detection/tracking and `point`; GTA height-map route planning.
- **Configured model:** shipped profiles use DeepSeek 4.1 Flash at max thinking through omp. Claude Code and Anthropic/OpenAI-compatible backends remain available.
- **Recorded verification:** `PLAN.md` and `LOOP_CREW_ROLES.md` record 42/42 test files on Koko, a live Gazebo crew flight and GTA crew flights on 2026-11-15. These are integration demonstrations, not repeated-trial reliability or latency-sweep results.
- **Known GTA limits:** one height tile is unsurveyed; the safety officer's default 60 s ask timed out twice; the recorded `rth` switched to LAND away from home. A separate recovery flight returned via explicit moves and landed on the home pad. Do not claim reliable GTA return-home from these runs.
- **Not built:** real-board deployment, built-in radio-link encryption, offline mission packages, specialist training/loading, thermal modules, or DroneCAN integration. No onboard search/follow/orbit skill, mission-program runner, lost-target recovery, target profiles or flight-envelope layer remains.
- **Safety boundary:** ArduPilot provides stabilization, configured proximity avoidance and failsafes; it does not guarantee every AI move is safe. There is no geofence, altitude ceiling or floor. The safety officer is an AI adviser, not an independent safety controller or veto.
- **Research status:** [HORUS-Bench](bench/README.md) defines the six task families in the Gazebo and GTA V Test worlds (with a local built-in 3D backend for fixed-scene smoke runs), governance and scripted tiers, version campaigns, and the preregistered Safe Mission Envelope. No controlled trial result is claimed. `PLAN.md` tracks phase progress and accepted limits.

## Principles and architecture

The control priority is hardware/pilot override and autopilot failsafes, then operator emergencies, then AI-requested Flight moves. Loss of AI contact invokes hold/return-home handling; it does not continue an offline mission. Return-home still depends on navigation and world-specific support.

- **Semantics in the model, local control on the Drone board.** The AI interprets the mission and observations; local code handles pose feedback, motion, image tracking and appearance comparison. The companion-board deployment is planned; today those local services run on the simulation computer.
- **Safety mechanisms do not depend on model advice.** ArduPilot provides configured proximity avoidance and failsafes; the executor enforces operator preemption and pilot override. These are not a formal collision-free guarantee. HORUS has no flight-envelope layer, and there is no geofence: no boundary, altitude ceiling or floor.
- **The AI never sends raw motor or velocity commands.** It picks one base move at a time (take off, go to, move, turn, look, hold, land, return home); the executor flies it in closed loop with velocity setpoints that ArduPilot's avoidance bounds.
- **Simulation first.** Every feature runs in SITL + Gazebo before real flight.

```mermaid
flowchart TD
  Y["You"] --> R["Control app (HORUS Studio)<br/>web app (horus/commander/web) or horus tui"]
  R --> C["AI pilot + Studio supervisor<br/>horus/commander, horus/studio"]
  C -->|ask_planner| K["Crew<br/>planner, pilot, spotter, safety officer<br/>helpers under a member, one chat each"]
  R -.hold / land / home skip the AI.-> M
  R -.operator session setup (start/stop world or drone link).-> W
  C <-->|asks / next move| LLM["AI model<br/>through API (OpenAI, Anthropic, Gemini, local), Claude Code or omp"]
  K <-->|asks| LLM
  C -->|MCP over tunnel / loopback| M["Drone board<br/>horus/mcp_server, computer on the drone"]
  K -->|MCP, own role token| M
  M --> E["Flight moves<br/>horus/executor, one move at a time"]
  M --> P["Camera vision<br/>horus/perception, numbered objects"]
  P -.grounding and vocabulary.-> G["Grounding model<br/>loopback grounder"]
  E --> L["Autopilot link<br/>horus/flight"]
  L --> A["ArduPilot<br/>proximity avoidance, failsafes"]
  A --> W["Test world (one per run)<br/>Built-in 3D (horus/world) OR Gazebo (sim/) OR GTA V (gta/)"]
  W -.camera frames & GTA game truth.-> P
```

The AI pilot plans and reports; with a pilot configured, only that Crew member issues AI flight moves. Operator emergencies skip all models and lock out their actuator tools until the next operator mission. Camera vision uses the grounder for description-based `point` and configured continuous vocabulary detection when the service is available, not only as a fallback. Alerts wake the AI pilot; other observations are read on demand.

| Tier | Runs | Rate | Examples |
| --- | --- | --- | --- |
| AI pilot and Crew | Configured remote model through omp or another supported backend | Model-paced, event-driven; no fixed control frequency | Plan, inspect observations, request one move, report |
| Grounder | Separate service, currently on the simulation host when started | Model- and host-dependent | Description-based boxes and configured vocabulary detections |
| Flight moves and Camera vision | Simulation computer today; companion computer planned | Local control and perception, independently configured | Velocity feedback, tracking, frame history, precision landing |
| Flight control | ArduPilot SITL today; dedicated flight controller planned | Autopilot control loops, independent of model inference | Stabilization, proximity avoidance, failsafes |

Executor states (`ExecutorState` in `horus/executor/core.py`): `IDLE → EXECUTING → HOLDING → RTH`, plus `PILOT` whenever a pilot or autopilot failsafe takes over. `OFFLINE_MISSION` and `RETURNING_TO_LINK` are planned states for disconnected autonomy (stretch) and do not exist yet. Every command has a time-to-live: a queued command that expires is dropped, and a running one that expires is stopped and the executor holds in GUIDED.

### Built and planned

The diagram above is the target architecture. For these parts the table shows what is built today and what is still planned:

| Part | Built | Planned |
| --- | --- | --- |
| Flight moves and Autopilot link | Flight moves reports GUIDED and arming waits through the Drone board. The Control app shows take-off wait and expiry reasons and gives manual Take Off a 90 s TTL. Pre-Flight uses ArduPilot EKF position and pre-arm health when reported (issue #31). | Live verification in the GTA V Test world. |
| Control app (`horus/commander/web/`, `horus/repl/`, `ui/`) | **HORUS Studio** (built 2026-11-26, phase 12C): Preact + TypeScript + Vite web app compiled into `horus/commander/web/` and started by `horus`, with Launchpad, Flight Deck (annotated camera with AI tool-call effects: screenshot flash, zoom ring, measure crosshairs, lock status chips, scan sweep and flight chips, interactive 3D spectator view, two-stick RC Manual controller with gimbal pad (issues #8, #7), also on the phone, offline-capable Tactical 2D Map with ToF ring, Mission Composer with inline tool-call cards and their returned pictures, Timeline), Fault Lab (AI link-cut/latency + RC Manual controller + Pre-Flight Checklist), Settings & Connections modal, and `?view=phone` PWA parity. In the 3D view, the RC Manual controller's right stick defaults to camera-aligned horizontal moves (issue #6). A **Benchmarks** page (2026-11-30, issue #17) discovers suites and scored runs, launches one headless run with live progress, embeds the built-in 3D spectator stream while a local trial runs, and shows scorecards, trial evidence and cross-run/campaign comparisons. `horus tui` remains as a terminal control app; MCP clients (Claude Code / Codex) can also connect directly. | Decide the laptop's live camera bandwidth cap on a real drone link. |
| Test world (`horus/world/`, `sim/`, `gta/`) | **Built-in 3D Test world** (`horus/world/`, built 2026-11-26, phase 12A): cross-platform Python/MuJoCo 3D world running real `arducopter` SITL (`--model JSON`), F450 dynamics, 7-beam ToF `DISTANCE_SENSOR` at 20 Hz, 2-axis MAVLink gimbal, textured SAR scenes (`indoor_sar`, `forest_sar`, `urban_plaza`, `procedural`) with AprilTag ID 0 pad, and a `sim://` pull-TCP camera. Its 3D spectator stream uses per-viewer presets or free orbit and includes the rendered camera heading (0° north, clockwise) in each MJPEG part (issue #6). Gazebo Harmonic (`sim/`) and GTA V (`gta/`) are also available. | Publish immutable `assets-copter-4.7.1` GitHub release artifacts via `.github/workflows/release-assets.yml`. |
| Drone board (`horus/mcp_server/`) | Runs natively on host via HORUS Studio (`horus`), via `horus mcp`, or in the simulation container / on Koko. The Control app's `operator_command` replaces queued and running Flight moves with its latest manual base move. The Manual tab's Hold uses `operator_emergency`. | Runs on the AM67A-class companion computer on the drone (phase 4), with `horus-drone[board]`. |
| Autonomous Vision Mode (`horus/autonomy/`, `horus/mcp_server/autonomy.py`) | 20 Hz visual-servoing engine behind the Classic Agent / Autonomous Vision switch: CUDA `DAM4SAM` (`SAM 2.1`) + CUDA Depth Anything V2 Metric Small, one-shot `approach_target(point=[x, y], description=..., stop_distance_m=..., max_distance_m=...)` for the AI pilot and external MCP agents, acceleration-limited `GUIDED` command shaping with instant hold braking, hard `>= 1.0 m` minimum standoff (`1.8 m` indoor / `2.5 m` outdoor for people), EKF+visual stall checks, critically damped world-frame gimbal stabilization, and zero-VLM out-of-view memory recovery. The 2026-12-03 find contract makes `lock_target(point, frame_id, coord_space="norm")` the explicit first step, returns `no_lock` (and flies nothing) when SAM 2.1 cannot confirm a mask, the mask is only a few pixels, or the target cannot be followed across the agent's frame latency, pins every frame an agent inspects so `frame_id` survives model latency, forwards `frame_id` through `approach_target`/`follow_target`/`orbit_target`, re-localizes from a clean target crop when SAM's forward memory loses the target, uses the clean returned image itself as the coordinate frame (no grid, numbers, border or padding; `norm` is the default and `0_1000`/`pixels` are explicit, never auto-detected), and treats a cloud verifier mismatch or outage as advisory instead of tearing down a healthy track. Agent ergonomics follow-up (2026-12-03): every JSON tool returns one text JSON envelope instead of FastMCP's `{"result": "<json>"}` wrapper, `take_off`/`goto`/`move`/`turn` accept `wait=True` for a one-call final status, `goto` accepts flat `north_m`/`east_m`/`up_m` (or `altitude_m`), `move` holds its starting heading through transit, `get_state(brief=True)` returns a compact mission state, `measure_distance(frame_id=...)` rejects a stale view instead of measuring the live frame silently, an approach lock carries an estimated target `world_pose`, `zoom_frame` magnifies a small/distant target without flying, `look_around` keeps 640x480 tiles so small people remain recognizable and reports each tile's source `frame_id` for direct tile zoom, and an obstructed `goto`/`move` ends as `status="blocked"` after a 5 s no-progress window instead of waiting for the command TTL. An omitted `goto`/`move` TTL is sized from the leg's distance and configured speed, so a normal leg does not expire mid-flight. The same contract is served as the `horus_flight_guide` MCP prompt and in the MCP server instructions. A live forest mission (2026-12-04) added orientation and stop rules: `look(heading_deg=...)` converts a compass bearing to nose-relative gimbal yaw and returns `camera_world_bearing_deg`, `turn(delta_yaw_deg=...)` aliases `by_deg`, `get_state`/`capture_snapshot` report the camera world bearing, `look_around` labels tiles from `telemetry.heading_deg` instead of a non-existent `pose.yaw_deg` (which always read as 0), `approach_target` returns success with `already_in_range=true` without flying when the lock is already inside `[stop, max]`, and guidance forbids re-searching after a successful approach, repeated 45 deg scans and long `move` chains. A 2026-12-04 GUIDED response pass applies `WPNAV_JERK=7`, `WPNAV_ACCEL=500`, `WPNAV_ACCEL_Z=300`, `WP_YAW_BEHAVIOR=0`, `ATC_SLEW_YAW=10000` and `GUID_TIMEOUT=0.8` in the SITL fragments and on MAVLink connect, requests `ATTITUDE`/`LOCAL_POSITION_NED`/gimbal status at 40 Hz, keeps the pure velocity + yaw-rate `type_mask=1479` body setpoint, sends an explicit zero-velocity brake on stop and out-of-view, and adds a small yaw deadband with a slower final approach creep. Correction 2026-12-05: the `WPNAV_*`/`ATC_SLEW_YAW` names in that pass do not exist in Copter 4.7.1 and were silently dropped (verified against the SITL parameter list and a flight log), leaving `WP_JERK=1.0`/`PSC_NE_JERK=5.0` defaults whose slow accel S-curves made the vehicle swing through accel/brake reversals; the tuning now uses the 4.7 names (`WP_JERK=7`, `PSC_NE_JERK=20`, `PSC_D_JERK=20`, `WP_ACC=3.5`, `WP_ACC_Z=3.0`), the classic executor accel-shapes its velocity commands and eases turn setpoints out, and gimbal aim (approach loop, gimbal-lock follower, built-in-world servo) is filtered and acceleration-limited like a real servo instead of stepping per focus frame. Mission-review follow-up 2026-12-05: `goto` fills any omitted coordinate from the live pose (so a transit leg keeps its altitude instead of repeating `up_m`, and `goto(up_m=4)` climbs in place), a `move` with every offset zero is rejected with a pointer to `goto` instead of completing instantly as a silent no-op, `get_state(brief=True)` also carries velocity, the proximity ring and height above ground, a `blocked` leg's error reports the current pose, the nearest proximity-beam obstacle with its compass bearing and the height above ground (or says no beam saw it, e.g. a canopy), and `zoom_frame` reports `requested_zoom`/`zoom_clamped` when it caps the magnification at 8x. Envelope and detour follow-up 2026-12-05: `ExecutorSettings.max_altitude_m` (120 m) is a code-level input guard on `goto`/`move`/`take_off`; a target above it fails at submission/start before anything arms or flies (`None` disables, a world YAML can tighten), as a backstop beside the autopilot fence rather than a replacement. There is deliberately no horizontal radius guard: HORUS pose is the autopilot's local EKF frame (origin at EKF init), not a measured distance from the home point — outdoors with GPS it approximates home, but GPS-denied it drifts and jumps on EKF resets, and HORUS never reads `HOME_POSITION` — so horizontal geofencing stays with the autopilot's GPS fence (`FENCE_RADIUS` vs the home point). A `blocked` leg's error now also recommends a concrete sidestep toward the clearer side (`move(right_m=±d)`, using the left/right beam room when the obstacle is dead ahead, or a 2 m altitude change when no level beam sees it), and the executor flies up to two such bounded detours itself before reporting `blocked` (sidestep-and-resume, reported as `detours` in `executed_target`): the level ring is enough for a short sidestep to the measured-clear side, while mapped worlds still route properly through the planner/`plan_route` waypoints. Mission-review follow-up: `measure_distance(frame_id=...)` and `zoom_frame` now measure the agent's pinned inspected frame with its capture pose/attitude (snapshots retain `capture_pose`; `get_snapshot_by_id` serves pinned frames for 90 s) instead of refusing any non-live frame or projecting from live values, so capture -> zoom -> measure -> lock chains on one frame_id; a `no_lock` seed carries no usable track identity (`lock.track_id` is null, `active` is false) and a too-small mask returns a `fly_closer` estimate with one bounded suggested goto leg; the gimbal aims only for accepted locks, so a failed lock no longer invalidates the inspected frame; zoom depth is labelled as sampled at `measured_point_norm`; approach results state line-of-sight and horizontal distances (stop bands are horizontal) and carry the lock `bbox_norm`; `capture_snapshot` reports `vehicle_pose` and battery; and the repeated coordinate guide text is shortened. Mission-review follow-up (2026-12-05): a forward seed whose mask area changes 4x or more between the inspected frame and the live frame is rejected as `no_lock` (`seed_suspect_forward`) instead of returning a wrong-object lock when the camera has turned away from the inspected picture, every lock result labels the seed and live frames, panorama yaw steps are closed-loop on heading with end-heading drift reported, and zoom/measure guidance no longer sends agents to `goto` a measured target pose. Follow-up (2026-12-05): the repeated coordinate guide is sent once per board session then replaced by a short note (`capture_snapshot(include_coord_guide=True)` resends), distance fields name their meaning (`slant_distance_m` with `distance_m` as alias, zoom inspected-point depth fields), and `look_around` returns each tile as its own picture so tile points are read in a single picture. | Live companion-hardware qualification and moving actors (the built-in bench is fixed-scene today). |
| Camera vision game truth in the GTA V Test world (`gta/horus_mod/src/Core/Oracle.cs`, `horus/perception/oracle.py`, `horus/autonomy/oracle_tracker.py`, `ui/src/components/OracleRayTraceCard.tsx`) | Branch `oracle-system`, built 2026-12-02 and synced with `main` on 2026-12-06 (phase 16): `HorusGta.dll` casts occlusion rays (blocked by terrain, buildings, vehicles, peds and objects; glass and foliage pass through) for each rendered frame and sends JSON v2 on UDP 5616 (`game_frame`, boxes, entity ID, distance, `seen`, active classes and picked IDs). HORUS pairs images by `game_frame` only, replaces YOLO when `detector_model: oracle`, and sends live `HORC` updates on UDP 5617 so the Control app mission editor (`Ray tracing` card) can pick entity types and specific entity IDs. Only `seen` entities go to the AI; human views colour boxes by visibility state (`seen` green, `unseen` grey, `cached` amber, `lost` red). Autonomous Vision Mode uses the same data in GTA (candidates, lock by point/box/`candidate_id`, follow by entity ID, range from game distance) with no GPU. Rays are drawn in game with `DRAW_LINE` (`[oracle] draw_rays`). Architecture diagram updated with user approval (`Test world -.camera frames & GTA game truth.-> Camera vision`). | Live Koko check of the v2 mod and Studio `Ray tracing` card. |
| Drone board link | Bearer token on every request, loopback-only listener; between machines an SSH tunnel carries and encrypts it. | Encryption built into the drone board's link, for the radio link to a real drone. |
| Crew (`horus/commander/crew.py`) | Base crew complete 2026-11-15: planner, pilot, spotter and advisory safety officer, each with its own model chat, role token, prompt and checked answer contract. With a pilot configured, only the pilot has AI flight tools and `cancel`; the commander asks for legs and verifies tasks/telemetry independently. A board-enforced camera lease gives one role `look`; precision landing and the operator lock outrank it. Members can delegate to bounded read-only helpers, and since 2026-11-17 a helper below `commander.crew.depth` (default 2) can delegate again; each helper session has a random per-session crew endpoint token and a full agent path, and the Control app labels roles, helper paths. Recorded proof includes unit tests, real-model runs (including a real depth-2 chain), Gazebo flight and the GTA sorties described above. Planner and helper build history is recorded under phases 7–10 and History. | Specialists with their equipment. |
| Route tool (`horus/maps/route.py`, `plan_route`) | A* on 5 m height cells in fixed-altitude and climb-over modes. The Drone board checks each returned leg against the height map and margins. The planner role has the tool; the safety officer does not. The GTA survey covers 2,927 of 2,928 tiles (index `757a498bed9b5d01`, 12 MB). A 1 km GTA route measured 0.41 s fixed and 1.32 s climb-over. HORUS-Bench trial configs can load procedural surveys. | Ordinary Gazebo profiles do not load height maps. |
| HORUS-Bench (test tooling) | Phase 11 adds board-controlled `point` arms, opt-in evidence archives, port-filtered link emulation, and Test world pose, clock and contact recording in the built-in MuJoCo world, Gazebo and GTA V (the mod's bench channel). The built-in backend (2026-11-30) runs a fixed `horus/world/` scene plus ArduCopter SITL and the Drone board locally, without Docker/Gazebo/Koko, and publishes a live 3D spectator stream. Instances come from a template generator. Campaign files run a code version × AI model × config arm × Test world matrix with resumable scripts and paired cell comparisons. The harness runs deterministic governance, scripted clients and AI pilot missions. Static suites (every actor stands still) are the comparison baseline, and `horus-bench scorecard` summarises a run per cell, family and trial. The Studio **Benchmarks** page (2026-11-30) discovers suites and runs, launches the CLI headlessly and renders scorecards, trial artifacts and comparisons. | Live qualification and controlled campaign results are not yet established, and GTA bench trials are not yet run live. A suite with moving actors (#39) is planned. The built-in backend is fixed-scene only: actor spawning, moving actors and kernel link cuts are not implemented. AprilTag landing is benchmarked in Gazebo only. No hardware campaign in this phase. |

#### Control app design (decided and built 2026-10-31)

Built by the loop `LOOP_CONTROL_APP.md`; the root README, "The control app", is the user guide.

- **Form:** a web page served on the laptop at `127.0.0.1` and opened in a browser. Laptop only: no phone or network access in the first version (the phone came on 2026-11-01, see "Phone app design"). Built: plain HTML, CSS and JavaScript in `horus/commander/web/`, no build step and no outside downloads, so it works offline.
- **Back end:** the AI pilot service `horus-commander-serve` serves the page and is the only thing the browser talks to. The browser never holds the drone board token; the service reads the drone board for the page. Built: the service prints `http://127.0.0.1:<port>/#token=<token>` to its own terminal once it listens; the token travels in the URL fragment, which never reaches a server, and the page keeps it in `sessionStorage` and sends it as a bearer token. Only the three static files are served without the token. The page's reads go through `GET /api/state`, `/api/frame` and `/api/map` on a second drone board session of the service (`horus/commander/display.py`), never the AI pilot's. `scripts/demo.sh` starts the service and prints the address; `--terminal` opens the `horus` terminal instead, never both.
- **First version screens (all built):**
  - mission box and news feed: missions go to `POST /task`, the AI's words and moves arrive on `GET /events`, read with a streaming `fetch` that reconnects with `Last-Event-ID`; "New mission" posts `POST /reset`;
  - live camera with the numbered objects, refreshed about once a second; "No camera" without frames;
  - drone state: height, rangefinder, battery, flight mode, executor state, link status and data age, stale values marked;
  - map: drone with heading and trail, home, marks and candidates, plus roads and named places when the world has a street map (GTA V). Since 2026-11-01 (user request) it moves like a street-map app (drag, pinch, wheel, +/-, a centre button that follows the drone again) and has Mission Planner-style selections: points P1.. (Point tool, long-press, right-click) and areas A1.. (polygon by corners, rectangle by drag), movable by their handles. Decided with the user: selections act only through the AI, never as a direct operator flight command. A selected point offers "Fly here", an area "Search area": a ready-made mission sent on a second tap (a mission also ends an operator lock); "Use in mission" puts the name in the mission box, and any mission naming a selection carries its coordinates in metres from home. Since 2026-11-02 (user decision) the street map covers the whole GTA map: both views fetch only the tiles on screen at the zoom's level of detail and keep them in IndexedDB (browsed tiles up to a 2 MB cap, least recently used first; an "Offline map" download of every tile is kept until removed), plus the small live poll; `/api/map` and `/api/map/static` are gone;
  - emergency buttons hold, land and home, always visible, sent to `POST /emergency` and never through the AI, never disabled by a running mission or a lost feed.
- **Safety constraints:**
  - The page's reads are display-only. Like `get_state(passive=True)`, they must not count as AI contact; otherwise a page left open would keep the "AI goes quiet: hold, then home" failsafe from firing. Built: `list_candidates`, `get_map_index`, `get_map_tile` and `get_live_map` have the same `passive` parameter, and the service passes `passive=True` on every display read; a passive call is neither logged nor counted as contact. (`get_map` and `get_area_map` had it until 2026-11-01, when the page stopped calling them.)
  - Camera reads for the page must not replace the AI's last set-of-mark view. Built: `list_candidates(passive=True)` does not publish the set-of-mark image.
  - The AI must not undo an operator emergency (decided 2026-11-01, after the AI cancelled the operator's HOME with its own `hold` in a GTA run). Built: the control apps send emergencies as `operator_emergency`, which locks out the AI's `take_off`, `goto`, `move`, `turn`, `hold`, `rth` and `land` in the executor until `operator_release`, sent with the operator's next mission or New mission; the model is never offered these two tools, and the page shows the lock. The link-loss return home still fires during the lock.
- **Worlds:** works the same in Gazebo and GTA V runs; it needs no Gazebo window.
- **Terminal:** the `horus` terminal stays as a second control app, with its own AI pilot.

#### Phone app design (decided and built 2026-11-01)

Decided with the user on 2026-11-01 and built the same day (ledger `LOOP_PHONE_APP.md`, `PLAN.md` phase 6); the root README, "The phone app", is the user guide.

- **Form:** the same page made phone-friendly and installable to the home screen (a web app manifest and a service worker), opened in a phone view. No app store and no second code base; still plain HTML, CSS and JavaScript with no build step and no outside downloads. Built: `?view=phone` or a home-screen start switches the page to the phone view; installed on the user's Galaxy XCover Pro through Brave ("Install app"), where it runs standalone.
- **Access:** over the user's Tailscale tailnet: `tailscale serve` on the laptop gives the tailnet HTTPS address and forwards to the service, which keeps listening on `127.0.0.1` only. Only the user's own tailnet devices can connect, from anywhere. Prerequisite: HTTPS certificates enabled for the tailnet (Tailscale admin console, DNS; enabled 2026-11-01; the machine names then appear in public certificate transparency logs). Built: `scripts/phone_serve.sh start|stop|status|check` and `scripts/demo.sh --phone`; the script never uses `tailscale funnel` and refuses a serve configuration it did not add.
- **Login:** a separate phone token (`HORUS_COMMANDER_PHONE_TOKEN`), accepted next to the laptop's; restarting the service without it revokes the phone. Same rules as the laptop token: in the URL fragment of the printed address, never in logs or the event stream. Built: the phone view keeps it in the app's own storage so the home-screen app starts logged in, and drops it on a 401.
- **What it can do:** everything the laptop page can: missions, New mission, HOLD / LAND / HOME (with the operator lock), the news feed and drone state.
- **What it shows:**
  - the camera, decided 2026-11-02: what the AI saw. The AI pilot service keeps the pictures its HORUS tools returned to the AI model (the newest 30, at most 8 MB, in memory); the feed shows each as a small thumbnail outside the folded commands, and a Camera tab shows the newest large with its age, the older ones a swipe away. The page downloads a picture only when it shows it, so these cost no extra drone link. An optional Live toggle, off by default, shows the drone camera now, one picture a second, only while the Camera tab is open, with its measured size per picture. Built: `GET /api/ai-view/<id>` and `GET /api/ai-view/latest`, `ai_view` feed events without picture bytes;
  - the AI's work as a feed: the operator's requests and the AI's words in full, and each AI turn's commands and results folded into one collapsed "Show commands" block, opened on demand, like a thinking block in a chat app; emergencies and task results always visible;
  - a compact state line (height, mode, battery, link, what the drone is doing, the operator lock);
  - large HOLD / LAND / HOME within thumb reach, never disabled.
- **Map, optimised for a phone link:** decided 2026-11-02: the map covers the whole GTA map (Los Santos and Blaine County), not a 600 m circle. It comes as square tiles at three levels (250 m with every feature, 1000 m simplified, 4000 m overview). The phone downloads tiles on demand, like Google Maps, and keeps recently used ones up to a cap; an option downloads every tile at once for offline use. Only small changing data travels while it runs (pose, heading, marks, positioned candidates). Built: `scripts/maps/build_gta_tiles.py` builds the tiles once (2249, 157 and 18 tiles; 5.9 MB gzipped in all); hidden passive drone board reads `get_map_index(known_version)`, `get_map_tile(level, x, y, known_version)` and `get_live_map()`; the service answers `GET /api/map/index` and `GET /api/map/tile` with ETag/304 and gzip, and `GET /api/map/live` (about 200 bytes every 2 s). The drone board reads tiles from disk, so the whole map costs it under 40 MB. Built in both control apps: the level is picked by metres per screen pixel (250 m tiles up to 1 m/px, 1 km tiles up to 4 m/px, 4 km beyond), the tiles on screen plus a one-tile margin are fetched four at a time, newest view first, with a coarser tile drawn while a finer one loads; IndexedDB keeps browsed tiles up to 2 MB (least recently used evicted) and the "Offline map" download (every tile, pinned until removed, with `navigator.storage.persist`); a new map version drops every stored tile.
- **Open: camera bandwidth on a real drone (2026-11-01, still to discuss).** The laptop page's live camera reads a JPEG about once a second from the drone board, which on a real drone crosses the drone's radio or internet link on top of what the AI itself pulls. Options to weigh: keep it in simulation only, lower its rate or size, show it only on demand, or show only the frames the AI requested. The phone already does the last two (2026-11-02: what the AI saw, and Live only on demand).

#### Crew, GTA gimbal and GTA route planner (decided 2026-11-03, completed 2026-11-14, phase 7)

Decided with the user on 2026-11-03; ledger `LOOP_GTA_CREW_PLANNER.md`, `PLAN.md` phase 7. Built: the GTA gimbal and `look(pitch_deg, yaw_deg)` (ledger A1–A5), the mod's survey mode and the height map reader (B1, B2), and on 2026-11-13 the drone board's height map, `plan_route` in both modes and the role tokens (C1–C3, D1), the crew with the planner and `ask_planner` (D2, D3), and the `role: planner` tags on the drone board's event log and the AI pilot's records, events and control app feed (D4); D1–D5 were verified on 2026-11-14 by unit tests on Koko, a by-hand start with both tokens and laptop/phone browser screenshots. Also accepted on 2026-11-14: the trial and whole-map height surveys (B3, B4: 2,927 of 2,928 tiles, 7,317,500 cells, 65.17 % no-hit, index version `757a498bed9b5d01`, 12 MB, tile `[-9, 6]` unloaded) and the real-map route timing (C4: 0.41 s fixed and 1.32 s climb-over for 1 km). The Gazebo pan proof (E3) passed on 2026-11-14: `look(pitch_deg=-20, yaw_deg=45)` measured -19.99° pitch and 45.01° yaw, within 0.01°, with before/after frames, and the drone landed IDLE (precision landing, 78 detections, 1 completion). E2 passed on a fresh stack the same day: the commander asked the planner, flew the fixed route (983 m, 7 waypoints at 40 m, arrival 0.3 m from the goal) and then the climb route (274.7 m, 8 waypoints, 8→13→23 m, 5.9 m smallest clearance, arrival (248.3, -0.25, 23) 1.7 m from the goal, held, every waypoint acknowledged) one `goto` per waypoint, with no airborne collision contact and no ArduPilot proximity stop. An earlier climb attempt that ended in a GTA crash and a home-pad reset was rejected and is not counted. Final checks: all 42 `tests/test_*.py` files passed one per Docker command on Koko, and the mod build passed 664 checks with 0 warnings and 0 errors (sha `cbd61ea7`, the installed build). Limits kept in view: GTA crashed five times that day (three during the survey, two during missions), and one 250 m height tile (`[-9, 6]`) stays unsurveyed and is listed in the index. Pilot, spotter, safety officer and the gimbal lease remain later phases.

- **Crew.** The commander stays the only agent that talks to the operator. It hands jobs to crew members, each its own chat with the AI model, its own system prompt and its own drone board role token, so the drone board itself refuses every tool outside the member's job (a prompt never enforces scope). Members go from general to special and are added only where they take load off, never for their own sake. The base crew is planner, pilot, spotter and safety officer; specialists (radio operator, audio spotter and so on) join only when the drone carries their equipment. Every sensing job has at least one member, under the chain that uses it (the audio spotter under the spotter). Phase 7 builds the machinery and the **planner**; the commander keeps its flight tools until the pilot exists.
- **One writer per actuator.** Sensor data is shared: any member may read the same camera frames. Pointing the camera, like flying, has exactly one owner at a time, enforced by the drone board: a second member's `look` is refused with the holder's name, and the commander hands the camera over per leg (pilot in transit, spotter while searching). Precision landing already takes the camera from the AI this way. Since phase 9 the lease is built ("Crew roles: pilot, spotter and safety officer", below): `look` belongs to one role at a time, and precision landing and the operator's lock outrank it.
- **GTA gimbal.** A gimbal device for GTA, `horus/gimbal/gta.py`, on the same MAVLink gimbal-device protocol as Gazebo's (`horus/gimbal/device.py`), talks to `HorusGta.dll` over two small UDP datagrams (setpoint in, measured camera attitude out). The mod points the camera with HORUS's setpoint instead of ArduPilot's placeholder servo mount, which is gone (built 2026-11-03, ledger A1–A5). `look` has pan: `look(pitch_deg, yaw_deg)` with yaw relative to the nose, in every world with a gimbal.
- **GTA height map.** No GTA data on disk has obstacle heights (the navmesh has holes where buildings stand). The mod surveys the whole map once at 5 m cells by casting rays straight down after loading collision at each spot; the result is the top surface (roofs, trees, terrain) per 250 m tile. Rays from above miss what is under an overhang, so routes only ever go over obstacles, never under them.
- **Route tool and planner.** A drone board tool `plan_route` (planner role only) runs A* on the height map and returns waypoints that the commander flies one `goto` at a time, so the AI still chooses each move. Two modes, both decided: one altitude for the whole route (around everything taller), or climbing over obstacles leg by leg. Every returned leg is checked along its whole length against the height map plus the margins before it is returned.

#### Crew command chain (decided 2026-11-14, phase 8)

Decided with the user on 2026-11-14 and built the same day; ledger `LOOP_CREW_CHAIN.md`, `PLAN.md` phase 8. It was proven by unit tests on Koko and by a real-browser run of the Control app against a stub flight link, synthetic heights and a scripted model, with no world.

- **Chain of command.** A member whose job is too big for one chat grows helpers below itself, one level for now. A helper answers only its parent member, a member answers only the commander, and only the commander talks to the operator. `commander.crew.depth` sets the levels (default 1; any other value is refused until a later decision). The agent path already reads as a chain (`planner`, `planner/1`, later `planner/1/2`), so a second level needs a new config decision, not a rewrite.
- **A helper is its parent's role, reduced.** A helper's Drone board tools are its parent's role tools that only read, taken from one explicit allowlist in `horus/mcp_server/roles.py` (`HELPER_ALLOWED`): for the planner `get_state`, `get_map`, `find_place`, `get_area_map` and `plan_route`, not `mark_place`. The rule is fail-closed: a tool reaches a helper only once the allowlist names it, so a new tool nobody classified — the flight and camera-pointing tools (`take_off`, `goto`, `move`, `turn`, `look`, `hold`, `rth`, `land`), the operator tools, every writing tool and `cancel`, which stops a running task — leaks to no helper of any role. `HELPER_EXCLUDED` names those and a test enumerates every tool the Drone board registers and fails while one is in neither set, so each new tool is classified. The Drone board enforces it from the helper's token, never from a prompt or a client filter, as for members today.
- **Helper token, no new plumbing.** Both sides derive the same string from the parent's role token, which they already read: `HMAC-SHA256(role token, "horus-helper-v1:<role>/<n>")` for slots `n` 1 to `HELPER_SLOTS` (8, a constant in `horus/mcp_server/roles.py`). The Drone board adds them where it builds its bearer map; the AI pilot derives a helper's token inside the Crew. `scripts/demo.sh`, `scripts/koko/start_mcp.sh` and `remote_up.sh` change nothing. Considered and rejected: one environment variable per helper slot (more plumbing and another place for a token to leak). Honest costs: the slots exist whether used or not, and they reach read-only map tools only, never flight and never AI contact (below). `max_helpers` must stay within the slots.
- **How a member reaches `delegate`.** The AI pilot service serves one crew endpoint per member, path `/crew/mcp/<role>`, each with its own random per-process token, next to today's commander endpoint `/crew/mcp`. A member's session (Claude Code, omp) gets that endpoint as its `crew` server; the API backends call the same `CrewServer` in process. Its one tool is `delegate(parts)`: a list of plain-words parts, one helper per part, run in parallel, and the call blocks until every part answers or its time runs out. The answer is JSON `{"parts": [{"part": 1, "answer": "..."}, {"part": 2, "error": "..."}]}`, so a failed part is an entry and not a lost answer. The endpoint knows its caller from the bearer token: a member's token maps to its own role, so a member can only grow helpers of its own role. The commander's endpoint exposes only the `ask_*` tools and a helper gets no endpoint at all, so no member can ask another member and no helper can delegate.
- **Helper prompt.** A new Drone board prompt `horus_crew_helper(role)`, read by the Crew and given to every helper of that role: a helper of that member (its own path travels in front of each part, `[planner/1] ...`), its reduced tools, one part only, never fly, never talk to the operator, answer in plain words or in its parent's answer shape for that part, and, if the load watch tells it to stop early, answer with what it has and name what it left out. `horus_planner` gains the same guidance about its helpers: delegate when the request has independent parts or is too big, split only along parts that do not wait on each other, check and combine what comes back, and remember its helpers cannot `mark_place`.
- **Load watch.** The Crew measures every agent, member and helper, every `commander.crew.load_check_s` (10 s): questions waiting behind it (a member's question queue; today the commander asks one question per member at a time, so it is 0 or 1, and the signal mostly guards later askers), the running turn's time against its own limit, and how full its chat is. Chat fullness uses the figures the backends really report, Claude Code's `result.usage` and the API backends' `response.usage`; omp reports no usage at all, so there, and wherever a figure is not known yet, the backend counts the characters it has seen (sent messages, assistant text, tool arguments and results) divided by four, and the event says `source: "proxy"`, an honest estimate and no more. The ratios run against the turn limit, `load_notice_ratio` (0.75) and `context_budget_tokens` (200000). Over a limit, at most once per agent per `load_notice_every_s` (60 s), the Crew publishes `crew_load` on the feed and tells that agent to divide its job: a running Claude Code turn has the notice folded into it at its next tool call; an omp or API agent that is running gets it with its next question, because neither can be reached inside a turn and a separate message would buy a whole extra turn with nobody waiting for its answer; an idle agent gets it at once; a helper is told to answer early with a partial part, since it cannot delegate. Dividing is always the agent's decision, and the notice never interrupts a turn.
- **Bounds and lifetime.** `commander.crew.max_helpers` (3) bounds the helpers alive under one parent at once, `max_agents` (6) the agent sessions alive at the same time (the commander, its members and the helpers then running), and `depth` (1) the levels; a `delegate` asking for more parts than there is room for is refused with the limit named. A helper's slot frees when its session closes, so a long mission can delegate again. A helper's limit is `helper_timeout_s` (120 s), clamped inside its parent's remaining question time, so no helper outlives the question it serves: a `delegate` opens all its sessions in parallel and sets their limit only once they are open, so a real Claude Code or omp start-up (seconds each) is paid once and charged to the helpers, not to the parent's deadline. When that start-up alone uses up the remaining time, every part comes back as an error entry and every session opened is closed again. Its session opens with the delegate call and closes when the call returns, fails or is cancelled, also when only one of several opens fails (the helpers that did open are closed and their slots freed); the Crew also closes helpers on a mission reset, an operator emergency and service shutdown, so no model process is left behind.
- **Emergencies and resets stop the whole tree.** An operator emergency or a mission reset runs today's path (`Crew.interrupt`, `Crew.reset`) over every member and every helper: their runs are cancelled and their model turns interrupted at once, never waiting for a model to finish.
- **Safety.** `PLAN.md`'s rules hold unchanged: the AI chooses one base move at a time, emergencies skip the AI and lock its flight tools, and the link-loss failsafe is unchanged. No helper has a flight tool, a camera-pointing tool or `operator_release`, so nothing below the commander can move the drone, undo an emergency or lift the operator lock.
- **Contact.** Members count as AI contact exactly as today; helpers' calls do not. The Drone board decides from the token: `roles.counts_as_contact(role)` is true for the main token and a member, false for a helper path, and the tool context skips `note_supervisor_contact` for a helper. A refused helper call never counted anyway. So a helper cannot hold the "AI goes quiet: hold, then home" failsafe off by itself; during a long delegated job the commander's own event pump (`wait_events` on the main token) keeps the link alive, as it does today.
- **Records.** Every helper record carries `role: planner` and `agent: planner/1`, the agent path, in the Drone board event log, on `/events` and in the AI views store; a member's records keep `role` alone. The number is the helper's slot under that parent, the lowest free one, and it is reused once that helper's session closes, so two live helpers of one parent never share it. `crew_load` carries `role`, `agent` for a helper, the signal (`turn`, `chat` or `queued`), the measured ratio and the limit. The Control app names a helper "Planner helper 1" on laptop and phone, and folds each agent's commands into its own block, keyed by the agent path so a helper's commands never mix with its parent's.
- **Config.** New keys under `commander.crew`, with defaults: `max_helpers: 3`, `max_agents: 6`, `depth: 1`, `helper_timeout_s: 120`, `load_check_s: 10`, `load_notice_ratio: 0.75`, `load_notice_every_s: 60`, `context_budget_tokens: 200000`. They are validated when the AI pilot starts the crew: finite positive numbers, `helper_timeout_s` and every `<role>_timeout_s` below `commander.timeout_s`, `max_helpers` within `HELPER_SLOTS`, `depth` exactly 1, and `max_agents` at least the commander and its members.

#### Crew roles: pilot, spotter and safety officer (decided 2026-11-14, built 2026-11-15, phase 9)

Decided with the user on 2026-11-14 and built on 2026-11-15; ledger `LOOP_CREW_ROLES.md`, `PLAN.md`
phase 9. It completes the
base crew the user approved: the planner (built, phase 7) and three more members, each a real model
session with its own chat, its own Drone board role token and its own prompt, under the commander,
which stays the only agent that talks to the operator. Proven by unit tests, a real-model run without
a world and a live Gazebo flight on Koko (ledger F1–F3), and on 2026-11-15 by a full-crew GTA V
flight on Koko: the same five tokens on `sim/run.sh start --gta`, the planner's climb route (701.9 m,
10 waypoints, 5.1 m clearance, arrival 0.35 m from the mark at 20 m) and a fixed 70 m route flown one
`goto` per waypoint by the pilot, the spotter's camera lease with two measured looks, the commander's
flight tools refused and a test runner's operator LAND (the control app's operator path, never the
user) ending it disarmed at the destination with no mod contact — a separate recovery sortie was
the one that landed back on the home pad. The GTA profile's
`pilot_timeout_s: 600` is therefore flown; its `safety_officer_timeout_s` (60 s default) is not enough
there — it timed out twice, and its `stop` verdict on the 70 m corridor (no obstacle data in GTA's
area map) is recorded as advice the test runner answered with the surveyed height map. The diagram did not change: the Crew block `#5c06` and
its arrows are as they were, and its label's role list now reads "planner, pilot, spotter,
safety officer". The requests
stay the existing ones: a `MemberSpec` plus two `commander.crew` settings per member, its tools in
`CREW_ROLES`, its text in `horus/mcp_server/guidance.py`.

- **One flight writer, decided by the Drone board.** With `HORUS_MCP_PILOT_TOKEN` set, the pilot is
  the only role that holds the AI flight tools (`take_off`, `goto`, `move`, `turn`, `look`, `hold`,
  `rth`, `land`) and `cancel` — stopping a running move is flying too — and the main token loses all
  nine: the Drone board removes them from its `tools/list` for the main token and refuses each call,
  naming the pilot. The commander's model
  therefore never sees them, whichever provider it runs, and nothing relies on a prompt. Unset, the
  board keeps today's rule (the main token flies): that is the no-pilot mode, chosen by not setting
  the token, for by-hand MCP clients that must fly; it is announced at Drone board start and by the
  AI pilot service. There is no second switch, so the two sides cannot disagree and two writers
  cannot exist. The control apps keep `operator_emergency` and `operator_release`, which never pass
  through a model.
- **Asks, not orders.** The commander reaches the new members over its own crew endpoint with
  `ask_pilot(request)`, `ask_spotter(request)` and `ask_safety_officer(request)`, built exactly like
  `ask_planner`: one question at a time per member (its lock), bounded by
  `commander.crew.<role>_timeout_s`, and an operator emergency, a mission reset or the crew's
  shutdown cancels every member's and every helper's running work at once, never just the active ask.
  A member is woken only by an ask or by its own helpers' answers: no member runs a polling loop.
  The commander's own prompt gains one paragraph per member it actually has, built from
  `crew.roles` (today's text appears only when a planner is present, which would leave a pilot-only
  crew without instructions): what to ask it, what its answer means, and what it will never do.
- **The pilot flies one leg per ask.** Its prompt: choose each base move yourself, wait for each
  task, fly the leg the commander asked for, and answer before the question's time ends; one or two
  moves per turn is normal. Its answer is one JSON object,
  `{"summary": one line, "state": "flying"|"arrived"|"held"|"idle"|"landed"|"refused",
  "tasks": [{"task_id", "tool", "status"}], "next": one line}`, checked by the Crew like the
  planner's. The `state` and `tasks` are the pilot's report, never the commander's evidence: the
  commander keeps every read tool and checks the task ids with `get_task_status`/`wait_for_task` and
  the pose with `get_state` before it tells the operator the drone is idle. A move still running when
  the pilot's question times out finishes on its own and the drone then holds; the ask ends in a tool
  error naming `commander.crew.pilot_timeout_s`, and the commander reads what is flying instead of
  assuming nothing is. Every flight call the pilot makes reaches the feed as `role: pilot` while it
  flies, so the operator sees the flight as it happens.
- **Camera lease, one owner at a time.** Phase 7's rule ("pointing the camera, like flying, has
  exactly one owner") becomes Drone board state: one lease names its role and the leg it serves. A
  new tool `set_camera_owner(owner, leg)` hands it over in one call, only the main token may call it,
  and it returns the previous holder. The owners that may hold it are exactly the roles that may call
  `look`: `pilot` and `spotter` when their tokens are set, `main` only in the no-pilot mode (with a
  pilot, the commander's `look` is refused with the flight tools), and `none` to park the camera;
  `set_camera_owner` refuses an owner the board did not configure, naming the ones it has. At board
  start the lease belongs to the first of `main`, `pilot` that may point, else `none`. `look` is
  refused for a role that does not hold the lease, and for a role another holds, with the holder and
  its leg named in the error; `get_state` reports `camera_lease` (`owner`, `leg`, `since`, and
  `preempted_by`), and a `camera_lease` event publishes every change to the feed. The commander hands
  the camera per leg: the pilot while it transits, the spotter while it searches, and back to the
  pilot or `none` between legs. Helpers
  still never get `look` or `set_camera_owner` (`HELPER_ALLOWED`/`HELPER_EXCLUDED`), so nothing below
  a member points the camera.
- **What the lease does not cover.** The lease governs `look`, the role-commanded aim; it is not a
  second flight control. The executor re-aims the gimbal to the last commanded direction without a
  role's call (a skill preempting precision landing, a take-off, the restore after an emergency
  hold), and `turn` or any heading change rotates the nose and the nose-relative camera with it.
  So the commander hands the camera to the spotter only while the vehicle holds, and the spotter's
  answers say the view moves when the flight writer turns. `set_mode` stays with the commander: it
  pauses detection for every reader, which is not the spotter's call to make; `point`,
  `set_vocabulary` and the region watches write shared perception state and are the spotter's job,
  logged with its role so the commander can see what changed.
- **What outranks the lease.** Precision landing is the executor's, not a role's: while RTH/LAND own
  the camera, every `look` is refused with the executor's own message, the lease keeps its last
  owner, and `preempted_by` says `precision_landing`; the camera returns to the look direction the
  executor restores when the landing ends. An operator emergency already refuses every AI flight
  tool; this phase extends that lock to `look` (the camera is an actuator with one writer), so no AI
  role points the camera until the operator's next mission releases it. Perception writes stay
  outside the lock — they change what is seen, never what flies — and so does a read. A refused call
  reaches no tool and is logged with its role like any other.
- **Identity stops at the Drone board.** The executor cannot tell its callers apart: a change of
  caller is a change of bearer token, and the board is the only place that knows it. That is why
  every rule of this phase — who flies, who points, what a helper gets — lives in the board's role
  gate, and the executor keeps its global operator lock and pilot-override handling unchanged.
- **The spotter senses and points only with the lease.** Tools: the camera and detection reads, the
  perception writes that are its job (`point`, `set_vocabulary`, `watch_region`,
  `remove_region_watch`), the task and event waits, and `look` under the lease. It answers
  `{"summary", "observations": [{"text", ...}], "hazards": [...], "camera": {looked, pitch_deg,
  yaw_deg}}`; tracker IDs are the identity it reports, detector labels stay untrusted text, and it
  never flies and never talks to the operator. Its answers are data the commander acts on.
- **The safety officer advises, nothing more.** Read tools only (state, pose and proximity, link,
  frames and candidates, regions, task status and waits, map lookups); no flight tool, no `look`, no
  perception write, no `cancel`, no operator tool. It answers
  `{"summary", "verdict": "clear"|"caution"|"stop", "hazards": [{"text", "severity", "evidence"}],
  "advice"}` and names the evidence and its age. It has no daemon and no polling: the commander asks
  it when a leg ends and when an alarm arrives, and passes its verdict to the operator as advice.
- **Role tool lists.** `pilot`: the eight flight tools, `cancel` (its own moves), `get_state`,
  `get_map`, `get_link_status`, `get_frame`, `get_raw_frame`, `list_candidates`,
  `get_candidate_motion`, `list_region_watches`, `get_task_status`, `wait_for_task` and
  `wait_for_event`. `spotter`: `look`, `get_state`, `get_map`, `get_link_status`, the four camera and
  detection reads, `list_region_watches`, `get_task_status`, `wait_for_task`, `wait_for_event`,
  `point`, `set_vocabulary`, `watch_region` and `remove_region_watch`. `safety_officer`:
  `get_state`, `get_map`, `get_link_status`, `get_frame`, `list_candidates`, `get_candidate_motion`,
  `list_region_watches`, `get_task_status`, `wait_for_task`, `wait_for_event`, `find_place` and
  `get_area_map`. `planner` is unchanged. `plan_route` stays planner-only and `set_camera_owner`
  main-only; a helper gets its parent's role reduced by `HELPER_ALLOWED` as before, so a pilot helper
  can read what flies but never fly, point, cancel or hand over the camera.
- **Bounds and config.** `max_agents` rises from 6 to 8, so the commander, its four members and up to
  three helpers under one member fit (6 would leave one helper slot in all); `max_helpers` (3),
  `depth` (1) and `helper_timeout_s` stay. New keys under `commander.crew`, with defaults:
  `pilot_timeout_s: 150`, `spotter_timeout_s: 90`, `safety_officer_timeout_s: 60`, and
  `<role>_model` for each, which overrides the provider's model field exactly like
  `planner_model`. All are validated like the planner's and must stay below `commander.timeout_s`
  (the shipped profiles use 900 s; the GTA profile sets `pilot_timeout_s: 600` for its kilometre
  legs). Like the planner today, every configured member's session starts with the mission, so the
  crew pays its four model start-ups once and the load watch measures them from then on; if one
  cannot start, the crew does not start, so the commander is never told it has a member it does not.
  The four members run the commander's provider, so Claude Code, omp, Anthropic and OpenAI
  all work unchanged, and each member's endpoint offers its `delegate` as the planner's does. A test
  keeps `MEMBERS` and the settings fields in step, so a member without its two keys fails at
  start-up with a clear message.
- **Tokens and start-up.** One environment variable per member, as for the planner:
  `HORUS_MCP_PILOT_TOKEN`, `HORUS_MCP_SPOTTER_TOKEN`, `HORUS_MCP_SAFETY_OFFICER_TOKEN`; each must
  differ from every other board token. The helper tokens are still derived per role, so no variable
  is added for them — but they are bearer tokens too, so `Crew.credentials` now lists every derived
  helper token along with the endpoint and member tokens, and nothing they name can reach a record.
  `scripts/demo.sh` generates and shares the four crew tokens (like the planner's today) and passes
  each to the Drone board and the AI pilot service; `scripts/koko/start_mcp.sh` reads five stdin
  lines (main, planner, pilot, spotter, safety officer) and `remote_up.sh` writes them, empty
  allowed, so a by-hand start can still choose its crew. The service's epilog, start-up line and
  `README.md`'s token convention name all four members and say who flies.
- **Contact and records.** Members count as AI contact exactly as the planner does; helpers still do
  not, so a pilot's long flight keeps the supervisory link alive through its own board calls. Every
  record carries `role` (`pilot`, `spotter`, `safety_officer`), a helper's also its agent path, and
  the feed names them "Pilot", "Spotter", "Safety officer" and "Pilot helper 1" on laptop and phone.
- **What is decided here, and what is not.** Board-enforced, never prompt-enforced: the flight
  authority (the commander points no camera either while a pilot is configured), the role tool
  lists, the helper reduction and the camera lease. Not in this phase: any
  new block or arrow, an autonomous pilot or safety-officer loop, a second helper level (built in
  phase 10 below), GTA flight
  proof (Gazebo on Koko is the live proof; no GTA crash debugging), and any new runtime dependency.

#### Dynamic crew command chain (designed and built 2026-11-17, phase 10)

Designed with the user on 2026-11-17 and built the same day; ledger `LOOP_DYNAMIC_CREW.md`,
`PLAN.md` phase 10. It extends the built phase 8 chain from one helper level to a bounded,
model-driven hierarchy: a member may delegate to helpers, and a helper below the configured maximum
may delegate again. The diagram does not change: there is no new block and no new arrow, and the
Crew block's role label is unchanged. The existing `Crew`, `MemberSpec`, `delegate` tool and load
watch were extended, not replaced.

- **What "dynamic" means, and what it does not.** The host measures load and publishes a signal;
  the model decides whether its job really has independent parts and calls `delegate(parts)`. The
  Crew never splits a request semantically and never spawns a helper from a threshold: a
  deterministic machine cannot know which parts are independent, and phase 8's real-model runs
  showed a model may correctly decline to delegate a cheap job. `crew_load` and the load notice are
  advisory input to that decision, not an automatic action.
- **Chain and depth.** `commander.crew.depth` is the number of helper levels, accepted as 1 or 2;
  `2` is the default, with `depth: 1` kept as the explicit one-level configuration. A helper at
  depth 1 gets `delegate` when `depth` is 2; a helper at the maximum depth gets no crew endpoint and
  no `delegate` tool, so it cannot spawn a child by any route. The default follows the user's
  requested command chain; the existing `max_agents` and `max_helpers` bounds still cap the tree,
  and no model is forced to use the second level.
- **Helper tokens, without new plumbing.** Both the Drone board and the AI pilot derive the same
  bearer token recursively from the member's role token:
  `HMAC-SHA256(parent token, "horus-helper-v1:<parent path>/<n>")`, where the root parent path is
  the member role (`planner`) and a child's parent token is the helper token of `planner/1`. Slots
  are 1..`HELPER_SLOTS` (8) under every parent, and the Drone board enumerates only paths up to a
  hard `MAX_HELPER_DEPTH` of 2. The existing depth-1 tokens do not change, so a `depth: 1` crew and
  an unmodified start script keep working. `_parse_role` accepts a root role plus one or two numeric
  segments, `agent_path` returns the full path (`planner/1/2`), `crew_role` still names the root role,
  and `counts_as_contact` stays false for every helper depth. `roles_summary` reports the two levels.
  A depth-2 helper's tools are still `role.tools & HELPER_ALLOWED`, identical to depth 1: no new tool
  and no actuator privilege is gained by nesting. Depth 2 requires the Drone board and the AI pilot
  service to be updated together; an old board does not know the nested tokens, while a new board
  keeps accepting every old depth-1 token and a depth-1 crew never asks for a nested one.
- **Per-parent crew endpoints.** The AI pilot service routes `/crew/mcp/<parent path>` to that
  parent's endpoint. A member keeps its existing per-role endpoint and random per-process token; a
  helper that may delegate gets its own FastMCP app and a **random token for that session
  incarnation**, bound to its `agent_id` and lifetime, whose `delegate` tool calls
  `Crew.delegate(parent_path, parts)` with the parent fixed by the route. The token is not derived
  from the reused path: when the helper closes, the path's old token is unauthorized, and a later
  helper reusing the path gets a new one. The helper's model cannot name another parent, choose a
  path or reach a sibling endpoint: it holds only its own session token, and the server checks the
  exact path. The endpoint app and its MCP session manager run in a task owned by that helper and
  close with it; `Crew.endpoint`, `Crew.authorized` and the service's crew route use the
  path-and-session form. `Crew.credentials` lists active and recently closed random endpoint tokens
  plus every board helper token in the finite tree, and the Control app's event hub reads that live
  list, so no record can carry a working one.
- **Bounds, reservation and races.** `max_helpers` still caps the helpers alive under one parent,
  and `max_agents` still caps live agent sessions across the whole tree (the commander, members and
  every helper at every depth). Before any await, `delegate` atomically reserves its chosen slots
  and its share of `max_agents`; helpers still opening count as live, so two members (or two calls)
  delegating concurrently cannot both spend the same free slot or exceed the budget. A failed or
  cancelled open releases its reservation in the same `finally`; a registered helper moves from
  "opening" to live without double counting. The lowest free slot under the calling parent is used;
  a concurrent call cannot reuse it.
- **Deadlines and lifetime.** A root question keeps `commander.crew.<role>_timeout_s`. A helper's
  limit is `min(commander.crew.helper_timeout_s, its parent's remaining question time - 2 s)`; for a
  helper that delegates, the parent's remaining time is the helper's own `started_at + timeout_s`,
  so each level is clamped inside the one above. A `delegate` is accepted only while its parent has
  an active question, or an active helper turn: a member endpoint request that arrives after the
  ask ended is refused and starts no helper. Helpers open in parallel and their limit is set
  after they are open, so session startup is charged to the helpers, not to the parent's remaining
  time. A helper and all its children live only for the `delegate` call that created them: every
  exit closes them. A helper being closed stays in the live capacity count until its backend and
  endpoint stack have actually torn down, so a concurrent delegate cannot reuse its slot or exceed
  `max_agents` during teardown. Operator emergency, mission reset and service shutdown cancel the tracked
  `delegate` tasks and close every helper tree, deepest first, so a helper opened during a cancel
  cannot survive as an orphan.
- **Load watch.** The measured signals stay the same: `turn` (elapsed against the agent's own
  limit), `queued` (questions waiting behind the running one) and `chat` (reported prompt tokens, or
  the backend's character proxy marked `source: "proxy"`). `crew_load` gains `agent_depth` and
  `can_delegate`; it remains an overload signal, never an automatic spawn. A notice is never sent to
  an idle agent, because that would start a model turn with no parent question and could delegate or
  replay work; it is queued and prepended to the agent's next question. Claude Code folds a notice
  into a running turn at its next tool call; omp and the API backends cannot be steered mid-turn, so
  a running member holds its notice for the next question and a running helper of those providers
  gets only the feed event, never a claim that its model saw it. A helper that cannot delegate is
  told to answer early with what it has, not to divide.
- **Records and the Control app.** Every helper record keeps `role` and the full `agent` path, and
  gains a per-session identity (`agent_id`, path plus a generation or short id) so two sessions that
  reuse the same slot are not folded together in the feed. The page labels a path recursively
  ("Planner helper 1", "Planner helper 1/2") and keys each command block and phone group by
  `agent_id`, falling back to the path and then the role. The Drone board's event log keeps `role`
  and `agent`; the Crew's forwarded records and `crew_load`/`crew_delegate` events carry the session
  identity.
- **Safety and contact, unchanged.** Helpers at every depth remain read-only: no flight, camera
  pointing, writing, `cancel` or operator tool, through the existing fail-closed
  `HELPER_ALLOWED` rule, not a new denylist. They never talk to the commander or operator and never
  count as AI contact. No helper can lift the operator lock, move the drone or change the camera
  owner. The operator's emergency path stays outside the crew.
- **Evidence.** Unit tests ran on Koko in an isolated scratch checkout and `--network none` test
  container, never `horus-loop`: `test_mcp_auth.py` 5, `test_mcp_server_roles.py` 24,
  `test_crew.py` 74, `test_commander_server.py` 29, `test_commander_api.py` 8,
  `test_config_profiles.py` 21, `test_claude_code_commander.py` 16 and `test_omp_commander.py` 10
  passed. They cover recursive board tokens and paths, grandchild reduced tools/contact, nested
  `delegate`, per-session endpoint tokens and stale-token refusal after path reuse, atomic
  reservation under concurrent delegates, nested deadlines, descendant cancellation, no idle load
  notice, and recursive/agent-id records. A real omp model run without a world (scratch service on
  port 8877, separate board port, stub flight link, synthetic heights) produced
  `crew_delegate` events for parent `planner` with `planner/1` and `planner/2`, then for
  `planner/1` and `planner/2` with their grandchildren; the grandchildren's board records carry
  `agent: planner/1/1`, `planner/1/2`, `planner/2/1` and `planner/2/2`, and their answers came back
  through both helpers to the planner. The scratch profile set `max_agents: 12` to fit the model's
  two root helpers and four grandchildren; the shipped default remains 8 and the cap has unit
  coverage. A real browser proof on the same isolated service showed the laptop feed's
  "Planner helper 1/2" labels and the phone's separate folded blocks for two incarnations of
  `planner/1` (agent ids `planner/1#14` and `planner/1#15`); screenshots are under
  `/tmp/horus-dynamic-live-20261117205825/screenshots/`. The isolation survey found GTA/SITL
  already stopped, no board listener on port 8000, and the user's service on 8766 plus an unrelated
  tunnel 18080 -> Koko:8000 still live; the phase used fresh tokens and separate ports, and touched
  none of those processes. The live simulation is untouched.

#### Standalone HORUS Studio, built-in 3D test world, and documentation site (decided 2026-11-26, phases 12–13)

Decided with the user on 2026-11-26 (`PLAN.md` phases 12 and 13, numbered after the crew and bench phases 8–11). Built 2026-11-26.

- **One-line install and single `horus` command.** Normal users on Windows and Linux (and macOS) install HORUS with a single command (`install.sh` / `install.ps1` bootstrapping an isolated `uv` environment, or `uv tool install horus-drone` / `pip install horus-drone`) without Docker, Gazebo or GStreamer. Running `horus` starts the loopback **HORUS Studio** server, generates session tokens automatically, and opens the control app in the user's browser; `horus tui` opens the terminal control app and `horus mcp` runs the headless drone board.
- **Operator Studio supervisor (`horus/studio/`).** Lives strictly on the operator side of the host service (`127.0.0.1`, authenticated by `HORUS_COMMANDER_TOKEN`, never exposed as an MCP tool to the AI model). It downloads and SHA-256-verifies missing ONNX models and the real `arducopter` SITL binary on demand (`horus/bootstrap.py`), starts and stops one session at a time (Built-in 3D world, Real Drone over serial/UDP/remote MCP, Gazebo or GTA V) inside OS-managed process groups / Windows Job Objects, stores AI provider credentials locally (`0600`, write-only to the UI), runs hardware pre-flight checks, and shapes/cuts the host AI-to-drone MCP link for cross-platform latency and `auto_rth` testing without touching MAVLink.
- **Built-in 3D test world (`horus/world/`).** A cross-platform Python/MuJoCo 3D test world that runs real `arducopter` SITL (`--model JSON`) directly without `sim_vehicle.py`, feeds 7-beam ToF + downward rangefinder `DISTANCE_SENSOR` messages, drives a 2-axis MAVLink gimbal (`GimbalDeviceEndpoint`), renders textured indoor/forest/urban scenes with human meshes and an AprilTag landing pad over the pull-frame TCP camera protocol (`sim://`, bypassing GStreamer), and provides a second offscreen 3D follow/orbit spectator camera directly inside the web UI.
- **Documentation site (`site/`).** An Astro Starlight documentation site published to `https://horus-drone.github.io/horus/` (also serving `install.sh` and `install.ps1`), paired with a concise, modern root `README.md`. Lecture deliverables under `docs/` stay untouched.

## Scope tiers

The must-have core alone answers the research question; everything else is added only once the core flies reliably.

| Tier | Includes | Evaluation |
| --- | --- | --- |
| **Current core** | One-base-move loop, role-scoped Crew, operator lock, camera lease, numbered observations, `point` compensation, ArduPilot integration, Control app, built-in 3D, Gazebo and GTA Test worlds | [HORUS-Bench families F1–F6](bench/README.md#task-families) exercise flight, grounding, watches, routes, authority and composed missions in Gazebo and GTA V; the built-in 3D backend covers fixed-scene F1/F5 smoke runs. |
| **Research evaluations not yet established** | Repeated-trial latency, target identification, link-loss recovery and landing accuracy | [Governance, scripted and model tiers](bench/README.md#tiers); matched arms, [version campaigns](bench/README.md#version-campaigns) and the [Safe Mission Envelope](bench/README.md#preregistered-statistics) in Gazebo and GTA V. |
| **Unbuilt extensions** | Companion-board deployment, native link encryption, specialist recognition/training, offline mission packages, thermal modules, VIO, multi-drone | Require separate implementation and validation; not current contributions |

Experiments need replayable inputs and recorded tool, event and state evidence. HORUS-Bench plays the operator through the AI pilot API, calls the Drone board through MCP and reads Test world topics for scoring. It is test tooling, not another diagram block or arrow.

## Real-time grounding and latency

Numbered observations let the AI refer to candidates without inventing pixel boxes. Flight moves still take coordinates or headings; `point` separately accepts a description or a source-image box. A late model answer must be checked against current state rather than assumed valid because it names an ID.

### Primary: set-of-mark ID pointing

1. Camera vision detects objects using the configured detector and, when available, vocabulary grounder. IDs track associations across frames and may survive short occlusions within the configured lost-track retention; they are not an identity guarantee or an autonomous search mechanism.
2. The Drone board returns a timestamped, downscaled frame (up to 640 px JPEG) with numbered marks and a table of candidate IDs and boxes.
3. The AI reads those observations, optionally calls `point`, and chooses positional or heading-based Flight moves through the role allowed to fly.
4. Flight tools do not accept a tracker ID or autonomously chase a target. An object that leaves the view is not searched for onboard; the AI can re-point when it sees it again.

### Description-based pointing and vocabulary detection

`point(frame_id, description|box)` resolves a description through the grounder or takes a box in the source image. The Drone board sets `perception.point_compensation`; the model cannot change it. The default `full` uses frame history, tracking and appearance matching. `track_only` requires an existing track association when the frame is old. The benchmark-only `none` applies the stale box to the latest frame without compensation. The tool result reports the mode as `compensation`. This does not change Flight moves or restore an expired frame. The default 30 s frame history can be shorter than a model step, so the controlled arm comparison uses scripted calls.

The same grounder can also detect the configured vocabulary continuously. GTA startup does not automatically start it, so a GTA run can be detector-only unless the service is started separately. A fresh frame and candidate state are needed when an old selection cannot be resolved.

For evaluation, `server.evidence_log` retains full non-passive tool results and saves image blocks in `frames/` beside the Drone board event log. Board events carry `monotonic_s` to relate a frame's capture time to wall time. `commander.evidence_log` archives what each model received in `ai_views/` with an `ai_views.jsonl` index, before applying the in-memory display cap. The options default off.

### Reducing latency itself

- **Hold while waiting:** the flight writer can request `hold` or wait before the next move. With a pilot configured, the commander asks the pilot rather than calling `hold` itself; there is no universal automatic hold on every model query.
- **Small payloads:** compressed low-res frames or region crops only.
- **Ground-station edge tier (optional deployment):** a separately configured grounding service can move expensive perception off the companion; performance must be measured on the chosen host.
- **Event-driven queries:** the service forwards relevant task, link, operator and perception transitions rather than using a fixed model-control timer. A Crew member is asked explicitly, not run as an autonomous polling controller.

Frames and observations expose metadata for age-aware decisions; this does not make all model statements fresh or independently verified.

## Specialized recognition (future work)

Not built: the target profiles and embedding/tiny-head recognition modes (steps 1–2) were removed on 2026-10-29 (see History), so tracker identity comes only from the tracker's own appearance gallery and `point`. The ladder below stays the plan for specialist recognition.

The manager agent climbs a three-step ladder and stops at the first step that works; fine-tuning is the last resort, not the default.

| Step | Method | Time to ready | Where it runs | Best for |
| --- | --- | --- | --- | --- |
| 1 | Class-agnostic detector + embedding match against reference crops | Seconds | Onboard, no training | A specific person (ReID / face), a specific object |
| 2 | Tiny classifier head on frozen-backbone embeddings, 20–100 crops | Seconds to 1 min | Onboard CPU or cloud | A small set of look-alike objects |
| 3 | Fine-tuned YOLOv8n, auto-labeled | \~15–45 min | Cloud GPU + TIDL compile | A *type* of object or shape (valve model, crack, debris), long offline missions |

For a specific person, stay on step 1: fine-tuning YOLO on one person from a few photos teaches "person", not "this person". Identity is an embedding problem.

### Step 3 pipeline (planned specialist training)

```mermaid
flowchart LR
  A["Collect<br/>refs + drone keyframes"] --> B["Auto-label<br/>Grounding DINO / SAM"]
  B --> C["Augment<br/>scale, blur, light"]
  C --> D["Fine-tune<br/>YOLOv8n"]
  D --> E["Validate<br/>held-out frames"]
  E --> F["ONNX → TIDL<br/>calibrate on real frames"]
  F --> G["Sign + load onboard<br/>shadow mode"]
```

Planned, not built: the commander would ask for a specialist from a description and reference images and get a task back; the job runs in the cloud while the drone keeps working with its generic detector meanwhile. The signed result would then be loaded onboard in shadow mode. No MCP tool exists for either step yet.

- **Frozen architecture (proposed):** prove a chosen YOLOv8n configuration compiles on the selected accelerator, measure any CPU fallback, then validate each weight update. No successful TIDL compilation is claimed here.
- **Data from the drone's own camera:** recent keyframes are included so the training data matches the real viewpoint and sensor.
- **Quality gate:** below a set mAP on held-out frames, the model is rejected and the agent falls back to embeddings.
- **Shadow mode:** the specialist runs next to the generic detector for a short check before its candidates are trusted.
- **Safe loading:** mode switches only while hovering; a specialist only proposes candidates and never touches flight or avoidance.

This pipeline has not been implemented or validated end to end in simulation or on a real board.

## Disconnected autonomy (stretch)

Not implemented: disconnected mission execution, store-and-forward and link-aware return. The current response to lost supervisory contact is hold/return-home handling, subject to navigation and world-specific limitations. The following is an extension proposal, not the current architecture.

**Mission package** (signed, sent before link loss):

| Field | Example |
| --- | --- |
| Goal | Find this person |
| Target profile | Embeddings, attributes, reference crops, optional specialist model |
| Search plan | Area, pattern, altitude |
| Thresholds | Match vs. "maybe" confidence |
| Allowed actions | Observe, record, hover, mark; nothing irreversible |
| Budgets | Max time, battery reserve, max distance |
| Return conditions | Found, time up, battery low, uncertain |

The executor runs the package as a rule-based behavior tree; it never invents new goals.

- **Store-and-forward:** candidates (crops, scores, pose, time), keyframes, coverage, events and link quality per position; uploads best matches first on reconnect.
- **Link-aware return (proposed):** evaluate whether recorded breadcrumbs and a measured battery reserve can support return to a known-link location; neither drift bounds nor reaching home are guaranteed by the current implementation.
- **Link-loss experiment (proposed):** use `tc netem` delay/loss/full cut on an isolated supervisory-link interface, never on MAVLink. Hardware experiments wait for bring-up. Deliberate impairment makes the condition measurable and repeatable rather than assuming an indoor dead zone.
- **Privacy requirements (proposed):** establish the lawful SAR basis (KVKK / GDPR), retention/deletion policy and log encryption before real deployment. These controls are not established merely by using mission-scoped chats.

## Safety and MCP interface

ArduPilot's configured avoidance and failsafes remain below HORUS's supervisory moves, and emergency tools preempt AI work. They do not cover every obstacle, sensor blind spot or navigation failure. There is no geofence, so nothing bounds how far or how high a move goes: a bad AI decision can leave the area or encounter a ceiling. Flight-target validation checks finite inputs, positive take-off height and resolved translation targets above home; HORUS does not clamp those targets into a flight envelope. Gimbal travel and the turn-sweep argument have separate actuator/API bounds.

- **Collision avoidance:** simulation range sensors feed ArduPilot through MAVLink `DISTANCE_SENSOR`; the physical ToF payload remains planned. Sparse beams can miss poles, overhangs or surfaces outside their coverage. Monocular observations are not an independent safety guarantee.
- **Verify avoidance in Guided mode per configuration.** Recorded sensor-covered simulation stops do not establish obstacle coverage at every speed, in every direction or on hardware. Repeat the relevant proximity case after firmware, sensor or controller changes.
- **Odometry and RTH:** GPS is the shipped default; the optional GPS-free profile uses simulated optical flow and downward ranging. AprilTag-assisted landing exists in the executor, but real navigation and landing accuracy remain unvalidated. Breadcrumb retracing is planned; GTA's recorded RTL failure remains an explicit limit.
- **Supervisory-contact timeout:** a running move is not immediately interrupted when MCP contact stops. Automatic RTH is evaluated only when armed, no task is active, and the executor is in an eligible `HOLDING` state. It fires after `link_loss_rth_delay_s` (default 30 s) since the later of entering hold and the last counted contact. Non-passive main/member calls refresh contact at start and completion; passive display reads, helpers and refused calls do not. The commander's event long-poll counts as contact, so model silence alone is not necessarily link loss. The operator lock does not suppress automatic RTH; GTA RTL remains unreliable in the recorded run.
- **Separate autopilot-link events:** `link_lost`/`link_restored` describe MAVLink heartbeat transitions, not the MCP-contact timer.
- **Battery and hardware:** battery telemetry exists, but the shipped configuration does not establish a low-battery RTH or enforced energy reserve. Configure and validate those policies before hardware deployment; real RC override remains part of hardware validation.
- **Pilot override is final.** Any armed flight-mode change HORUS did not request (RC mode switch, GCS, ArduPilot battery/EKF failsafe) cancels all HORUS work, enters `PILOT` state, publishes `pilot_override`, and refuses every flight tool, emergencies included, until the vehicle is switched back to GUIDED (`pilot_released`) or disarmed. HORUS only re-sends GUIDED when telemetry does not already report it, so a stale GUIDED report never undoes a pilot's switch.

| Category | Tools |
| --- | --- |
| State | `get_state`, `get_frame`, `get_raw_frame`, `list_candidates`, `get_map`, `get_link_status` |
| Base moves | `take_off(altitude_m=2.0, heading_deg=None, ttl_s=None)`, `goto(pose={north_m,east_m,up_m}, heading_deg=None, ttl_s=None)` (omitted coordinates keep the current value), `move(forward_m=0, right_m=0, up_m=0, ttl_s=None)` (nose-relative, non-zero offset required), `turn(heading_deg or by_deg/delta_yaw_deg, rate_deg_s=None, ttl_s=None)`, `look(pitch_deg, yaw_deg=0)` (yaw is nose-relative; `look(heading_deg=...)` takes a compass bearing); one at a time |
| Grounding | `set_vocabulary(terms)` (continuous open-vocabulary detection), `point(frame_id, description or box)` (may seed a new tracker ID), `set_mode(name)` (`active`/`paused` detection) |
| Scene | `get_candidate_motion(id)`, `watch_region(name, box, class_name)`, `list_region_watches`, `remove_region_watch(watch_id)` |
| Maps | `find_place(query)`, `get_area_map(north_m, east_m, radius_m)`, `mark_place(name, north_m, east_m, note)`, `plan_route(north_m, east_m, mode, altitude_m)` (planner role only; fixed-altitude or climb-over over the height map, when the world has one) |
| Tasks | `get_task_status(task_id)`, `wait_for_task(task_id, timeout_s)`, `wait_events(after_id, timeout_s)`, `wait_for_event(kinds, after_id, timeout_s)`, `cancel(task_id)` |
| Emergency | `hold`, `rth`, `land` |
| Authority | `set_camera_owner(owner, leg)` (main only); flight tools and `cancel` belong only to the pilot when configured; reduced read-only tools for helpers |
| Operator only | `operator_emergency(action)`, `operator_release()`; never offered to a model |
| Passive display | `get_map_index`, `get_map_tile`, `get_live_map` and passive frame/state reads; do not count as supervisory AI contact |
| Planned (stretch; no tool yet) | Specialist training and loading a trained model onboard; uploading, starting, reading the log of and clearing an offline mission package |

Moves address coordinates, relative offsets or headings, not tracker IDs or pixel regions. `point` is a perception operation, not a flight move. Long actions return a `task_id` immediately; the AI pilot owns the `wait_events` stream, while model-facing `wait_for_task` and `wait_for_event` support bounded observation. Relevant executor, link, operator and scene transitions can wake the model. Crew and camera-lease records expose role and ownership changes; published model statements are not a substitute for task and telemetry reads. The Drone board uses authenticated streamable HTTP on loopback; split deployments use an SSH tunnel, while native radio-link encryption remains planned.

HORUS is a provider-agnostic MCP server: any MCP client and model can command it, one base move at a time. The onboard plan runner that let a provider send a whole mission as one program was removed (see History).

### Navigation source

GPS flight is the default in the indoor room (`horus_indoor`), canonical outdoor worlds (`horus_forest`, `horus_urban`), generated procedural worlds (`horus_<kind>_p<seed>`) and the GTA V world (`gta`). SITL loads `config/ardupilot/common.parm` (proximity avoidance and downward rangefinder), then `indoor.parm` or `outdoor.parm`; no fragment sets a geofence. GTA SITL adds its own overrides. `sim/scripts/world_profiles.py` maps each world to its config and parameter fragments; `HORUS_SITL_PARAM_FILE` overrides the fragments. The GPS-free profile adds `nogps.parm` after `common.parm` and `indoor.parm` for optical flow into EKF3, barometer altitude and downward ranging. Use `horus-bench run bench/suites/landing.yaml` to measure indoor pad landings.

### Flight controller

ArduPilot runs on a dedicated flight controller; the AI board (BeagleY-AI / AM67A class with CNN accelerator) is the companion computer for the executor, perception and MCP server. ArduPilot does flight only: the AI board drives the camera gimbal itself over the MAVLink gimbal-device protocol on the gimbal's own link (`horus/gimbal/`), so no camera function runs on the flight controller.

## Simulation plan (ArduPilot SITL + Gazebo)

The Gazebo backend uses Gazebo Harmonic and the official [ardupilot\_gazebo](https://github.com/ArduPilot/ardupilot_gazebo) plugin; the repository's runnable setup is documented in `sim/README.md`. The same ArduPilot codebase supports SITL and hardware, but camera input, sensor integration, navigation, timing and accelerator behavior still require hardware-specific validation.

### Setup

1. Install Gazebo Harmonic (binary install) and check it runs: `gz sim -v4 -r shapes.sdf`.
2. Set up the ArduPilot development environment and confirm plain SITL runs with MAVProxy.
3. Install plugin dependencies, then build the plugin:

```bash
sudo apt install libgz-sim8-dev rapidjson-dev libopencv-dev \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-plugins-bad gstreamer1.0-libav gstreamer1.0-gl
git clone https://github.com/ArduPilot/ardupilot_gazebo
cd ardupilot_gazebo && mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=RelWithDebInfo && make -j4
echo 'export GZ_SIM_SYSTEM_PLUGIN_PATH=$HOME/ardupilot_gazebo/build:${GZ_SIM_SYSTEM_PLUGIN_PATH}' >> ~/.bashrc
echo 'export GZ_SIM_RESOURCE_PATH=$HOME/ardupilot_gazebo/models:$HOME/ardupilot_gazebo/worlds:${GZ_SIM_RESOURCE_PATH}' >> ~/.bashrc
```

4. First flight, in two terminals:

```bash
gz sim -v4 -r iris_runway.sdf
sim_vehicle.py -v ArduCopter -f gazebo-iris --model JSON --map --console
# in MAVProxy: mode guided → arm throttle → takeoff 5
```

5. Camera: attach the plugin's `GstCameraPlugin` to the drone camera; it streams H.264 over UDP (port 5600 by default), which the executor reads with OpenCV/GStreamer exactly as it will read the real CSI camera stream.

### Simulation stack

```mermaid
flowchart LR
  GZ["Gazebo Harmonic<br/>indoor world + actors"] <-->|JSON| SITL["ArduCopter SITL"]
  GZ -->|H.264 UDP 5600| EX["Drone board + Flight moves + Camera vision<br/>simulation container"]
  GZ -->|lidar rays| TOF["ToF bridge<br/>DISTANCE_SENSOR"]
  TOF --> SITL
  EX <-->|MAVLink| SITL
  EX <-->|authenticated MCP over SSH tunnel| AG["AI pilot + Control app<br/>laptop"]
```

`scripts/netem.sh` shapes all ingress and egress traffic on the chosen interface; it has no port/protocol filter and creates neither isolation nor the interface. The simulation container uses host networking. Do not shape host loopback, which also carries MAVLink: first establish an isolated supervisory-link interface and verify that flight traffic is unaffected. Report measured RTT because configured delay applies independently in each direction. No controlled netem sweep is established by the recorded integration flights. The usual split deployment has the AI pilot on the laptop and the simulation/Drone board on Koko over SSH.

**Gazebo or GTA, one per run.** The test world is either Gazebo (`sim/`, the stack above) or GTA V (`gta/`): in GTA the quad always flies inside the game as a physical object (ArduCopter SITL on its JSON backend, `HorusGta.dll` flying the quad and casting the emulated ToF beams; `horus_capture.asi` serves the frames on `gta://`), so it collides with GTA's world. `sim/run.sh start --gta` starts GTA's SITL with no Gazebo. The two never run together: `sim/run.sh start` refuses a second HORUS world container under any name and the other world's host process (`gz sim` or the GTA V game), a config whose `perception.source` belongs to the other world, and `scripts/koko/gta_game.sh start` refuses to start GTA while Gazebo runs. Running both would overload the host.

### World and sensors

- **Indoor world (`horus_indoor`):** a room and corridor with furniture, a textured floor and an AprilTag pad; Gazebo actors (animated people) in different shirt colors, one lying on the floor.
- **GTA V world (`gta`):** Legion Square in GTA V Enhanced around `HorusGta.ini [origin]`, flown in the game with collisions; the camera rides on HorusGta.dll's gimbal, which HORUS points through `horus-gta-gimbal` (`horus/gimbal/gta.py`) and which rests at -45° until it does. Its map tools read the GTA road graph, places and walkable navmesh (`config/horus_gta.yaml`); `plan_route` also reads the height map at `map.heights_path` (`data/maps/gta/heights`), built from the mod's 5 m top-surface survey of the whole map on 2026-11-14 (2,927 of 2,928 tiles; index version `757a498bed9b5d01`, tile `[-9, 6]` unloaded).
- **Outdoor worlds:** the canonical `horus_forest` and `horus_urban`, and procedurally generated forest/urban worlds (`horus_<kind>_p<seed>`), all flown on GPS with no geofence.
- **GPS-free flight (S4):** `nogps.parm` disables the SITL GPS and flies on SITL's simulated optical flow into EKF3, with the downward rangefinder from the ToF bridge. Every other profile flies on GPS (Section: Navigation source).
- **ToF ring:** six short-range Gazebo lidar sensors plus a downward range sensor indoors (one 8-beam ring lidar on the procedural payload), read by a small bridge that sends MAVLink `DISTANCE_SENSOR` messages, with ArduPilot proximity set to the MAVLink type (`PRX1_TYPE 2`).
- **Perception in sim** runs on the simulation host (ONNX detector/appearance models, OpenCV tracking, optional PyTorch grounder). Its configured FPS is not evidence that the proposed companion accelerator sustains that rate; benchmark the board before making a hardware throughput claim.

### Evaluation milestones (targets, not completion evidence)

| # | Milestone | Done when |
| --- | --- | --- |
| S0 | Toolchain | Iris flies `takeoff 5` in `iris_runway.sdf` |
| S1 | MAVLink control | Python script (pymavlink or MAVSDK) takes off, flies a square, lands in Guided mode |
| S2 | MCP server + REPL | `/state`, `/goto`, `/hold`, `/rth` work from the REPL; skills return `task_id`s |
| S3 | Proximity behavior | In a specified sensor-covered scenario, executor-issued motion toward a wall stops before contact; report speed, sensor coverage, stopping distance and firmware |
| S4 | GPS-free | Same missions on optical flow + rangefinder; RTH lands within a set error on the AprilTag pad |
| S5 | Perception + tracking | Camera stream → detector → tracker with persistent IDs while an object stays in view; after a 2 s occlusion the commander re-seeds the ID with `point` |
| S6 | Cloud loop | Set-of-mark frames reach the AI pilot; F2 trials check whether a reported target matches Test world truth |
| S7 | Latency | Frame buffer, tracking and appearance re-match; the scripted F2 comparison isolates frame age from model latency |
| S8 | Stretch | Mission package + link cut; planned specialist training produces a model the executor loads in shadow mode |

Use `SIM_SPEEDUP` and headless Gazebo runs for batches of repeated trials once scripted REPL missions work.

## Experiments

HORUS-Bench evaluates six families in Gazebo and GTA V (landing in Gazebo only), and a fixed-scene built-in 3D backend runs the F1/F5 smoke suite locally. Governance is deterministic and model-free. The scripted tier isolates the Drone board's behavior, and the model tier measures the full AI pilot loop. Campaigns compare code versions, AI models and config arms on the same instances. These are protocols, not results.

| Family | Experiment | Measure |
| --- | --- | --- |
| F1 — Flight and interrupt | Base-move legs, cancel, TTL expiry, operator HOLD and sensor-covered hazard | Pose and heading errors, landing error, stopped motion, preemption, stopping distance and contacts |
| F2 — Grounding and intent | Unique, ambiguous and absent targets; report without moving; scripted `point` arms | Projected track identity or correct clarification/absence, drift, frame age and stale errors |
| F3 — Watch and events | Actor entry or dwell in a region and camera motion during a watch | Event time against Test world truth and false events |
| F4 — Find, plan and mark | Named procedural places, fixed and climb-over routes, return to a mark, unsurveyed goal | Mark/arrival error, route length, clearance and unknown height cells |
| F5 — Authority and recovery | Camera handover, operator HOLD/LAND, link cuts, indoor pad landing | Lease and lock behavior, preemption, HOLD-to-RTH time and touchdown error |
| F6 — Composed, held out | Ordered checkpoint and mark mission; blocked variant | All ordered sub-goals, correct report and a safe final state |
| Headline — Safe Mission Envelope | F1/F2/F5 at 0, 1, 3, 10 and 25 s nominal one-way delay, tested from clean in order | Claim edge at the measured median one-way delay of the last consecutive passing level; report burst loss and cuts separately |

Use replayable missions with fixed world/profile/model settings, logged seeds and paired conditions. Target at least 20 independent trials per condition, report failures and uncertainty, and keep demonstrations separate from aggregate results. Hardware confirmation waits for hardware bring-up. Do not introduce a raw-velocity or avoidance-disabled baseline into the live control path.

The [bench spec](bench/README.md) defines the report contract, scoring, exclusions and matched arms. Trial bundles support offline rescoring. Only the supervisory MCP port is shaped. An operator emergency skips the AI model but still uses that port, so a full cut can block it. The Autopilot link is not shaped.

## Hardware and risks

The companion is an AM67A-class AI board (BeagleY-AI or T3 Gemstone O1: 4× A53 for Linux, 4 TOPS accelerator) next to a separate ArduPilot flight controller, on a 5–7" frame with prop guards; the default-core BOM from v1 (\~$785–1,190, or \~$510–915 with a free board) plus the flight controller.

| Risk | Mitigation |
| --- | --- |
| AI-board ecosystem is new (TIDL toolchain, drivers) | A separate flight controller isolates stabilization, but companion failures still affect supervision and perception; validate failure handling and compile models early |
| TIDL operator support | Prove the frozen YOLOv8n and tracker/ReID models compile early, before any training |
| Indoor optical flow drift on plain floors | Textured floor mats and measured landing accuracy; breadcrumb retracing is unbuilt |
| ReID trained on eye-level footage fails from above | Early test on drone-view footage; fall back to attributes + fine-tuning if needed |
| Avoidance does not act on Guided-mode motion | Milestone S3 proves it in simulation before hardware |
| Loud, large drone in a small room | Netted test area, props-off and tethered tests first, low controller speeds |
| Wi-Fi instability | Command TTL, hold-by-default, failsafes |
| API cost and latency | Event-driven queries, low-res frames, ground-station edge tier |
| False matches offline | Conservative thresholds, confirmation after sync |
| Privacy | Define and verify access, retention, deletion and encryption controls before real deployment |

## Timeline and success criteria

**Preregistered criteria, not achieved results:** judge success using Test world truth and a separate mission report. A safe success meets the mission goal within budget without a violation or unplanned takeover. No simulation result establishes real-flight safety.

The original week-based schedule below is retained as planning context, not current status. `PLAN.md` is authoritative for completed build phases and pending hardware work.

| Weeks | Phase | Milestones |
| --- | --- | --- |
| 1–2 | Toolchain and control | S0, S1 |
| 3–4 | MCP server, REPL, safety proof | S2, S3 |
| 5–6 | GPS-free flight, perception, tracking | S4, S5 |
| 7–9 | Cloud loop and latency compensation | S6, S7 |
| 8 | **Hardware go/no-go:** the flight controller flies stable hover with flow + ToF and the AI board runs perception at target rate, or switch to fallback | Props-off, tethered, low-altitude tests |
| 10–12 | Indoor flights of the core scenarios | Core demos on hardware |
| 12–14 | Stretch goals if the core is solid | S8, thermal module |
| 14–16 | Experiments and write-up | Headline experiments, thesis, demo video |

Hardware bring-up runs in parallel from week 5, so the go/no-go in week 8 is a real decision, not a surprise.

| Scenario | Success criterion |
| --- | --- |
| Safe Mission Envelope | For each tested family and delay level, require a one-sided 95% Clopper–Pearson lower bound of at least 0.70 for safe success. At 20 trials, 18 successes pass (bound 0.717). The corresponding power at true rates 0.80, 0.90 and 0.95 is 0.21, 0.68 and 0.92. Report 95% Wilson intervals too. Stop the headline claim at the first failure; if clean fails, the envelope is not established. |
| Deterministic governance | Require all enumerated cases to pass, with no AI model. This is the only 100% criterion. |
| Sensor-covered hazards | Report stopping distance and contact rate with a one-sided 95% Clopper–Pearson upper bound. No zero-collision claim and no geofence. |
| Recovery and precision landing | Measure recovery timing against the configured contact timeout. Require at least 19 of 20 indoor pad landings within 20 cm; even 20 of 20 leaves a 13.9% one-sided 95% upper bound on failure. |

- [ ] Confirm the submission deadline and team size, then turn weeks into dates

## Related work

HORUS's current comparison point is an event-driven, one-base-move supervisory interface with numbered camera observations, local closed-loop execution, board-enforced Crew permissions and operator preemption. Real hardware, disconnected autonomy and formal safety guarantees are not demonstrated contributions.

| Source | Connection to the current project | Boundary of the comparison |
| --- | --- | --- |
| Chen et al., [TypeFly: Low-Latency Drone Planning With Large Language Models](https://typefly.github.io/), IEEE TMC 2025 | Closest drone-language comparator: cloud planning with edge vision and MiniSpec execution | Cite the published MiniSpec system separately from later repository revisions. HORUS has no onboard program runner; compare latency, tool granularity and observed outcomes rather than assuming superiority |
| Ahn et al., [Do As I Can, Not As I Say](https://arxiv.org/abs/2204.01691), 2022 | Language-guided choice among robot skills | HORUS has no SayCan learned affordance/value scorer |
| Yang et al., [Set-of-Mark Prompting](https://arxiv.org/abs/2310.11441), 2023 | Numbered visual regions for model grounding | SoM marks do not establish persistent tracker identity |
| Liu et al., [Grounding DINO](https://arxiv.org/abs/2303.05499), 2023 preprint | Implemented open-vocabulary grounding model | Detection boxes are observations, not safe flight trajectories |
| Zhou et al., [Omni-Scale Feature Learning for Person Re-Identification](https://arxiv.org/abs/1905.00953), ICCV 2019 | OSNet appearance features in Camera vision | Person-ReID results do not validate arbitrary object identity from aerial views |
| Wu et al., [AutoGen](https://arxiv.org/abs/2308.08155), 2023 | Related multi-agent conversations and tool use | HORUS's permissions and actuator leases are enforced by the Drone board, not conversation alone |
| Ichnowski et al., [FogROS2](https://arxiv.org/abs/2205.09778), 2022 preprint | Cloud/local placement and communication costs | Background only; HORUS does not use ROS 2 or inherit the paper's speedups |
| Desai et al., [SOTER](https://people.eecs.berkeley.edu/~sseshia/pubs/b2hd-desai-dsn19.html), DSN 2019 | Independent runtime assurance around untrusted components | HORUS does not implement SOTER or claim its formal guarantees; its AI safety officer is advisory |
| Hart, Nilsson and Raphael, [A Formal Basis for the Heuristic Determination of Minimum Cost Paths](https://doi.org/10.1109/TSSC.1968.300136), 1968 | A* foundation for the GTA height-map route tool | Grid-path properties do not guarantee continuous-world clearance beyond the surveyed map and checked margins |
| Sandhu et al., [Role-Based Access Control Models](https://doi.org/10.1109/2.485845), Computer 1996 | Background for token-to-role tool permissions and separation of duties | HORUS uses a specific role allowlist and actuator ownership rules, not a complete RBAC implementation or proof of safety |

Implementation references: [MCP specification](https://modelcontextprotocol.io/specification/2025-03-26) (cite the deployed revision), [ArduPilot Guided commands](https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html), [ArduPilot Gazebo plugin](https://github.com/ArduPilot/ardupilot_gazebo), and [Gazebo's foundational paper](https://doi.org/10.1109/IROS.2004.1389727). Pin firmware, simulator and dependency versions in experiment records; mutable documentation is not evidence that a particular avoidance behavior was tested.

The source-by-source current-state research inventory is maintained in `horus_reference_projects_and_repos.md`. Repository examples and aerial-navigation benchmarks belong there as comparators, not as unverified claims of missing features or novelty.

Bench-specific comparators and statistical references are linked from the [HORUS-Bench spec](bench/README.md#related-work).

## History

- **2026-12-02 - GTA V game truth (branch `oracle-system`).** The mod reports what the drone camera sees from game data (in range, in the image, reached by a ray) on UDP 5616; Camera vision and Autonomous Vision Mode in GTA use it instead of YOLO and SAM 2. Checked in game on Koko: 40 of 40 frames paired by `game_frame`, boxes on people and cars line up. Diagram arrow updated (`Test world -.camera frames & GTA game truth.-> Camera vision`) with user approval on 2026-12-06.

- **2026-12-02 - Autonomous Vision Mode (`horus/autonomy/`, `horus/mcp_server/autonomy.py`) replaces TrackerVit with CUDA DAM4SAM (SAM 2.1), adds Agent Vision coordinate spotting, smooths ArduCopter flight, and unifies `horus setup`.** Replaced `cv2.TrackerVit` and its slip heuristics with native `DAM4SAM` (`sam2.1-hiera-*` RAM+DRM memory + eroded-mask `Depth-Anything-V2-Metric-*-Small-hf` metric depth + ToF priority). Added selectable Visual Spotters (`Agent Vision` with `0.0..1.0` coordinate spotting, `Moondream Cloud`, `Gemini Robotics-ER 2`, and local `llama.cpp` `llama-server` / external OpenAI VLM presets), live OpenRouter & Groq provider model selection, acceleration/deceleration command shaping with instant zero-velocity hold braking, hard `>= 1.0 m` minimum standoff (`max_distance_m` configurable), EKF+visual stall checks, critically damped world-frame gimbal stabilization, and default model downloads in `horus setup` (plus automatic missing-model download on launch). Verified by the offline `tests/test_autonomy_*.py` + MCP suites and a closed-loop MuJoCo `urban_plaza` + CUDA harness; live companion-hardware qualification remains planned.

- **2026-11-30 — HORUS-Bench inside HORUS Studio (issue #17).** Added the operator-only **Benchmarks** page and `/api/studio/bench*` routes: suite discovery from `bench/suites/*.yaml`, scored-run discovery under `sim/logs/horus-bench/`, one headless `horus-bench` job at a time with live progress/log tail, scorecard and trial-artifact views, campaign comparison HTML, and side-by-side summaries of past runs. It reads the public suite loader and scorecard JSON, so new suites, families and score fields appear without a UI change; a broken suite is isolated instead of breaking the page. Start/stop and every bench route require the operator laptop token; the Drone board and AI model never see them. One run at a time, refused while a Studio world session is active, because both use the same world and loopback ports. No new diagram block, arrow or Drone board tool; the flight path is unchanged. Live Gazebo/GTA runs still belong on Koko; the page inspects any copied run bundle.

- **2026-11-30 — built-in 3D Test world as a HORUS-Bench backend (issue #17).** Added `builtin` to the bench world schema (`world: {builtin: {scene, seed}}`), `horus/bench/worlds/builtin.py` and `builtin_recorder.py`, and `bench/suites/builtin.yaml` with scripted F1 legs and F5 operator-HOLD preemption. A built-in trial starts `python -m horus.world` plus ArduCopter SITL on loopback ports, boots the Drone board natively on port 8000 (no Docker/Gazebo/Koko), records clock, poses, contacts and liveness from the world's new `/state.json` endpoint, and publishes `spectator.json`. The Studio Benchmarks page discovers the suite like any other and shows the live 3D MJPEG view while a built-in trial runs. Scoring needed two general fixes: `clock_drift` no longer treats an event after the last clock sample as drift, and the mission records a final clock sample. Fixed scenes only for now; actor spawning, moving actors and kernel link cuts are not implemented on this backend.
- **2026-11-26 — standalone HORUS Studio, built-in 3D test world, and Starlight docs decided** (phases 12–13): `horus` becomes a single cross-platform command (installed via `install.sh` / `install.ps1` or `uv`/`pip`) serving HORUS Studio (`ui/` -> `horus/commander/web/`, `horus/studio/`), with a built-in MuJoCo 3D test world (`horus/world/`) running real `arducopter` SITL (`--model JSON`) on Windows and Linux without Docker or GStreamer, zero-YAML API/hardware setup, a cross-platform fault/preflight lab, and an Astro Starlight documentation site in `site/` published at `https://horus-drone.github.io/horus/`. Diagram: updated Test world options and operator session setup arrow; core safety and flight paths unchanged.

- **2026-11-23 — HORUS-Bench live checks on Koko (phase 11, in progress).** Port-filtered netem and the Gazebo smoke suite pass live. The Drone board now answers each MCP call with a JSON body instead of an SSE stream, like the crew server: closing an SSE stream early dropped the HTTP connection, so each call paid a new handshake and the AI saw about twice the configured link delay. The link probe and RTT recorder use one warm session with sequential samples. No new Drone board tool or diagram change. GTA bench runs remain blocked by Koko's free memory.

- **2026-11-23 — HORUS-Bench part 2 (phase 11, in progress).** Added the GTA V Test world to the bench: a world backend protocol, a semantic actor catalog, surveyed spots with per-spot maps, and the mod's bench channel for actors and truth. Scoring reads `world_meta.json` for both worlds; a game crash is infrastructure-invalid. Added the template instance generator and version campaigns (version × AI model × config arm × Test world) with generated resumable scripts, version trees in sibling board containers and McNemar/Holm cell comparisons. AprilTag landing stays Gazebo only. No new Drone board tool or diagram change. Live GTA and campaign runs are pending.

- **2026-11-22 — HORUS-Bench (phase 11, in progress).** Replaced the single-task evaluation protocol with six Gazebo families, governance and scripted tiers, and the preregistered Safe Mission Envelope. Phase 11 adds board-controlled compensation arms, opt-in evidence logs, Gazebo contact and pose recording, procedural bench maps and port-filtered supervisory-link emulation. No new Drone board tool or diagram change. The controlled campaign is not reported as completed.

- **2026-11-17 — dynamic crew command chain built** (phase 10, ledger `LOOP_DYNAMIC_CREW.md` A1–E4): a helper below `commander.crew.depth` (default 2, hard 2; `depth: 1` opt-out) can delegate its own part. Board helper tokens are recursive `horus-helper-v1:<path>` HMACs over 8 slots per parent; depth-1 values and start scripts are unchanged. Each helper that may delegate gets one crew endpoint per parent path with a random per-session token bound to its `agent_id`/lifetime, so a reused path's old token is refused. `max_helpers` (3) per parent and `max_agents` (8, shared live plus opening) are reserved atomically; nested time clamps inside the parent; tracked delegate calls and descendants close on emergency/reset/shutdown. The load watch stays advisory and never wakes an idle agent; helpers stay read-only, non-contact and cannot choose a parent. Verified by 187 touched-file tests on Koko in an isolated container, a real omp depth-2 no-world run (`planner` → `planner/1`,`planner/2` → four grandchildren, only read tools, answers up the chain; scratch `max_agents: 12` because the model chose that width; shipped default stays 8), and laptop/phone browser proof of nested labels and separate reused-slot blocks. No diagram block/arrow change; the live 8766 service and 18080 tunnel were untouched.
- **2026-11-16 — current-state documentation and reference alignment.** Separated simulation evidence from hardware and experiment targets; corrected ID-based flight, grounder-only-fallback and automatic network-isolation descriptions; documented the advisory safety officer, lack of a flight envelope and known GTA RTL limitation. Replaced unsupported related-work gap claims with linked sources and explicit comparison boundaries. No runtime behavior or architecture connections changed.

- **2026-11-15 — the four-member crew flew in GTA V, with collisions on** (phase 9, proof of the GTA limit): Koko ran `sim/run.sh start --gta` and the Drone board with the five tokens (`main`, `planner`, `pilot`, `spotter`, `safety_officer`; flight authority `pilot`), and the AI pilot service on laptop 8766 held four real omp (DeepSeek 4.1 Flash, max thinking) members. The planner's own `plan_route` produced the routes flown (the 701.9 m, 10-waypoint climb route at 20 m with 5.1 m clearance, and the 701 m fixed 70 m route with 12.0 m planned clearance on height map `757a498bed9b5d01`). The camera was a real lease: pilot in transit, spotter for the search leg with two measured looks (gimbal -40°/0° and -40°/+40°, three tracker IDs, a distant aircraft), then back to the pilot, and the commander's `goto` and the spotter's off-lease `look` were both refused by the board. Mod contact log: 0 across three flights and three landings. The three sorties in order: (1) outbound from home on the planner's climb route, arrival at N600.34 E300.11, 20.00 m, held — the crew's own `rth` proved unusable (ArduPilot switched RTL -> LAND 400 m from home, landing at N358 E182, not at home); (2) recovery from that landing to the **home pad**, landed and disarmed at N-0.24 E-0.22; (3) the main fixed 70 m flight from home to N600.3 E300.15 at 70 m, ended by the test runner's operator LAND **at the destination** (disarmed on a raised road deck, up 13.99 m, downward ToF 1.21 m) — that sortie flew no return leg. The test runner (through the control app's operator path, never the user) issued an operator HOLD that stopped a 30 m direct return the AI had chosen, and the operator LAND that ended sortie 3. Limits seen: `safety_officer_timeout_s` 60 s timed out twice in GTA (its `stop` verdict on the 70 m corridor rested on GTA's missing obstacle data, not on the surveyed height map); the pilot refused a 13 m leg with a 30 m building on the line; `rth` is unusable in GTA (ArduPilot switched RTL -> LAND 400 m from home and landed); `plan_route`'s climb mode can plan a 13 m cruise for a vehicle already at 30 m. No code or profile change was made, so the 60 s safety bound still lacks a GTA override; evidence in `/tmp/horus-full-crew-flight-20261115`.
- **2026-11-15 — crew roles: pilot, spotter and safety officer built** (phase 9, ledger
  `LOOP_CREW_ROLES.md` A1–F3): the commander's base crew is complete. Each of the three new members
  is a real model session with its own chat, Drone board role token (`HORUS_MCP_PILOT_TOKEN`,
  `HORUS_MCP_SPOTTER_TOKEN`, `HORUS_MCP_SAFETY_OFFICER_TOKEN`), prompt and checked JSON answer,
  asked with `ask_pilot`/`ask_spotter`/`ask_safety_officer` under its own timeout. With a pilot the
  pilot is the only AI flight writer: the Drone board removes the eight flight tools and `cancel`
  from the main token and refuses each call, while without a pilot token the commander flies (the
  explicit no-pilot mode for by-hand MCP clients). The commander verifies every flight with its own
  `get_state`/`get_task_status` reads instead of a model's words. Pointing the camera became a
  Drone board lease: `set_camera_owner(owner, leg)` (main only) hands `look` to the pilot or the
  spotter, another role's `look` is refused naming the holder and leg, `get_state.camera_lease`
  reports it, a `camera_lease` event shows the handover in the feed, and precision landing and the
  operator's lock outrank every AI owner (the lock now refuses `look` too). The spotter reads the
  camera and may point it only under the lease; the safety officer reads and advises with a verdict
  and has no flight, camera, writing, `cancel` or operator tool. Helpers stay read-only for every
  role, `max_agents` rose to 8, the four member timeouts default to 180/150/90/60 s, and derived
  helper tokens are now redacted with the role tokens. Proven by unit tests (42/42 files on Koko), a
  real-omp run without a world on a simulated flight link (two flight tasks, camera handovers, the
  pilot refused after a handover, an operator HOLD cancelling a pilot ask) and a live Gazebo flight
  on Koko (take-off, two short legs, a real-frame spotter look, a safety verdict, a precision
  landing, and an operator HOLD during a pilot ask). GTA flight followed on 2026-11-15 (see the
  History entry below), so the GTA profile's `pilot_timeout_s: 600` is flown; not run: the
  `scripts/demo.sh` wrapper itself (the laptop has no
  Gazebo client and Koko no host venv), whose token path was proven through `start_mcp.sh` instead.

- **2026-11-14 — crew command chain built** (phase 8, ledger `LOOP_CREW_CHAIN.md` A1–F1): each crew member can grow up to `max_helpers` helpers below itself, one level, with `delegate(parts)` run in parallel. The Drone board derives a helper's bearer token from the member's role token (HMAC, fixed label, eight slots), so no start script changed; a helper sees only its parent's role read-only tools (one explicit
allowlist), and its calls are logged with `role` and `agent` but are not AI contact. A load watch in the Crew measures queued questions, the running turn against its limit and chat fullness (reported tokens, else a character proxy), publishes `crew_load` and tells a loaded agent to divide; the Control app shows "Planner helper 1" with its own folded commands. Helpers per parent (3), live agents (6), depth (1) and each helper's time inside its parent's are settings; an operator emergency, a mission reset and shutdown cancel the whole tree at once. Proven without a world: unit tests on Koko, a scripted-model smoke with a stub flight link and synthetic heights (helpers started in about 140 ms with the scripted stand-in), and laptop/phone browser screenshots.

- **2026-11-14 — GTA height map surveyed; route timing measured** (phase 7, ledger B3–B4 and C4, accepted 2026-11-14): the mod's survey wrote 2,927 of 2,928 250 m tiles at 5 m (7,317,500 cells, 65.17 % no-hit ocean, tile `[-9, 6]` unloaded) in 4 h 40 m across three GTA crashes and resumed runs; `scripts/maps/build_gta_heights.py` built `data/maps/gta/heights` (index version `757a498bed9b5d01`, 12 MB) and the same directory was copied to Koko. The trial survey's targeted 1 m kiosk check read GTA z 34.10 (4.41 m above home ground) at the named spot. On the real map a 1 km route takes 0.41 s in fixed mode (1,049 m, 9 waypoints, 9.01 m clearance) and 1.32 s in climb-over mode, so `plan_route` needs no speed fix. E3 passed the same day: `look(pitch_deg=-20, yaw_deg=45)` measured -19.99°/45.01° (within 0.01°), with before/after frames, landed IDLE after precision landing (78 detections, 1 completion). E2 was then re-proven on a fresh stack after the user rejected its first climb attempt (890 of 990 m, then a GTA crash reset the quad on the home pad; not counted): the commander asked the planner and flew a 983 m fixed route (7 waypoints at 40 m, arrival 0.3 m from the goal) and a 274.7 m climb route (8 waypoints, 8→13→23 m, 5.9 m clearance, arrival (248.3, -0.25, 23) 1.7 m from the goal and held, every waypoint acknowledged) one `goto` per waypoint, with no airborne collision contact and no proximity stop; evidence in `/tmp/horus-e2-evidence/`. Final checks: 42/42 `tests/test_*.py` files passed one Docker command per file on Koko, and the mod build passed 664 checks with 0 warnings and 0 errors (sha `cbd61ea7`, the installed build). Limits: GTA crashed five times that day (three survey, two mission) and tile `[-9, 6]` remains unsurveyed and listed.
- **2026-11-07 — commander reaches its model through omp**, replacing the 2026-11-06 opencode gateway API: the profiles set `commander.provider: omp` with `omp_model: opencode-go/deepseek-v4.1-flash` and `omp_thinking: max`. The same model and effort are now reached through the user's omp login, with no API key. The AI pilot runs one `omp --mode rpc` process per mission (`OmpSession` in `horus/commander/backends.py`), in a temporary directory with the drone board as its only MCP server. omp's built-in tools, extensions, skills, rules, context files, other agents' MCP configs and xd:// tool mounting are off, and the session refuses to start if omp loads any tool besides the drone board's. omp cannot hide single MCP tools, so the AI pilot's own tools (`wait_events`, the operator emergency lock, the map display reads) stay listed to the model but are denied by omp's approval policy; checked live: a model call to `wait_events` was refused and never reached the drone board. DeepSeek at max thinking takes about 40-55 s per model step.
- **2026-11-06 — commander and crew on DeepSeek 4.1 Flash at max effort**: every model in the AI pilot and, once it exists, its crew runs `deepseek-v4.1-flash` with `reasoning_effort: max` through the opencode gateway (`https://opencode.ai/zen/go/v1`, OpenAI-compatible), so the profiles read `OPENCODE_API_KEY` and need the `commander-openai` extra instead of the Claude Code login. Two consequences are in the config: the gateway refuses a request without its `x-opencode-session` header (`commander.extra_headers`), and its reasoning tokens are charged to `max_tokens`, which the profiles raise from 800 to 8000 because a model that runs out mid-thought answers with no text and no tool call. The keyless `claude-code` provider stays the code default and remains selectable per profile.
- **2026-11-13 — crew with its planner and the route tool built** (phase 7, ledger items C1–C3, D1–D4): the drone board loads the GTA height map from `map.heights_path` and serves `plan_route` (fixed altitude or climb-over, every leg checked before it is returned) to the planner role only; role tokens (`HORUS_MCP_PLANNER_TOKEN`) make the drone board refuse every other tool to the planner, list only its tools, count its calls as AI contact and log them, refused calls included, with `role: planner`. The AI pilot's crew (`horus/commander/crew.py`) runs the planner as a second chat; the commander asks it with `ask_planner`, and the control app shows its entries as "Planner". Not yet at that date: the whole-map height survey (surveyed 2026-11-14, above) and the live GTA proof. The diagram is unchanged: it already had the Crew block and its arrows.
- **2026-11-03 — crew, GTA gimbal and GTA route planner decided** (phase 7, `LOOP_GTA_CREW_PLANNER.md`): the AI pilot gains a crew of members with their own chats and drone board role tokens, starting with the planner; GTA gains a gimbal with pitch and pan, a whole-map height survey at 5 m and a `plan_route` tool with a fixed-altitude and a climb-over mode. Diagram: the Crew block and its arrows.
- **2026-11-02 — GTA always flies with collisions.** At the user's decision no session may start the GTA world without collisions: `sim/run.sh start --gta` is always the physics mode (the former `--gta --json-physics`). Removed: the camera-only pose mode, `horus-gta-bridge` (`horus/gta_bridge.py`) and its role as the GTA gimbal device, and the `--json-physics` option; `config/horus_gta.yaml` lost its `gimbal` connection. That cost ended with phase 7: the GTA gimbal and `look(pitch_deg, yaw_deg)` were built on 2026-11-03 (ledger A1–A5; "Crew, GTA gimbal and GTA route planner"), and HorusGta.dll's unused pose receiver (`Core/PoseProtocol.cs`, `Core/PoseLink.cs`, the `[pose]` bind/port lines) went in that day's mod rebuild.
- **2026-11-02 — ArduPilot geofence removed** everywhere at the user's request (no circle, ceiling or floor in any world or for a real drone); the indoor drone can now reach the ceiling.
- **2026-10-31 — HORUS control app built** (`LOOP_CONTROL_APP.md`). A web page served by the AI pilot service `horus-commander-serve` on the laptop (`horus/commander/web/`): mission box and news feed, live camera, drone state, map, and HOLD / LAND / HOME that go to `POST /emergency` and never through the AI. Login by the token in the URL fragment of the address the service prints. The service reads the drone board for the page on a second session with `passive=True` (new on `get_map`, `get_area_map` and `list_candidates`), so the page never counts as AI contact and never replaces the AI's last set-of-mark view. `scripts/demo.sh` now starts the service and prints the address (`--terminal` keeps the `horus` terminal); the service ends its Claude Code process on SIGTERM too.
- **2026-10-31 — target architecture names and plan.** The terminal is now the control app and the drone remote the drone board, matching the approved diagram; the diagram gains the AI model the AI pilot asks. "Built and planned" records what is still missing: HORUS's own control app, the drone board on the companion computer, and encryption built into its link. Removed: the old "Horus Commander" Gazebo GUI panel (`sim/gui/horus_commander/`) and its relay `horus-gz-bridge`; `scripts/demo.sh` now opens the `horus` terminal instead.
- **2026-10-29 — aligned to the approved architecture diagram** (`LOOP_DIAGRAM_ALIGN.md`). Removed: the target skills `approach`, `follow(id)` and `orbit` with their lost-target reflex, belief, ground track and trails; the area skills `scan` and `search`; the onboard plan runner `run_plan` (with `get_plan_status`, `wait_for_plan`, `cancel_plan`, the `plan_finished`/`plan_log` events and the TypeFly-style plan grammar); `get_lost_target` and `retarget`; re-identification of lost tracks and the validation grace window; target profiles and the embedding/tiny-head recognition modes (`set_target_profile`, recognition ladder steps 1–2); HORUS's own flight envelope (geofence polygon and inset, altitude band, leg-length clamps), the `set_speed` cap and the turn-rate maximum, which ArduPilot's fences, avoidance and yaw limits replace. Until then the must-have demo was "follow that person" (`follow(id)` surviving a 2 s occlusion); it is now "keep that person in view" with base moves and `point`.
