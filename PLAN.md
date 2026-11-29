# HORUS plan

The target architecture is the diagram in [`HORUS — Design Document v2.md`](<HORUS — Design Document v2.md#principles-and-architecture>),
approved on 2026-10-31. Its "Built and planned" table lists what is still missing. This file says in
what order to build it and how each phase counts as done. Update the status lines when a phase moves.

## Blocks

The block codes are stable (`~/.omp/agent/easify/ezcode`), so a code pasted in chat always means the
same block.

| Code | Block | Path | One line |
| --- | --- | --- | --- |
| `#63bb` | Control app | `horus/commander/web/`, `horus/repl/` | Where you give missions: a web page or the terminal; emergencies skip the AI |
| `#61d9` | AI pilot | `horus/commander/` | One chat per mission with the AI model; HTTP API for apps; serves the web page |
| `#5c06` | Crew | `horus/commander/crew.py` | Members the commander asks (planner first), each its own chat and drone board role token |
| `#a581` | AI model | outside | Reached through omp (shipped profiles), Claude Code, Anthropic or OpenAI; picks the next single move |
| `#03a1` | Drone board | `horus/mcp_server/` | The tool server on the drone's computer; the AI's only control panel |
| `#a3f1` | Flight moves | `horus/executor/` | take off, go to, move, turn, look, hold, land, home; one at a time |
| `#31b9` | Camera vision | `horus/perception/` | Detects, numbers and tracks things in the camera picture |
| `#9295` | Grounder | `horus/grounder/` | Finds things by description; called by camera vision |
| `#d27f` | Autopilot link | `horus/flight/` | MAVLink to ArduPilot; velocity setpoints only |
| `#12e6` | ArduPilot | outside | Stabilization, proximity avoidance, failsafes, RC override; no geofence |
| `#71dd` | Test world (Gazebo) | `sim/` | Gazebo + ArduCopter SITL; heavy runs on Koko |
| `#85c8` | Test world (GTA V) | `gta/` | GTA V, the quad always flown in the game with collisions (JSON physics) |

## Rules every phase keeps

- The AI chooses one base move at a time; no skill chases a target or sweeps an area by itself.
- When a pilot is configured (phase 9) it is the crew's only flight writer: one role holds the
  flight tools, and the commander asks it for each leg and verifies the flight with its own reads.
  Without a pilot the commander flies, as it does today (the no-pilot mode).
- HORUS checks only its inputs and sends velocity setpoints only. No world, and no real drone, has
  a geofence: no boundary, altitude ceiling or floor (removed 2026-11-02 at the user's request).
- Emergency commands (hold, land, home) never wait for the AI, in every control app, and the AI
  cannot undo them: its flight tools stay refused until the operator's next mission.
- If the AI goes quiet, the drone holds, then returns home (`executor.link_loss_rth_delay_s`).
- One test world per run: Gazebo or GTA V, never both.
- Live runs and test suites run on Koko (see `CLAUDE.md`).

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
| 11 | HORUS-Bench: general evaluation bench | In progress 2026-11-23: Gazebo and GTA backends, generator and version campaigns built; live Koko checks pending (LOOP_HORUS_BENCH.md) |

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
  live simulation was not touched. README, the design document, `PLAN.md` and `NEXT_SESSION.md`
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
  channel; scoring reads `world_meta.json`, so one scorer serves both worlds. AprilTag landing
  stays Gazebo only. A template generator writes every non-smoke instance. Campaign files expand
  version × AI model × config arm × Test world into `plan.jsonl` and resumable block scripts;
  each version runs from an exported tree in its own board container, and `compare` applies
  exact McNemar with Holm correction to declared cell pairs.

The ledger tracks implementation and verification separately. Do not claim an envelope or
promote prior integration demonstrations to trial results.

## How to run a phase as a loop

Use a loop only once a phase is split into many atomic, testable items:

1. `/seref_loop <goal>` checks the claims and writes `LOOP_<SLUG>.md` from the seref_loop template.
2. `/seref_manager run LOOP_<SLUG>.md --max N` works through it; the manager reviews each iteration.
3. `seref-loop-gate LOOP_<SLUG>.md` exits 0 only when every item is ticked with evidence.

`LOOP_DIAGRAM_ALIGN.md` is the worked example of the ledger format and the Koko test protocol.
