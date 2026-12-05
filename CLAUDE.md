# HORUS project memory

- Run resource-intensive work on Koko, not this laptop: live Gazebo/SITL episodes, full worldgen
  seed sweeps, grounder/model evaluation sweeps. Koko runs at RTF ~0.87 against ~0.2-0.35 here.
  Use `scripts/koko/remote_up.sh` / `remote_down.sh` / `remote_fetch_logs.sh`. The fetch copies only
  the files in Koko's `sim/logs/` and `runs/` written since the last `remote_up.sh`.
- Before claiming Koko is unreachable, check it: `ssh -o BatchMode=yes -o ConnectTimeout=10 koko true`.
- `rsync` to Koko excludes `/models`: copy `models/grounder-venv` and `models/hf` separately when needed.
- The whole-map GTA tiles (`scripts/maps/build_gta_tiles.py`, built on the laptop) are copied to
  Koko's `~/horus-loop/data/maps/gta/tiles` (rsync leaves out `/data`, so they survive syncs);
  `config/horus_gta.yaml` reads them there.
- Koko runs two X screens since 2026-11-02 (`scripts/koko/display/`, installed with the user's sudo
  once): `:0.0` is the laptop panel (eDP) with the Cinnamon desktop, `:0.1` the HDMI dummy plug,
  where simulations run (no window manager there). `gta_game.sh` and `sim/run.sh --gui` pick `:0.1`
  when it exists, else `:0`. Steam must run on `:0.1` for GTA to open there: `gta_game.sh start`
  launches it when none runs, and refuses one on the panel. Before launching it signs Steam in as
  the Steam account that owns GTA (kept outside git) and turns off Steam's "Who's playing?" picker
  (`config.vdf` `AlwaysShowUserChooser`). LightDM logs `sero` in by itself.
- The panel is off by default (an autostart entry switches it off at login); Ctrl+Alt+] runs
  `~/.local/bin/screen-backlight-toggle`, which with two screens switches only the panel
  (`xrandr -d :0.0 --output eDP --off|--auto`) and never the dummy. Never use `xset dpms force off`:
  DPMS is per X server and switches the dummy off too (GTA then crawls at 1 frame/s).
- `sudo -n /usr/local/sbin/horus-display two-screens|one-screen|restart|status` needs no password
  (one-screen is the old single desktop; switching restarts the desktop and closes GTA/Gazebo).
- The drone's first GTA frames at the start pose are white (camera at ground level); take off to
  see the plaza. `gta_game.sh start` wants 9728 MiB available (`GTA_MIN_AVAILABLE_MIB`); after a
  desktop restart with Steam and the drone board running Koko has only 8.3-9.2 GB.
- GTA always flies with collisions (user decision 2026-11-02): `sim/run.sh start --gta` runs
  SITL's JSON backend, the quad is a physical object in GTA, its seven ToF beams feed ArduPilot's
  avoidance, and it stops about 1 m from walls (checked 2026-11-02: a `goto` into the Legion
  Square sculpture stopped at east 11-12, face at 13.1, no contact). The camera-only pose mode and
  `--json-physics` are gone; never bring back a GTA start without collisions. The camera rides on
  HorusGta.dll's gimbal, pointed by HORUS through `horus-gta-gimbal` (started by
  `start_gta_sitl.sh`), resting at -45° until HORUS points it. Collision works anywhere on the map: the
  2026-11-02 fall through a Vinewood hillside was the mod's contact response, not unloaded
  collision (fixed that day, `gta/horus_mod/README.md` "Checked in game"). After landing on a
  steep slope ArduPilot refuses to arm (`PreArm: Proximity … want > 0.6m`: the level beams see the
  slope); a world restart puts the quad back at home. ArduPilot moves home to where it arms, so
  after a take-off away from home `rth` lands there; fly home with `goto` instead.
- Unit tests run fine locally in docker; `pytest-timeout` is not installed, so always wrap them in a
  shell `timeout` and run test files one by one. Run only the targeted files for the change (see
  "Testing: targeted by default" below):
  `timeout 900 docker run --rm -v "$PWD":/horus -w /horus --entrypoint /opt/horus-venv/bin/python horus-sim:local-s1s2-gui -m pytest -q <files>`

## Agent instructions: communication vision

HORUS is flown by AI agents, so how HORUS speaks to agents is part of the product. The vision:
any agent, with no memory of earlier sessions and no knowledge of this codebase, should be able
to pick up the drone board tools and fly safely and confidently, in any setting (a real drone
outdoors, a test world, indoors), from the instructions and tool descriptions alone.

Rules for every agent-facing text (MCP server instructions, commander and crew prompts, the
flight guide, tool descriptions, and guidance carried inside tool results):

- Plain and short: everyday words over jargon, one idea per sentence or bullet, only as long
  as the job needs. Define a term the first time it is needed, or use a plainer word instead
  (say "the tracker", not an internal model name; "direct distance from the camera", not
  unexplained "slant"; "metres from home", not an unexplained frame acronym).
- General, never mission-specific: describe the drone, the camera, coordinates and the tool
  contract. Never write instructions for one particular target, place, scene or past flight,
  and never name a past mission or its date in agent-facing text. Lessons from a flight belong
  here in CLAUDE.md (generalized), in `PLAN.md` status history, or in tests, not in prompts.
- Self-contained: assume the reader sees only the tool list, these texts and tool results.
  State units, coordinate frames, angles and what each result field means, every time it
  matters. Generic call shapes (tool name plus arguments) are fine; worked stories are not.
- Safety first and consistent: the same safety rules (for example never land or fly home
  unless asked, one move at a time, be sure before flying to a lock, stop after success) must
  read the same everywhere they appear. When a contract changes, update every surface in the
  same change: `horus/mcp_server/guidance.py`, tool docstrings in `horus/mcp_server/`, result
  texts in `horus/autonomy/skills.py`, and the tests that pin the wording.
- Say what to do next: errors and unusual statuses should tell the agent the concrete next
  action (what to call, with what), not just what went wrong.

## Architecture and plan

- The target architecture is the diagram in `HORUS — Design Document v2.md` ("Principles and
  architecture"); its "Built and planned" table lists what is missing. `PLAN.md` holds the phases,
  their status, the rules every phase keeps and the stable block codes (`#63bb` etc.). Read
  `PLAN.md` before feature work; a code pasted in chat means that block.
- New work must fit the diagram. Adding or removing a block or an arrow needs the user's approval
  and a diagram update first.
- Use the diagram's names in docs and replies: Control app, AI pilot, AI model, Drone board,
  Flight moves, Camera vision, Autopilot link, ArduPilot, Test world.
- A change that alters behaviour updates `README.md`, the design document's "Built and planned"
  table and `PLAN.md`'s status in the same step.
- Keep `README.md` short and clear for a first reader: what HORUS is, how to install and run it,
  highlights, architecture sketch, safety principles, project structure, license. Do not add deep
  technical detail to README (control contracts, model layouts, API key steps, autopilot
  parameters, long comparison tables). That material belongs in `docs/` or the documentation
  site (`site/`); put a one-line summary and a link in README instead. Edit README only when
  install, quickstart, highlights or structure actually change, and keep any addition brief.

## Working rules

- Never touch the lecture deliverables `docs/course/` and `docs/paf/`, or `annotated.jpg`,
  `omp-session-*.html`, `models/`, `data/`, `runs/`, `.venv-host/`.
- Team rule (2026-11-30, amended): a change you are sure of, have tested yourself, and that passes
  the targeted tests for the areas it touches (see "Testing: targeted by default" below; plus
  `npm run build` in `ui/` when the UI changed) goes straight to `main` with no PR, but only after verification: show the user the
  uncommitted changes and how they were verified, and ask the user to confirm before committing.
  Never commit or push to any branch (including `main`) before the user has verified and
  approved. Open a PR only when you want a review or are unsure, and merge your own PR yourself
  once it is tested and verified. Never force-push `main` or rewrite its history.
- Never use an em dash (the long dash character) in docs, commit messages, PR comments or replies.
  Use a hyphen, a colon, commas or parentheses instead.
- Before posting PR or issue comments on the user's behalf, show the draft comment(s) and wait
  for the user's approval. Do not comment first and report afterwards.
- Work with many atomic items runs as a seref_loop ledger `LOOP_<SLUG>.md` (see `PLAN.md`,
  "How to run a phase as a loop"); `LOOP_DIAGRAM_ALIGN.md` is the worked example.

## Testing: targeted by default

- Run only the tests that cover the code you changed. Before running anything, map each
  changed file to its test file(s) (for example `horus/autonomy/skills.py` and
  `horus/mcp_server/autonomy.py` to `tests/test_autonomy_agent_grounding.py`) and run those,
  file by file with a shell `timeout` as above.
- Do not run the full test suite by default. It is slow, and a green full run mostly re-proves
  code the change never touched. Run the full suite only when the change is cross-cutting
  (shared contracts, tool schemas or roles, safety guards, executor or flight-core behaviour),
  when targeted runs leave a real doubt about wider breakage, when preparing a release, or
  when the user explicitly asks for it. Say which files you ran and why the rest were skipped.
- New or changed behaviour needs a targeted test in the file that already covers that area;
  if the failing part of a mission or bug was tooling or instructions, test that layer (the
  MCP tools and prompts), not only the internals below it.

## Flight lessons for agents

General lessons for flying with the tools, independent of any one mission:

- Chain read-only geometry on ONE inspected frame: `capture_snapshot` pins its frame for
  90 s, so `zoom_frame` -> `measure_distance(point, frame_id)` -> `lock_target(point,
  frame_id)` on that same id needs no re-capture. `stale_frame` means the frame truly
  expired, not merely that the live camera advanced.
- A zoom's `distance_m`/`world_pose` describe the depth sampled at `measured_point_norm`
  (the inspected point), and a zoom `lock_point` is only that inspected point. Map the
  target's own crop center through `crop_norm` before locking; never lock a point that
  sits on a neighbouring object instead of the target.
- `no_lock` is never a lock: `lock.track_id` is null there. For a too-small mask, fly the
  result's `fly_closer` suggested goto (bounded, about half the estimated horizontal
  distance) only after a zoom confirmed the identity, then re-capture and re-lock.
- Distances named `distance_m` in lock/approach results are line-of-sight slant; approach
  stop bands are horizontal. Report `horizontal_distance_m` and expect slant to read
  larger at altitude even on a correct stop.
- A failed lock moves neither drone nor gimbal (same-frame points stay valid); an accepted
  lock aims the gimbal at the target, so re-capture before reusing points read earlier.
- `capture_snapshot` now reports `vehicle_pose` (the frame's capture pose) and battery;
  use them instead of a separate `get_state` round trip when sizing a leg from a frame.
