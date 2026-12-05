<div align="center">

<img src="horus/commander/web/icon.svg" alt="HORUS logo" width="84" height="84" />

# HORUS

**Safety-first, latency-tolerant autonomous drone supervision. Natural-language AI pilots backed by deterministic safety, onboard vision, and 3D simulation.**

[![Documentation](https://img.shields.io/badge/docs-Starlight-3b82f6)](https://horus-drone.github.io/horus/)
[![CI](https://img.shields.io/badge/CI-Linux%20%26%20Windows-22c55e)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-slate)](pyproject.toml)

[Documentation](https://horus-drone.github.io/horus/) ·
[Quickstart](https://horus-drone.github.io/horus/getting-started/quickstart/) ·
[Safety Model](https://horus-drone.github.io/horus/concepts/safety-model/) ·
[MCP Tools](https://horus-drone.github.io/horus/reference/mcp-tools/) ·
[Credits & Licenses](https://horus-drone.github.io/horus/reference/credits-and-licenses/)

</div>

---

HORUS lets a natural-language **AI model** supervise an **ArduPilot** multirotor over unreliable or high-latency links without ever trusting the LLM with flight stability, obstacle avoidance, or emergency overrides. Run everything locally in **HORUS Studio** with a built-in 3D **Test world**, or connect directly to real hardware.

## Documentation

> [!TIP]
> **Full guides, installation scripts, hardware checklists, and API references live on the [HORUS Documentation Site](https://horus-drone.github.io/horus/).**

| Section | Guides |
| --- | --- |
| **Getting Started** | [Installation](https://horus-drone.github.io/horus/getting-started/installation/) · [Quickstart](https://horus-drone.github.io/horus/getting-started/quickstart/) · [AI Providers & Crew](https://horus-drone.github.io/horus/getting-started/ai-providers/) |
| **Core Concepts & Safety** | [Architecture](https://horus-drone.github.io/horus/concepts/architecture/) · [Safety Model](https://horus-drone.github.io/horus/concepts/safety-model/) · [Vision & Latency](https://horus-drone.github.io/horus/concepts/vision-and-latency/) |
| **Simulation Worlds** | [Built-in 3D World](https://horus-drone.github.io/horus/simulation/builtin-3d/) · [Gazebo Harmonic](https://horus-drone.github.io/horus/simulation/gazebo/) · [GTA V Integration](https://horus-drone.github.io/horus/simulation/gta-v/) |
| **Hardware & Field Ops** | [Companion Setup](https://horus-drone.github.io/horus/hardware/companion-setup/) · [Pre-flight & Testing](https://horus-drone.github.io/horus/hardware/preflight-and-testing/) · [Phone Companion App](https://horus-drone.github.io/horus/hardware/phone-app/) |
| **Reference** | [MCP Drone Board Tools](https://horus-drone.github.io/horus/reference/mcp-tools/) · [CLI & Configuration](https://horus-drone.github.io/horus/reference/cli-and-config/) · [Experiments & Logs](https://horus-drone.github.io/horus/reference/experiments/) · [Credits & Licenses](https://horus-drone.github.io/horus/reference/credits-and-licenses/) |

## Quickstart

### One-line install (recommended)

No Python, `uv`, or `git` needed. Installs HORUS, downloads SITL & vision models, and launches **HORUS Studio**:

**Windows (PowerShell):**

```powershell
irm https://horus-drone.github.io/horus/install.ps1 | iex
```

**Linux / macOS:**

```sh
curl -LsSf https://horus-drone.github.io/horus/install.sh | sh
```

After installation, launch **HORUS Studio** anytime with:

```sh
horus
```

<details>
<summary><h3 style="display: inline;">Install from source (development)</h3></summary>

Clone the repository:

```sh
git clone https://github.com/horus-drone/horus.git
cd horus
```

#### Windows (PowerShell)

**With [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (recommended):**

```powershell
uv sync --python 3.12
uv run horus
```

Or activate `.venv` once so you can run `horus` and `pytest` directly without `uv run`:

```powershell
.\.venv\Scripts\Activate.ps1
horus
```

<details>
<summary><strong>With <code>pip</code> (Python 3.10–3.13)</strong></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
horus
```

</details>

#### Linux / macOS

**With [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (recommended):**

```sh
uv sync --python 3.12
uv run horus
```

Or activate `.venv` once so you can run `horus` and `pytest` directly without `uv run`:

```sh
source .venv/bin/activate
horus
```

<details>
<summary><strong>With <code>pip</code> (Python 3.10–3.13)</strong></summary>

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
horus
```

</details>

</details>

### CLI commands

```sh
# Web dashboard (default when running `horus` alone)
horus                             # Start HORUS Studio and open it in your browser
horus studio --port 8765          # Choose a custom port (optional: --no-browser, --phone)

# Terminal client & standalone Drone board
horus tui                         # Interactive terminal control app (--server-url, --config)
horus mcp                         # Run the Drone board MCP server (--no-perception for flight-only)

# Setup & diagnostics
horus setup                       # Download & verify SITL, ONNX, SAM 2.1 (DAM4SAM), and Depth Anything V2 models (--check, --skip-vision-models, --sam2-size)
horus setup --local-vlm qwen3.5-4b  # Also download Qwen/Gemma GGUF + mmproj + pinned llama.cpp (b12900)
horus doctor                      # Check Python, MuJoCo, SITL, models, serial ports, and AI keys (--json)

# Help
horus --help                      # List all commands (short form: horus -h)
horus <command> --help            # Show options for a specific command (e.g. horus studio --help)
```

See the [CLI & Configuration reference](https://horus-drone.github.io/horus/reference/cli-and-config/) for standalone entrypoints, YAML profiles, HTTP/SSE APIs, and environment variables.

## Highlights

- **Standalone 3D Test world:** Cross-platform Python/MuJoCo 3D simulation running real ArduCopter 4.7.1 SITL (`--model JSON`), 7-beam ToF proximity avoidance, stabilized 2-axis gimbal, textured SAR scenes, and an AprilTag `tag36h11` precision landing pad.
- **HORUS Studio Control app:** Unified web dashboard with live annotated camera, interactive 3D spectator view, offline-capable Tactical 2D Map, Fault Lab (latency and AI link-cut simulator), Manual Flight Pad, and multi-provider AI setup (OpenAI, Anthropic, Gemini, OpenRouter, Groq, Ollama, Claude Code CLI, OMP). Drag to orbit and use the wheel or pinch to zoom. With the 3D view active, manual horizontal moves default to the camera's perspective.
  Pre-Flight shows ArduPilot readiness, and manual Take Off gives ArduPilot up to 90 seconds to become ready and complete the move. The timeline shows why take-off is waiting or expired.
- **Manual flight:** The latest take-off, move, turn, or map goto accepted by the Drone board replaces all queued and running Flight moves. Hold uses the emergency path and locks AI flight tools until released. AI pilot moves execute one at a time in FIFO order. In Autonomous Vision Mode the Manual tab's **Gimbal lock** checkbox (under Camera-aligned) keeps the camera pointed at the locked target during manual moves until it is unticked there; manual moves themselves never release it, while clearing the target lock or an operator emergency does. The Manual tab's Lock section also embeds the Visual Spotter configuration (provider, SAM 2.1 model, keys/local VLM), and the Indoor/Outdoor environment profile lives in the flight deck's Settings tab.
- **Latency-tolerant Camera vision:** Onboard YOLOv8n + OSNet ReID set-of-mark numbered targets, CSRT ring-buffer fast-forward compensation (`point()`), scene motion/region watches, and optional open-vocabulary grounding (`horus-grounder`).
- **Bench to field:** Connect USB/telemetry radios directly in Studio, deploy `horus mcp` (`pip install -e ".[board]"`) on companion computers, attach Gazebo Harmonic or GTA V, or install the Tailscale phone PWA (`/?view=phone`).
- **Crew:** a planner, pilot, spotter and safety officer under the commander, each with its own Drone board role token; one AI flight writer, one camera owner, and helpers a member can grow with `delegate` (see [Crew](https://horus-drone.github.io/horus/concepts/crew/)).
- **HORUS-Bench:** six mission families across Test worlds (local built-in MuJoCo 3D, Gazebo or GTA V; the built-in backend currently covers fixed-scene F1/F5 scripted smoke) with governance, scripted and AI pilot tiers, generated instances and version campaigns (`horus-bench`, see [HORUS-Bench](https://horus-drone.github.io/horus/reference/horus-bench/)). The Studio **Benchmarks** page discovers suites and scored runs, launches a headless run with live progress and the built-in 3D spectator view, and shows scorecards, trial evidence and cross-run comparisons.

## Architecture

```mermaid
flowchart LR
  User([Operator]) --> ControlApp["Control app\n(HORUS Studio / horus tui)"]
  ControlApp -- "missions & emergencies" --> AIPilot["AI pilot\n(horus/commander + horus/studio)"]
  AIPilot <--> AIModel["AI model\n(OpenAI / Anthropic / Gemini / CLI)"]
  ControlApp -. "passive state, camera, map" .-> AIPilot
  AIPilot -- "MCP + operator_emergency" --> DroneBoard["Drone board\n(horus mcp)"]
  DroneBoard --> FlightMoves["Flight moves\n(horus/executor)"]
  DroneBoard <--> CameraVision["Camera vision\n(horus/perception)"]
  FlightMoves -- "velocity setpoints only" --> AutopilotLink["Autopilot link\n(horus/flight)"]
  AutopilotLink <--> ArduPilot["ArduPilot\n(Real FC or SITL)"]
  ArduPilot <--> TestWorld["Test world\n(Built-in 3D / Gazebo / GTA V)"]
  TestWorld -- "camera + 7-beam ToF + gimbal" --> CameraVision
```

> **Design reference:** See [HORUS Design Document v2](HORUS%20%E2%80%94%20Design%20Document%20v2.md) for full block contracts and [PLAN.md](PLAN.md) for phased roadmap status.

## Safety Principles

1. **One base move at a time:** The **AI model** selects one move (`take_off`, `goto`, `move`, `turn`, `look`, `hold`, `land`, `rth`). No autonomous search or chase loop runs behind the scenes.
2. **Velocity setpoints & deterministic avoidance:** **Autopilot link** sends `GUIDED` velocity setpoints only; **ArduPilot** enforces proximity braking via 7-beam ToF `DISTANCE_SENSOR` (`AVOID_ENABLE`). No artificial geofence is imposed.
3. **Instant operator priority:** `HOLD`, `LAND`, and `HOME` bypass the **AI pilot**, interrupt active model turns, and lock out AI flight tools (`operator_lock`) until your next mission. Hardware RC `PILOT` override always wins.
4. **AI link-loss failsafe:** If the **AI model** or **AI pilot** goes quiet past `link_loss_rth_delay_s` (default 30 s), **Flight moves** holds and triggers `auto_rth`. Passive UI reads never keep the watchdog alive.

## Project Structure

```text
horus/
├── horus/                  # Main Python package
│   ├── cli.py              # `horus` CLI (studio, tui, mcp, setup, doctor)
│   ├── bootstrap.py        # ArduCopter SITL + YOLOv8n/OSNet asset fetcher & doctor
│   ├── studio/             # HORUS Studio supervisor, settings/secrets, preflight & Fault Lab
│   ├── commander/          # AI pilot backend, ASGI/SSE server & built UI (`web/`)
│   ├── repl/               # Terminal Control app (`horus tui`)
│   ├── mcp_server/         # Drone board MCP HTTP server (`horus mcp`)
│   ├── autonomy/           # Autonomous Vision Mode (GPU DAM4SAM SAM 2.1 + Depth Anything V2 + 20 Hz GUIDED flight controller + Agent Vision / Moondream / Gemini / Local llama.cpp VLM spotters)
│   ├── executor/           # Flight moves engine (single move, watchdog, operator_lock, auto_rth)
│   ├── flight/             # Autopilot link (MAVLink velocity setpoints & ArduPilot interface)
│   ├── perception/         # Camera vision (YOLOv8n + OSNet ReID, Set-of-Mark, CSRT, AprilTag)
│   ├── grounder/           # Optional open-vocabulary grounding service (Grounding DINO / OWLv2)
│   ├── gimbal/             # 2-axis gimbal stabilization & pointing
│   ├── tof_bridge/         # 7-beam ToF proximity bridge
│   ├── maps/ & own_map.py  # Offline tactical 2D maps & operator marks
│   └── world/              # Built-in Python/MuJoCo 3D Test world (4 scenes + JSON SITL runner)
│
├── ui/                     # React + TypeScript + Tailwind CSS + Vite source for HORUS Studio
├── site/                   # Astro Starlight documentation website + install.sh / install.ps1
├── config/                 # YAML flight & sim profiles (horus.yaml, horus_gta.yaml, horus_nogps.yaml, ...)
├── sim/                    # Optional Docker + Gazebo Harmonic + ArduPilot SITL stack
├── gta/                    # Optional GTA V (Windows) bridge/mod for photorealistic simulation
├── scripts/                # Utilities (phone_serve.sh, sync_icons.mjs, start_grounder.sh, netem.sh, ...)
├── tests/                  # Pytest suite (world physics, Studio API, safety executor, MCP, CLI)
├── docs/                   # Course & PAF project deliverables (separate from Starlight site)
├── .github/workflows/      # CI (`ci.yml`), docs deploy (`docs.yml`), asset releases (`release-assets.yml`)
├── pyproject.toml          # Package metadata, dependencies & optional extras (`[board]`, `[test]`, etc.)
└── PLAN.md                 # Phased roadmap & block tracking
```

## Flight Control Engines: Classic Agent Mode vs Autonomous Vision Mode

HORUS separates **Layer 1 (The Brain)** (`AI Pilot` or external MCP agents like Claude Code, Codex, and Cursor) from **Layer 2 (The Flight Control Engine)** in **Settings -> Flight Control Engine**. Switching engines updates both the built-in AI Pilot and external MCP clients automatically.

| Capability | Classic Agent Mode (Step-by-Step) | Autonomous Vision Mode (20 Hz Flight Loop) |
| --- | --- | --- |
| Control loop | Turn-based discrete moves (`goto`, `move`, `turn`) chosen by the AI one snapshot at a time | 20 Hz acceleration-limited `GUIDED` flight/safety loop (`AutonomyFlightController`) fed by streaming GPU `DAM4SAM` + periodic Depth V2 + 20 Hz ToF, critically damped world-frame gimbal tracking, and 360 panorama search (`look_around`, `approach_target`, `follow_target`, `orbit_target`) |
| Local GPU vision | None required (0 GB CUDA VRAM) | Streaming CUDA `DAM4SAM` (`sam2.1-hiera-small`, RAM+DRM memory) + periodic `Depth-Anything-V2-Metric-*-Small-hf` (FP16, stride 3 default), `< 3 GB VRAM` auto-managed budget |
| Visual spotter | Optional open-vocab grounder | Selectable: Agent Vision (clean image, no grid/numbers/border/padding; the returned image itself is the coordinate frame; default), Moondream Cloud (`moondream3.1-9B-A2B`), Gemini Robotics-ER 2 (`v1beta`), or Local Model (PC) via built-in managed `llama.cpp` (`llama-server`) or External Server |
| Studio controls | Selectable AI Pilot model, Stop AI turn button, persistent Studio MCP gateway (`:8000`), editable System Prompts | Same persistent Studio MCP gateway + AI Pilot brain + editable System Prompts + Stop AI turn + SAM 2.1 model selector (`tiny` / `small` / `base-plus`) + minimal live HUD (thin target corners and one status line; no filled box, mask tint or center dot) |
| Arrival & standoff | AI inspects telemetry/frames between moves | Eroded SAM 2.1 mask metric depth, rangefinder priority, configurable `max_distance_m` & `max_travel_m` click-to-fly checkpoints, hard `>= 1.0 m` minimum standoff (`1.8 m` indoor / `2.5 m` outdoor for people), stall/obstacle guard |

### How an AI agent flies HORUS (the control contract)

The layers are deliberately separate, so an agent only has to learn one contract:

| Layer | Who | Responsibility |
| --- | --- | --- |
| Mission | AI pilot or external MCP agent | Chooses the goal, reads frames, spots `[x, y]`, verifies results |
| Skills | `AutonomySkills` | One call = one closed visual-servo task (`lock_target`, `approach_target`, ...) |
| Flight loop | `AutonomyFlightController` | 20 Hz acceleration-shaped `GUIDED` velocity/yaw setpoints, stall and obstacle guards |
| Autopilot | ArduPilot | Stabilization, 360 proximity avoidance, failsafes, RC override |

**Find contract.** A request to find, locate, search for, check or go to a target is complete only after:

1. `take_off(altitude_m=3.0, wait=True)` when the vehicle is grounded; `wait=True` on `goto`/`move`/`turn` returns the final task status in one call (or use `wait_for_task` for a move queued without it). `move` holds the heading at its start, so a lateral/diagonal move does not swing the nose and change what `forward` means for the next call.
2. `capture_snapshot()` and read `[x, y]` at the **center of the target's visible body**. The returned JPEG **is the coordinate frame**: it is clean, with no grid, numbers, border or padding, so `[0, 1]` maps to the exact image the agent sees (x `0.0` left → `1.0` right, y `0.0` top → `1.0` bottom). If the target is small or ambiguous, `zoom_frame(point=[x, y], frame_id=<frame_id>, zoom=4)` returns a magnified crop plus `lock_point` in the original frame, without flying. **Certainty is the gate, not distance:** DAM4SAM can lock and track from far away (a `point` or a `bbox` seed are both fine) and the depth distance at range is approximate, which `approach_target` servo-closes as it flies - so lock and fly whenever you are *sure* the sighting is the target, at any range. The opposite also holds: a tight `bbox` does not make an uncertain sighting certain, and if the returned box also covers a neighbouring object or structure, identity is not confirmed - fly closer and lock again instead of approaching on that box. In Autonomous Vision mode `capture_snapshot.candidates` has no YOLO detections because the perception pipeline is paused; only the active DAM4SAM lock may appear, so inspect the image and `zoom_frame`.
3. `lock_target(point=[x, y], description="...", frame_id=<snapshot frame_id>, coord_space="norm")` and require `status == "success"`. A seed SAM 2.1 cannot confirm returns `no_lock` with a fresh image and **flies nothing**. A mask smaller than ~0.05% of the frame (a few pixels) is also rejected: fly closer with `goto`/`move` and lock again, because SAM 2.1 drifts on tiny targets. If the drone moved while the agent was deciding, SAM forwards the pinned mask to the current frame; if that fails, a clean-crop appearance match re-seeds the target. When neither is confident, the result is `no_lock` with `seed_stale=true` (nothing flies) instead of trusting the old point.
4. `approach_target(track_id=<lock.track_id>, stop_distance_m=3.0, max_distance_m=4.5)` and require `status == "success"`. If the lock is already inside that band it returns `success` with `already_in_range=true` **without flying**; do not then fly a new search leg. A success result's `next` tells you to confirm a small or partly hidden lock once with `zoom_frame(bbox=<lock.bbox_norm>, frame_id=<snapshot frame_id>, zoom=4)` rather than re-searching.
5. Report the tracker ID, metric distance and estimated world position (the approach result's `lock.world_pose`, or `measure_distance(point=[x, y])` / `get_drone_state()`), with the returned image. Once the approach succeeds, the find is complete: stop and report unless the zoom clearly shows a different object or the tracker is lost.

`capture_snapshot` reports `heading_deg`, `gimbal_yaw_deg` (relative to the nose) and `camera_world_bearing_deg` (compass), so an agent never has to add the two by hand. `goto`/`turn`/`look(heading_deg=...)` use compass headings; `look(yaw_deg=...)` is gimbal yaw relative to the nose, **not** a compass heading (passing 241 while facing 47° looks at 288°). `turn` also accepts `delta_yaw_deg` as an alias for `by_deg`, matching `yaw_and_scan`.

If the target is not in view, search at 3-5 m AGL with the gimbal at -20..-35° (never climb above 5 m to search), use `find_place`/`get_area_map` for named landmarks, and do **one** `look_around(num_views=4, pitch_deg=-25)` before falling back to 45° `yaw_and_scan` sweeps. Inspect every person-sized blob, bright color, tent/cart/sign or landmark at ≤6 m or with `zoom_frame`; each `look_around` tile reports its source `frame_id`, `tile_origin_px` and `tile_size_px`, so you can zoom that tile directly (subtract the tile origin from the panorama pixel and divide by the tile size). A person at 15 m is only a few tens of pixels, so do not dismiss a colored blob until you have zoomed or flown closer. Snapshots mark a lock with thin corner brackets only, never a filled box, mask tint or center dot, so the subject stays visible. Move in bounded legs (`goto` or `move` ≤ 8-10 m); after two legs with no target, stop and re-plan from a fresh `look_around` instead of chaining long `move` calls. A `goto`/`move` that stops closing on its target first tries up to two bounded detours itself (sidestep toward the clearer side, or a 2 m altitude change when no level beam sees the obstruction) and then resumes the goal; if it is still obstructed it ends as `status="blocked"` with the current pose, the nearest proximity-beam obstacle, the remaining distance and a manual sidestep toward the clearer side to take before re-issuing the goal — never retry the same line. Any `goto` coordinate you omit keeps the current value, so `goto(north_m=…, east_m=…)` holds altitude; `move` is nose-relative and rejects an all-zero offset instead of silently flying nowhere. Every base move is also bounded by the configured `max_altitude_m` and rejected at submission above it. There is deliberately no horizontal radius guard: HORUS pose is the autopilot's local EKF frame, whose origin is not a reliably known home distance in GPS-denied flight (it drifts and jumps on EKF resets), so horizontal geofencing stays with the autopilot's GPS fence (`FENCE_RADIUS`). If you omit `ttl_s`, the executor sizes the lease from the leg's distance and configured speed, so a normal leg does not expire mid-flight on a slow link. The one-call `approach_target(point=[x, y], frame_id=..., coord_space="norm", ...)` form still works, but the explicit lock-then-approach sequence is preferred because it proves the lock before motion. `follow_target(track_id=...)` and `orbit_target(track_id=...)` use the same contract.

Coordinates are **normalized to the returned image** by default and every result echoes the interpreted `coord_space`; `0_1000` and `pixels` are explicit alternatives and are never auto-detected (their ranges overlap on small images). The snapshot frame is pinned for 90 s, so the `frame_id` an agent read survives model latency; the live camera ring alone would drop it in under a second. The full machine-readable contract is served as the `horus_flight_guide` MCP prompt and in the MCP `InitializeResult.instructions`.

HORUS seeds GPU `DAM4SAM` (`SAM 2.1`) + periodic `Depth Anything V2` (sampling metric depth strictly inside the eroded mask) while `AutonomyFlightController` closes the 20 Hz `GUIDED` safety and velocity loop, so the agent spots once and never steers frame by frame. DAM4SAM maintains a pinned frame-0 anchor alongside a 3-slot Recent Appearance Memory (RAM) and 3-slot Distractor-Resolving Memory (DRM) with explicit per-step tensor pruning to keep VRAM bounded. When a target leaves the camera view or becomes occluded, HORUS pauses immediately in hover with the gimbal frozen (`Target out of view | Waiting`) and automatically re-acquires anywhere in frame with zero VLM calls, escalating only if `HORUS_OUT_OF_VIEW_TIMEOUT_S` (`6.0 s` default) expires. A cloud verifier that disagrees or is unavailable no longer tears down a healthy SAM 2.1 track; three consecutive mismatches trigger one re-anchor attempt and keep the lock if it fails.

### `./models/` Folder Layout & Local Setup (`Windows` & `Linux`)

Store all vision weights, local VLMs, and managed `llama.cpp` binaries directly under `./models/`:

```text
models/
├── sam2.1-hiera-small/                        # Default DAM4SAM SAM 2.1 weights (tiny / small / base-plus)
│   ├── config.json
│   └── model.safetensors
├── Depth-Anything-V2-Metric-Indoor-Small-hf/
│   ├── config.json
│   ├── preprocessor_config.json
│   └── model.safetensors
├── Depth-Anything-V2-Metric-Outdoor-Small-hf/
│   ├── config.json
│   ├── preprocessor_config.json
│   └── model.safetensors
├── local_vlm/                                 # Local VLM spotters (Qwen 3.5 4B / 2B / Gemma 4 E2B)
│   └── qwen3.5-4b/
│       ├── Qwen3.5-4B-UD-Q4_K_XL.gguf
│       └── mmproj-F16.gguf
└── bin/                                       # Cross-platform llama.cpp llama-server (Windows .exe / Linux binary)
```

`horus setup` (which also runs automatically on one-line installs and on startup whenever required SITL or model files are missing) downloads SITL, ONNX, DAM4SAM SAM 2.1 (`--sam2-size`), and Indoor/Outdoor Depth Anything V2 models by default:

```bash
# Download/verify SITL, ONNX, SAM 2.1, and Depth Anything V2 models (default)
horus setup

# Optional: also install a Local VLM preset (qwen3.5-4b) GGUF + mmproj + pinned llama.cpp (b12900)
horus setup --local-vlm qwen3.5-4b
# Lighter presets: qwen3.5-2b | gemma-4-e2b
```

Built-in local VLM mode runs exclusively via managed `llama.cpp` (`llama-server`, pinned release `b12900` with automatic CUDA 12/13 + `cudart`, Vulkan, or CPU archive selection; `llama-server` boots asynchronously so 3D world startup never blocks). You can also select **External Server** to point at Ollama (`ollama pull qwen3.5:4b` on `http://127.0.0.1:11434/v1`) or an external OpenAI-compatible vision server.

### Visual Spotter API Keys (Moondream / Gemini)

1. For **Moondream Cloud**, create a key at `console.moondream.ai`, paste it in **Settings -> Flight Control Engine**, click **Save Key**, and click **Test Connection**.
2. For **Gemini Robotics-ER 2**, open [Google AI Studio API Keys](https://aistudio.google.com/apikey), paste your key (or reuse your `AI Pilot` `GEMINI_API_KEY`), and test connection on `v1beta`.
3. For **Local Model (PC)**, select **Built-in (`models/local_vlm/`)** (managed `llama-server` auto-starts/stops cleanly with Autonomous Vision Mode) or **External Server** (e.g., Ollama on `http://127.0.0.1:11434/v1`). Raw keys are never sent back to the frontend over HTTP.

### Safety Layers and Autopilot Backstops

- **Pilot RC override yield:** Leaving ArduCopter `GUIDED` mode (`LOITER`, `BRAKE`, `STABILIZE`, `RTL`, `LAND`) immediately stops velocity streaming and yields control (`pilot_override`).
- **Snappy GUIDED response:** The **Autopilot link** requests `ATTITUDE` and `LOCAL_POSITION_NED` at `40 Hz` and applies `WP_JERK=7`, `PSC_NE_JERK=20`, `PSC_D_JERK=20`, `WP_ACC=3.5`, `WP_ACC_Z=3.0`, `WP_YAW_BEHAVIOR=0`, and `GUID_TIMEOUT=0.8` on connect. Autonomous body setpoints use the pure velocity + yaw-rate mask `1479` (`0x05C7`), and stops, hovers, obstacle brakes and out-of-view holds send an explicit `(0, 0, 0, 0)` brake packet instead of letting commands lapse.
- **Dead-man watchdogs:** Stale perception frames or stale skill velocity commands (`> 500 ms`) automatically command zero-velocity hover.
- **Mode-aware safety profiles & standoff bounds:** Minimum `1.0 m` target standoff across all targets, with person targets clamped to at least `1.8 m` (Indoor: `0.6 m/s`, `1.2 m` obstacle brake) or `2.5 m` (Outdoor: `1.5 m/s`, `2.0 m` obstacle brake). `approach_target` accepts an optional `max_distance_m` to stop safely inside `[stop_distance_m, max_distance_m]` near obstacles or terrain.
- **Rangefinder priority:** Fresh MAVLink `OBSTACLE_DISTANCE` / forward `DISTANCE_SENSOR` telemetry overrides advisory monocular depth.
- **Autopilot backstops (SITL / field recommended):** Keep `FENCE_ENABLE=1`, `FENCE_RADIUS=60`, `FENCE_ALT_MAX=30`, and `FS_GCS_ENABLE=1` enabled in ArduCopter.

### Testing Both Modes in SITL

1. Launch HORUS Studio (`horus`) and start **Built-in 3D (`indoor_sar` or `urban_plaza`)**.
2. In **Classic Agent Mode**, ask the AI Pilot or an external MCP client to take off and inspect candidates step-by-step.
3. Switch **Settings -> Flight Control Engine** to **Autonomous Vision Mode**, verify all Readiness Checklist items are green, then send a natural-language prompt such as *"Take off and approach the person in the red shirt, stopping 3 meters away."*

## License & Credits

HORUS is released under the **MIT License**. Third-party AI vision checkpoints (such as `Kalray/yolov8` under **AGPL-3.0** and `OSNet` under **MIT**), map datasets (OpenStreetMap **ODbL**), and Gazebo Fuel 3D simulation assets carry their own upstream licenses and attributions; see **[Credits & Licenses](https://horus-drone.github.io/horus/reference/credits-and-licenses/)** for full details.
