# Objective generator

Tell it what to test in plain words. It builds a mission in GTA V and the drone tries to find the objectives.

Status: implemented offline (schema, agent, checker, terrain checks, objective paper, multi-objective scorer, 20-seed runner/replay, and GTA mod `scene` support). Live GTA V game verification on Koko is pending. Tracked in [issue #54](https://github.com/horus-drone/horus/issues/54).

## The idea in one picture

```mermaid
flowchart LR
  you(("You<br/>the tester<br/>write a prompt"))
  agent(("Agent<br/>mission builder<br/>invents the mission"))
  you -->|"red car, night"| agent
  check(("Checker<br/>automatic<br/>tests the mission"))
  agent -->|"mission file"| check
  check -.->|"fix this"| agent
  check -.->|"objective paper"| you
  gta(("GTA V<br/>HORUS mod<br/>places objectives"))
  check -->|"approved mission"| gta
  drone(("Drone<br/>HORUS<br/>finds objectives"))
  gta -->|"mission starts"| drone
  drone -.->|"found 2 of 3"| you
```

## Words

- **Objective:** something the drone has to find. It can be a person, a car, an animal, a sign, a box, or anything else the game can place.
- **Static objective:** stays in one place.
- **Dynamic objective:** moves around, either along a route or wandering.
- **Look-alike:** something near an objective that looks like it, placed to make the search harder.
- **Seed:** a number that decides the random details. The same seed always gives the same mission.
- **Objective paper:** a one-page sheet that explains the mission to people.

## How a mission is made

1. **You write a prompt.**
   1. It can be exact: "a red car parked at a gas station, at night, in the rain".
   2. It can be loose: "a hard search in the city".
2. **The agent fills in everything the prompt leaves out:**
   1. a place anywhere on the GTA V map
   2. one or more objectives, each static or dynamic
   3. look-alikes nearby
   4. weather and time of day
3. **The seed shuffles the small details:**
   1. exact positions
   2. where moving objectives start
   3. which other things stand nearby
4. **The checker tests the mission.** It sends the mission back to the agent unless:
   1. every objective is on solid ground, not in water or inside a wall
   2. the drone can reach and see every objective
   3. the mission matches the prompt (a "night" prompt really is at night)
5. **The objective paper is written.**

## Difficulty

The mission editor labels each mission **easy**, **medium** or **hard**. It can consider:

1. dynamic objectives
2. look-alikes
3. things blocking the view (trees, walls)
4. night, rain or fog
5. crowds and traffic
6. more objectives

## The objective paper

The paper is for people. **The drone never sees it.** It only gets the task in words, otherwise it would be cheating. The paper shows:

1. the prompt and the place
2. each objective, whether it is static or dynamic, and its look-alikes
3. a small map of where everything is
4. what counts as success for each objective: proof, timing and accuracy
5. the difficulty label
6. the seed

## Scoring

1. **The drone decides when it is done.** It says "done" and gives one answer per objective it found.
2. **The game checks each answer.** GTA V knows where everything really is, so the answer is simply true or false.
3. **Each objective sets its own rules before the run.** The game checks the proof using the timing and accuracy written in the mission file.
4. The drone may find the objectives in any order.
5. **Score = objectives found ÷ objectives total.** Finding 2 of 3 scores 0.67.
6. **Wrong picks cost nothing.** Marking a look-alike just earns no points.
7. **Timed or untimed.** Each mission is one of the two:
   1. **Timed:** objectives still unfound when time runs out count as missed.
   2. **Untimed:** the mission runs until the drone says "done".

## Fair, repeatable tests

1. **Same seed, same mission.** Every drone and every HORUS version can be tested on exactly the same mission.
2. **Seed saving.** Every run stores the prompt, the mission file, the seed, the objective paper and the result.
3. **Replays reuse the saved mission file.** The agent gives a different answer each time it is asked, so a replay never asks it again.
4. **20 runs for now.** Run each mission 20 times with 20 different seeds, one per run. Save each seed with its result and report results by difficulty.

## What already exists

1. The GTA mod's bench channel (`gta/horus_mod/src/Core/BenchRequest.cs`):
   1. places up to 32 people, vehicles and props around a point
   2. makes each one static or dynamic
   3. clears the area of random city people and traffic
   4. records where everything really was during the run
2. Height data for almost the whole GTA V map (2,927 of 2,928 tiles).

## What is built

1. Mission schema and arbitrary GTA V map places: `horus/bench/objective_generator/schema.py`, `geo.py`, `realize.py`.
2. Mission builder agent (LLM + offline heuristic) and automatic checker revision loop: `horus/bench/objective_generator/agent.py`, `checker.py`.
3. Per-mission weather and time of day in the GTA V mod bench channel: `gta/horus_mod/src/Core/BenchRequest.cs`, `gta/horus_mod/src/HorusGtaScript.cs`, and `horus/bench/worlds/gta.py`.
4. Human-only one-page objective paper (Markdown + printable HTML with inline SVG map): `horus/bench/objective_generator/paper.py`.
5. Multi-objective scorer (any order, per-objective proof/timing/accuracy, zero penalty for look-alikes, timed and untimed missions): `horus/bench/objective_generator/scoring.py`.
6. 20-seed runner, deterministic replay without re-calling the agent, difficulty summary reporter, and `horus-bench objective` CLI: `horus/bench/objective_generator/runner.py`, `report.py`, `cli.py`.

## Usage

```bash
# 1. Generate a checked mission file and preview objective paper
horus-bench objective generate "a red car parked at a gas station, at night, in the rain" \
  --out sim/logs/horus-bench/gas_station --provider heuristic --seed 1000

# Use an LLM provider (OpenAI-compatible or Anthropic)
horus-bench objective generate "a hard search in the city" \
  --out sim/logs/horus-bench/city_hard --provider openai --model gpt-4o-mini

# 2. Run the automatic checker against GTA height tiles
horus-bench objective check sim/logs/horus-bench/gas_station/mission.yaml \
  --heights-dir data/maps/gta/heights --seeds 1000,1001,1002

# 3. Run 20 distinct seeds (dry-run generates all 20 papers + GTA requests; use --mode gta on Koko)
horus-bench objective run sim/logs/horus-bench/gas_station/mission.yaml \
  --out sim/logs/horus-bench/gas_station_20 --runs 20 --mode dry-run

# 4. Replay the exact saved mission and seeds without calling the agent again
horus-bench objective replay sim/logs/horus-bench/gas_station_20 \
  --out sim/logs/horus-bench/gas_station_20_replay --mode dry-run

# 5. Score a run and report results by difficulty (easy / medium / hard)
horus-bench objective score sim/logs/horus-bench/gas_station_20/runs/run_01_seed_1000
horus-bench objective report sim/logs/horus-bench/gas_station_20 --out sim/logs/horus-bench/summary
```

## Remaining verification

1. Live GTA V story-mode test on Koko with the rebuilt `HorusGta.dll` (confirming per-trial `scene` weather/hour override and restore, arbitrary map origin spawning, and live AI pilot scoring).

## What counts as success?

1. **Proof:** Each objective says what the drone must show. A map spot or a camera photo might be enough; the task decides.
2. **Timing:** Finding a moving objective can be checked at the moment of the sighting. Tracking it for 30 seconds must be checked over those 30 seconds. One sighting is not enough.
3. **Accuracy:** Each objective says how precise the answer must be. There is no single distance that counts as close enough for every task.

The mission file sets these rules before the run. The objective paper explains them in plain words.
