# gameperf-agent

A game-performance analysis **agent** over [CapFrameX](https://www.capframex.com/)
captures. Point it at a `.csv` (or `.json`) export and it produces a prioritised
performance diagnosis — bottleneck, stutter, frame-pacing, and concrete fixes —
while **remembering past runs** and **accumulating reusable lessons** so its
diagnoses compound over time instead of resetting every session.

It runs in two modes:

- **Offline (no API key):** a deterministic heuristic report. Fully functional,
  good for CI and demos.
- **Claude (with `ANTHROPIC_API_KEY`):** Claude authors the analysis and uses
  **tool calling** to pull history, lessons, and deeper metric detail on demand.

## Quickstart

```bash
pip install -r requirements.txt

# offline heuristic
python -m gameperf_agent.cli examples/sample_capframex.csv --offline

# with Claude (tool-using agent)
export ANTHROPIC_API_KEY=sk-...
python -m gameperf_agent.cli examples/sample_capframex.csv

# options
python -m gameperf_agent.cli capture.csv --root ./workspace --model claude-sonnet-4-6
python -m gameperf_agent.cli capture.csv --json          # machine-readable
python -m gameperf_agent.cli capture.csv --no-memory     # stateless run
```

Run the same game twice and the report grows a **Trend** line ("avg FPS regressed
11% vs the previous run") — that comes from persistent memory, not the file.

## What it computes

From the `MsBetweenPresents` frametime series: average / median FPS, percentile
lows (`P1`, `P0.1`) and the reviewer-style averaged 1% low, frametime spread and
**frame-pacing CoV**, **stutter-time %** (share of time in >2x-median spike
frames), and — when sensor columns exist — a **CPU- vs GPU-bound** verdict. The
LLM reasons *about* these numbers; it never invents them.

## Architecture

```
parser.py    tolerant CapFrameX CSV/JSON ingestion -> normalised frametimes + sensors
metrics.py   deterministic perf metrics (lows, pacing, stutter, bound heuristic)
memory.py    per-(system,game) run history  (markdown + JSONL workspace files)
lessons.py   accumulating reusable lessons  (self-improvement / skill evolution)
tools.py     Claude tool-use: get_run_history / compare_to_previous / get_lessons /
             get_metric_detail  (+ dispatcher)
prompts.py   system prompt + context assembly + lesson extraction
agent.py     orchestrator: tool-use loop, offline fallback, persist + distil lesson
cli.py       command-line entrypoint
```

The memory and lesson layers follow the **workspace-as-files** pattern that
OpenClaw and Hermes Agent use: durable state lives in plain markdown/JSONL under a
workspace dir (`~/.gameperf_agent/` by default), human-readable alongside
machine-readable.

## How each piece maps to agent design

- **Context organisation** — metrics are pre-computed and handed over as compact
  JSON; bulky detail (histograms, worst frames) is fetched only on demand via tools.
- **Tool orchestration** — Claude decides when to look up history, the regression
  delta, lessons, or deeper metrics, instead of being force-fed everything.
- **Memory** — every run is keyed by `(system, game)`, enabling regression tracking.
- **Self-improvement / skill evolution** — each analysis distils one transferable
  lesson; relevant lessons are re-injected into future runs, so accuracy compounds.

## Roadmap: live CapFrameX via MCP

CapFrameX ships an in-process **MCP server** (default `http://localhost:1337/mcp`)
that exposes live captures to MCP clients such as Claude Code / Claude Desktop. The
metrics + memory + lesson core here is transport-agnostic, so a natural v2 is to
back the same agent with that MCP server for live, no-export analysis.

## Notes / limitations

- The CSV parser sniffs delimiter and column names because CapFrameX layouts vary
  by version/locale; it recognises `MsBetweenPresents` / `MsBetweenDisplayChange`
  / generic `frametime` columns, falls back to an `FPS` column, and tolerates a
  bare single-column frametime list.
- The CPU/GPU-bound verdict needs sensor columns in the capture; without them it
  reports "unknown" rather than guessing.
- The bound and stutter thresholds are simple, transparent heuristics — tune them
  in `metrics.py` for your titles.
