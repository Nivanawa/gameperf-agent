---
name: game-performance-analysis
description: >
  Analyse a CapFrameX capture (.csv/.json) of a game and produce a prioritised
  performance diagnosis: average/low FPS, frame-pacing and stutter, CPU- vs
  GPU-bound verdict, and concrete fixes. Use when the user shares a CapFrameX
  export, asks why a game stutters or runs slowly, or wants to compare runs
  before/after a settings or hardware change. Keeps per-game/per-system memory
  and reuses accumulated lessons across runs.
version: 0.1.0
license: MIT
---

# Game Performance Analysis

## When to use
Trigger when a user provides a CapFrameX capture file or asks to diagnose a
game's frametime/FPS/stutter behaviour, or to compare two capture runs.

## How to run
```bash
python -m gameperf_agent.cli <CAPTURE.csv|.json> [--offline] [--root WORKSPACE]
```
- Without `ANTHROPIC_API_KEY` (or with `--offline`): deterministic heuristic report.
- With a key: Claude authors the analysis and calls the tools below as needed.

## Inputs
A CapFrameX `.csv` (optional metadata header + data table) or `.json`
(`Info` + `Runs[].CaptureData.MsBetweenPresents`). Sensor columns (GPU/CPU
usage) are used for the bound verdict when present.

## Tools the agent exposes
- `get_run_history` — prior runs for the same game+system.
- `compare_to_previous` — avg-FPS delta vs the last run.
- `get_lessons` — accumulated reusable diagnoses (optionally tag-filtered).
- `get_metric_detail` — `frametime_histogram` | `worst_frames` | `sensors`.

## Memory & self-improvement
Durable state lives as markdown + JSONL under the workspace dir
(`~/.gameperf_agent/` by default): `memory/<system>/<game>.{md,jsonl}` for run
history and `lessons.{md,jsonl}` for transferable lessons distilled after each
analysis. This makes diagnoses regression-aware and compounding over time.

## Output
A short report: Verdict / Diagnosis / Recommendations (impact-tagged) / Trend,
plus one stored lesson. Use `--json` for a machine-readable result.
