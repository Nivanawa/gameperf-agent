"""Command-line interface.

    python -m gameperf_agent.cli CAPTURE.csv [options]
"""

from __future__ import annotations

import argparse
import json
import sys

from .agent import GamePerfAgent, DEFAULT_MODEL


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="gameperf-agent",
        description="Analyse a CapFrameX capture (.csv/.json) and produce a "
                    "prioritised performance diagnosis.",
    )
    p.add_argument("capture", help="Path to a CapFrameX .csv or .json export")
    p.add_argument("--root", default=None,
                   help="Memory/lesson workspace dir (default: ~/.gameperf_agent)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Anthropic model id")
    p.add_argument("--game", default=None, help="Override game name for memory keying")
    p.add_argument("--offline", action="store_true",
                   help="Force the deterministic heuristic (no API call)")
    p.add_argument("--no-memory", action="store_true",
                   help="Do not read/write memory or lessons for this run")
    p.add_argument("--json", action="store_true",
                   help="Emit machine-readable JSON instead of formatted text")
    args = p.parse_args(argv)

    use_llm = False if args.offline else None
    agent = GamePerfAgent(root=args.root, model=args.model, use_llm=use_llm)

    try:
        result = agent.analyze(args.capture, game_override=args.game,
                               persist=not args.no_memory)
    except Exception as e:  # noqa: BLE001 - surface a clean message to the user
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    m = result["metrics"]
    mode = "Claude" if result["used_llm"] else "offline heuristic"
    print(f"\n=== {result['game']} — {result['system']} ===")
    print(f"(analysis mode: {mode})\n")
    print(f"avg {m['avg_fps']} fps | median {m['median_fps']} | "
          f"1% low {m['p1_low_fps']} | 0.1% low {m['p0_1_low_fps']}")
    print(f"frames {m['frames']} | {m['duration_s']}s | "
          f"pacing CoV {m['frame_pacing_cov']} | stutter-time {m['stutter_time_pct']}%")
    print(f"bound: {m['bound_analysis']['verdict']} ({m['bound_analysis']['reason']})\n")
    print(result["report"])
    if result["lesson"]:
        print(f"\n[lesson stored] {result['lesson']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
