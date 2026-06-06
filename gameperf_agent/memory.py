"""Persistent memory across runs.

Modelled on the workspace-as-memory pattern that OpenClaw and Hermes Agent use:
durable state lives in plain files under a workspace dir, human-readable
markdown alongside machine-readable JSONL. Each (system, game) pair gets its own
history so the agent can say "you regressed 11% versus last Tuesday" instead of
treating every capture as the first one it has ever seen.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

DEFAULT_ROOT = Path.home() / ".gameperf_agent"


def _slug(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower())
    return re.sub(r"-+", "-", text).strip("-") or "unknown"


class RunMemory:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else DEFAULT_ROOT
        self.mem_dir = self.root / "memory"
        self.mem_dir.mkdir(parents=True, exist_ok=True)

    def _paths(self, system: str, game: str) -> tuple[Path, Path]:
        d = self.mem_dir / _slug(system)
        d.mkdir(parents=True, exist_ok=True)
        stem = _slug(game)
        return d / f"{stem}.jsonl", d / f"{stem}.md"

    def history(self, system: str, game: str, limit: int = 10) -> list[dict]:
        jsonl, _ = self._paths(system, game)
        if not jsonl.exists():
            return []
        records = []
        for line in jsonl.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records[-limit:]

    def previous(self, system: str, game: str) -> dict | None:
        h = self.history(system, game, limit=1)
        return h[-1] if h else None

    def append_run(self, system: str, game: str, metrics: dict,
                   summary: str = "", lesson: str = "") -> dict:
        jsonl, md = self._paths(system, game)
        record = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "game": game,
            "system": system,
            "avg_fps": metrics.get("avg_fps"),
            "p1_low_fps": metrics.get("p1_low_fps"),
            "low_1pct_avg_fps": metrics.get("low_1pct_avg_fps"),
            "stutter_time_pct": metrics.get("stutter_time_pct"),
            "frame_pacing_cov": metrics.get("frame_pacing_cov"),
            "bound": metrics.get("bound_analysis", {}).get("verdict"),
            "summary": summary,
            "lesson": lesson,
        }
        with jsonl.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        with md.open("a") as f:
            f.write(
                f"\n## {record['ts']} — {game}\n"
                f"- avg **{record['avg_fps']}** fps | "
                f"1% low {record['p1_low_fps']} | "
                f"stutter-time {record['stutter_time_pct']}% | "
                f"{record['bound']}\n"
            )
            if summary:
                f.write(f"- {summary.strip()}\n")
            if lesson:
                f.write(f"- lesson: {lesson.strip()}\n")
        return record

    @staticmethod
    def delta(prev: dict | None, metrics: dict) -> dict | None:
        """Percentage change in avg FPS versus the previous run, if any."""
        if not prev or not prev.get("avg_fps") or not metrics.get("avg_fps"):
            return None
        old, new = prev["avg_fps"], metrics["avg_fps"]
        pct = 100.0 * (new - old) / old if old else None
        return {
            "previous_avg_fps": old,
            "current_avg_fps": new,
            "avg_fps_change_pct": round(pct, 1) if pct is not None else None,
            "previous_ts": prev.get("ts"),
        }
