"""Self-improvement layer: the agent's accumulated, reusable lessons.

This is the "skill evolution / experience reuse" mechanism. After each analysis
the agent distils one transferable lesson (e.g. "GPU usage dropping to 0 during
a spike usually means shader-compilation stutter") and stores it. On future
runs the most relevant lessons are loaded back into the model's context, so the
agent's diagnoses compound instead of resetting every session.

Lessons are stored as plain files (markdown for humans, JSONL for the agent),
the same durable-file pattern OpenClaw/Hermes use for skills.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .memory import DEFAULT_ROOT


class LessonStore:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root else DEFAULT_ROOT
        self.root.mkdir(parents=True, exist_ok=True)
        self.jsonl = self.root / "lessons.jsonl"
        self.md = self.root / "lessons.md"

    def all(self) -> list[dict]:
        if not self.jsonl.exists():
            return []
        out = []
        for line in self.jsonl.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return out

    def relevant(self, tags: list[str] | None = None, limit: int = 8) -> list[dict]:
        lessons = self.all()
        if tags:
            tagset = {t.lower() for t in tags}
            scored = sorted(
                lessons,
                key=lambda l: len(tagset & {t.lower() for t in l.get("tags", [])}),
                reverse=True,
            )
            return scored[:limit]
        return lessons[-limit:]

    def add(self, text: str, tags: list[str] | None = None) -> dict | None:
        text = (text or "").strip()
        if not text:
            return None
        # De-duplicate near-identical lessons.
        for existing in self.all():
            if existing.get("text", "").strip().lower() == text.lower():
                return None
        record = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "text": text,
            "tags": tags or [],
        }
        with self.jsonl.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        with self.md.open("a") as f:
            tagstr = f" _({', '.join(record['tags'])})_" if record["tags"] else ""
            f.write(f"- {record['text']}{tagstr}\n")
        return record
