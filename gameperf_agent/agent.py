"""The agent: parse -> metrics -> (Claude tool-use loop | offline heuristic)
-> report -> persist run + distil a lesson.

Runs fully offline (deterministic heuristic report) when no ANTHROPIC_API_KEY is
set, and upgrades to LLM-authored analysis with tool calling when a key exists.
"""

from __future__ import annotations

import os

from .parser import load_capture
from .metrics import compute_metrics
from .memory import RunMemory
from .lessons import LessonStore
from . import tools as tool_mod
from . import prompts

DEFAULT_MODEL = "claude-sonnet-4-6"
MAX_TOOL_TURNS = 6


def _derive_tags(metrics: dict, capture) -> list[str]:
    tags = []
    bound = metrics.get("bound_analysis", {}).get("verdict", "")
    if "GPU" in bound:
        tags.append("gpu-bound")
    if "CPU" in bound:
        tags.append("cpu-bound")
    if (metrics.get("stutter_time_pct") or 0) >= 5:
        tags.append("stutter")
    if (metrics.get("frame_pacing_cov") or 0) >= 0.3:
        tags.append("pacing")
    tags.append(capture.game.lower())
    return tags


class GamePerfAgent:
    def __init__(self, root=None, model=DEFAULT_MODEL, use_llm=None):
        self.memory = RunMemory(root)
        self.lessons = LessonStore(root)
        self.model = model
        if use_llm is None:
            use_llm = bool(os.environ.get("ANTHROPIC_API_KEY"))
        self.use_llm = use_llm

    def analyze(self, path, game_override=None, persist=True) -> dict:
        capture = load_capture(path)
        if game_override:
            capture.metadata["GameName"] = game_override

        metrics = compute_metrics(capture)
        system, game = capture.system_descriptor, capture.game
        history = self.memory.history(system, game)
        prev = self.memory.previous(system, game)
        delta = self.memory.delta(prev, metrics)

        if self.use_llm:
            report = self._llm_report(capture, metrics, history, delta)
        else:
            report = _offline_report(capture, metrics, delta)

        lesson = prompts.extract_lesson(report)
        clean_report = "\n".join(
            ln for ln in report.splitlines() if not ln.strip().upper().startswith("LESSON:")
        ).strip()

        if persist:
            if lesson:
                self.lessons.add(lesson, tags=_derive_tags(metrics, capture))
            summary = clean_report.splitlines()[0][:200] if clean_report else ""
            self.memory.append_run(system, game, metrics, summary=summary, lesson=lesson)

        return {
            "game": game,
            "system": system,
            "metrics": metrics,
            "report": clean_report,
            "lesson": lesson,
            "delta": delta,
            "used_llm": self.use_llm,
        }

    # -- LLM path -----------------------------------------------------------
    def _llm_report(self, capture, metrics, history, delta) -> str:
        from anthropic import Anthropic

        client = Anthropic()
        ctx = tool_mod.ToolContext(capture, metrics, history, delta, self.lessons)
        messages = [
            {"role": "user",
             "content": prompts.build_user_message(metrics, capture, delta)}
        ]

        for _ in range(MAX_TOOL_TURNS):
            resp = client.messages.create(
                model=self.model,
                max_tokens=1500,
                system=prompts.SYSTEM_PROMPT,
                tools=tool_mod.TOOL_SPECS,
                messages=messages,
            )
            messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason != "tool_use":
                return "".join(b.text for b in resp.content if b.type == "text")

            results = []
            for block in resp.content:
                if block.type == "tool_use":
                    out = tool_mod.dispatch(block.name, block.input or {}, ctx)
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": _stringify(out),
                    })
            messages.append({"role": "user", "content": results})

        # Fell through the tool-use budget: ask once for a final answer.
        resp = client.messages.create(
            model=self.model, max_tokens=1500, system=prompts.SYSTEM_PROMPT,
            messages=messages + [{"role": "user",
                                  "content": "Give your final report now."}],
        )
        return "".join(b.text for b in resp.content if b.type == "text")


def _stringify(out) -> str:
    import json
    if isinstance(out, str):
        return out
    return json.dumps(out, ensure_ascii=False)


# -- Offline heuristic path -------------------------------------------------
def _offline_report(capture, metrics, delta) -> str:
    m = metrics
    bound = m.get("bound_analysis", {})
    lines = [f"**Verdict** — {m['smoothness_verdict']}. "
             f"Average {m['avg_fps']} fps, 1% low {m['p1_low_fps']} fps "
             f"({bound.get('verdict', 'bound unknown')}).", "", "**Diagnosis**"]

    gap = None
    if m["avg_fps"] and m["p1_low_fps"]:
        gap = 100.0 * (m["avg_fps"] - m["p1_low_fps"]) / m["avg_fps"]
    if gap is not None and gap > 35:
        lines.append(f"- Large avg-to-1%-low gap (~{gap:.0f}%): the slow tail, "
                     f"not raw throughput, is hurting feel — classic hitching.")
    if (m.get("stutter_time_pct") or 0) >= 5:
        lines.append(f"- {m['stutter_time_pct']}% of capture time is in spike "
                     f"frames (>2x median): real stutter, not just low FPS.")
    if (m.get("frame_pacing_cov") or 0) >= 0.3:
        lines.append(f"- Frame pacing is inconsistent (CoV {m['frame_pacing_cov']}); "
                     f"delivery is uneven even where FPS looks adequate.")
    if bound.get("verdict", "").startswith("GPU"):
        lines.append(f"- {bound['reason']}: lowering GPU-side settings should "
                     f"raise FPS roughly linearly.")
    elif "CPU" in bound.get("verdict", ""):
        lines.append(f"- {bound['reason']}: GPU settings won't help much; the "
                     f"bottleneck is CPU/draw-call/sim side.")
    if len(lines) == 3:
        lines.append("- No dominant pathology; frametimes are reasonably consistent.")

    lines += ["", "**Recommendations**"]
    if "CPU" in bound.get("verdict", ""):
        lines += ["- [high] Reduce CPU load: draw distance, crowd/NPC density, "
                  "shadow cascades, physics; check background processes.",
                  "- [med] Cap FPS just below the CPU ceiling to stabilise pacing."]
    elif bound.get("verdict", "").startswith("GPU"):
        lines += ["- [high] Lower the heaviest GPU settings (resolution scale, "
                  "shadows, post-processing, RT) and re-measure.",
                  "- [med] Enable upscaling (DLSS/FSR/XeSS) to recover GPU headroom."]
    else:
        lines += ["- [high] Identify the limiter: watch GPU vs CPU utilisation "
                  "during a spike; capture sensor data if absent here.",
                  "- [med] Verify no FPS/v-sync cap is masking the real ceiling."]
    if (m.get("stutter_time_pct") or 0) >= 5:
        lines.append("- [high] Hunt the spikes: traversal/shader-comp stutter, "
                     "asset streaming, or background I/O. Inspect worst frames.")
    lines.append("- [low] Re-run after each change so the agent can track the delta.")

    if delta and delta.get("avg_fps_change_pct") is not None:
        d = delta["avg_fps_change_pct"]
        word = "regressed" if d < 0 else "improved"
        lines += ["", f"**Trend** — avg FPS {word} {abs(d)}% vs the previous run "
                  f"on {delta['previous_ts']} ({delta['previous_avg_fps']} -> "
                  f"{delta['current_avg_fps']} fps)."]

    # Heuristic lesson for the self-improvement store.
    if "CPU" in bound.get("verdict", ""):
        lesson = ("When GPU utilisation stays well below 95% while FPS is capped, "
                  "treat the bottleneck as CPU/engine-side before touching GPU settings.")
    elif (m.get("stutter_time_pct") or 0) >= 5 and (m.get("avg_fps") or 0) >= 60:
        lesson = ("High stutter-time % with a healthy average FPS points to frame-"
                  "delivery problems (streaming/shader comp), not insufficient horsepower.")
    else:
        lesson = "none"
    lines += ["", f"LESSON: {lesson}"]
    return "\n".join(lines)
