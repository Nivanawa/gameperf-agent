"""Tools exposed to the model during analysis (Anthropic tool-use).

Rather than dumping everything into one prompt, the agent gives Claude a small
toolset and lets it pull what it needs: prior runs for this game, the regression
delta, accumulated lessons, and a deeper look at any single metric. This is the
"tool orchestration / context organisation" the agent demonstrates.
"""

from __future__ import annotations

import numpy as np

TOOL_SPECS = [
    {
        "name": "get_run_history",
        "description": "Return previous captures for the SAME game and system, "
                       "oldest to newest, so you can spot regressions or trends.",
        "input_schema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer",
                          "description": "Max past runs to return (default 5)."}
            },
        },
    },
    {
        "name": "compare_to_previous",
        "description": "Return the change in average FPS versus the most recent "
                       "previous capture of this game on this system.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_lessons",
        "description": "Return the agent's accumulated reusable lessons from past "
                       "diagnoses. Use these before proposing root causes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "tags": {"type": "array", "items": {"type": "string"},
                         "description": "Optional tags to prioritise, e.g. "
                                        "['gpu-bound','stutter']."}
            },
        },
    },
    {
        "name": "get_metric_detail",
        "description": "Get a deeper view of one aspect of the capture. "
                       "metric must be one of: 'frametime_histogram', "
                       "'worst_frames', 'sensors'.",
        "input_schema": {
            "type": "object",
            "properties": {"metric": {"type": "string"}},
            "required": ["metric"],
        },
    },
]


class ToolContext:
    """Everything the tools need to answer, assembled per analysis run."""

    def __init__(self, capture, metrics, history, delta, lessons):
        self.capture = capture
        self.metrics = metrics
        self.history = history
        self.delta = delta
        self.lessons = lessons


def _frametime_histogram(ft: np.ndarray, bins: int = 8) -> dict:
    counts, edges = np.histogram(ft, bins=bins)
    return {
        "bins_ms": [round(float(e), 2) for e in edges],
        "counts": [int(c) for c in counts],
    }


def _worst_frames(ft: np.ndarray, k: int = 10) -> dict:
    idx = np.argsort(ft)[-k:][::-1]
    return {
        "worst_frametimes_ms": [round(float(ft[i]), 2) for i in idx],
        "frame_indices": [int(i) for i in idx],
        "median_frametime_ms": round(float(np.median(ft)), 2),
    }


def dispatch(name: str, tool_input: dict, ctx: ToolContext):
    if name == "get_run_history":
        limit = int(tool_input.get("limit", 5))
        return ctx.history[-limit:] if ctx.history else "No previous runs recorded."
    if name == "compare_to_previous":
        return ctx.delta or "No previous run to compare against."
    if name == "get_lessons":
        tags = tool_input.get("tags")
        relevant = ctx.lessons.relevant(tags=tags)
        return [l["text"] for l in relevant] if relevant else "No lessons recorded yet."
    if name == "get_metric_detail":
        metric = tool_input.get("metric", "")
        ft = np.asarray(ctx.capture.frametimes_ms, float)
        if metric == "frametime_histogram":
            return _frametime_histogram(ft)
        if metric == "worst_frames":
            return _worst_frames(ft)
        if metric == "sensors":
            return ctx.metrics.get("sensors", {}) or "No sensor data in capture."
        return f"Unknown metric '{metric}'."
    return f"Unknown tool '{name}'."
