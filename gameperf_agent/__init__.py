"""gameperf_agent — a game-performance analysis agent over CapFrameX captures.

Pipeline: parse capture -> deterministic metrics -> Claude (tool-use) or offline
heuristic -> report, with persistent per-game/per-system memory and an
accumulating lesson store for self-improvement.
"""

from .agent import GamePerfAgent
from .parser import load_capture, Capture
from .metrics import compute_metrics

__all__ = ["GamePerfAgent", "load_capture", "Capture", "compute_metrics"]
__version__ = "0.1.0"
