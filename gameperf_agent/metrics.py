"""Deterministic performance metrics derived from a frametime series.

These are the numbers a performance engineer actually reads: average and
median FPS, the percentile / averaged lows that expose hitching, frame-pacing
consistency, stutter share, and a CPU-vs-GPU bound heuristic when sensor data
is present. The LLM layer reasons *about* these numbers; it never invents them.
"""

from __future__ import annotations

import numpy as np

from .parser import Capture


def _round(x, n=2):
    try:
        return round(float(x), n)
    except (TypeError, ValueError):
        return None


def compute_metrics(cap: Capture) -> dict:
    ft = np.asarray(cap.frametimes_ms, dtype=float)
    ft = ft[np.isfinite(ft) & (ft > 0)]
    n = ft.size
    fps = 1000.0 / ft

    duration_s = ft.sum() / 1000.0
    median_ft = float(np.median(ft))

    # Percentile lows (CapFrameX "P1"/"P0.2" style): the FPS at the slow tail.
    p1_low = 1000.0 / np.percentile(ft, 99)
    p01_low = 1000.0 / np.percentile(ft, 99.9)

    # Averaged lows (reviewer "1% low" style): mean FPS of the worst-1% frames.
    thr99 = np.percentile(ft, 99)
    worst1 = ft[ft >= thr99]
    low1_avg = 1000.0 / worst1.mean() if worst1.size else None

    # Stutter: frames markedly slower than the local norm.
    spike_thr = 2.0 * median_ft
    spikes = ft[ft > spike_thr]
    spike_count = int(spikes.size)
    stutter_time_pct = 100.0 * spikes.sum() / ft.sum() if n else 0.0

    cov = float(np.std(ft) / np.mean(ft)) if np.mean(ft) else 0.0  # frame-pacing

    metrics = {
        "frames": n,
        "duration_s": _round(duration_s),
        "avg_fps": _round(1000.0 / ft.mean()),
        "median_fps": _round(float(np.median(fps))),
        "min_fps": _round(fps.min()),
        "max_fps": _round(fps.max()),
        "p1_low_fps": _round(p1_low),
        "p0_1_low_fps": _round(p01_low),
        "low_1pct_avg_fps": _round(low1_avg),
        "mean_frametime_ms": _round(ft.mean()),
        "median_frametime_ms": _round(median_ft),
        "p99_frametime_ms": _round(np.percentile(ft, 99)),
        "max_frametime_ms": _round(ft.max()),
        "frametime_std_ms": _round(np.std(ft)),
        "frame_pacing_cov": _round(cov, 3),
        "stutter_spike_count": spike_count,
        "stutter_spike_pct": _round(100.0 * spike_count / n if n else 0.0),
        "stutter_time_pct": _round(stutter_time_pct),
    }

    metrics["sensors"] = _summarise_sensors(cap)
    metrics["bound_analysis"] = _bound_heuristic(metrics["sensors"])
    metrics["smoothness_verdict"] = _smoothness_verdict(cov, stutter_time_pct)
    return metrics


def _summarise_sensors(cap: Capture) -> dict:
    out = {}
    for name, arr in cap.sensors.items():
        arr = np.asarray(arr, float)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            out[name] = {"mean": _round(arr.mean()), "max": _round(arr.max())}
    return out


def _match_sensor(sensors: dict, *needles) -> float | None:
    for name, stats in sensors.items():
        low = name.lower()
        if all(nd in low for nd in needles):
            return stats.get("mean")
    return None


def _bound_heuristic(sensors: dict) -> dict:
    if not sensors:
        return {"verdict": "unknown", "reason": "no sensor data in capture"}

    gpu = (_match_sensor(sensors, "gpu", "usage") or _match_sensor(sensors, "gpu", "load")
           or _match_sensor(sensors, "gpu", "%"))
    cpu = (_match_sensor(sensors, "cpu", "total") or _match_sensor(sensors, "cpu", "usage")
           or _match_sensor(sensors, "cpu", "load") or _match_sensor(sensors, "cpu", "%"))

    if gpu is None and cpu is None:
        return {"verdict": "unknown", "reason": "no GPU/CPU utilisation sensors found",
                "gpu_usage_mean": gpu, "cpu_usage_mean": cpu}

    if gpu is not None and gpu >= 95:
        verdict, reason = "GPU-bound", f"GPU averaged {gpu}% utilisation"
    elif gpu is not None and gpu < 90 and (cpu is not None and cpu >= 70):
        verdict, reason = "CPU-bound (likely)", f"GPU only {gpu}% while CPU {cpu}%"
    elif gpu is not None and gpu < 85:
        verdict = "not GPU-bound"
        reason = f"GPU only {gpu}% — investigate CPU, engine limits, or v-sync/fps cap"
    else:
        verdict, reason = "mixed/inconclusive", f"GPU {gpu}%, CPU {cpu}%"

    return {"verdict": verdict, "reason": reason,
            "gpu_usage_mean": gpu, "cpu_usage_mean": cpu}


def _smoothness_verdict(cov: float, stutter_time_pct: float) -> str:
    if cov < 0.15 and stutter_time_pct < 1:
        return "smooth — consistent frame pacing"
    if cov < 0.30 and stutter_time_pct < 5:
        return "mostly smooth — occasional hitches"
    if stutter_time_pct >= 10 or cov >= 0.5:
        return "poor — frequent/severe stutter, pacing is the main problem"
    return "uneven — noticeable stutter worth investigating"
