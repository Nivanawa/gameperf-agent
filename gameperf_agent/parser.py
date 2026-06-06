"""Ingestion of CapFrameX captures.

CapFrameX records frame-to-frame times via PresentMon. The primary frametime
metric is ``MsBetweenPresents`` (milliseconds between the game's present calls).
This module reads either:

  * CapFrameX CSV exports (an optional metadata preamble followed by a data
    table), and
  * CapFrameX JSON exports (``Info`` block + ``Runs[].CaptureData``).

The parser is deliberately tolerant: column names and delimiters vary across
CapFrameX versions and locales, so we sniff rather than hard-code.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Column names that, across CapFrameX/PresentMon versions, hold the frametime
# series we want to analyse. Order = preference.
_FRAMETIME_CANDIDATES = [
    "msbetweenpresents",
    "msbetweendisplaychange",
    "frametime",
    "frametime_ms",
    "frametimes",
]
_FPS_CANDIDATES = ["fps", "framerate", "framespersecond"]

# Substrings that mark a column as a hardware sensor reading. "%" catches
# CapFrameX columns like "CPU Total (%)" that have no other hint word.
_SENSOR_HINTS = ("usage", "load", "temp", "clock", "power", "watt", "vram",
                 "mem", "%")


@dataclass
class Capture:
    """A parsed capture, normalised to milliseconds-between-frames."""

    frametimes_ms: np.ndarray
    metadata: dict = field(default_factory=dict)
    sensors: dict = field(default_factory=dict)  # name -> np.ndarray
    source_path: str = ""

    @property
    def game(self) -> str:
        for key in ("GameName", "Game", "ProcessName", "Application"):
            if self.metadata.get(key):
                return str(self.metadata[key])
        return "unknown-game"

    @property
    def system_descriptor(self) -> str:
        """Stable-ish hardware string used to bucket memory per machine."""
        parts = [
            self.metadata.get(k, "")
            for k in ("GPU", "Processor", "CPU", "Motherboard", "RAM")
        ]
        desc = " | ".join(p for p in parts if p)
        return desc or "default-system"


def _detect_delimiter(sample: str) -> str:
    commas = sample.count(",")
    semis = sample.count(";")
    tabs = sample.count("\t")
    return max({",": commas, ";": semis, "\t": tabs}.items(), key=lambda kv: kv[1])[0]


def _find_header_row(lines: list[str], delim: str) -> int | None:
    """Return index of the data-table header row, or None."""
    for i, line in enumerate(lines):
        fields = [f.strip().strip('"').lower() for f in line.split(delim)]
        if len(fields) < 2:
            continue
        if any(any(c in f for c in _FRAMETIME_CANDIDATES) for f in fields):
            return i
        if any(f in _FPS_CANDIDATES for f in fields):
            return i
    return None


def _pick_column(columns: list[str], candidates: list[str]) -> str | None:
    norm = {c: re.sub(r"[^a-z0-9]", "", c.lower()) for c in columns}
    for cand in candidates:
        for orig, n in norm.items():
            if cand.replace("_", "") in n:
                return orig
    return None


def _parse_metadata(lines: list[str], delim: str) -> dict:
    meta: dict = {}
    for line in lines:
        cells = [c.strip().strip('"') for c in line.split(delim)]
        cells = [c for c in cells if c != ""]
        if len(cells) == 2:
            meta[cells[0]] = cells[1]
    return meta


def _extract_sensors(df: pd.DataFrame, exclude: set[str]) -> dict:
    sensors: dict = {}
    for col in df.columns:
        if col in exclude:
            continue
        if any(h in col.lower() for h in _SENSOR_HINTS):
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(series) > 0:
                sensors[col] = series.to_numpy(dtype=float)
    return sensors


def _load_csv(path: Path) -> Capture:
    raw = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    raw = [ln for ln in raw if ln.strip() != ""]
    if not raw:
        raise ValueError(f"{path} is empty")

    delim = _detect_delimiter("\n".join(raw[:50]))
    header_idx = _find_header_row(raw, delim)

    if header_idx is None:
        # Fallback: maybe a bare single-column frametime list, or plain table.
        df = pd.read_csv(io.StringIO("\n".join(raw)), sep=delim, engine="python",
                         on_bad_lines="skip")
        meta = {}
    else:
        meta = _parse_metadata(raw[:header_idx], delim)
        df = pd.read_csv(io.StringIO("\n".join(raw[header_idx:])), sep=delim,
                         engine="python", on_bad_lines="skip")

    df.columns = [str(c).strip() for c in df.columns]

    ft_col = _pick_column(list(df.columns), _FRAMETIME_CANDIDATES)
    if ft_col is not None:
        frametimes = pd.to_numeric(df[ft_col], errors="coerce").dropna().to_numpy(float)
    else:
        fps_col = _pick_column(list(df.columns), _FPS_CANDIDATES)
        if fps_col is not None:
            fps = pd.to_numeric(df[fps_col], errors="coerce").dropna().to_numpy(float)
            fps = fps[fps > 0]
            frametimes = 1000.0 / fps
            ft_col = fps_col
        elif df.shape[1] == 1:
            frametimes = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().to_numpy(float)
            ft_col = df.columns[0]
        else:
            raise ValueError(
                f"Could not locate a frametime/FPS column in {path}. "
                f"Columns seen: {list(df.columns)[:12]}"
            )

    sensors = _extract_sensors(df, exclude={ft_col})
    return Capture(frametimes_ms=frametimes, metadata=meta, sensors=sensors,
                   source_path=str(path))


def _load_json(path: Path) -> Capture:
    data = json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))
    info = data.get("Info", {}) if isinstance(data, dict) else {}
    runs = data.get("Runs", []) if isinstance(data, dict) else []
    if not runs:
        raise ValueError(f"No 'Runs' found in {path}")
    cd = runs[0].get("CaptureData", {})
    ft_key = next((k for k in ("MsBetweenPresents", "MsBetweenDisplayChange")
                   if k in cd), None)
    if ft_key is None:
        raise ValueError(f"No MsBetweenPresents array in {path}")
    frametimes = np.asarray(cd[ft_key], dtype=float)

    sensors = {}
    for k, v in cd.items():
        if k == ft_key or not isinstance(v, list):
            continue
        if any(h in k.lower() for h in _SENSOR_HINTS):
            arr = pd.to_numeric(pd.Series(v), errors="coerce").dropna().to_numpy(float)
            if len(arr) > 0:
                sensors[k] = arr

    meta = {}
    if isinstance(info, dict):
        for key in ("GameName", "ProcessName", "Comment", "Motherboard", "OS",
                    "Processor", "GPU", "GpuName", "RAM", "Resolution"):
            if info.get(key):
                meta[key] = info[key]
    return Capture(frametimes_ms=frametimes, metadata=meta, sensors=sensors,
                   source_path=str(path))


def load_capture(path: str | Path) -> Capture:
    """Load a CapFrameX capture from .csv or .json into a normalised Capture."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    cap = _load_json(path) if path.suffix.lower() == ".json" else _load_csv(path)

    ft = cap.frametimes_ms
    ft = ft[np.isfinite(ft) & (ft > 0)]
    if ft.size < 10:
        raise ValueError(
            f"Only {ft.size} valid frames parsed from {path}; need >=10. "
            "Check the export format."
        )
    cap.frametimes_ms = ft
    return cap
