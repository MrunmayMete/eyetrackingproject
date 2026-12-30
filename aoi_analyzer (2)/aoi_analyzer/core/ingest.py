"""
Feature 1 - Ingest.

Loads a gaze CSV from any eye tracker, detects which columns carry which role,
infers the timestamp unit, and returns a canonical frame.

Design rules:
  - Detection PROPOSES, it never silently decides. Every guess is reported with
    a confidence and can be overridden by the caller (the UI turns this into a
    "confirm the columns" screen).
  - Ambiguity fails loudly rather than picking a winner.
  - The timestamp unit is inferred from the data itself, not from the header
    text, because headers lie. Tobii writes "Recording timestamp" for a column
    that is microseconds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- roles ----

# Canonical role -> list of (regex, score). Higher score = stronger evidence.
# Patterns are matched case-insensitively against the raw column name.
ROLE_PATTERNS: dict[str, list[tuple[str, int]]] = {
    "t": [
        (r"^recording\s*timestamp$", 100),
        (r"^computer\s*timestamp$", 60),
        (r"^eyetracker\s*timestamp$", 90),
        (r"\btimestamp\b", 50),
        (r"^time$", 40),
        (r"\btime\s*\(?(ms|us|s)\)?", 45),
    ],
    "gaze_x": [
        (r"^gaze\s*point\s*x$", 100),
        (r"^gaze\s*point\s*x\s*\(dacspx\)$", 95),
        (r"^gaze\s*x$", 80),
        (r"^(fpogx|bpogx)$", 70),
        (r"^x$", 20),
    ],
    "gaze_y": [
        (r"^gaze\s*point\s*y$", 100),
        (r"^gaze\s*point\s*y\s*\(dacspx\)$", 95),
        (r"^gaze\s*y$", 80),
        (r"^(fpogy|bpogy)$", 70),
        (r"^y$", 20),
    ],
    "fix_x": [
        (r"^fixation\s*point\s*x$", 100),
        (r"^fixation\s*x$", 80),
    ],
    "fix_y": [
        (r"^fixation\s*point\s*y$", 100),
        (r"^fixation\s*y$", 80),
    ],
    "validity_left": [(r"^validity\s*left$", 100), (r"left.*valid", 60)],
    "validity_right": [(r"^validity\s*right$", 100), (r"right.*valid", 60)],
    "movement_type": [
        (r"^eye\s*movement\s*type$", 100),
        (r"\bmovement\s*type\b", 70),
        (r"^(fixation|gaze)\s*event\s*type$", 60),
    ],
    "movement_index": [
        (r"^eye\s*movement\s*type\s*index$", 100),
        (r"\bmovement.*index\b", 70),
        (r"^fixation\s*(id|index)$", 60),
    ],
    "event_duration": [
        (r"^gaze\s*event\s*duration$", 100),
        (r"\bevent\s*duration\b", 70),
        (r"^fixation\s*duration$", 60),
    ],
    "sensor": [(r"^sensor$", 100)],
    "stimulus": [(r"^presented\s*stimulus\s*name$", 100), (r"\bstimulus\b", 50)],
    "media": [(r"^presented\s*media\s*name$", 100)],
    "event": [(r"^event$", 100)],
    "event_value": [(r"^event\s*value$", 100)],
    "mouse_x": [(r"^mouse\s*position\s*x$", 100), (r"\bmouse.*\bx\b", 60)],
    "mouse_y": [(r"^mouse\s*position\s*y$", 100), (r"\bmouse.*\by\b", 60)],
    "participant": [(r"^participant\s*name$", 100), (r"\bparticipant\b", 60)],
    "recording": [
        (r"^recording\s*name$", 100),
        (r"\brecording\b(?!.*(?:timestamp|resolution))", 40),
    ],
}

REQUIRED_ROLES = ("t", "gaze_x", "gaze_y")

# Roles the pipeline can work without, but which unlock features when present.
OPTIONAL_ROLES = tuple(r for r in ROLE_PATTERNS if r not in REQUIRED_ROLES)


@dataclass
class ColumnCandidate:
    """One possible source column for a role."""
    column: str
    score: int
    reason: str


@dataclass
class ColumnMap:
    """
    Proposed mapping from canonical role -> source column name.

    `chosen` is what ingest will actually use. `candidates` keeps the runners-up
    so the UI can offer a dropdown instead of a free-text box.
    """
    chosen: dict[str, Optional[str]] = field(default_factory=dict)
    candidates: dict[str, list[ColumnCandidate]] = field(default_factory=dict)
    ambiguous: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)

    def override(self, role: str, column: Optional[str]) -> None:
        """Apply a user decision. `None` explicitly marks a role as absent."""
        if role not in ROLE_PATTERNS:
            raise KeyError(f"unknown role: {role}")
        self.chosen[role] = column
        if role in self.ambiguous:
            self.ambiguous.remove(role)
        if column is not None and role in self.missing_required:
            self.missing_required.remove(role)

    def is_usable(self) -> bool:
        return not self.missing_required and not self.ambiguous

    def to_dict(self) -> dict:
        return {
            "chosen": self.chosen,
            "ambiguous": self.ambiguous,
            "missing_required": self.missing_required,
            "candidates": {
                k: [asdict(c) for c in v] for k, v in self.candidates.items()
            },
        }


def detect_columns(columns: list[str]) -> ColumnMap:
    """
    Score every column against every role and propose a mapping.

    A role is flagged ambiguous when its top two candidates are within 10 points
    of each other -- that is the case where guessing would be irresponsible.
    """
    cmap = ColumnMap()

    for role, patterns in ROLE_PATTERNS.items():
        hits: list[ColumnCandidate] = []
        for col in columns:
            name = str(col).strip().lower()
            best_score, best_pat = 0, ""
            for pat, score in patterns:
                if re.search(pat, name):
                    if score > best_score:
                        best_score, best_pat = score, pat
            if best_score:
                hits.append(ColumnCandidate(col, best_score, f"matched /{best_pat}/"))

        hits.sort(key=lambda c: (-c.score, len(c.column)))
        cmap.candidates[role] = hits[:5]

        if not hits:
            cmap.chosen[role] = None
            if role in REQUIRED_ROLES:
                cmap.missing_required.append(role)
            continue

        cmap.chosen[role] = hits[0].column

        if len(hits) > 1 and (hits[0].score - hits[1].score) < 10:
            cmap.ambiguous.append(role)

    return cmap


# ------------------------------------------------------------ timestamps ----

# Plausible sampling rates for commercial eye trackers, Hz.
_PLAUSIBLE_HZ = (30, 50, 60, 60.24, 90, 120, 128, 150, 200, 250, 300, 500, 600, 1000, 1200)


@dataclass
class TimeUnit:
    """Result of timestamp unit inference."""
    unit: str                 # 'us' | 'ms' | 's'
    to_ms: float              # multiply raw values by this to get ms
    sample_hz: Optional[float]
    median_interval_ms: Optional[float]
    confidence: str           # 'high' | 'medium' | 'low'
    reason: str


def infer_time_unit(t_raw: pd.Series,
                    duration_hint_ms: Optional[float] = None) -> TimeUnit:
    """
    Work out whether a timestamp column is microseconds, milliseconds or seconds.

    Primary evidence is the median inter-sample interval: for any real tracker
    that lands between 0.8 ms and 34 ms once converted correctly. Secondary
    evidence is a known recording duration, when the file provides one.
    """
    t = pd.to_numeric(t_raw, errors="coerce").dropna()
    if len(t) < 3:
        return TimeUnit("ms", 1.0, None, None, "low", "too few samples to infer")

    t = t.sort_values()
    diffs = np.diff(t.values)
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return TimeUnit("ms", 1.0, None, None, "low", "timestamps do not advance")

    med = float(np.median(diffs))
    span = float(t.iloc[-1] - t.iloc[0])

    options = {"us": 0.001, "ms": 1.0, "s": 1000.0}

    # Score each unit by how close its implied rate is to a plausible tracker rate.
    scored: list[tuple[float, str, float, float]] = []
    for unit, factor in options.items():
        interval_ms = med * factor
        if not (0.5 <= interval_ms <= 40.0):
            continue
        hz = 1000.0 / interval_ms
        err = min(abs(hz - p) / p for p in _PLAUSIBLE_HZ)
        scored.append((err, unit, factor, interval_ms))

    if not scored:
        # Nothing plausible. Fall back on the duration hint if we have one.
        if duration_hint_ms:
            best = min(options.items(),
                       key=lambda kv: abs(span * kv[1] - duration_hint_ms))
            unit, factor = best
            return TimeUnit(unit, factor, None, med * factor, "low",
                            "interval implausible; matched recording duration")
        return TimeUnit("ms", 1.0, None, med, "low",
                        f"median interval {med:g} matches no known sampling rate")

    scored.sort()
    err, unit, factor, interval_ms = scored[0]
    hz = 1000.0 / interval_ms

    conf = "high" if err < 0.02 else "medium" if err < 0.10 else "low"
    reason = (f"median interval {interval_ms:.3f} ms as '{unit}' "
              f"implies {hz:.2f} Hz")

    # Cross-check against a stated duration when available.
    if duration_hint_ms:
        implied = span * factor
        rel = abs(implied - duration_hint_ms) / max(duration_hint_ms, 1.0)
        if rel < 0.05:
            conf = "high"
            reason += f"; span {implied/1000:.1f} s agrees with stated duration"
        elif rel > 0.5:
            conf = "low"
            reason += (f"; WARNING span {implied/1000:.1f} s disagrees with "
                       f"stated duration {duration_hint_ms/1000:.1f} s")

    return TimeUnit(unit, factor, round(hz, 2), interval_ms, conf, reason)


# --------------------------------------------------------------- loading ----

CANONICAL_NUMERIC = ("gaze_x", "gaze_y", "fix_x", "fix_y",
                     "mouse_x", "mouse_y", "event_duration", "movement_index")


@dataclass
class GazeData:
    """
    A loaded recording in canonical form.

    `df` always has: t_ms, plus whichever canonical roles were mapped.
    `raw` keeps the untouched source frame so nothing is ever lost.
    """
    df: pd.DataFrame
    raw: pd.DataFrame
    colmap: ColumnMap
    time_unit: TimeUnit
    screen: Optional[tuple[int, int]]
    report: dict

    @property
    def n_rows(self) -> int:
        return len(self.df)

    @property
    def duration_ms(self) -> float:
        return float(self.df["t_ms"].max() - self.df["t_ms"].min())


def _find_screen_size(raw: pd.DataFrame) -> Optional[tuple[int, int]]:
    """Look for tracker-reported screen dimensions in the usual header columns."""
    w = h = None
    for col in raw.columns:
        n = str(col).strip().lower()
        if re.search(r"(recording|screen).*resolution.*width", n):
            w = pd.to_numeric(raw[col], errors="coerce").dropna()
            w = int(w.iloc[0]) if len(w) else None
        elif re.search(r"(recording|screen).*resolution.*height", n):
            h = pd.to_numeric(raw[col], errors="coerce").dropna()
            h = int(h.iloc[0]) if len(h) else None
    return (w, h) if w and h else None


def _find_duration_hint(raw: pd.DataFrame) -> Optional[float]:
    """Some exports carry a recording duration in ms. Use it to cross-check."""
    for col in raw.columns:
        if re.search(r"^recording\s*duration$", str(col).strip().lower()):
            v = pd.to_numeric(raw[col], errors="coerce").dropna()
            if len(v):
                return float(v.iloc[0])
    return None


def load_gaze(path: str,
              colmap: Optional[ColumnMap] = None,
              strict: bool = True,
              sheet: Optional[str] = None) -> GazeData:
    """
    Load a gaze export into canonical form.

    Accepts CSV, TSV/TXT (tab-separated, as Tobii writes them) and Excel.
    Reading these formats directly removes the convert-everything-to-CSV pass
    that otherwise has to run before any analysis can start.

    Parameters
    ----------
    path
        CSV, TSV or Excel file.
    colmap
        Pre-confirmed mapping (from the UI). When omitted, one is detected.
    strict
        When True, raise on ambiguous or missing required columns instead of
        guessing. The UI sets strict=False, resolves interactively, then reloads.
    sheet
        Worksheet name for Excel inputs; the first sheet is used by default.
    """
    low = str(path).lower()
    if low.endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path, sheet_name=sheet or 0)
    else:
        sep = "\t" if low.endswith((".tsv", ".txt")) else ","
        raw = pd.read_csv(path, sep=sep, low_memory=False)
    raw.columns = [str(c).strip() for c in raw.columns]

    if colmap is None:
        colmap = detect_columns(list(raw.columns))

    if strict:
        if colmap.missing_required:
            raise ValueError(
                "could not identify required column(s): "
                + ", ".join(colmap.missing_required)
                + " -- map them explicitly with ColumnMap.override()"
            )
        if colmap.ambiguous:
            detail = "; ".join(
                f"{r}: " + " vs ".join(c.column for c in colmap.candidates[r][:2])
                for r in colmap.ambiguous
            )
            raise ValueError(f"ambiguous column detection -- {detail}")

    duration_hint = _find_duration_hint(raw)
    tcol = colmap.chosen["t"]
    tunit = infer_time_unit(raw[tcol], duration_hint)

    out = pd.DataFrame(index=raw.index)
    t = pd.to_numeric(raw[tcol], errors="coerce")
    out["t_ms"] = (t - t.min()) * tunit.to_ms

    for role, src in colmap.chosen.items():
        if role == "t" or src is None:
            continue
        col = raw[src]
        out[role] = (pd.to_numeric(col, errors="coerce")
                     if role in CANONICAL_NUMERIC else col)

    screen = _find_screen_size(raw)

    report = {
        "path": path,
        "rows": len(raw),
        "source_columns": len(raw.columns),
        "mapped_roles": sorted(k for k, v in colmap.chosen.items() if v),
        "unmapped_roles": sorted(k for k, v in colmap.chosen.items() if not v),
        "time_unit": tunit.unit,
        "time_confidence": tunit.confidence,
        "time_reason": tunit.reason,
        "sample_hz": tunit.sample_hz,
        "duration_s": round(float(out["t_ms"].max()) / 1000.0, 3),
        "duration_hint_s": round(duration_hint / 1000.0, 3) if duration_hint else None,
        "screen": screen,
        "ambiguous_roles": list(colmap.ambiguous),
    }

    return GazeData(df=out, raw=raw, colmap=colmap,
                    time_unit=tunit, screen=screen, report=report)
