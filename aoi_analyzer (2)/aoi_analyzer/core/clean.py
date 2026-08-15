"""
Feature 2 - Clean.

Applies an ordered cascade of filters to an ingested recording.

Design rules:
  - NOTHING IS DELETED. Every row keeps a `retained` flag and a `drop_reason`,
    so a researcher can always ask "what did the tool throw away, and why?"
  - Order is deliberate: cheap categorical filters run before any geometry, so
    the expensive steps see a much smaller frame.
  - Out-of-bounds gaze is dropped and counted, never silently clamped onto the
    screen edge. Clamping invents fixations at the border.
  - Every step's count goes into a report that reads as a methods paragraph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .ingest import GazeData


@dataclass
class CleanConfig:
    """Every filter can be switched off; the default is the defensible cascade."""
    require_eye_tracker_sensor: bool = True
    sensor_value: str = "Eye Tracker"

    exclude_calibration: bool = True
    calibration_pattern: str = r"calib|validat"

    # Rows not attributed to any stimulus cannot be mapped onto AOIs, so they
    # are dropped by default -- but as a visible step, never silently.
    require_named_stimulus: bool = True

    require_valid_eye: bool = True
    valid_token: str = "Valid"
    require_both_eyes: bool = False          # default: either eye suffices

    keep_movement_types: tuple[str, ...] = ("Fixation", "Saccade")
    filter_movement_type: bool = True

    require_gaze_xy: bool = True

    check_bounds: bool = True
    screen: Optional[tuple[int, int]] = None  # falls back to GazeData.screen
    bounds_tolerance_px: float = 0.0          # widen the accepted box if wanted

    # Fixation-level derivation
    min_fixation_ms: Optional[float] = None   # None = keep all, only report
    max_fixation_ms: Optional[float] = None


@dataclass
class CleanStep:
    name: str
    description: str
    removed: int
    remaining: int
    pct_of_raw: float


@dataclass
class CleanedData:
    """Result of the cascade. `samples` is the retained sample-level frame."""
    df: pd.DataFrame                 # full frame incl. dropped rows + flags
    steps: list[CleanStep]
    report: dict
    fixations: pd.DataFrame
    config: CleanConfig

    @property
    def samples(self) -> pd.DataFrame:
        """Retained sample-level rows only."""
        return self.df[self.df["retained"]]

    @property
    def n_retained(self) -> int:
        return int(self.df["retained"].sum())

    def methods_paragraph(self) -> str:
        """Prose summary suitable for pasting into a methods section."""
        r = self.report
        lines = [
            f"Of {r['raw_rows']:,} recorded samples, {r['retained_rows']:,} "
            f"({r['retained_pct']:.1f}%) were retained for analysis."
        ]
        for s in self.steps:
            if s.removed:
                lines.append(f"{s.description} removed {s.removed:,} samples.")
        if r["fixations"]:
            lines.append(
                f"The retained samples comprise {r['fixations']:,} fixations "
                f"(median duration {r['fix_median_ms']:.0f} ms, "
                f"IQR {r['fix_q1_ms']:.0f}-{r['fix_q3_ms']:.0f} ms)."
            )
        if r["gap_count"]:
            lines.append(
                f"{r['gap_count']} temporal gaps exceeding "
                f"{r['gap_threshold_ms']:.0f} ms were present, totalling "
                f"{r['gap_total_ms']/1000:.1f} s."
            )
        return " ".join(lines)


def _mark(df: pd.DataFrame, mask_drop: pd.Series, reason: str) -> int:
    """Flag rows failing this step, but only those still alive. Returns count."""
    hit = df["retained"] & mask_drop.fillna(True)
    df.loc[hit, "retained"] = False
    df.loc[hit, "drop_reason"] = reason
    return int(hit.sum())


def clean(gaze: GazeData, config: Optional[CleanConfig] = None) -> CleanedData:
    """Run the cascade. Returns a CleanedData; the input is not modified."""
    cfg = config or CleanConfig()
    df = gaze.df.copy()
    raw_n = len(df)

    df["retained"] = True
    df["drop_reason"] = pd.NA

    steps: list[CleanStep] = []

    def record(name: str, desc: str, removed: int) -> None:
        remaining = int(df["retained"].sum())
        steps.append(CleanStep(name, desc, removed, remaining,
                               100.0 * remaining / raw_n))

    # 1. Sensor -------------------------------------------------------------
    if cfg.require_eye_tracker_sensor and "sensor" in df:
        removed = _mark(df, df["sensor"] != cfg.sensor_value, "non_eyetracker_sensor")
        record("sensor", f"Restricting to {cfg.sensor_value} samples", removed)

    # 2. Calibration --------------------------------------------------------
    if cfg.exclude_calibration and "stimulus" in df:
        pat = re.compile(cfg.calibration_pattern, re.I)
        is_calib = df["stimulus"].astype("string").fillna("").str.contains(pat)
        removed = _mark(df, is_calib, "calibration")
        record("calibration", "Excluding calibration and validation screens", removed)

    if cfg.require_named_stimulus and "stimulus" in df:
        unattributed = df["stimulus"].isna()
        removed = _mark(df, unattributed, "no_stimulus")
        record("stimulus", "Removing samples not attributed to a stimulus", removed)

    # 3. Validity -----------------------------------------------------------
    if cfg.require_valid_eye and {"validity_left", "validity_right"} <= set(df):
        vl = df["validity_left"].astype("string") == cfg.valid_token
        vr = df["validity_right"].astype("string") == cfg.valid_token
        ok = (vl & vr) if cfg.require_both_eyes else (vl | vr)
        removed = _mark(df, ~ok, "invalid_eye")
        which = "both eyes" if cfg.require_both_eyes else "at least one eye"
        record("validity", f"Requiring {which} to be valid", removed)

    # 4. Eye movement type --------------------------------------------------
    if cfg.filter_movement_type and "movement_type" in df:
        keep = df["movement_type"].isin(cfg.keep_movement_types)
        removed = _mark(df, ~keep, "movement_type")
        record("movement_type",
               "Restricting to " + " and ".join(cfg.keep_movement_types).lower()
               + " samples", removed)

    # 5. Coordinates present ------------------------------------------------
    if cfg.require_gaze_xy:
        missing = df["gaze_x"].isna() | df["gaze_y"].isna()
        removed = _mark(df, missing, "missing_xy")
        record("missing_xy", "Removing samples without gaze coordinates", removed)

    # 6. Bounds -------------------------------------------------------------
    screen = cfg.screen or gaze.screen
    if cfg.check_bounds and screen:
        w, h = screen
        tol = cfg.bounds_tolerance_px
        oob = ((df["gaze_x"] < -tol) | (df["gaze_x"] > w + tol) |
               (df["gaze_y"] < -tol) | (df["gaze_y"] > h + tol))
        removed = _mark(df, oob, "out_of_bounds")
        record("bounds", f"Removing gaze outside the {w}x{h} screen", removed)

    kept = df[df["retained"]]

    # --- fixation-level derivation ----------------------------------------
    fixations = _derive_fixations(kept, cfg)

    # --- temporal gaps in the retained stream -----------------------------
    # A gap only counts as tracking loss if it sits INSIDE the analysis window.
    # Time removed by structural filters (wrong sensor, calibration, no
    # stimulus) is not missing data -- it is time we deliberately excluded, and
    # counting it would wildly overstate data loss.
    gap_threshold = 3.0 * (gaze.time_unit.median_interval_ms or 16.7)
    structural = {"non_eyetracker_sensor", "calibration", "no_stimulus"}
    in_window = df["retained"] | ~df["drop_reason"].isin(structural)
    segment = (~in_window).cumsum()

    big_list: list[float] = []
    for _, seg in df[df["retained"]].groupby(segment[df["retained"]]):
        if len(seg) > 1:
            d = np.diff(seg["t_ms"].values)
            big_list.extend(d[d > gap_threshold].tolist())
    big = np.array(big_list)

    report = {
        "raw_rows": raw_n,
        "retained_rows": len(kept),
        "retained_pct": 100.0 * len(kept) / raw_n if raw_n else 0.0,
        "drop_counts": df.loc[~df["retained"], "drop_reason"]
                         .value_counts().to_dict(),
        "screen": screen,
        "fixations": len(fixations),
        "fix_median_ms": float(fixations["dur_ms"].median()) if len(fixations) else None,
        "fix_q1_ms": float(fixations["dur_ms"].quantile(.25)) if len(fixations) else None,
        "fix_q3_ms": float(fixations["dur_ms"].quantile(.75)) if len(fixations) else None,
        "gap_threshold_ms": gap_threshold,
        "gap_count": int(big.size),
        "gap_total_ms": float(big.sum()) if big.size else 0.0,
        "gap_max_ms": float(big.max()) if big.size else 0.0,
    }

    return CleanedData(df=df, steps=steps, report=report,
                       fixations=fixations, config=cfg)


def _derive_fixations(kept: pd.DataFrame, cfg: CleanConfig) -> pd.DataFrame:
    """
    Collapse retained samples into one row per fixation.

    Uses the tracker's own fixation index -- the I-VT filter has already run
    upstream, so re-detecting events here would only disagree with the export.
    Position prefers the tracker's fixation centroid and falls back to the mean
    of the constituent gaze samples.
    """
    if "movement_index" not in kept or "movement_type" not in kept:
        return pd.DataFrame(columns=["fix_id", "start_ms", "end_ms", "dur_ms",
                                     "x", "y", "n_samples"])

    fix = kept[kept["movement_type"] == "Fixation"]
    if fix.empty:
        return pd.DataFrame(columns=["fix_id", "start_ms", "end_ms", "dur_ms",
                                     "x", "y", "n_samples"])

    agg = {
        "start_ms": ("t_ms", "min"),
        "end_ms": ("t_ms", "max"),
        "n_samples": ("t_ms", "size"),
        "gx": ("gaze_x", "mean"),
        "gy": ("gaze_y", "mean"),
    }
    if "fix_x" in fix:
        agg["fx"] = ("fix_x", "median")
        agg["fy"] = ("fix_y", "median")
    if "event_duration" in fix:
        agg["reported_ms"] = ("event_duration", "median")

    out = fix.groupby("movement_index").agg(**agg).reset_index()
    out = out.rename(columns={"movement_index": "fix_id"})

    # Prefer the tracker's own duration; fall back to sample span.
    if "reported_ms" in out:
        out["dur_ms"] = out["reported_ms"].fillna(out["end_ms"] - out["start_ms"])
    else:
        out["dur_ms"] = out["end_ms"] - out["start_ms"]

    if "fx" in out:
        out["x"] = out["fx"].fillna(out["gx"])
        out["y"] = out["fy"].fillna(out["gy"])
    else:
        out["x"], out["y"] = out["gx"], out["gy"]

    out = out[["fix_id", "start_ms", "end_ms", "dur_ms", "x", "y", "n_samples"]]
    out = out.sort_values("start_ms").reset_index(drop=True)

    # Duration bounds are reported, and only applied when explicitly configured.
    if cfg.min_fixation_ms is not None:
        out = out[out["dur_ms"] >= cfg.min_fixation_ms]
    if cfg.max_fixation_ms is not None:
        out = out[out["dur_ms"] <= cfg.max_fixation_ms]

    return out.reset_index(drop=True)
