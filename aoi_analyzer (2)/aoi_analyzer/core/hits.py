"""
Feature 4 - Hit detection.

Pure geometry: gaze coordinates in, AOI membership out. No timing semantics
beyond gating, no interpretation.

Multi-membership is recorded faithfully rather than resolved on the spot. A
point genuinely can be inside a question box and one of its options at the
same time, and flattening that too early throws away the nesting structure.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from matplotlib.path import Path

from .aoi import AOI


def detect_hits(gaze_x,
                gaze_y,
                aois: list[AOI],
                margin_px: float = 0.0,
                t_ms=None,
                sections: Optional[dict[str, tuple[float, float]]] = None,
                dynamic_step_ms: float = 100.0) -> pd.DataFrame:
    """
    Test every gaze point against every AOI.

    Returns a boolean frame: rows = gaze points, columns = AOI ids.

    margin_px expands each AOI outward to absorb tracker spatial error.

    sections gates AOIs by time, so only the section actually on screen is
    testable. Without it, AOIs from different sections that occupy the same
    screen position all register on a single point -- on this stimulus that
    produced up to eight simultaneous hits on one gaze sample.

    Dynamic AOIs (multiple keyframes) are evaluated in time slices of
    dynamic_step_ms, since their geometry changes across the recording.
    """
    gx = np.asarray(gaze_x, dtype=float)
    gy = np.asarray(gaze_y, dtype=float)
    pts = np.column_stack([gx, gy])
    finite = np.isfinite(gx) & np.isfinite(gy)

    t = None
    if t_ms is not None:
        t = np.asarray(t_ms, dtype=float)

    gate: dict[str, np.ndarray] = {}
    if sections is not None:
        if t is None:
            raise ValueError("t_ms is required when sections is given")
        for name, (start, end) in sections.items():
            gate[name] = (t >= start) & (t < end)

    out: dict[str, np.ndarray] = {}

    for aoi in aois:
        hits = np.zeros(len(pts), dtype=bool)

        allowed = finite
        if sections is not None:
            window = gate.get(aoi.section)
            if window is None:
                # Section has no declared time window -> AOI is never testable.
                out[aoi.aoi_id] = hits
                continue
            allowed = allowed & window

        if not allowed.any():
            out[aoi.aoi_id] = hits
            continue

        if not aoi.is_dynamic:
            hits = _test_static(pts, allowed, aoi.path, aoi.bbox,
                                gx, gy, margin_px)
        else:
            if t is None:
                raise ValueError(f"AOI '{aoi.aoi_id}' is dynamic; t_ms required")
            hits = _test_dynamic(pts, allowed, aoi, gx, gy, t,
                                 margin_px, dynamic_step_ms)

        out[aoi.aoi_id] = hits

    return pd.DataFrame(out)


def _test_static(pts, allowed, path, bbox, gx, gy, margin_px) -> np.ndarray:
    """Bounding-box prefilter, then the polygon test on survivors only."""
    hits = np.zeros(len(pts), dtype=bool)
    x0, y0, x1, y1 = bbox
    cand = (allowed
            & (gx >= x0 - margin_px) & (gx <= x1 + margin_px)
            & (gy >= y0 - margin_px) & (gy <= y1 + margin_px))
    if cand.any():
        hits[cand] = path.contains_points(pts[cand], radius=margin_px)
    return hits


def _test_dynamic(pts, allowed, aoi: AOI, gx, gy, t,
                  margin_px, step_ms) -> np.ndarray:
    """
    Evaluate a moving AOI in time slices.

    Within one slice the shape is treated as fixed at its midpoint geometry.
    A 100 ms slice is well under a typical fixation, so the approximation sits
    below the resolution at which anything is reported.
    """
    hits = np.zeros(len(pts), dtype=bool)
    idx = np.flatnonzero(allowed)
    if idx.size == 0:
        return hits

    lo, hi = float(t[idx].min()), float(t[idx].max())
    edges = np.arange(lo, hi + step_ms, step_ms)
    if len(edges) < 2:
        edges = np.array([lo, hi + 1.0])

    for a, b in zip(edges[:-1], edges[1:]):
        sel = idx[(t[idx] >= a) & (t[idx] < b)]
        if sel.size == 0:
            continue
        verts = aoi.shape_at(0.5 * (a + b))
        if verts is None:
            continue
        x0, y0 = verts[:, 0].min(), verts[:, 1].min()
        x1, y1 = verts[:, 0].max(), verts[:, 1].max()
        keep = sel[(gx[sel] >= x0 - margin_px) & (gx[sel] <= x1 + margin_px) &
                   (gy[sel] >= y0 - margin_px) & (gy[sel] <= y1 + margin_px)]
        if keep.size:
            hits[keep] = Path(verts, closed=True).contains_points(
                pts[keep], radius=margin_px)
    return hits


def resolve_primary(hit_df: pd.DataFrame,
                    aois: list[AOI],
                    strategy: str = "smallest",
                    priority: Optional[Iterable[str]] = None) -> pd.Series:
    """
    Collapse multi-AOI membership to one label per gaze point.

    'smallest' lets the smallest-area AOI win, so a hit on an answer option
    beats the question box enclosing it. That is a sensible default, not a
    fact about the stimulus -- 'priority' takes an explicit ordering when the
    nesting is not simply a matter of size.
    """
    cols = list(hit_df.columns)

    if strategy == "priority":
        if priority is None:
            raise ValueError("strategy='priority' requires a priority list")
        rank = {name: i for i, name in enumerate(priority)}
        order = sorted(range(len(cols)),
                       key=lambda i: rank.get(cols[i], len(rank)))
    elif strategy == "smallest":
        areas = {a.aoi_id: a.area for a in aois}
        order = sorted(range(len(cols)), key=lambda i: areas.get(cols[i], np.inf))
    elif strategy == "largest":
        areas = {a.aoi_id: a.area for a in aois}
        order = sorted(range(len(cols)),
                       key=lambda i: -areas.get(cols[i], 0.0))
    else:
        order = list(range(len(cols)))

    mat = hit_df.values
    primary = np.full(len(hit_df), None, dtype=object)
    for i in order[::-1]:                 # later assignment wins -> apply in reverse
        primary[mat[:, i]] = cols[i]
    return pd.Series(primary, index=hit_df.index, name="primary_aoi")


def hit_summary(hit_df: pd.DataFrame) -> dict:
    """Overlap diagnostics -- the signal that section gating is missing."""
    n_per_point = hit_df.sum(axis=1)
    return {
        "points": len(hit_df),
        "in_any_aoi": int((n_per_point > 0).sum()),
        "in_multiple": int((n_per_point > 1).sum()),
        "max_simultaneous": int(n_per_point.max()) if len(hit_df) else 0,
        "pct_any": round(float(100.0 * (n_per_point > 0).mean()), 2) if len(hit_df) else 0.0,
        "pct_multiple": round(float(100.0 * (n_per_point > 1).mean()), 2) if len(hit_df) else 0.0,
    }
