"""
Feature computation.

Turns hits into visits, then visits into the measures named in the catalogue.

Everything here is arithmetic. Nothing in this module decides what a number
means -- interpretation lives in the catalogue, attributed to the paper that
made the claim, and is attached downstream.

Computation is opt-in: the caller passes the feature ids it wants. A feature
that is never selected is never computed, so nothing appears in a report that
the researcher did not ask for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

from .aoi import AOI
from .catalogue import BY_ID, Feature

Progress = Optional[Callable[[str, float], None]]


# --------------------------------------------------------------- visits ----

def extract_visits(fixations: pd.DataFrame,
                   primary: pd.Series,
                   out_label: str = "OUT") -> pd.DataFrame:
    """
    Collapse a per-fixation AOI label into a list of visits.

    A visit is a run of consecutive fixations sharing one AOI label. Time spent
    outside every AOI becomes an explicit OUT visit with its own duration,
    rather than being dropped -- otherwise a long look away silently vanishes
    and the sequence implies a continuity that never happened.
    """
    if fixations.empty:
        return pd.DataFrame(columns=["visit_id", "aoi", "start_ms", "end_ms",
                                     "dur_ms", "n_fix", "first_fix_ms"])

    lab = pd.Series(primary).fillna(out_label).astype(str).values
    start_ms = fixations["start_ms"].values
    end_ms = fixations["end_ms"].values
    dur = fixations["dur_ms"].values

    rows = []
    i = 0
    vid = 0
    while i < len(lab):
        j = i
        while j + 1 < len(lab) and lab[j + 1] == lab[i]:
            j += 1
        rows.append({
            "visit_id": vid,
            "aoi": lab[i],
            "start_ms": float(start_ms[i]),
            "end_ms": float(end_ms[j]),
            "dur_ms": float(dur[i:j + 1].sum()),
            "n_fix": int(j - i + 1),
            "first_fix_ms": float(dur[i]),
        })
        vid += 1
        i = j + 1

    return pd.DataFrame(rows)


def fixation_primary_aoi(fixations: pd.DataFrame,
                         aois: list[AOI],
                         margin_px: float = 0.0,
                         sections: Optional[dict] = None,
                         strategy: str = "smallest") -> pd.Series:
    """Assign one AOI label per fixation, using the fixation centroid."""
    from .hits import detect_hits, resolve_primary
    if fixations.empty:
        return pd.Series(dtype=object)
    hits = detect_hits(fixations["x"], fixations["y"], aois,
                       margin_px=margin_px,
                       t_ms=fixations["start_ms"] if sections else None,
                       sections=sections)
    return resolve_primary(hits, aois, strategy)


# ------------------------------------------------------------ helpers ----

def _visual_angle_deg(x1, y1, x2, y2, dist_mm, px_per_mm: float) -> np.ndarray:
    """
    Angular distance between two screen points, in degrees.

    Uses the tracker's measured eye-to-screen distance rather than a fixed
    assumption, so amplitude is a real visual angle rather than a proxy that
    silently changes whenever the participant leans forward.
    """
    dx_mm = (np.asarray(x2) - np.asarray(x1)) / px_per_mm
    dy_mm = (np.asarray(y2) - np.asarray(y1)) / px_per_mm
    d = np.hypot(dx_mm, dy_mm)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.degrees(2.0 * np.arctan(d / (2.0 * np.asarray(dist_mm))))


def _entropy(counts: np.ndarray) -> float:
    c = np.asarray(counts, dtype=float)
    c = c[c > 0]
    if c.size < 2:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def _repeated_substrings(seq: list[str], min_len: int = 2,
                         max_len: int = 4) -> dict[str, int]:
    """Find repeated AOI substrings -- the oscillation signature."""
    out: dict[str, int] = {}
    n = len(seq)
    for L in range(min_len, min(max_len, n // 2) + 1):
        seen: dict[tuple, int] = {}
        for i in range(n - L + 1):
            seen[tuple(seq[i:i + L])] = seen.get(tuple(seq[i:i + L]), 0) + 1
        for k, v in seen.items():
            if v > 1 and len(set(k)) > 1:
                out["".join(f"{x}>" for x in k).rstrip(">")] = v
    return dict(sorted(out.items(), key=lambda kv: -kv[1])[:12])


# ----------------------------------------------------------- computation ----

@dataclass
class FeatureSet:
    """Computed values plus the provenance needed to report them honestly."""
    values: dict                       # feature_id -> value or table
    selected: list[str]
    skipped: dict[str, str]            # feature_id -> why not computed
    visits: pd.DataFrame
    fixations: pd.DataFrame

    def flat(self) -> dict:
        """Scalar values only, for a summary table."""
        return {k: v for k, v in self.values.items()
                if isinstance(v, (int, float, str)) or v is None}


def compute(feature_ids: Iterable[str],
            *,
            fixations: pd.DataFrame,
            samples: pd.DataFrame,
            aois: list[AOI],
            visits: Optional[pd.DataFrame] = None,
            primary: Optional[pd.Series] = None,
            clicks: Optional[pd.DataFrame] = None,
            sections: Optional[dict] = None,
            screen: Optional[tuple[int, int]] = None,
            sample_hz: Optional[float] = None,
            raw: Optional[pd.DataFrame] = None,
            progress: Progress = None) -> FeatureSet:
    """
    Compute the requested features.

    Only what is asked for is calculated, and anything that cannot be computed
    is recorded with a reason rather than quietly returning nothing.
    """
    ids = list(feature_ids)
    values: dict = {}
    skipped: dict[str, str] = {}
    delivered: set[str] = set()      # features answered inside a grouped table

    def step(msg: str, frac: float) -> None:
        if progress:
            progress(msg, frac)

    if primary is None:
        step("Mapping fixations to areas", 0.05)
        primary = fixation_primary_aoi(fixations, aois, sections=sections)
    if visits is None:
        step("Building the visit sequence", 0.12)
        visits = extract_visits(fixations, primary)

    in_aoi = visits[visits["aoi"] != "OUT"]
    aoi_by_id = {a.aoi_id: a for a in aois}
    total_dwell = float(in_aoi["dur_ms"].sum())
    duration_s = (float(samples["t_ms"].max() - samples["t_ms"].min()) / 1000.0
                  if len(samples) else 0.0)

    def want(fid: str) -> bool:
        return fid in ids

    # ---- fixation-level -------------------------------------------------
    step("Measuring fixations", 0.25)
    d = fixations["dur_ms"].values if len(fixations) else np.array([])

    if want("fix_duration_mean"):
        values["fix_duration_mean"] = float(np.mean(d)) if d.size else None
    if want("fix_duration_median"):
        values["fix_duration_median"] = float(np.median(d)) if d.size else None
    if want("fix_duration_sd"):
        values["fix_duration_sd"] = float(np.std(d, ddof=1)) if d.size > 1 else None
    if want("fix_duration_skew"):
        values["fix_duration_skew"] = (float(pd.Series(d).skew())
                                       if d.size > 2 else None)
    if want("fix_duration_kurtosis"):
        values["fix_duration_kurtosis"] = (float(pd.Series(d).kurtosis())
                                           if d.size > 3 else None)
    if want("fix_count_total"):
        values["fix_count_total"] = int(d.size)
    if want("fix_rate"):
        values["fix_rate"] = round(d.size / duration_s, 3) if duration_s else None

    for fid, lo, hi in [("fix_short_66_150", 66, 150),
                        ("fix_medium_300_500", 300, 500),
                        ("fix_long_1000", 1000, np.inf)]:
        if want(fid):
            n = int(((d >= lo) & (d < hi)).sum()) if d.size else 0
            values[fid] = {"count": n,
                           "pct": round(100.0 * n / d.size, 2) if d.size else None}

    # ---- AOI-level ------------------------------------------------------
    step("Measuring areas of interest", 0.42)
    aoi_ids = sorted(in_aoi["aoi"].unique()) if len(in_aoi) else []

    aoi_group = ("aoi_dwell_time", "aoi_fix_count", "aoi_dwell_pct",
                 "aoi_ttff", "aoi_revisits", "aoi_visit_duration_mean",
                 "aoi_first_fix_duration", "aoi_area_normalised_dwell")
    if any(want(f) for f in aoi_group):
        rows = []
        t0 = float(fixations["start_ms"].min()) if len(fixations) else 0.0
        for a in aoi_ids:
            v = in_aoi[in_aoi["aoi"] == a]
            area = aoi_by_id[a].area if a in aoi_by_id else np.nan
            rows.append({
                "aoi": a,
                "role": aoi_by_id[a].role if a in aoi_by_id else "",
                "dwell_ms": float(v["dur_ms"].sum()),
                "dwell_pct": (round(100.0 * v["dur_ms"].sum() / total_dwell, 2)
                              if total_dwell else None),
                "fix_count": int(v["n_fix"].sum()),
                "visits": len(v),
                "revisits": max(len(v) - 1, 0),
                "ttff_ms": round(float(v["start_ms"].min()) - t0, 1),
                "visit_dur_mean_ms": round(float(v["dur_ms"].mean()), 1),
                "first_fix_ms": round(float(v.iloc[0]["first_fix_ms"]), 1),
                "dwell_per_kpx": (round(float(v["dur_ms"].sum()) / (area / 1000.0), 2)
                                  if area and area > 0 else None),
            })
        table = pd.DataFrame(rows)
        if not table.empty:
            table = table.sort_values("dwell_ms", ascending=False)
        values["aoi_table"] = table.to_dict("records")
        delivered.update(f for f in aoi_group if want(f))

    # ---- scanpath -------------------------------------------------------
    step("Reading the scanpath", 0.55)
    seq_all = visits["aoi"].tolist()
    seq_aoi = in_aoi["aoi"].tolist()

    if want("scanpath_string"):
        values["scanpath_string"] = " > ".join(seq_all)
    if want("scanpath_collapsed"):
        col = [seq_aoi[i] for i in range(len(seq_aoi))
               if i == 0 or seq_aoi[i] != seq_aoi[i - 1]]
        values["scanpath_collapsed"] = " > ".join(col)
    if want("repetitive_aoi_patterns"):
        values["repetitive_aoi_patterns"] = _repeated_substrings(seq_aoi)

    if any(want(f) for f in ("transition_matrix", "transition_entropy",
                             "transition_density", "aoi_switching_rate")):
        pairs = list(zip(seq_aoi[:-1], seq_aoi[1:]))
        pairs = [(a, b) for a, b in pairs if a != b]
        if want("transition_matrix") and pairs:
            m = pd.crosstab(pd.Series([p[0] for p in pairs]),
                            pd.Series([p[1] for p in pairs]))
            values["transition_matrix"] = {"labels": list(m.columns),
                                           "index": list(m.index),
                                           "counts": m.values.tolist()}
        if want("transition_entropy"):
            cnt = pd.Series(pairs).value_counts().values if pairs else np.array([])
            values["transition_entropy"] = round(_entropy(cnt), 3)
        if want("transition_density"):
            values["transition_density"] = (round(len(pairs) / len(fixations), 3)
                                            if len(fixations) else None)
        if want("aoi_switching_rate"):
            values["aoi_switching_rate"] = (round(len(pairs) / duration_s, 3)
                                            if duration_s else None)

    # ---- saccades -------------------------------------------------------
    step("Measuring saccades", 0.65)
    if want("saccade_count"):
        values["saccade_count"] = (int((samples["movement_type"] == "Saccade").sum())
                                   if "movement_type" in samples else None)

    if want("saccade_amplitude"):
        if len(fixations) > 1 and screen and raw is not None:
            zcols = [c for c in raw.columns if "Eye position" in str(c) and "Z" in str(c)]
            dist_mm = np.nan
            if zcols:
                z = pd.to_numeric(raw[zcols[0]], errors="coerce").dropna()
                if len(z):
                    dist_mm = float(z.median())
            wcols = [c for c in raw.columns
                     if "resolution" in str(c).lower() and "width" in str(c).lower()]
            px_per_mm = None
            for c in raw.columns:
                if "display area width" in str(c).lower():
                    w = pd.to_numeric(raw[c], errors="coerce").dropna()
                    if len(w):
                        px_per_mm = screen[0] / float(w.iloc[0])
            if px_per_mm is None:
                px_per_mm = screen[0] / 530.0        # typical 24" monitor width, mm
            if np.isnan(dist_mm):
                dist_mm = 650.0
            amp = _visual_angle_deg(fixations["x"].values[:-1],
                                    fixations["y"].values[:-1],
                                    fixations["x"].values[1:],
                                    fixations["y"].values[1:],
                                    dist_mm, px_per_mm)
            amp = amp[np.isfinite(amp)]
            values["saccade_amplitude"] = {
                "mean_deg": round(float(np.mean(amp)), 3) if amp.size else None,
                "median_deg": round(float(np.median(amp)), 3) if amp.size else None,
                "viewing_distance_mm": round(dist_mm, 1),
                "px_per_mm": round(px_per_mm, 3),
            }
        else:
            skipped["saccade_amplitude"] = "needs screen size and eye position data"

    # ---- pupil ----------------------------------------------------------
    if want("pupil_mean") or want("pupil_change"):
        step("Reading pupil diameter", 0.74)
        pcol = None
        if raw is not None:
            for c in raw.columns:
                if str(c).strip().lower() == "pupil diameter filtered":
                    pcol = c
            if pcol is None:
                for c in raw.columns:
                    if "pupil diameter" in str(c).lower():
                        pcol = c
                        break
        if pcol is None:
            skipped["pupil_mean"] = "no pupil diameter column in this export"
        else:
            p = pd.to_numeric(raw[pcol], errors="coerce")
            p = p.loc[p.index.intersection(samples.index)].dropna()
            if want("pupil_mean"):
                values["pupil_mean"] = round(float(p.mean()), 3) if len(p) else None
            if want("pupil_change"):
                if len(p) > 20:
                    base = float(p.iloc[:max(len(p) // 20, 5)].mean())
                    values["pupil_change"] = round(float(p.mean()) - base, 3)
                else:
                    skipped["pupil_change"] = "not enough pupil samples for a baseline"

    # ---- blinks ---------------------------------------------------------
    if want("blink_rate") or want("blink_duration"):
        step("Detecting blinks", 0.80)
        if raw is None or "Eye movement type" not in raw.columns:
            skipped["blink_rate"] = "needs the raw movement-type column"
        else:
            mt = raw["Eye movement type"].astype("string")
            lost = (mt == "EyesNotFound").fillna(False).to_numpy(dtype=bool)
            runs, i = [], 0
            while i < len(lost):
                if lost[i]:
                    j = i
                    while j + 1 < len(lost) and lost[j + 1]:
                        j += 1
                    runs.append((i, j))
                    i = j + 1
                else:
                    i += 1
            per_sample_ms = 1000.0 / (sample_hz or 60.0)
            durs = [(b - a + 1) * per_sample_ms for a, b in runs]
            # Blinks last roughly 75-400 ms; longer losses are tracking failure.
            blinks = [x for x in durs if 75.0 <= x <= 400.0]
            mins = duration_s / 60.0 if duration_s else 0
            if want("blink_rate"):
                values["blink_rate"] = round(len(blinks) / mins, 2) if mins else None
            if want("blink_duration"):
                values["blink_duration"] = (round(float(np.mean(blinks)), 1)
                                            if blinks else None)
            values["_blink_note"] = (f"{len(blinks)} of {len(runs)} tracking-loss runs "
                                     f"fell in the 75-400 ms blink range")

    # ---- session --------------------------------------------------------
    step("Summarising the session", 0.86)
    if want("tracking_ratio") and raw is not None and sample_hz:
        expected = duration_s * sample_hz
        values["tracking_ratio"] = (round(100.0 * len(samples) / expected, 2)
                                    if expected else None)
    if want("gaze_entropy"):
        cnt = in_aoi.groupby("aoi")["dur_ms"].sum().values if len(in_aoi) else np.array([])
        values["gaze_entropy"] = round(_entropy(cnt), 3)
    if want("whitespace_pct"):
        tot = float(visits["dur_ms"].sum())
        out = float(visits[visits["aoi"] == "OUT"]["dur_ms"].sum())
        values["whitespace_pct"] = round(100.0 * out / tot, 2) if tot else None
    if want("vergence") and raw is not None:
        lx = [c for c in raw.columns if str(c).strip() == "Gaze point left X"]
        rx = [c for c in raw.columns if str(c).strip() == "Gaze point right X"]
        if lx and rx:
            a = pd.to_numeric(raw[lx[0]], errors="coerce")
            b = pd.to_numeric(raw[rx[0]], errors="coerce")
            diff = (a - b).dropna()
            values["vergence"] = round(float(diff.abs().mean()), 2) if len(diff) else None
        else:
            skipped["vergence"] = "per-eye gaze columns not found"

    # ---- decision episodes ---------------------------------------------
    episode_group = ("response_time", "dwell_before_commit",
                     "last_aoi_before_click", "unviewed_options",
                     "correct_vs_incorrect_dwell", "click_revision")
    if any(want(f) for f in episode_group):
        if clicks is not None and len(clicks):
            step("Reconstructing decision episodes", 0.93)
            values["episodes"] = _episodes(visits, clicks, aoi_by_id, ids)
            delivered.update(f for f in episode_group if want(f))
        else:
            for f in episode_group:
                if want(f):
                    skipped[f] = "no clicks, so there are no decision episodes"

    # ---- record what was asked for but not produced ---------------------
    for fid in ids:
        f: Optional[Feature] = BY_ID.get(fid)
        if fid in values or fid in skipped or fid in delivered:
            continue
        if f is None:
            skipped[fid] = "unknown feature id"
        elif f.status != "ready":
            skipped[fid] = f.needs or f"not computable here (status: {f.status})"
        else:
            skipped[fid] = "no data available for this feature"

    step("Done", 1.0)
    return FeatureSet(values=values, selected=ids, skipped=skipped,
                      visits=visits, fixations=fixations)


def _episodes(visits: pd.DataFrame, clicks: pd.DataFrame,
              aoi_by_id: dict, ids: list[str]) -> list[dict]:
    """
    Build one record per click: the gaze that preceded that decision.

    The window runs from the previous click, so the recording becomes a chain
    of decision episodes with no threshold or clustering rule to tune.
    """
    ct = clicks["t_ms"].values
    labels = (clicks["label"].astype(str).values if "label" in clicks
              else np.array([""] * len(ct)))
    out = []

    for i, t in enumerate(ct):
        start = float(ct[i - 1]) if i else float(visits["start_ms"].min() if len(visits) else 0)
        win = visits[(visits["start_ms"] >= start) & (visits["start_ms"] < t)]
        seen = win[win["aoi"] != "OUT"]

        dwell = seen.groupby("aoi")["dur_ms"].sum().sort_values(ascending=False)
        last = seen.iloc[-1]["aoi"] if len(seen) else None

        rec = {
            "click_index": i,
            "label": str(labels[i]),
            "window_ms": [round(start, 1), round(float(t), 1)],
            "response_time_ms": round(float(t) - start, 1),
            "n_fixations": int(win["n_fix"].sum()),
            "visits": [{"aoi": r.aoi, "start_ms": round(r.start_ms, 1),
                        "dur_ms": round(r.dur_ms, 1), "n_fix": int(r.n_fix)}
                       for r in win.itertuples()],
            "dwell_by_aoi": {k: round(float(v), 1) for k, v in dwell.items()},
            "last_aoi_before_click": last,
        }

        if "correct_vs_incorrect_dwell" in ids:
            by_role: dict[str, float] = {}
            for a, ms in dwell.items():
                role = aoi_by_id[a].role if a in aoi_by_id else "unknown"
                by_role[role] = by_role.get(role, 0.0) + float(ms)
            rec["dwell_by_role"] = {k: round(v, 1) for k, v in by_role.items()}

        if "unviewed_options" in ids:
            looked = set(dwell.index)
            rec["unviewed_aois"] = sorted(
                a for a, obj in aoi_by_id.items()
                if a not in looked and obj.role in ("correct answer", "distractor"))

        if "click_revision" in ids and i:
            gap = float(t) - float(ct[i - 1])
            between = win[win["aoi"] != "OUT"]
            rec["since_previous_click_ms"] = round(gap, 1)
            rec["fixations_since_previous_click"] = int(between["n_fix"].sum())

        out.append(rec)

    return out
