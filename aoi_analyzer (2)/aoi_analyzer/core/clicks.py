"""
Feature 6 - Clickstream: ingest, synchronisation, sections, binning.

The clickstream is treated exactly like the gaze file: columns are detected,
proposed, and confirmable. Nothing is hardcoded to one logging system.

Synchronisation is wall-clock first. Tobii records an absolute UTC start time
and an elapsed offset per sample; a browser clickstream records absolute UTC
timestamps. Both therefore land on a real clock, and no drift estimation or
anchor matching is needed. Anchor alignment exists only as a fallback for
streams that carry no absolute time.

Sections come from the clickstream too: the participant advances the task by
clicking, so those clicks ARE the section boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .ingest import GazeData

# ---------------------------------------------------------------- roles ----

CLICK_ROLE_PATTERNS: dict[str, list[tuple[str, int]]] = {
    "t": [
        (r"^timestamp$", 100),
        (r"^datetime(_utc)?$", 90),
        (r"^(event\s*)?time$", 70),
        (r"\btimestamp\b", 60),
        (r"\bdate\s*time\b", 55),
    ],
    "label": [
        (r"^text$", 100),
        (r"^(event|action)\s*(name|label|type)$", 90),
        (r"^label$", 80),
        (r"^event$", 70),
        (r"\bdescription\b", 40),
    ],
    "target": [
        (r"^clicklocation$", 100),
        (r"^click\s*location$", 100),
        (r"^(target|element|selector)$", 85),
        (r"\btarget\b", 60),
    ],
    "context": [
        (r"^uicontext$", 100),
        (r"^ui\s*context$", 100),
        (r"^(page|screen|view|context)$", 70),
    ],
    "x": [(r"^viewportx$", 100), (r"^viewport\s*x$", 100),
          (r"^(click|mouse|pos)\s*x$", 80), (r"^x$", 30)],
    "y": [(r"^viewporty$", 100), (r"^viewport\s*y$", 100),
          (r"^(click|mouse|pos)\s*y$", 80), (r"^y$", 30)],
    "participant": [(r"^participant(_id)?$", 100), (r"^user(_id)?$", 80),
                    (r"^session(_id)?$", 60)],
}

CLICK_REQUIRED = ("t",)


@dataclass
class ClickColumnMap:
    chosen: dict[str, Optional[str]] = field(default_factory=dict)
    candidates: dict[str, list[tuple[str, int]]] = field(default_factory=dict)
    ambiguous: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)

    def override(self, role: str, column: Optional[str]) -> None:
        self.chosen[role] = column
        if role in self.ambiguous:
            self.ambiguous.remove(role)
        if column is not None and role in self.missing_required:
            self.missing_required.remove(role)


def detect_click_columns(columns: list[str]) -> ClickColumnMap:
    """Propose a role mapping for an arbitrary clickstream export."""
    cm = ClickColumnMap()
    for role, patterns in CLICK_ROLE_PATTERNS.items():
        hits = []
        for col in columns:
            name = str(col).strip().lower()
            best = 0
            for pat, score in patterns:
                if re.search(pat, name) and score > best:
                    best = score
            if best:
                hits.append((col, best))
        hits.sort(key=lambda h: (-h[1], len(h[0])))
        cm.candidates[role] = hits[:5]
        if not hits:
            cm.chosen[role] = None
            if role in CLICK_REQUIRED:
                cm.missing_required.append(role)
            continue
        cm.chosen[role] = hits[0][0]
        if len(hits) > 1 and hits[0][1] - hits[1][1] < 10:
            cm.ambiguous.append(role)
    return cm


# ------------------------------------------------------------- wall clock ----

def recording_start_utc(gaze: GazeData) -> Optional[pd.Timestamp]:
    """
    Recover the recording's absolute UTC start from the raw export.

    Tobii writes the date and start time into every row. Combining them with
    the per-sample elapsed offset gives each gaze sample a true wall-clock
    time, which is what makes exact clickstream alignment possible.
    """
    raw = gaze.raw
    date_col = time_col = None
    for c in raw.columns:
        n = str(c).strip().lower()
        if n == "recording date utc":
            date_col = c
        elif n == "recording start time utc":
            time_col = c
    if date_col is None or time_col is None:
        for c in raw.columns:
            n = str(c).strip().lower()
            if n == "recording date":
                date_col = date_col or c
            elif n == "recording start time":
                time_col = time_col or c
    if date_col is None or time_col is None:
        return None

    d = raw[date_col].dropna()
    t = raw[time_col].dropna()
    if d.empty or t.empty:
        return None
    try:
        return pd.Timestamp(pd.to_datetime(f"{d.iloc[0]} {t.iloc[0]}", dayfirst=True))
    except Exception:
        return None


def _parse_click_time(series: pd.Series) -> tuple[pd.Series, str]:
    """
    Parse a clickstream time column.

    Returns (parsed, kind) where kind is 'absolute' for wall-clock datetimes or
    'relative' for numeric offsets. Timezone is stripped to naive UTC so the
    two streams can be compared without one silently being local time.
    """
    s = series.dropna()
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(series, errors="coerce"), "relative"
    try:
        dt = pd.to_datetime(series, utc=True, format="mixed")
        return dt.dt.tz_convert(None), "absolute"
    except Exception:
        pass
    try:
        dt = pd.to_datetime(series, utc=True)
        return dt.dt.tz_convert(None), "absolute"
    except Exception:
        return pd.to_numeric(series, errors="coerce"), "relative"


# ---------------------------------------------------------------- loading ----

@dataclass
class ClickData:
    df: pd.DataFrame              # canonical: t_ms, label, target, context, x, y
    raw: pd.DataFrame
    colmap: ClickColumnMap
    time_kind: str                # 'absolute' | 'relative'
    t0_utc: Optional[pd.Timestamp]
    report: dict


def load_clicks(path: str,
                colmap: Optional[ClickColumnMap] = None,
                strict: bool = True) -> ClickData:
    """Load a clickstream file (CSV, TSV or Excel) into canonical form."""
    low = str(path).lower()
    if low.endswith((".xlsx", ".xls")):
        raw = pd.read_excel(path)
    else:
        raw = pd.read_csv(path, sep="\t" if low.endswith((".tsv", ".txt")) else ",")
    raw.columns = [str(c).strip() for c in raw.columns]

    if colmap is None:
        colmap = detect_click_columns(list(raw.columns))
    if strict and colmap.missing_required:
        raise ValueError("clickstream missing required column(s): "
                         + ", ".join(colmap.missing_required))

    parsed, kind = _parse_click_time(raw[colmap.chosen["t"]])

    out = pd.DataFrame(index=raw.index)
    t0_utc = None
    if kind == "absolute":
        t0_utc = parsed.min()
        out["t_utc"] = parsed
        out["t_ms"] = (parsed - t0_utc).dt.total_seconds() * 1000.0
    else:
        out["t_ms"] = parsed - parsed.min()

    for role in ("label", "target", "context", "x", "y", "participant"):
        src = colmap.chosen.get(role)
        if src is None:
            continue
        out[role] = (pd.to_numeric(raw[src], errors="coerce")
                     if role in ("x", "y") else raw[src].astype("string"))

    out = out.sort_values("t_ms").reset_index(drop=True)

    report = {
        "path": path,
        "events": len(out),
        "time_kind": kind,
        "t0_utc": str(t0_utc) if t0_utc is not None else None,
        "span_s": round(float(out["t_ms"].max()) / 1000.0, 2) if len(out) else 0.0,
        "mapped_roles": sorted(k for k, v in colmap.chosen.items() if v),
        "ambiguous_roles": list(colmap.ambiguous),
    }
    return ClickData(df=out, raw=raw, colmap=colmap,
                     time_kind=kind, t0_utc=t0_utc, report=report)


def extract_embedded_clicks(gaze: GazeData,
                            down_only: bool = True) -> ClickData:
    """
    Pull clicks out of the gaze file itself.

    Tobii logs mouse events inline, on the same clock as the gaze samples, so
    this path needs no synchronisation at all. Click rows carry a timestamp but
    no coordinates, so position is recovered from the nearest mouse-position
    sample.
    """
    df = gaze.df
    if "event" not in df:
        raise ValueError("no event column in this recording")

    ev = df[df["event"].astype("string").str.contains("MouseEvent", na=False)].copy()
    if down_only and "event_value" in ev:
        ev = ev[ev["event_value"].astype("string").str.contains("Down", na=False)]

    out = pd.DataFrame({
        "t_ms": ev["t_ms"].values,
        "label": ev.get("event_value", pd.Series(index=ev.index)).astype("string").values,
    })

    # Recover click position from the surrounding mouse stream.
    if {"mouse_x", "mouse_y"} <= set(df.columns):
        mouse = (df[["t_ms", "mouse_x", "mouse_y"]]
                 .dropna(subset=["mouse_x", "mouse_y"])
                 .sort_values("t_ms"))
        if not mouse.empty and not out.empty:
            merged = pd.merge_asof(out.sort_values("t_ms"), mouse,
                                   on="t_ms", direction="nearest")
            out["x"] = merged["mouse_x"].values
            out["y"] = merged["mouse_y"].values

    out = out.sort_values("t_ms").reset_index(drop=True)
    report = {"path": "<embedded in gaze file>", "events": len(out),
              "time_kind": "gaze_clock", "t0_utc": None,
              "span_s": round(float(out["t_ms"].max()) / 1000.0, 2) if len(out) else 0.0,
              "mapped_roles": list(out.columns), "ambiguous_roles": []}
    return ClickData(df=out, raw=ev, colmap=ClickColumnMap(),
                     time_kind="gaze_clock", t0_utc=None, report=report)


# -------------------------------------------------------- synchronisation ----

@dataclass
class SyncResult:
    method: str
    offset_ms: float          # add to click t_ms to land on the gaze clock
    scale: float
    t0_label: Optional[str]
    quality: dict
    clicks: pd.DataFrame      # clicks with t_ms expressed on the gaze clock


def sync_wall_clock(gaze: GazeData, clicks: ClickData) -> SyncResult:
    """
    Align by absolute UTC. Exact, no estimation.

    Both streams carry real timestamps, so the offset is a subtraction rather
    than a fit -- there is no drift term to estimate and no residual to report.
    """
    rec_start = recording_start_utc(gaze)
    if rec_start is None:
        raise ValueError("gaze file carries no absolute recording start time")
    if clicks.time_kind != "absolute" or clicks.t0_utc is None:
        raise ValueError("clickstream carries no absolute timestamps")

    offset_ms = (clicks.t0_utc - rec_start).total_seconds() * 1000.0

    out = clicks.df.copy()
    out["t_ms"] = out["t_ms"] + offset_ms

    gaze_end = float(gaze.df["t_ms"].max())
    inside = int(((out["t_ms"] >= 0) & (out["t_ms"] <= gaze_end)).sum())

    return SyncResult(
        method="wall_clock",
        offset_ms=offset_ms,
        scale=1.0,
        t0_label=(str(clicks.df["label"].iloc[0])
                  if "label" in clicks.df and len(clicks.df) else None),
        quality={
            "recording_start_utc": str(rec_start),
            "first_click_utc": str(clicks.t0_utc),
            "offset_s": round(offset_ms / 1000.0, 3),
            "clicks_within_recording": inside,
            "clicks_total": len(out),
            "clicks_outside": len(out) - inside,
            "exact": True,
        },
        clicks=out,
    )


def sync_anchor(gaze_click_ms: np.ndarray,
                click_ms: np.ndarray) -> tuple[float, float, dict]:
    """
    Fallback alignment when one stream has no absolute clock.

    Fits offset and scale by least squares over matched anchor pairs, and
    reports the residual so a bad alignment is visible rather than assumed.
    """
    g = np.asarray(gaze_click_ms, dtype=float)
    c = np.asarray(click_ms, dtype=float)
    n = min(len(g), len(c))
    if n < 2:
        raise ValueError("need at least two anchors")
    g, c = g[:n], c[:n]

    scale, offset = np.polyfit(c, g, 1)
    resid = g - (scale * c + offset)
    return float(offset), float(scale), {
        "anchors": n,
        "residual_rms_ms": float(np.sqrt(np.mean(resid ** 2))),
        "residual_max_ms": float(np.max(np.abs(resid))),
        "drift_ppm": float((scale - 1.0) * 1e6),
        "exact": False,
    }


# -------------------------------------------------------------- sections ----

@dataclass
class SectionConfig:
    start_pattern: str = r"initiali[sz]e"
    advance_pattern: str = r"next\s*section"
    prefix: str = "Section_"
    allow_restart: bool = False       # a repeated start marker does NOT reset


def infer_sections(clicks: pd.DataFrame,
                   config: Optional[SectionConfig] = None,
                   label_col: str = "label") -> tuple[pd.Series, dict[str, tuple[float, float]]]:
    """
    Derive section membership and boundaries from the click labels.

    The participant advances the task by clicking, so those clicks are the
    section boundaries -- no manual entry, and it generalises to every
    participant automatically.

    Returns the per-click section label and a {section: (start_ms, end_ms)}
    map, which is exactly what the hit engine needs to gate AOIs by time.
    """
    cfg = config or SectionConfig()
    if label_col not in clicks:
        raise ValueError(f"no '{label_col}' column to infer sections from")

    start_re = re.compile(cfg.start_pattern, re.I)
    adv_re = re.compile(cfg.advance_pattern, re.I)

    labels: list[str] = []
    n = 0
    started = False
    for text in clicks[label_col].astype("string").fillna(""):
        if start_re.search(text):
            # Guard against a repeated start marker silently resetting the
            # counter and collapsing later sections onto earlier ones.
            if not started or cfg.allow_restart:
                n = 1
                started = True
        elif adv_re.search(text):
            n += 1
            started = True
        labels.append(f"{cfg.prefix}{n}" if n > 0 else "PRE_TASK")

    series = pd.Series(labels, index=clicks.index, name="section")

    bounds: dict[str, tuple[float, float]] = {}
    t = clicks["t_ms"].values
    for sec in series.unique():
        if sec == "PRE_TASK":
            continue
        mask = (series == sec).values
        start = float(t[mask].min())
        after = t[t > float(t[mask].max())]
        end = float(after.min()) if len(after) else float("inf")
        bounds[sec] = (start, end)

    return series, bounds


# --------------------------------------------------------------- binning ----

def bin_gaze_to_clicks(gaze_t_ms: np.ndarray,
                       clicks: pd.DataFrame,
                       sections: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    Label each gaze sample with the click interval it falls inside.

    Every sample is tagged with the most recent preceding click, which turns
    the recording into a chain of decision episodes without needing any
    threshold or clustering rule. Samples before the first click are PRE_TASK.
    """
    t = np.asarray(gaze_t_ms, dtype=float)
    ct = clicks["t_ms"].values
    idx = np.searchsorted(ct, t, side="right") - 1
    pre = idx < 0
    idx_clipped = np.clip(idx, 0, max(len(ct) - 1, 0))

    out = pd.DataFrame(index=np.arange(len(t)))
    out["click_interval"] = np.where(pre, -1, idx_clipped)

    if "label" in clicks:
        lab = clicks["label"].astype("string").values
        out["active_click_label"] = np.where(pre, "PRE_TASK", lab[idx_clipped])
    if sections is not None:
        sec = sections.values
        out["active_section"] = np.where(pre, "PRE_TASK", sec[idx_clipped])

    # Time since the interval's opening click -- how far into this episode.
    out["t_since_click_ms"] = np.where(pre, np.nan, t - ct[idx_clipped])
    return out


def trim_pre_task(df: pd.DataFrame,
                  section_col: str = "active_section") -> pd.DataFrame:
    """Drop samples recorded before the participant began the task."""
    if section_col not in df:
        return df
    return df[df[section_col] != "PRE_TASK"]


# -------------------------------------------------------------- coverage ----

def pre_click_coverage(gaze_t_ms: np.ndarray,
                       clicks: pd.DataFrame,
                       window_ms: float = 5000.0,
                       expected_hz: Optional[float] = None) -> pd.DataFrame:
    """
    Count usable gaze samples in the window before each click.

    A click with little or no gaze behind it cannot support any claim about
    what preceded the decision. Surfacing that per click stops thin episodes
    being read as if they were solid ones.
    """
    t = np.sort(np.asarray(gaze_t_ms, dtype=float))
    rows = []
    for i, ct in enumerate(clicks["t_ms"].values):
        lo, hi = ct - window_ms, ct
        n = int(np.searchsorted(t, hi, "left") - np.searchsorted(t, lo, "left"))
        expected = (window_ms / 1000.0) * expected_hz if expected_hz else None
        rows.append({
            "click_index": i,
            "t_ms": float(ct),
            "label": (str(clicks["label"].iloc[i])
                      if "label" in clicks else None),
            "n_gaze": n,
            "expected": round(expected, 1) if expected else None,
            "coverage_pct": round(100.0 * n / expected, 1) if expected else None,
        })
    return pd.DataFrame(rows)
