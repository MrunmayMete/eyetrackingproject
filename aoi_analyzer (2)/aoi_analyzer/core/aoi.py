"""
Feature 3 - AOI model and importers.

Two ways in:
  load_aoi_key(csv)    - the flat key-file format (ID, Role, Section, Vertices)
  load_aois_json(.aois) - Tobii Pro Lab's native AOI export

Design rules:
  - Polygons keep ALL their vertices. The earlier pipeline truncated to
    vertices[:4], which silently converted every shape into a quadrilateral.
    That truncation is the whole reason the project was locked to rectangles.
  - Keyframes are preserved, not discarded. An AOI that moves or appears part
    way through the recording is represented as a series of timed shapes, and
    its geometry at time t is interpolated between them.
  - Rows sharing an ID AND identical geometry are ONE region with several
    semantic links, not several regions. Merging them prevents dwell being
    counted two or three times over.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from matplotlib.path import Path


# ----------------------------------------------------------------- model ----

@dataclass
class KeyFrame:
    """One timed shape for an AOI."""
    t_ms: float
    vertices: np.ndarray          # (N, 2)
    active: bool = True

    @property
    def path(self) -> Path:
        return Path(self.vertices, closed=True)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        v = self.vertices
        return (v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max())

    @property
    def area(self) -> float:
        return _polygon_area(self.vertices)


@dataclass
class AOI:
    """
    One area of interest.

    Static AOIs have a single keyframe at t=0. Dynamic AOIs have several, and
    their shape at any time is interpolated between the bracketing pair.
    """
    aoi_id: str
    keyframes: list[KeyFrame] = field(default_factory=list)
    role: str = ""
    section: str = ""
    meaning: str = ""
    associations: list[str] = field(default_factory=list)
    color: Optional[tuple[int, int, int]] = None

    # ---- static convenience accessors (first keyframe) ----
    @property
    def is_dynamic(self) -> bool:
        return len(self.keyframes) > 1

    @property
    def vertices(self) -> np.ndarray:
        return self.keyframes[0].vertices

    @property
    def path(self) -> Path:
        return self.keyframes[0].path

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return self.keyframes[0].bbox

    @property
    def area(self) -> float:
        return self.keyframes[0].area

    @property
    def n_vertices(self) -> int:
        return len(self.keyframes[0].vertices)

    @property
    def is_rectangle(self) -> bool:
        """True when the shape is an axis-aligned box within 0.5 px."""
        v = self.keyframes[0].vertices
        if len(v) != 4:
            return False
        xs, ys = np.unique(np.round(v[:, 0], 1)), np.unique(np.round(v[:, 1], 1))
        return len(xs) == 2 and len(ys) == 2

    @property
    def hex_color(self) -> Optional[str]:
        if self.color is None:
            return None
        return "#%02x%02x%02x" % self.color

    def active_span(self) -> tuple[float, float]:
        """Time range over which this AOI has any active keyframe."""
        act = [k.t_ms for k in self.keyframes if k.active]
        return (min(act), max(act)) if act else (np.inf, -np.inf)

    def shape_at(self, t_ms: float) -> Optional[np.ndarray]:
        """
        Geometry at time t, linearly interpolated between keyframes.

        Returns None when the AOI is not active at t. Interpolation requires
        both bracketing keyframes to have the same vertex count -- when they
        do not, the earlier shape is held rather than inventing a morph.
        """
        kfs = self.keyframes
        if not kfs:
            return None
        if len(kfs) == 1:
            return kfs[0].vertices if kfs[0].active else None

        if t_ms <= kfs[0].t_ms:
            return kfs[0].vertices if kfs[0].active else None
        if t_ms >= kfs[-1].t_ms:
            return kfs[-1].vertices if kfs[-1].active else None

        i = int(np.searchsorted([k.t_ms for k in kfs], t_ms, side="right")) - 1
        a, b = kfs[i], kfs[min(i + 1, len(kfs) - 1)]

        if not a.active:
            return None
        if a.vertices.shape != b.vertices.shape or not b.active:
            return a.vertices

        span = b.t_ms - a.t_ms
        if span <= 0:
            return a.vertices
        f = (t_ms - a.t_ms) / span
        return a.vertices + f * (b.vertices - a.vertices)

    def path_at(self, t_ms: float) -> Optional[Path]:
        v = self.shape_at(t_ms)
        return Path(v, closed=True) if v is not None else None


# ------------------------------------------------------------- geometry ----

def _polygon_area(v: np.ndarray) -> float:
    x, y = v[:, 0], v[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def _parse_vertices(row: pd.Series) -> Optional[np.ndarray]:
    """
    Read a polygon from a key-file row.

    Prefers the free-form 'Vertices' string, which has no vertex ceiling, and
    falls back to numbered x1..y32 columns. No truncation at four points.
    """
    v = row.get("Vertices")
    if isinstance(v, str) and v.strip():
        nums = [float(n) for n in v.replace(";", ",").split(",") if n.strip()]
        if len(nums) >= 6 and len(nums) % 2 == 0:
            return np.array(nums, dtype=float).reshape(-1, 2)

    pts = []
    for i in range(1, 33):
        xk, yk = f"x{i}", f"y{i}"
        if xk in row.index and yk in row.index and pd.notna(row[xk]) and pd.notna(row[yk]):
            pts.append((float(row[xk]), float(row[yk])))
        elif pts:
            break
    return np.array(pts, dtype=float) if len(pts) >= 3 else None


# --------------------------------------------------------- CSV key file ----

def load_aoi_key(path: str) -> list[AOI]:
    """Parse a flat AOI key CSV (or Excel) into AOI objects."""
    df = (pd.read_excel(path) if str(path).lower().endswith((".xlsx", ".xls"))
          else pd.read_csv(path))

    aois: list[AOI] = []
    seen: dict[tuple, AOI] = {}

    for _, row in df.iterrows():
        verts = _parse_vertices(row)
        if verts is None or len(verts) < 3:
            continue

        aoi_id = str(row["ID"]).strip()
        geom_key = (aoi_id, tuple(np.round(verts.ravel(), 3)))
        assoc = str(row.get("Description / Association", "")).strip()

        if geom_key in seen:
            # Same ID, same shape -> one region carrying several meanings.
            if assoc:
                seen[geom_key].associations.append(assoc)
            continue

        aoi = AOI(
            aoi_id=aoi_id,
            keyframes=[KeyFrame(t_ms=0.0, vertices=verts, active=True)],
            role=str(row.get("Role", "")).strip().lower(),   # normalises case bug
            section=str(row.get("Section ID", "")).strip(),
            meaning=str(row.get("Full Form / Meaning", "")).strip(),
            associations=[assoc] if assoc else [],
        )
        seen[geom_key] = aoi
        aois.append(aoi)

    return aois


# -------------------------------------------------------- .aois importer ----

def load_aois_json(path: str,
                   section_map: Optional[dict[str, str]] = None) -> list[AOI]:
    """
    Import Tobii Pro Lab's native .aois export.

    Structure: {"Aois": [{"Name", "Red","Green","Blue", "KeyFrames":[
                  {"IsActive", "Seconds", "Vertices":[{"X","Y"}, ...]}]}]}

    Every vertex is kept and every keyframe is kept, so polygons stay polygons
    and moving AOIs stay moving. 'Seconds' is converted to ms at import so the
    whole pipeline speaks one time unit.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    aois: list[AOI] = []

    for entry in data.get("Aois", []):
        name = str(entry.get("Name", "")).strip()

        color = None
        if all(k in entry for k in ("Red", "Green", "Blue")):
            try:
                color = (int(entry["Red"]), int(entry["Green"]), int(entry["Blue"]))
            except (TypeError, ValueError):
                color = None

        kfs: list[KeyFrame] = []
        for kf in entry.get("KeyFrames", []):
            verts = [(float(v.get("X", 0.0)), float(v.get("Y", 0.0)))
                     for v in kf.get("Vertices", [])]
            if len(verts) < 3:
                continue
            kfs.append(KeyFrame(
                t_ms=float(kf.get("Seconds", 0.0)) * 1000.0,
                vertices=np.array(verts, dtype=float),
                active=bool(kf.get("IsActive", True)),
            ))

        if not kfs:
            continue

        kfs.sort(key=lambda k: k.t_ms)
        aois.append(AOI(
            aoi_id=name,
            keyframes=kfs,
            section=(section_map or {}).get(name, ""),
            color=color,
        ))

    return aois


# ------------------------------------------------------------- reporting ----

def describe_aois(aois: list[AOI]) -> dict:
    """Summary of a loaded AOI set, for the confirmation screen."""
    if not aois:
        return {"count": 0}

    verts = [a.n_vertices for a in aois]
    all_v = np.vstack([a.vertices for a in aois])
    dynamic = [a for a in aois if a.is_dynamic]

    return {
        "count": len(aois),
        "sections": sorted({a.section for a in aois if a.section}),
        "per_section": pd.Series([a.section for a in aois]).value_counts().to_dict(),
        "roles": pd.Series([a.role for a in aois if a.role]).value_counts().to_dict(),
        "rectangles": sum(a.is_rectangle for a in aois),
        "polygons": sum(not a.is_rectangle for a in aois),
        "vertices_min": int(min(verts)),
        "vertices_max": int(max(verts)),
        "dynamic": len(dynamic),
        "keyframes_max": max(len(a.keyframes) for a in aois),
        "merged_ids": {a.aoi_id: a.associations
                       for a in aois if len(a.associations) > 1},
        "extent": {
            "x": (float(all_v[:, 0].min()), float(all_v[:, 0].max())),
            "y": (float(all_v[:, 1].min()), float(all_v[:, 1].max())),
        },
        "with_color": sum(a.color is not None for a in aois),
    }
