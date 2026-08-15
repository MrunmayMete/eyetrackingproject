"""
Batch and cohort processing.

Runs the whole pipeline over a set of participants and writes per-participant
outputs, a combined cohort file, and a summary report.

Design rules:
  - Participants are paired by an ID PARSED FROM THE FILENAME, never by sorting
    two directory listings and zipping them. Sorted-order pairing silently
    mismatches as soon as there are ten or more participants, because
    'Recording10' sorts before 'Recording2' and every participant after that
    point is analysed against someone else's clicks.
  - One participant failing never stops the run. Failures are recorded and
    reported alongside the successes.
  - Everything the run decided is written down, so the batch is reproducible.
"""

from __future__ import annotations

import os
import re
import traceback
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from .aoi import AOI, load_aoi_key, load_aois_json, describe_aois
from .clean import CleanConfig, clean
from .clicks import (SectionConfig, bin_gaze_to_clicks, extract_embedded_clicks,
                     infer_sections, load_clicks, pre_click_coverage,
                     recording_start_utc, sync_wall_clock, trim_pre_task)
from .hits import detect_hits, hit_summary, resolve_primary
from .ingest import load_gaze

GAZE_EXTS = (".csv", ".tsv", ".txt", ".xlsx", ".xls")


@dataclass
class BatchConfig:
    gaze_dir: str
    click_dir: Optional[str] = None
    aoi_key: str = ""
    output_dir: str = "output"

    # How to pull a participant ID out of a filename. The first capture group
    # is the ID; files that do not match are reported, never silently skipped.
    id_pattern: str = r"(\d+)"

    participants: Optional[list[str]] = None   # None = whatever is found

    clean_config: CleanConfig = field(default_factory=CleanConfig)
    section_config: SectionConfig = field(default_factory=SectionConfig)

    use_embedded_clicks: bool = False          # True = clicks from the gaze file
    margin_px: float = 0.0
    primary_strategy: str = "smallest"
    pre_click_window_ms: float = 5000.0
    trim_pre_task: bool = True
    write_per_participant: bool = True


@dataclass
class ParticipantResult:
    participant: str
    ok: bool
    gaze_path: str = ""
    click_path: str = ""
    error: str = ""
    report: dict = field(default_factory=dict)
    events: Optional[pd.DataFrame] = None
    extras: dict = field(default_factory=dict)


def index_files(directory: str, pattern: str,
                exts: tuple[str, ...] = GAZE_EXTS) -> tuple[dict[str, str], list[str]]:
    """
    Map participant ID -> file path.

    Returns the mapping plus a list of files whose ID could not be parsed, so
    the caller can show them rather than pretend they were not there.
    """
    rx = re.compile(pattern)
    found: dict[str, str] = {}
    unmatched: list[str] = []
    if not os.path.isdir(directory):
        return found, unmatched

    for name in sorted(os.listdir(directory)):
        if not name.lower().endswith(exts):
            continue
        m = rx.search(os.path.splitext(name)[0])
        if not m:
            unmatched.append(name)
            continue
        pid = m.group(1) if m.groups() else m.group(0)
        path = os.path.join(directory, name)
        if pid in found:
            unmatched.append(f"{name} (duplicate id {pid})")
            continue
        found[pid] = path
    return found, unmatched


def pair_participants(cfg: BatchConfig) -> tuple[dict[str, tuple[str, Optional[str]]],
                                                 dict[str, list]]:
    """Pair gaze and click files by parsed ID and report anything unpaired."""
    gaze_files, gaze_unmatched = index_files(cfg.gaze_dir, cfg.id_pattern)
    click_files, click_unmatched = ({}, [])
    if cfg.click_dir and not cfg.use_embedded_clicks:
        click_files, click_unmatched = index_files(cfg.click_dir, cfg.id_pattern)

    ids = sorted(gaze_files, key=lambda s: (len(s), s))
    if cfg.participants is not None:
        wanted = {str(p) for p in cfg.participants}
        ids = [i for i in ids if i in wanted]

    pairs = {pid: (gaze_files[pid], click_files.get(pid)) for pid in ids}

    issues = {
        "gaze_unparsed": gaze_unmatched,
        "click_unparsed": click_unmatched,
        "gaze_without_clicks": [p for p in ids if p not in click_files
                                and not cfg.use_embedded_clicks],
        "clicks_without_gaze": [p for p in click_files if p not in gaze_files],
        "requested_but_missing": ([p for p in map(str, cfg.participants or [])
                                   if p not in gaze_files]
                                  if cfg.participants else []),
    }
    return pairs, issues


def process_participant(pid: str,
                        gaze_path: str,
                        click_path: Optional[str],
                        aois: list[AOI],
                        cfg: BatchConfig,
                        progress=None) -> ParticipantResult:
    """Run the full pipeline for one participant."""
    def step(msg: str, frac: float) -> None:
        if progress:
            progress(msg, frac)

    try:
        step("Reading the gaze recording", 0.05)
        gaze = load_gaze(gaze_path)
        step(f"Cleaning {len(gaze.df):,} samples", 0.25)
        cleaned = clean(gaze, cfg.clean_config)
        samples = cleaned.samples

        # --- clicks -------------------------------------------------------
        step("Reading clicks", 0.42)
        sync_quality: dict = {}
        if cfg.use_embedded_clicks or click_path is None:
            cdata = extract_embedded_clicks(gaze)
            clicks = cdata.df
            sync_method = "embedded (same clock)"
        else:
            cdata = load_clicks(click_path)
            if cdata.time_kind == "absolute" and recording_start_utc(gaze) is not None:
                res = sync_wall_clock(gaze, cdata)
                clicks, sync_method = res.clicks, res.method
                sync_quality = res.quality
            else:
                clicks, sync_method = cdata.df.copy(), "relative (no absolute clock)"

        # --- sections -----------------------------------------------------
        try:
            sections, bounds = infer_sections(clicks, cfg.section_config)
        except ValueError:
            sections, bounds = None, {}

        # --- hits ---------------------------------------------------------
        step(f"Testing {len(samples):,} points against {len(aois)} areas", 0.60)
        hits = detect_hits(samples["gaze_x"], samples["gaze_y"], aois,
                           margin_px=cfg.margin_px,
                           t_ms=samples["t_ms"] if bounds else None,
                           sections=bounds or None)
        primary = resolve_primary(hits, aois, cfg.primary_strategy)

        step("Mapping fixations to areas", 0.80)
        from .features import fixation_primary_aoi
        fix_primary = fixation_primary_aoi(cleaned.fixations, aois,
                                           margin_px=cfg.margin_px,
                                           sections=bounds or None,
                                           strategy=cfg.primary_strategy)

        # --- binning ------------------------------------------------------
        binned = bin_gaze_to_clicks(samples["t_ms"].values, clicks, sections)
        binned.index = samples.index

        merged = samples[["t_ms", "gaze_x", "gaze_y", "movement_type",
                          "movement_index"]].copy()
        merged["primary_aoi"] = primary.values
        merged["n_aoi"] = hits.sum(axis=1).values
        for c in binned.columns:
            merged[c] = binned[c]
        merged.insert(0, "participant", pid)

        if cfg.trim_pre_task:
            merged = trim_pre_task(merged)

        coverage = pre_click_coverage(samples["t_ms"].values, clicks,
                                      cfg.pre_click_window_ms,
                                      gaze.time_unit.sample_hz)

        report = {
            "participant": pid,
            "gaze_file": os.path.basename(gaze_path),
            "click_file": os.path.basename(click_path) if click_path else None,
            "sync_method": sync_method,
            "sync": sync_quality,
            "raw_rows": cleaned.report["raw_rows"],
            "retained_rows": cleaned.report["retained_rows"],
            "retained_pct": cleaned.report["retained_pct"],
            "fixations": cleaned.report["fixations"],
            "clicks": len(clicks),
            "sections": {k: [round(v[0], 1), (None if np.isinf(v[1]) else round(v[1], 1))]
                         for k, v in bounds.items()},
            "hits": hit_summary(hits),
            "aoi_dwell_samples": (merged["primary_aoi"].value_counts().to_dict()),
            "coverage": coverage.to_dict("records"),
            "cleaning_steps": [(s.name, s.removed, s.remaining) for s in cleaned.steps],
            "methods_paragraph": cleaned.methods_paragraph(),
        }

        step("Writing output", 0.95)
        if cfg.write_per_participant:
            os.makedirs(cfg.output_dir, exist_ok=True)
            merged.to_csv(os.path.join(cfg.output_dir,
                                       f"events_{pid}.csv"), index=False)
            clicks.to_csv(os.path.join(cfg.output_dir,
                                       f"clicks_{pid}.csv"), index=False)

        return ParticipantResult(
            pid, True, gaze_path, click_path or "", report=report, events=merged,
            extras={"fixations": cleaned.fixations, "samples": samples,
                    "fix_primary": fix_primary, "clicks": clicks,
                    "bounds": bounds, "screen": gaze.screen,
                    "sample_hz": gaze.time_unit.sample_hz, "raw": gaze.raw})

    except Exception as exc:                      # one bad file must not stop the run
        return ParticipantResult(pid, False, gaze_path, click_path or "",
                                 error=f"{type(exc).__name__}: {exc}\n"
                                       + traceback.format_exc(limit=3))


def run_batch(cfg: BatchConfig) -> dict:
    """Process every paired participant and write the cohort outputs."""
    os.makedirs(cfg.output_dir, exist_ok=True)

    aois = (load_aois_json(cfg.aoi_key) if cfg.aoi_key.lower().endswith(".aois")
            else load_aoi_key(cfg.aoi_key))

    pairs, issues = pair_participants(cfg)

    results = [process_participant(pid, gp, cp, aois, cfg)
               for pid, (gp, cp) in pairs.items()]

    ok = [r for r in results if r.ok]
    failed = [r for r in results if not r.ok]

    combined_path = None
    if ok:
        combined = pd.concat([r.events for r in ok], ignore_index=True)
        combined_path = os.path.join(cfg.output_dir, "all_participants_events.csv")
        combined.to_csv(combined_path, index=False)

    summary_path = write_summary(results, issues, describe_aois(aois), cfg)

    return {
        "processed": len(ok),
        "failed": len(failed),
        "issues": issues,
        "results": results,
        "combined_file": combined_path,
        "summary_file": summary_path,
    }


def write_summary(results: list[ParticipantResult],
                  issues: dict,
                  aoi_info: dict,
                  cfg: BatchConfig) -> str:
    """Write a plain-text report covering the whole cohort."""
    path = os.path.join(cfg.output_dir, "batch_summary.txt")
    ok = [r for r in results if r.ok]

    with open(path, "w", encoding="utf-8") as f:
        f.write("AOI ANALYSIS - BATCH SUMMARY\n")
        f.write("=" * 68 + "\n\n")
        f.write(f"Gaze directory   : {cfg.gaze_dir}\n")
        f.write(f"Click directory  : {cfg.click_dir or '(embedded in gaze files)'}\n")
        f.write(f"AOI key          : {cfg.aoi_key}\n")
        f.write(f"Participants     : {len(ok)} processed, "
                f"{len(results) - len(ok)} failed\n\n")

        f.write(f"AOIs loaded      : {aoi_info.get('count', 0)} "
                f"({aoi_info.get('rectangles', 0)} rectangular, "
                f"{aoi_info.get('polygons', 0)} polygonal, "
                f"{aoi_info.get('dynamic', 0)} dynamic)\n")
        if aoi_info.get("merged_ids"):
            f.write(f"Merged duplicates: {len(aoi_info['merged_ids'])} IDs shared "
                    f"geometry and were counted once\n")
        f.write("\n")

        for key, label in [("gaze_unparsed", "Gaze files with unreadable ID"),
                           ("click_unparsed", "Click files with unreadable ID"),
                           ("gaze_without_clicks", "Gaze without matching clicks"),
                           ("clicks_without_gaze", "Clicks without matching gaze"),
                           ("requested_but_missing", "Requested but not found")]:
            if issues.get(key):
                f.write(f"  ! {label}: {issues[key]}\n")
        f.write("\n")

        for r in results:
            f.write("=" * 68 + "\n")
            f.write(f"  PARTICIPANT {r.participant}\n")
            f.write("=" * 68 + "\n")
            if not r.ok:
                f.write(f"  FAILED - {r.error.splitlines()[0]}\n\n")
                continue

            rep = r.report
            f.write(f"  Gaze file        : {rep['gaze_file']}\n")
            f.write(f"  Click file       : {rep['click_file'] or '(embedded)'}\n")
            f.write(f"  Synchronisation  : {rep['sync_method']}\n")
            if rep["sync"]:
                f.write(f"    offset         : {rep['sync'].get('offset_s')} s\n")
                f.write(f"    clicks in range: "
                        f"{rep['sync'].get('clicks_within_recording')} / "
                        f"{rep['sync'].get('clicks_total')}\n")
            f.write(f"  Samples retained : {rep['retained_rows']:,} / "
                    f"{rep['raw_rows']:,} ({rep['retained_pct']:.1f}%)\n")
            f.write(f"  Fixations        : {rep['fixations']:,}\n")
            f.write(f"  Click events     : {rep['clicks']}\n\n")

            if rep["sections"]:
                f.write("  Section boundaries (ms):\n")
                for sec, (a, b) in rep["sections"].items():
                    f.write(f"    {sec:<12} {a:>10.0f} -> "
                            f"{'end' if b is None else format(b, '.0f')}\n")
                f.write("\n")

            h = rep["hits"]
            f.write(f"  Gaze in an AOI   : {h['in_any_aoi']:,} ({h['pct_any']}%)\n")
            f.write(f"  Multi-AOI points : {h['in_multiple']:,} "
                    f"(max {h['max_simultaneous']} at once)\n\n")

            thin = [c for c in rep["coverage"]
                    if c["coverage_pct"] is not None and c["coverage_pct"] < 50]
            if thin:
                f.write(f"  ! {len(thin)} click(s) have under 50% gaze coverage in "
                        f"the preceding {cfg.pre_click_window_ms/1000:.0f} s:\n")
                for c in thin:
                    f.write(f"      [{c['click_index']}] {str(c['label'])[:34]:<34} "
                            f"{c['coverage_pct']:>5.1f}%\n")
                f.write("\n")

            f.write("  " + rep["methods_paragraph"] + "\n\n")

    return path
