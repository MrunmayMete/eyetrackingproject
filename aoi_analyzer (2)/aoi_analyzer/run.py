#!/usr/bin/env python3
"""
Command-line entry point.

    python run.py inspect  <gaze-file>              what did the detector find?
    python run.py single   <gaze> <aoi-key> [opts]  one participant
    python run.py batch    <gaze-dir> <aoi-key>     a whole cohort

Run any subcommand with -h for its options.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

from core.aoi import describe_aois, load_aoi_key, load_aois_json
from core.batch import BatchConfig, ParticipantResult, process_participant, run_batch
from core.clean import CleanConfig
from core.clicks import SectionConfig, detect_click_columns, load_clicks
from core.ingest import detect_columns, load_gaze


def _load_aois(path: str):
    return (load_aois_json(path) if path.lower().endswith(".aois")
            else load_aoi_key(path))


# ------------------------------------------------------------- inspect ----

def cmd_inspect(args) -> int:
    """Show what the detector proposes, without processing anything."""
    print(f"\nFile: {args.gaze}\n" + "-" * 64)

    gaze = load_gaze(args.gaze, strict=False)
    rep = gaze.report

    print(f"  rows              : {rep['rows']:,}")
    print(f"  source columns    : {rep['source_columns']}")
    print(f"  timestamp unit    : {rep['time_unit']}  ({rep['time_confidence']} confidence)")
    print(f"    reason          : {rep['time_reason']}")
    print(f"  sampling rate     : {rep['sample_hz']} Hz")
    print(f"  duration          : {rep['duration_s']} s")
    print(f"  screen            : {rep['screen']}")

    print("\n  Column mapping:")
    for role, col in sorted(gaze.colmap.chosen.items()):
        flag = "  <-- AMBIGUOUS" if role in gaze.colmap.ambiguous else ""
        print(f"    {role:<16} {col or '(not found)'}{flag}")

    if gaze.colmap.ambiguous:
        print("\n  Ambiguous roles have close-scoring alternatives:")
        for role in gaze.colmap.ambiguous:
            alts = ", ".join(f"{c.column} ({c.score})"
                             for c in gaze.colmap.candidates[role][:3])
            print(f"    {role}: {alts}")
    if gaze.colmap.missing_required:
        print(f"\n  MISSING REQUIRED: {', '.join(gaze.colmap.missing_required)}")

    if args.clicks:
        cd = load_clicks(args.clicks, strict=False)
        print(f"\n  Clickstream: {args.clicks}")
        print(f"    events          : {cd.report['events']}")
        print(f"    time kind       : {cd.time_kind}")
        for role, col in sorted(cd.colmap.chosen.items()):
            print(f"    {role:<16} {col or '(not found)'}")

    if args.aoi:
        info = describe_aois(_load_aois(args.aoi))
        print(f"\n  AOI key: {args.aoi}")
        for k in ("count", "sections", "rectangles", "polygons", "dynamic"):
            print(f"    {k:<16} {info.get(k)}")
        if info.get("merged_ids"):
            print(f"    merged IDs      : {list(info['merged_ids'])}")
    print()
    return 0


# -------------------------------------------------------------- single ----

def cmd_single(args) -> int:
    """Process one participant."""
    cfg = BatchConfig(
        gaze_dir=os.path.dirname(args.gaze) or ".",
        click_dir=os.path.dirname(args.clicks) if args.clicks else None,
        aoi_key=args.aoi,
        output_dir=args.out,
        use_embedded_clicks=args.embedded_clicks,
        margin_px=args.margin,
        primary_strategy=args.primary,
        trim_pre_task=not args.keep_pre_task,
        clean_config=CleanConfig(
            require_both_eyes=args.both_eyes,
            check_bounds=not args.no_bounds_check,
        ),
        section_config=SectionConfig(
            start_pattern=args.section_start,
            advance_pattern=args.section_advance,
        ),
    )

    aois = _load_aois(args.aoi)
    res = process_participant(args.participant, args.gaze, args.clicks, aois, cfg)

    if not res.ok:
        print(f"FAILED: {res.error}", file=sys.stderr)
        return 1

    rep = res.report
    print(f"\nParticipant {res.participant}\n" + "-" * 64)
    print(f"  retained       : {rep['retained_rows']:,} / {rep['raw_rows']:,} "
          f"({rep['retained_pct']:.1f}%)")
    print(f"  fixations      : {rep['fixations']:,}")
    print(f"  clicks         : {rep['clicks']}  ({rep['sync_method']})")
    if rep["sections"]:
        print("  sections       :")
        for s, (a, b) in rep["sections"].items():
            print(f"      {s:<12} {a:>9.0f} -> {'end' if b is None else f'{b:.0f}'} ms")
    h = rep["hits"]
    print(f"  gaze in AOI    : {h['in_any_aoi']:,} ({h['pct_any']}%)")
    print(f"  multi-AOI      : {h['in_multiple']:,} (max {h['max_simultaneous']})")

    thin = [c for c in rep["coverage"]
            if c["coverage_pct"] is not None and c["coverage_pct"] < 50]
    if thin:
        print(f"\n  WARNING: {len(thin)} click(s) have under 50% gaze coverage "
              f"in the 5 s before them:")
        for c in thin:
            print(f"      [{c['click_index']}] {str(c['label'])[:32]:<32} "
                  f"{c['coverage_pct']:>5.1f}%")

    print("\n  Top AOIs by sample count:")
    for k, v in list(rep["aoi_dwell_samples"].items())[:10]:
        print(f"      {str(k):<16} {v:,}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"report_{res.participant}.json"), "w") as f:
        json.dump(rep, f, indent=2, default=str)
    print(f"\n  Written to {args.out}/\n")
    return 0


# --------------------------------------------------------------- batch ----

def cmd_batch(args) -> int:
    """Process a directory of participants."""
    cfg = BatchConfig(
        gaze_dir=args.gaze_dir,
        click_dir=args.click_dir,
        aoi_key=args.aoi,
        output_dir=args.out,
        id_pattern=args.id_pattern,
        participants=args.participants,
        use_embedded_clicks=args.embedded_clicks,
        margin_px=args.margin,
        primary_strategy=args.primary,
        trim_pre_task=not args.keep_pre_task,
        clean_config=CleanConfig(
            require_both_eyes=args.both_eyes,
            check_bounds=not args.no_bounds_check,
        ),
        section_config=SectionConfig(
            start_pattern=args.section_start,
            advance_pattern=args.section_advance,
        ),
    )

    result = run_batch(cfg)

    print(f"\nProcessed {result['processed']}, failed {result['failed']}")
    for key, label in [("gaze_unparsed", "gaze files with unreadable ID"),
                       ("click_unparsed", "click files with unreadable ID"),
                       ("gaze_without_clicks", "gaze without matching clicks"),
                       ("clicks_without_gaze", "clicks without matching gaze"),
                       ("requested_but_missing", "requested but not found")]:
        if result["issues"].get(key):
            print(f"  ! {label}: {result['issues'][key]}")

    for r in result["results"]:
        if not r.ok:
            print(f"  FAILED P{r.participant}: {r.error.splitlines()[0]}")

    print(f"\n  summary : {result['summary_file']}")
    if result["combined_file"]:
        print(f"  combined: {result['combined_file']}")
    print()
    return 0 if result["processed"] else 1


# ---------------------------------------------------------------- main ----

def _shared(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", default="output", help="output directory")
    p.add_argument("--margin", type=float, default=0.0,
                   help="expand AOIs by N px for tracker error")
    p.add_argument("--primary", default="smallest",
                   choices=["smallest", "largest", "priority", "none"],
                   help="how to pick one AOI when several contain a point")
    p.add_argument("--embedded-clicks", action="store_true",
                   help="take clicks from the gaze file's own mouse events")
    p.add_argument("--both-eyes", action="store_true",
                   help="require BOTH eyes valid (default: either)")
    p.add_argument("--no-bounds-check", action="store_true",
                   help="keep gaze outside the screen rectangle")
    p.add_argument("--keep-pre-task", action="store_true",
                   help="keep gaze recorded before the first click")
    p.add_argument("--section-start", default=r"initiali[sz]e",
                   help="regex marking the first section")
    p.add_argument("--section-advance", default=r"next\s*section",
                   help="regex marking a section advance")


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="run.py", description="Eye-gaze AOI analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("inspect", help="show detected columns, no processing")
    p1.add_argument("gaze")
    p1.add_argument("--clicks")
    p1.add_argument("--aoi")
    p1.set_defaults(func=cmd_inspect)

    p2 = sub.add_parser("single", help="process one participant")
    p2.add_argument("gaze")
    p2.add_argument("aoi")
    p2.add_argument("--clicks")
    p2.add_argument("--participant", default="1")
    _shared(p2)
    p2.set_defaults(func=cmd_single)

    p3 = sub.add_parser("batch", help="process a directory of participants")
    p3.add_argument("gaze_dir")
    p3.add_argument("aoi")
    p3.add_argument("--click-dir")
    p3.add_argument("--id-pattern", default=r"(\d+)",
                    help="regex whose first group is the participant ID")
    p3.add_argument("--participants", nargs="*",
                    help="only these IDs")
    _shared(p3)
    p3.set_defaults(func=cmd_batch)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
