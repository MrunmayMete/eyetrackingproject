"""Runtime health checks for the app's manual testing profile."""

from __future__ import annotations

import csv
import os
from typing import Any, Iterable


def _check(
    check_id: str,
    title: str,
    component: str,
    status: str,
    detail: str,
    category: str,
    recommendation: str = "",
) -> dict[str, str]:
    return {
        "id": check_id,
        "title": title,
        "component": component,
        "status": status,
        "detail": detail,
        "category": category,
        "recommendation": recommendation,
    }


def inspect_health(inspection: dict[str, Any]) -> list[dict[str, str]]:
    checks = [
        _check(
            "api-inspect",
            "File inspection request",
            "FastAPI / inspection API",
            "passed",
            "The local API returned an inspection result.",
            "app",
        )
    ]

    gaze = inspection.get("gaze")
    if not gaze:
        checks.append(_check(
            "gaze-read", "Gaze file parsed", "core.ingest.load_gaze", "failed",
            "No gaze inspection result was returned.", "input",
            "Select a supported gaze file and retry.",
        ))
    else:
        report = gaze.get("report", {})
        rows = report.get("rows", 0)
        if rows > 0:
            checks.append(_check(
                "gaze-read", "Gaze file parsed", "core.ingest.load_gaze", "passed",
                f"Read {rows:,} rows and {report.get('source_columns', 0)} columns.",
                "data",
            ))
        else:
            checks.append(_check(
                "gaze-read", "Gaze file parsed", "core.ingest.load_gaze", "failed",
                "The gaze file contains no data rows.", "input",
                "Check that the selected file is the recording export and is not empty.",
            ))

        missing = gaze.get("missing", [])
        if missing:
            checks.append(_check(
                "required-columns", "Required gaze columns detected",
                "core.ingest column detection", "failed",
                f"Could not identify: {', '.join(missing)}.", "input",
                "Check the source headers and confirm that timestamp and both gaze coordinates are present.",
            ))
        elif gaze.get("ambiguous"):
            checks.append(_check(
                "required-columns", "Gaze column detection",
                "core.ingest column detection", "warning",
                "Close column matches need review: " + ", ".join(gaze["ambiguous"]) + ".",
                "input",
                "Verify that the detected columns correspond to the intended gaze fields.",
            ))
        else:
            checks.append(_check(
                "required-columns", "Required gaze columns detected",
                "core.ingest column detection", "passed",
                "Timestamp and gaze coordinate columns were detected without ambiguity.",
                "data",
            ))

        confidence = report.get("time_confidence", "unknown")
        if confidence == "high":
            checks.append(_check(
                "timestamp-unit", "Timestamp unit inference",
                "core.ingest time-unit inference", "passed",
                f"Interpreted timestamps as {report.get('time_unit', 'unknown')} with high confidence.",
                "data",
            ))
        else:
            checks.append(_check(
                "timestamp-unit", "Timestamp unit inference",
                "core.ingest time-unit inference", "warning",
                f"Confidence is {confidence}; {report.get('time_reason', 'the unit could not be confirmed confidently')}.",
                "input",
                "Verify the inferred duration and sampling rate against the recording.",
            ))

    aoi = inspection.get("aoi")
    aoi_count = aoi.get("count", 0) if aoi else 0
    checks.append(_check(
        "aoi-read",
        "AOI geometry loaded",
        "core.aoi.load_aoi_key / load_aois_json",
        "passed" if aoi_count > 0 else "failed",
        f"Loaded {aoi_count} AOIs." if aoi_count else "No usable AOI geometry was found.",
        "data" if aoi_count else "input",
        "" if aoi_count else "Check the AOI file format and ensure regions have valid polygon vertices.",
    ))

    clicks = inspection.get("clicks")
    if clicks is None:
        checks.append(_check(
            "click-input", "Clickstream available",
            "core.clicks ingestion", "skipped",
            "No separate clickstream was selected; embedded clicks are checked during analysis.",
            "input",
        ))
    else:
        event_count = clicks.get("report", {}).get("events", 0)
        checks.append(_check(
            "click-input", "Clickstream parsed",
            "core.clicks.load_clicks",
            "passed" if event_count > 0 else "warning",
            f"Read {event_count} click events.",
            "data" if event_count else "input",
            "" if event_count else "Check that the selected file contains click rows and a usable timestamp column.",
        ))
    return checks


def _check_csv_output(path: str, required_columns: Iterable[str]) -> tuple[bool, str]:
    if not os.path.isfile(path):
        return False, f"Expected output was not created: {os.path.basename(path)}."
    if os.path.getsize(path) == 0:
        return False, f"Output file is empty: {os.path.basename(path)}."
    try:
        with open(path, newline="", encoding="utf-8-sig") as file:
            header = next(csv.reader(file), [])
    except (OSError, UnicodeError, csv.Error) as exc:
        return False, f"Could not read {os.path.basename(path)}: {exc}"
    missing = sorted(set(required_columns) - set(header))
    if missing:
        return False, f"{os.path.basename(path)} is missing expected columns: {', '.join(missing)}."
    return True, f"{os.path.basename(path)} exists and has the expected columns."


def analysis_health(
    report: dict[str, Any],
    output_dir: str,
    requested_features: Iterable[str] = (),
) -> list[dict[str, str]]:
    checks = [_check(
        "analysis-returned",
        "Analysis pipeline completed",
        "core.batch.process_participant",
        "passed",
        "The analysis pipeline returned a participant report.",
        "app",
    )]

    raw_rows = int(report.get("raw_rows", 0) or 0)
    retained = int(report.get("retained_rows", 0) or 0)
    if raw_rows <= 0 or retained < 0 or retained > raw_rows:
        checks.append(_check(
            "cleaning-counts", "Cleaning row counts are consistent",
            "core.clean.clean", "failed",
            f"Received {retained} retained rows from {raw_rows} raw rows.",
            "app",
            "Inspect the cleaning report and server traceback for an invalid count.",
        ))
    elif retained == 0:
        checks.append(_check(
            "cleaning-counts", "Samples remain after cleaning",
            "core.clean.clean", "failed",
            f"All {raw_rows:,} gaze samples were excluded.", "input",
            "Review the cleaning filters and the recording's validity, stimulus, and movement columns.",
        ))
    else:
        checks.append(_check(
            "cleaning-counts", "Cleaning row counts are consistent",
            "core.clean.clean", "passed",
            f"{retained:,} of {raw_rows:,} samples remain ({report.get('retained_pct', 0)}%).",
            "data",
        ))

    fixations = int(report.get("fixations", 0) or 0)
    checks.append(_check(
        "fixations", "Fixation derivation",
        "core.clean._derive_fixations",
        "passed" if fixations > 0 else "warning",
        f"Derived {fixations:,} fixations." if fixations else "No fixations were derived.",
        "data",
        "" if fixations else "Verify that the export includes fixation type and index columns.",
    ))

    click_count = int(report.get("clicks", 0) or 0)
    checks.append(_check(
        "clicks", "Click events available",
        "core.clicks ingestion and synchronization",
        "passed" if click_count > 0 else "warning",
        f"Analysis used {click_count} click events.",
        "data",
        "" if click_count else "If this task uses clicks, check the clickstream or embedded mouse-event columns.",
    ))

    sections = report.get("sections", {}) or {}
    checks.append(_check(
        "sections", "Task sections inferred",
        "core.clicks.infer_sections",
        "passed" if sections else "warning",
        f"Inferred {len(sections)} section boundaries." if sections else "No section boundaries were inferred.",
        "data",
        "" if sections else "If the task has sections, verify click labels and the start/advance patterns.",
    ))

    hits = report.get("hits", {}) or {}
    in_any = int(hits.get("in_any_aoi", 0) or 0)
    checks.append(_check(
        "aoi-hits", "Gaze-to-AOI matching",
        "core.hits.detect_hits",
        "passed" if in_any > 0 else "warning",
        f"{in_any:,} gaze samples landed in an AOI ({hits.get('pct_any', 0)}%)."
        if in_any else "No gaze samples landed in any AOI.",
        "data",
        "" if in_any else "Check AOI coordinates, screen dimensions, and gaze coordinate mapping.",
    ))
    max_overlap = int(hits.get("max_simultaneous", 0) or 0)
    if max_overlap > 2:
        checks.append(_check(
            "aoi-overlap", "AOI overlap diagnostic",
            "core.hits.detect_hits / section gating", "warning",
            f"A gaze point matched up to {max_overlap} AOIs simultaneously.",
            "data",
            "Verify section boundaries and AOI geometry; overlapping regions may be intentional.",
        ))
    else:
        checks.append(_check(
            "aoi-overlap", "AOI overlap diagnostic",
            "core.hits.detect_hits / section gating", "passed",
            f"Maximum simultaneous AOI matches: {max_overlap}.",
            "data",
        ))

    events_path = os.path.join(output_dir, f"events_{report.get('participant', '1')}.csv")
    events_ok, events_detail = _check_csv_output(
        events_path, ("participant", "t_ms", "gaze_x", "gaze_y", "primary_aoi", "n_aoi"))
    checks.append(_check(
        "events-output", "Events CSV written and readable",
        "core.batch.process_participant output", "passed" if events_ok else "failed",
        events_detail, "output" if events_ok else "app",
        "" if events_ok else "Check output-folder permissions and the server traceback.",
    ))
    clicks_path = os.path.join(output_dir, f"clicks_{report.get('participant', '1')}.csv")
    clicks_ok, clicks_detail = _check_csv_output(clicks_path, ("t_ms",))
    checks.append(_check(
        "clicks-output", "Clicks CSV written and readable",
        "core.batch.process_participant output", "passed" if clicks_ok else "failed",
        clicks_detail, "output" if clicks_ok else "app",
        "" if clicks_ok else "Check output-folder permissions and the server traceback.",
    ))

    feature_ids = list(requested_features)
    if feature_ids:
        values = report.get("features", {}) or {}
        skipped = report.get("features_skipped", {}) or {}
        grouped_features = set()
        if "aoi_table" in values:
            grouped_features.update({
                "aoi_dwell_time", "aoi_fix_count", "aoi_dwell_pct",
                "aoi_ttff", "aoi_revisits", "aoi_visit_duration_mean",
                "aoi_first_fix_duration", "aoi_area_normalised_dwell",
            })
        if "episodes" in values:
            grouped_features.update({
                "response_time", "dwell_before_commit", "last_aoi_before_click",
                "unviewed_options", "correct_vs_incorrect_dwell", "click_revision",
            })
        unaccounted = [feature for feature in feature_ids
                       if feature not in values and feature not in skipped
                       and feature not in grouped_features]
        if unaccounted:
            status, category = "failed", "app"
            detail = "Requested features were neither returned nor marked skipped: " + ", ".join(unaccounted[:8]) + "."
            recommendation = "Check core.features.compute and the feature catalogue IDs."
        elif skipped:
            status, category = "warning", "data"
            detail = f"{len(skipped)} requested feature(s) were skipped with a reason."
            recommendation = "Review the skipped-feature reasons and the input fields each feature requires."
        else:
            status, category = "passed", "app"
            detail = f"All {len(feature_ids)} requested feature(s) returned values."
            recommendation = ""
        checks.append(_check(
            "feature-computation", "Requested feature computation",
            "core.features.compute", status, detail, category, recommendation,
        ))
    return checks


def batch_health(result: dict[str, Any]) -> list[dict[str, str]]:
    processed = int(result.get("processed", 0) or 0)
    failed = int(result.get("failed", 0) or 0)
    checks = [_check(
        "batch-processing",
        "Cohort processing",
        "core.batch.run_batch",
        "passed" if processed > 0 else "failed",
        f"{processed} participant(s) processed; {failed} failed.",
        "data" if processed > 0 else "input",
        "" if processed > 0 else "Check the gaze folder, AOI key, and participant ID pattern.",
    )]
    if failed:
        checks.append(_check(
            "batch-failures",
            "Participant failures recorded",
            "core.batch.process_participant",
            "warning",
            f"{failed} participant(s) failed; individual errors are included in the cohort results.",
            "data",
            "Review the affected participant rows and their error messages.",
        ))

    combined_path = result.get("combined_file")
    if processed and combined_path:
        combined_ok, detail = _check_csv_output(
            combined_path, ("participant", "t_ms", "gaze_x", "gaze_y"))
        checks.append(_check(
            "batch-output", "Combined cohort output",
            "core.batch.run_batch output", "passed" if combined_ok else "failed",
            detail, "output" if combined_ok else "app",
            "" if combined_ok else "Check the output folder and write permissions.",
        ))
    return checks
