import csv
import tempfile
import unittest
from pathlib import Path

from core.health import analysis_health, batch_health, inspect_health


class InspectHealthTests(unittest.TestCase):
    def test_missing_required_columns_identifies_ingest_component(self):
        checks = inspect_health({
            "gaze": {
                "report": {
                    "rows": 10,
                    "source_columns": 2,
                    "time_confidence": "high",
                    "time_unit": "ms",
                },
                "missing": ["gaze_x", "gaze_y"],
                "ambiguous": [],
            },
            "aoi": {"count": 1},
        })

        required = next(item for item in checks if item["id"] == "required-columns")
        self.assertEqual(required["status"], "failed")
        self.assertIn("core.ingest", required["component"])
        self.assertEqual(required["category"], "input")

    def test_empty_aoi_and_low_time_confidence_are_reported_separately(self):
        checks = inspect_health({
            "gaze": {
                "report": {
                    "rows": 10,
                    "source_columns": 4,
                    "time_confidence": "low",
                    "time_unit": "unknown",
                    "time_reason": "irregular intervals",
                },
                "missing": [],
                "ambiguous": [],
            },
            "aoi": {"count": 0},
        })

        by_id = {item["id"]: item for item in checks}
        self.assertEqual(by_id["timestamp-unit"]["status"], "warning")
        self.assertEqual(by_id["aoi-read"]["status"], "failed")
        self.assertEqual(by_id["click-input"]["status"], "skipped")


class AnalysisHealthTests(unittest.TestCase):
    def test_grouped_feature_outputs_are_accounted_for(self):
        checks = analysis_health(
            {
                "participant": "1",
                "features": {"aoi_table": [], "episodes": []},
            },
            "unused-output-folder",
            ["aoi_dwell_time", "response_time"],
        )

        feature_check = next(item for item in checks if item["id"] == "feature-computation")
        self.assertEqual(feature_check["status"], "passed")

    def test_valid_report_and_csv_pass_component_checks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            events_path = Path(temp_dir) / "events_1.csv"
            with events_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow([
                    "participant", "t_ms", "gaze_x", "gaze_y",
                    "primary_aoi", "n_aoi",
                ])
                writer.writerow(["1", 0, 10, 20, "aoi-1", 1])
            with (Path(temp_dir) / "clicks_1.csv").open("w", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow(["t_ms", "label"])

            checks = analysis_health(
                {
                    "participant": "1",
                    "raw_rows": 10,
                    "retained_rows": 8,
                    "retained_pct": 80,
                    "fixations": 2,
                    "clicks": 1,
                    "sections": {"1": [0, None]},
                    "hits": {"in_any_aoi": 5, "pct_any": 62.5, "max_simultaneous": 1},
                    "features": {"fix_count_total": 2},
                },
                temp_dir,
                ["fix_count_total"],
            )

        statuses = {item["id"]: item["status"] for item in checks}
        self.assertEqual(statuses["cleaning-counts"], "passed")
        self.assertEqual(statuses["aoi-hits"], "passed")
        self.assertEqual(statuses["events-output"], "passed")
        self.assertEqual(statuses["clicks-output"], "passed")
        self.assertEqual(statuses["feature-computation"], "passed")

    def test_impossible_cleaning_counts_and_missing_output_identify_components(self):
        checks = analysis_health(
            {"participant": "2", "raw_rows": 5, "retained_rows": 7, "hits": {}},
            "missing-output-folder",
        )

        by_id = {item["id"]: item for item in checks}
        self.assertEqual(by_id["cleaning-counts"]["status"], "failed")
        self.assertEqual(by_id["cleaning-counts"]["component"], "core.clean.clean")
        self.assertEqual(by_id["events-output"]["status"], "failed")
        self.assertIn("core.batch", by_id["events-output"]["component"])

    def test_batch_failure_is_visible_without_marking_successful_batch_as_failed(self):
        checks = batch_health({
            "processed": 2,
            "failed": 1,
            "combined_file": None,
        })

        by_id = {item["id"]: item for item in checks}
        self.assertEqual(by_id["batch-processing"]["status"], "passed")
        self.assertEqual(by_id["batch-failures"]["status"], "warning")


if __name__ == "__main__":
    unittest.main()
