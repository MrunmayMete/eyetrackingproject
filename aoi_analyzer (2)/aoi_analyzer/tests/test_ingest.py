import unittest

from core.ingest import detect_columns


class DetectColumnsTests(unittest.TestCase):
    def test_recording_resolution_columns_are_not_recording_names(self):
        columns = [
            "Recording timestamp",
            "Gaze point X",
            "Gaze point Y",
            "Recording resolution width",
            "Recording resolution height",
        ]

        mapping = detect_columns(columns)

        self.assertNotIn("recording", mapping.ambiguous)
        self.assertIsNone(mapping.chosen["recording"])
        self.assertEqual(mapping.missing_required, [])


if __name__ == "__main__":
    unittest.main()
