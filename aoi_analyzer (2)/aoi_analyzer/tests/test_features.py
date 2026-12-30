import unittest

import pandas as pd

from core.aoi import AOI
from core.features import compute


class FeatureComputationTests(unittest.TestCase):
    def test_aoi_feature_returns_empty_table_when_there_are_no_fixations(self):
        result = compute(
            ["aoi_dwell_time"],
            fixations=pd.DataFrame(columns=["start_ms", "end_ms", "dur_ms"]),
            samples=pd.DataFrame({"t_ms": []}),
            aois=[AOI("aoi-1")],
            primary=pd.Series(dtype=object),
        )

        self.assertEqual(result.values["aoi_table"], [])
        self.assertNotIn("aoi_dwell_time", result.skipped)


if __name__ == "__main__":
    unittest.main()
