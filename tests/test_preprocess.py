import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocess import preprocess_city


class PreprocessTests(unittest.TestCase):
    def test_features_use_past_only_fill_and_targets_remain_missing(self):
        frame = pd.DataFrame({
            "datetime": pd.date_range("2020-01-01", periods=5, freq="h"),
            "city": "ankara",
            "target": [1.0, np.nan, 3.0, np.nan, 5.0],
            "feature": [np.nan, 2.0, np.nan, 4.0, np.nan],
        })

        processed = preprocess_city(frame, "target", ["feature"])

        self.assertTrue(np.isnan(processed.loc[0, "feature"]))
        self.assertEqual(processed.loc[2, "feature"], 2.0)
        self.assertEqual(processed.loc[4, "feature"], 4.0)
        self.assertTrue(processed["target"].isna().equals(frame["target"].isna()))


if __name__ == "__main__":
    unittest.main()
