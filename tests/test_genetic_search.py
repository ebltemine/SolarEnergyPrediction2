import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genetic_search import (
    GA_SEED_CANDIDATE,
    data_fingerprint,
    evaluate_persistence,
    genetic_search,
    prepare_data,
    random_search,
    search_space,
)


class GeneticSearchTests(unittest.TestCase):
    def test_elitism_resume_and_search_space(self):
        calls = []

        def fitness(params):
            calls.append(params)
            return abs(params["units"] - 32) + params["dropout"]

        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "checkpoint.json"
            args = ("LSTM", fitness, 42, 6, 4, checkpoint, "same-data")
            best, score, history, cache = genetic_search(*args, elite_count=2, mutation_rate=0.4)
            self.assertEqual(len(calls), len(cache))
            self.assertEqual(score, fitness(best))
            self.assertTrue(all(history[i]["best_val_rmse"] >= history[i + 1]["best_val_rmse"]
                                for i in range(len(history) - 1)))
            for key, value in best.items():
                self.assertIn(value, search_space("LSTM")[key])
            calls.clear()
            resumed = genetic_search(*args, elite_count=2, mutation_rate=0.4)
            self.assertEqual(calls, [])
            self.assertEqual((best, score, history, cache), resumed)
            with self.assertRaisesRegex(ValueError, "does not match"):
                genetic_search("LSTM", fitness, 42, 6, 4, checkpoint, "other-data")

    def test_prepare_data_does_not_use_future_split_values(self):
        df = pd.DataFrame({
            "datetime": pd.date_range("2020-01-01", periods=100, freq="h"),
            "x": np.arange(100, dtype=float),
            "target": np.arange(100, dtype=float),
        })
        df.loc[0, "x"] = np.nan
        df.loc[[69, 70, 84, 85], "x"] = np.nan
        prepared = prepare_data(df, ["x"], "target", 2)
        cleaned = prepared["clean"]
        self.assertTrue(np.isnan(cleaned.loc[0, "x"]))
        self.assertEqual(cleaned.loc[69, "x"], 68)
        self.assertEqual(cleaned.loc[70, "x"], 68)
        self.assertEqual(cleaned.loc[84, "x"], 83)
        self.assertEqual(cleaned.loc[85, "x"], 83)
        self.assertEqual(prepared["x_scaler"].data_max_[0], 68)
        modified = df.copy()
        modified.loc[85:, ["x", "target"]] = 5000
        changed = prepare_data(modified, ["x"], "target", 2)
        for split in ("train", "val"):
            for first, second in zip(prepared[split], changed[split]):
                np.testing.assert_array_equal(first, second)
        self.assertEqual(data_fingerprint(prepared, "LSTM", search_space("LSTM"), 42, 30, 5),
                         data_fingerprint(changed, "LSTM", search_space("LSTM"), 42, 30, 5))
        self.assertNotEqual(
            data_fingerprint(prepared, "LSTM", search_space("LSTM"), 42, 30, 5,
                             {"generations": 5}),
            data_fingerprint(prepared, "LSTM", search_space("LSTM"), 42, 30, 5,
                             {"generations": 6}),
        )

    def test_expanding_folds_use_disjoint_test_blocks_without_future_leakage(self):
        df = pd.DataFrame({
            "datetime": pd.date_range("2020-01-01", periods=400, freq="h"),
            "x": np.arange(400, dtype=float),
            "target": np.arange(400, dtype=float),
        })
        expected = [(220, 280, 320), (260, 320, 360), (300, 360, 400)]
        for fold, (train_end, val_end, test_end) in enumerate(expected, 1):
            with self.subTest(fold=fold):
                prepared = prepare_data(df, ["x"], "target", 24, fold=fold)
                meta = prepared["split_metadata"]
                self.assertEqual((meta["train_rows"], meta["validation_rows"], meta["test_rows"]),
                                 (train_end, val_end - train_end, test_end - val_end))
                self.assertEqual(prepared["x_scaler"].data_max_[0], train_end - 1)
                self.assertEqual(prepared["test_times"].iloc[0], df["datetime"].iloc[val_end + 24])
                self.assertEqual(prepared["test_times"].iloc[-1], df["datetime"].iloc[test_end - 1])
                modified = df.copy()
                modified.loc[val_end:, ["x", "target"]] = 5000
                changed = prepare_data(modified, ["x"], "target", 24, fold=fold)
                for split in ("train", "val"):
                    for first, second in zip(prepared[split], changed[split]):
                        np.testing.assert_array_equal(first, second)
                self.assertEqual(
                    data_fingerprint(prepared, "LSTM", search_space("LSTM"), 42, 30, 5),
                    data_fingerprint(changed, "LSTM", search_space("LSTM"), 42, 30, 5),
                )

    def test_rolling_fold_requires_two_test_targets(self):
        df = pd.DataFrame({
            "datetime": pd.date_range("2020-01-01", periods=250, freq="h"),
            "x": np.arange(250),
            "target": np.arange(250),
        })
        with self.assertRaisesRegex(ValueError, "at least two test targets"):
            prepare_data(df, ["x"], "target", 24, fold=1)

    def test_no_training_data_for_a_feature_is_explicit_error(self):
        df = pd.DataFrame({
            "datetime": pd.date_range("2020-01-01", periods=100, freq="h"),
            "x": [np.nan] * 70 + [1.0] * 30,
            "target": range(100),
        })
        with self.assertRaisesRegex(ValueError, "training feature"):
            prepare_data(df, ["x"], "target", 2)

    def test_ga_seed_candidates_belong_to_search_spaces(self):
        for name, params in GA_SEED_CANDIDATE.items():
            space = search_space(name)
            self.assertEqual(set(params), set(space))
            for key, value in params.items():
                self.assertIn(value, space[key])

    def test_random_search_uses_unique_budget_including_standard_candidate(self):
        calls = []

        def fitness(params):
            calls.append(dict(params))
            return float(params["units"])

        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "random.json"
            args = ("LSTM", fitness, 42, 8, checkpoint, "same-data")
            best, score, history, cache = random_search(*args)
            self.assertEqual(len(calls), 8)
            self.assertEqual(len({json.dumps(item, sort_keys=True) for item in calls}), 8)
            self.assertEqual(len(cache), 8)
            self.assertEqual(calls[0], GA_SEED_CANDIDATE["LSTM"])
            self.assertEqual(len(history), 8)
            self.assertEqual(history[-1]["unique_evaluations"], 8)
            self.assertEqual(best["units"], 32)
            self.assertEqual(score, 32)
            calls.clear()
            resumed = random_search(*args)
            self.assertEqual(calls, [])
            self.assertEqual((best, score, history, cache), resumed)
            with self.assertRaisesRegex(ValueError, "does not match"):
                random_search("LSTM", fitness, 42, 8, checkpoint, "other-data")

    def test_random_search_rejects_budget_larger_than_search_space(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "exceeds the 81 unique candidates"):
                random_search("LSTM", lambda params: 1, 42, 82,
                              Path(folder) / "random.json", "fingerprint")

    def test_persistence_matches_test_targets_with_24_record_lag(self):
        df = pd.DataFrame({
            "datetime": pd.date_range("2020-01-01", periods=200, freq="h"),
            "x": np.arange(200, dtype=float),
            "target": np.arange(200, dtype=float),
        })
        for lookback in (4, 24):
            with self.subTest(lookback=lookback):
                prepared = prepare_data(df, ["x"], "target", lookback)
                metrics, actual, predicted = evaluate_persistence(prepared, "target")
                start = 170 + lookback
                np.testing.assert_allclose(actual, np.arange(start, 200))
                np.testing.assert_allclose(predicted, np.arange(start - 24, 176))
                self.assertEqual(prepared["test_times"].iloc[0], df["datetime"].iloc[start])
                self.assertAlmostEqual(metrics["mae"], 24)
                self.assertAlmostEqual(metrics["rmse"], 24)

    def test_missing_targets_are_not_imputed_and_test_rows_are_common(self):
        df = pd.DataFrame({
            "datetime": pd.date_range("2020-01-01", periods=200, freq="h"),
            "x": np.arange(200, dtype=float),
            "target": np.arange(200, dtype=float),
        })
        df.loc[[50, 150, 180], "target"] = np.nan
        df.loc[185, "x"] = np.nan
        prepared = prepare_data(df, ["x"], "target", 4)

        self.assertTrue(prepared["clean"].loc[[50, 150, 180], "target"].isna().all())
        self.assertEqual(prepared["clean"].loc[185, "x"], 184)
        metadata = prepared["split_metadata"]
        self.assertEqual(metadata["train_missing_target_rows"], 1)
        self.assertEqual(metadata["validation_missing_target_rows"], 1)
        self.assertEqual(metadata["test_missing_target_rows"], 1)
        for split in ("train", "val", "test"):
            self.assertTrue(np.isfinite(prepared[split][1]).all())
        train_actual = prepared["y_scaler"].inverse_transform(prepared["train"][1]).ravel()
        val_actual = prepared["y_scaler"].inverse_transform(prepared["val"][1]).ravel()
        self.assertEqual(len(train_actual), 135)
        self.assertEqual(len(val_actual), 25)
        self.assertFalse(np.isclose(train_actual, 50).any())
        self.assertFalse(np.isclose(val_actual, 150).any())
        np.testing.assert_array_equal(
            prepared["test_indices"],
            np.array([175, 176, 177, 178, 179, *range(181, 200)]),
        )
        self.assertEqual(
            list(prepared["test_times"]),
            list(df.loc[prepared["test_indices"], "datetime"]),
        )
        _, actual, predicted = evaluate_persistence(prepared, "target")
        np.testing.assert_allclose(actual, prepared["test_indices"])
        np.testing.assert_array_equal(predicted, prepared["test_indices"] - 24)

    def test_target_as_feature_is_never_filled(self):
        df = pd.DataFrame({
            "datetime": pd.date_range("2020-01-01", periods=200, freq="h"),
            "target": np.arange(200, dtype=float),
        })
        df.loc[176, "target"] = np.nan
        prepared = prepare_data(df, ["target"], "target", 4)
        self.assertTrue(np.isnan(prepared["clean"].loc[176, "target"]))
        np.testing.assert_array_equal(
            prepared["test_indices"], np.array([174, 175, *range(181, 200)])
        )

    def test_persistence_uses_record_offset_with_irregular_timestamps(self):
        dates = pd.Series(pd.date_range("2020-01-01", periods=200, freq="h"))
        dates.iloc[160:] += pd.Timedelta(hours=3)
        df = pd.DataFrame({"datetime": dates, "x": np.arange(200), "target": np.arange(200)})
        prepared = prepare_data(df, ["x"], "target", 4)
        _, actual, predicted = evaluate_persistence(prepared, "target")
        self.assertAlmostEqual(actual[0], 174)
        self.assertEqual(predicted[0], 150)
        self.assertEqual(dates.iloc[174] - dates.iloc[150], pd.Timedelta(hours=27))

    def test_persistence_requires_sufficient_history(self):
        df = pd.DataFrame({
            "datetime": pd.date_range("2020-01-01", periods=20, freq="h"),
            "x": np.arange(20),
            "target": np.arange(20),
        })
        with self.assertRaisesRegex(ValueError, "24 prior records"):
            evaluate_persistence(prepare_data(df, ["x"], "target", 1), "target")


if __name__ == "__main__":
    unittest.main()
