import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_ga_experiments


class FakeModel:
    def save(self, path):
        Path(path).write_text("test-model", encoding="utf-8")


class RunGaExperimentsTests(unittest.TestCase):
    def _run(self, output, include_standard):
        dates = pd.date_range("2020-01-01", periods=100, freq="h")
        frame = pd.DataFrame({
            "datetime": dates,
            "city": "ankara",
            "feature": np.arange(100, dtype=float),
            "GSI": np.arange(100, dtype=float),
        })
        history = SimpleNamespace(history={"loss": [0.5], "val_loss": [0.6]})
        fitted = []

        def fake_fit(model_name, params, data, seed, epochs, patience):
            fitted.append(dict(params))
            # Standard params score worse than any other candidate.
            score = 20.0 if params == run_ga_experiments.STANDARD_PARAMS[model_name] else 10.0
            return FakeModel(), history, score

        def fake_evaluate(model, data):
            count = len(data["test"][1])
            actual = np.arange(count, dtype=float)
            return {"mae": 1.0, "rmse": 1.0, "mape": 1.0, "r2": 0.9}, actual, actual

        with patch.object(run_ga_experiments, "fit_candidate", side_effect=fake_fit), \
                patch.object(run_ga_experiments, "evaluate_test", side_effect=fake_evaluate):
            result = run_ga_experiments.run_experiments(
                {"ankara": frame},
                {"data": {"columns": {"target": "GSI"}, "feature_candidates": ["feature"]}},
                output_dir=output,
                population_size=3,
                generations=1,
                elite_count=1,
                lookback=4,
                epochs=1,
                models=("LSTM",),
                include_standard=include_standard,
            )
        return result, fitted

    def test_runner_writes_standard_and_ga_results(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "comparison"
            result, fitted = self._run(output, include_standard=True)
            self.assertEqual(sorted(result["model"]),
                             ["GA-LSTM", "LSTM", "Persistence-24", "Random-LSTM"])
            rows = result.set_index("model")
            self.assertEqual(rows.loc["LSTM", "optimization"], "standard")
            self.assertEqual(rows.loc["GA-LSTM", "optimization"], "ga")
            self.assertEqual(json.loads(rows.loc["LSTM", "parameters"]),
                             run_ga_experiments.STANDARD_PARAMS["LSTM"])
            self.assertNotEqual(json.loads(rows.loc["GA-LSTM", "parameters"]),
                                run_ga_experiments.STANDARD_PARAMS["LSTM"])
            self.assertEqual(fitted[0], run_ga_experiments.STANDARD_PARAMS["LSTM"])
            self.assertTrue((output / "model_comparison.csv").is_file())
            self.assertTrue((output / "standard_lstm/ankara_model.keras").is_file())
            self.assertTrue((output / "standard_lstm/ankara_parameters.json").is_file())
            self.assertTrue((output / "ga_lstm/ankara_model.keras").is_file())
            predictions = pd.read_csv(output / "persistence_24/ankara_predictions.csv")
            np.testing.assert_allclose(predictions["y_true"], np.arange(89, 100))
            np.testing.assert_allclose(predictions["y_pred"], np.arange(65, 76))
            self.assertEqual(rows.loc["Persistence-24", "optimization"], "baseline")
            self.assertEqual(rows.loc["Persistence-24", "features"], "GSI")
            self.assertEqual(rows.loc["Persistence-24", "lookback"], 24)
            self.assertEqual(rows.loc["Random-LSTM", "optimization"], "random")
            self.assertEqual(rows.loc["GA-LSTM", "search_evaluations"],
                             rows.loc["Random-LSTM", "search_evaluations"])
            self.assertTrue((output / "random_lstm/ankara_model.keras").is_file())
            self.assertTrue((output / "random_search/ankara/lstm/best.json").is_file())

    def test_runner_can_skip_standard_models(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "comparison"
            result, _ = self._run(output, include_standard=False)
            self.assertEqual(set(result["model"]),
                             {"GA-LSTM", "Persistence-24", "Random-LSTM"})
            self.assertFalse((output / "standard_lstm").exists())

    def test_rolling_runs_three_folds_and_seeds_with_separate_outputs(self):
        frame = pd.DataFrame({
            "datetime": pd.date_range("2020-01-01", periods=200, freq="h"),
            "feature": np.arange(200, dtype=float),
            "GSI": np.arange(200, dtype=float),
        })
        cfg = {"data": {"columns": {"target": "GSI"}, "feature_candidates": ["feature"]}}
        history = SimpleNamespace(history={"loss": [0.5], "val_loss": [0.6]})

        def fake_fit(name, params, data, seed, epochs, patience):
            model = FakeModel()
            model.seed = seed
            return model, history, float(params["units"])

        def fake_evaluate(model, data):
            actual = data["y_scaler"].inverse_transform(data["test"][1]).ravel()
            metrics = {"mae": float(model.seed), "rmse": float(model.seed),
                       "mape": 1.0, "r2": 0.9}
            return metrics, actual, actual

        with tempfile.TemporaryDirectory() as folder:
            with patch.object(run_ga_experiments, "fit_candidate", side_effect=fake_fit), \
                    patch.object(run_ga_experiments, "evaluate_test", side_effect=fake_evaluate):
                results = run_ga_experiments.run_rolling_experiments(
                    {"ankara": frame}, cfg, folder, population_size=2, generations=1,
                    elite_count=1, lookback=4, epochs=1, models=("LSTM",),
                )
                resumed = run_ga_experiments.run_rolling_experiments(
                    {"ankara": frame}, cfg, folder, population_size=2, generations=1,
                    elite_count=1, lookback=4, epochs=1, models=("LSTM",),
                )
            root = Path(folder) / "rolling"
            self.assertEqual(len(results), 36)
            self.assertEqual(set(results["fold"]), {1, 2, 3})
            self.assertEqual(set(results["seed"]), {42, 43, 44})
            searches = results[results["optimization"].isin(["ga", "random"])]
            self.assertTrue((searches.groupby(["fold", "seed"])["search_evaluations"].nunique() == 1).all())
            self.assertTrue(resumed[resumed["optimization"].isin(["ga", "random"])]["search_seconds"].isna().all())
            for fold, (train_rows, val_rows, test_rows) in enumerate(
                [(110, 30, 20), (130, 30, 20), (150, 30, 20)], 1
            ):
                for seed in (42, 43, 44):
                    folder_path = root / f"fold_{fold:02d}" / f"seed_{seed}"
                    metadata = json.loads((folder_path / "processed/ankara_split.json").read_text())
                    self.assertEqual(
                        (metadata["train_rows"], metadata["validation_rows"], metadata["test_rows"]),
                        (train_rows, val_rows, test_rows),
                    )
                    self.assertTrue((folder_path / "model_comparison.csv").is_file())
            summary = pd.read_csv(root / "rolling_by_fold.csv")
            lstm = summary[summary["model"] == "LSTM"]
            np.testing.assert_allclose(lstm["rmse_mean"], 43)
            np.testing.assert_allclose(lstm["rmse_std"], 1)
            self.assertTrue((lstm["rmse_count"] == 3).all())
            pairs = pd.read_csv(root / "rolling_ga_vs_random.csv")
            self.assertEqual(len(pairs), 9)
            np.testing.assert_allclose(pairs["rmse_ga_minus_random"], 0)
            self.assertTrue((root / "rolling_by_seed.csv").exists())

    def test_colab_notebook_runs_single_and_rolling_modes(self):
        notebook = json.loads(
            (Path(__file__).resolve().parents[1] / "notebooks/solar_energy_colab.ipynb").read_text()
        )
        cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        dates = pd.date_range("2020-01-01", periods=200, freq="h")
        frame = pd.DataFrame({
            "YIL": dates.year, "AY": dates.month, "GUN": dates.day, "SAAT": dates.hour,
            "GSI": np.arange(200), "GSI60": np.arange(200),
        })
        frame.loc[[50, 150, 180], "GSI"] = np.nan
        frame.loc[155, "GSI60"] = np.nan

        class NotebookModel(FakeModel):
            def predict(self, x, verbose=0):
                return np.zeros((len(x), 1))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "ankara.csv"
            frame.to_csv(path, index=False)
            for rolling in (False, True):
                with self.subTest(rolling=rolling), contextlib.redirect_stdout(io.StringIO()):
                    scope = {
                        "__name__": "__main__", "display": lambda value: None,
                        "CITY_FILES": {"ankara": path}, "OUTPUT_DIR": root / str(rolling),
                        "CSV_SEPARATOR": ",", "CSV_DECIMAL": ".", "CSV_ENCODING": "utf-8",
                        "TARGET": "GSI", "FEATURES": ["GSI60"], "LOOKBACK": 4,
                        "SEED": 42, "RUN_ROLLING": rolling, "EPOCHS": 1, "PATIENCE": 1,
                        "POPULATION_SIZE": 2, "GENERATIONS": 1, "ELITE_COUNT": 1,
                        "MUTATION_RATE": 0.2,
                    }
                    exec("".join(cells[1]["source"]), scope)
                    scope["MODEL_NAMES"] = ("LSTM",)
                    exec("".join(cells[2]["source"]), scope)
                    scope["fit_candidate"] = lambda *args: (
                        NotebookModel(), SimpleNamespace(history={"loss": [1]}), 1.0
                    )
                    exec("".join(cells[3]["source"]), scope)
                    self.assertEqual(len(scope["runs"]), 9 if rolling else 1)
                    self.assertTrue((root / str(rolling) / "processed/summary.csv").exists())
                    for fold, seed, run_dir, comparison in scope["runs"]:
                        self.assertEqual(len(comparison), 4)
                        ga = comparison.loc[comparison["optimization"] == "ga"].iloc[0]
                        random_result = comparison.loc[comparison["optimization"] == "random"].iloc[0]
                        self.assertEqual(ga["search_evaluations"], random_result["search_evaluations"])
                        self.assertTrue((run_dir / "processed/ankara_split.json").exists())
                        clean = pd.read_csv(run_dir / "processed/ankara_clean.csv")
                        self.assertTrue(pd.isna(clean.loc[150, "GSI"]))
                        self.assertEqual(clean.loc[155, "GSI60"], 154)
                        baseline = pd.read_csv(
                            run_dir / "persistence_24/ankara_predictions.csv"
                        )
                        self.assertFalse(baseline["y_true"].isna().any())
                        for model_dir in ("standard_lstm", "ga_lstm", "random_lstm"):
                            predictions = pd.read_csv(run_dir / model_dir / "ankara_predictions.csv")
                            pd.testing.assert_series_equal(
                                predictions["datetime"], baseline["datetime"], check_names=False
                            )
                            np.testing.assert_allclose(predictions["y_true"], baseline["y_true"])
                    if rolling:
                        self.assertEqual({seed for _, seed, _, _ in scope["runs"]}, {42, 43, 44})
                        self.assertTrue((root / "True/rolling/rolling_summary.csv").exists())
                        self.assertEqual(
                            len(pd.read_csv(root / "True/rolling/rolling_ga_vs_random.csv")), 9
                        )
                    scope["runs"] = scope["runs"][:1]
                    with patch("matplotlib.pyplot.show"):
                        exec("".join(cells[4]["source"]), scope)
                    self.assertTrue((scope["runs"][0][2] / "reports/ga_vs_random_improvement.csv").exists())

if __name__ == "__main__":
    unittest.main()
