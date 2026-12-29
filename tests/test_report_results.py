import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import report_results


def row(model, city, rmse, mae=1.0, r2=0.9):
    return {"model": model, "city": city, "mae": mae, "rmse": rmse, "mape": 1.0, "r2": r2}


class ReportResultsTests(unittest.TestCase):
    def test_report_rejects_unknown_models(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model_comparison.csv"
            pd.DataFrame([row("RandomForest", "ankara", 1.0)]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "RandomForest"):
                report_results.main(path)

    def test_report_compares_standard_and_ga_models(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model_comparison.csv"
            rows = []
            for city in ("ankara", "bursa"):
                rows.append(row("Persistence-24", city, rmse=110.0))
                for name in report_results.BASE_MODELS:
                    rows.append(row(name, city, rmse=100.0, mae=50.0, r2=0.80))
                    rows.append(row(f"GA-{name}", city, rmse=90.0, mae=55.0, r2=0.85))
                    rows.append(row(f"Random-{name}", city, rmse=95.0, mae=52.0, r2=0.83))
            pd.DataFrame(rows).to_csv(path, index=False)
            report_results.main(path)
            reports = Path(folder) / "reports"
            pivot = pd.read_csv(reports / "pivot_rmse.csv", index_col="city")
            self.assertEqual(list(pivot.columns), list(report_results.ALLOWED_MODELS))
            improvement = pd.read_csv(reports / "ga_vs_standard_improvement.csv")
            self.assertEqual(len(improvement), 6)
            self.assertTrue((improvement["rmse_improvement_%"].round(6) == 10.0).all())
            self.assertTrue((improvement["mae_improvement_%"].round(6) == -10.0).all())
            self.assertTrue((improvement["r2_change"].round(6) == 0.05).all())
            self.assertTrue((reports / "ga_rmse_improvement.png").is_file())
            random_comparison = pd.read_csv(reports / "ga_vs_random_improvement.csv")
            self.assertEqual(len(random_comparison), 6)
            self.assertTrue(
                (random_comparison["rmse_improvement_%"].round(6) == round(5 / 95 * 100, 6)).all()
            )
            self.assertTrue((reports / "ga_vs_random_rmse_improvement.png").is_file())

    def test_ga_improvement_ignores_persistence(self):
        df = pd.DataFrame([
            row("Persistence-24", "ankara", 110),
            row("GA-LSTM", "ankara", 90),
        ])
        self.assertTrue(report_results.ga_improvement(df).empty)

    def test_ga_random_pairs_do_not_require_a_standard_row(self):
        df = pd.DataFrame([
            row("LSTM", "ankara", 100), row("GA-LSTM", "ankara", 90),
            row("Random-LSTM", "ankara", 95),
            row("GA-LSTM", "bursa", 80), row("Random-LSTM", "bursa", 100),
        ])
        pairs = report_results.paired_improvement(df, "random", "ga")
        self.assertEqual(set(pairs["city"]), {"ankara", "bursa"})


if __name__ == "__main__":
    unittest.main()
