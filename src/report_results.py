"""Build tables and charts comparing standard and GA-optimized models."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BASE_MODELS = ("LSTM", "BiLSTM", "CNN-LSTM")
PERSISTENCE_MODEL = "Persistence-24"
ALLOWED_MODELS = (
    BASE_MODELS
    + tuple(f"GA-{name}" for name in BASE_MODELS)
    + tuple(f"Random-{name}" for name in BASE_MODELS)
    + (PERSISTENCE_MODEL,)
)
METRICS = ["mae", "rmse", "mape", "r2"]


def paired_improvement(df, reference, candidate):
    """Compare two search/training groups per city and architecture (positive = candidate better)."""
    df = df[df["model"].isin(ALLOWED_MODELS[:-1])].copy()
    df["base_model"] = df["model"].str.replace(r"^(GA-|Random-)", "", regex=True)
    df["optimization"] = df["model"].map(
        lambda name: "ga" if name.startswith("GA-") else
        "random" if name.startswith("Random-") else "standard"
    )
    df = df[df["optimization"].isin([reference, candidate])]
    wide = df.pivot_table(index=["city", "base_model"], columns="optimization",
                          values=["mae", "rmse", "r2"], aggfunc="first")
    if reference not in wide.columns.get_level_values(1) or candidate not in wide.columns.get_level_values(1):
        return pd.DataFrame()
    wide = wide.dropna()
    result = pd.DataFrame(index=wide.index)
    for metric in ("mae", "rmse", "r2"):
        result[f"{reference}_{metric}"] = wide[(metric, reference)]
        result[f"{candidate}_{metric}"] = wide[(metric, candidate)]
    for metric in ("mae", "rmse"):
        result[f"{metric}_improvement_%"] = (
            (result[f"{reference}_{metric}"] - result[f"{candidate}_{metric}"])
            / result[f"{reference}_{metric}"].replace(0, float("nan")) * 100
        )
    result["r2_change"] = result[f"{candidate}_r2"] - result[f"{reference}_r2"]
    return result.reset_index()


def ga_improvement(df):
    return paired_improvement(df, "standard", "ga")


def main(comparison_path=Path("results/comparison/model_comparison.csv")):
    comparison_path = Path(comparison_path)
    if not comparison_path.exists():
        raise FileNotFoundError(
            "Karşılaştırma dosyası bulunamadı. Önce python src/train.py çalıştırın."
        )

    df = pd.read_csv(comparison_path)
    unknown = sorted(set(df["model"].astype(str)) - set(ALLOWED_MODELS))
    if df.empty or unknown:
        raise ValueError(
            "Yalnızca standart, GA, Random- ve Persistence-24 sonuçları "
            f"raporlanabilir. Tanınmayan modeller: {unknown}"
        )
    model_order = [name for name in ALLOWED_MODELS if name in set(df["model"])]

    out_dir = comparison_path.parent / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Şehir bazlı en iyi model (RMSE min)
    best_per_city = df.loc[df.groupby("city")["rmse"].idxmin()].sort_values("city")
    best_per_city.to_csv(out_dir / "best_model_per_city.csv", index=False, encoding="utf-8")

    # 2) Model bazında ortalama metrikler
    avg_metrics = df.groupby("model", as_index=False)[METRICS].mean().sort_values("rmse")
    avg_metrics.to_csv(out_dir / "average_metrics_by_model.csv", index=False, encoding="utf-8")

    # 3) Pivot tablolar
    pivots = {}
    for metric in METRICS:
        pivots[metric] = df.pivot_table(index="city", columns="model", values=metric)[model_order]
        pivots[metric].to_csv(out_dir / f"pivot_{metric}.csv", encoding="utf-8")

    # 4) GA'nın standart modele göre iyileşmesi
    improvement = ga_improvement(df)
    if not improvement.empty:
        improvement.to_csv(out_dir / "ga_vs_standard_improvement.csv", index=False, encoding="utf-8")
    random_improvement = paired_improvement(df, "random", "ga")
    if not random_improvement.empty:
        random_improvement.to_csv(
            out_dir / "ga_vs_random_improvement.csv", index=False, encoding="utf-8"
        )

    # 5) Grafikler
    plt.style.use("seaborn-v0_8-whitegrid")

    plt.figure(figsize=(10, 5))
    plt.bar(avg_metrics["model"], avg_metrics["rmse"])
    plt.title("Average RMSE by Model")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    for i, v in enumerate(avg_metrics["rmse"]):
        plt.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(out_dir / "avg_rmse_by_model.png", dpi=150)
    plt.close()

    for metric in ("rmse", "r2"):
        pivots[metric].plot(kind="bar", figsize=(12, 6))
        plt.title(f"{metric.upper()} Comparison by City and Model")
        plt.xlabel("City")
        plt.ylabel(metric.upper())
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(out_dir / f"{metric}_by_city_model.png", dpi=150)
        plt.close()

    if not improvement.empty:
        improvement.pivot(index="city", columns="base_model",
                          values="rmse_improvement_%").plot(kind="bar", figsize=(10, 6))
        plt.axhline(0, color="black", linewidth=0.8)
        plt.title("RMSE Improvement of GA over Standard Models (%)")
        plt.xlabel("City")
        plt.ylabel("RMSE improvement (%)")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(out_dir / "ga_rmse_improvement.png", dpi=150)
        plt.close()

    if not random_improvement.empty:
        random_improvement.pivot(index="city", columns="base_model",
                                 values="rmse_improvement_%").plot(kind="bar", figsize=(10, 6))
        plt.axhline(0, color="black", linewidth=0.8)
        plt.title("RMSE Improvement of GA over Random Search (%)")
        plt.xlabel("City")
        plt.ylabel("RMSE improvement (%)")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(out_dir / "ga_vs_random_rmse_improvement.png", dpi=150)
        plt.close()

    print("Raporlar üretildi:", out_dir)
    print("\n[Best Model Per City]")
    print(best_per_city)
    print("\n[Average Metrics By Model]")
    print(avg_metrics)
    if not improvement.empty:
        print("\n[GA vs Standard Improvement]")
        print(improvement)
    if not random_improvement.empty:
        print("\n[GA vs Random Search Improvement]")
        print(random_improvement)


if __name__ == "__main__":
    main()
