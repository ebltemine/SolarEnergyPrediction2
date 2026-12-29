"""Run standard (fixed hyperparameter) and GA-optimized LSTM-family experiments.

For each city, LSTM, BiLSTM and CNN-LSTM are trained once with the standard
hyperparameters, once with genetic-algorithm-selected hyperparameters, and once
with equal-budget random-search-selected hyperparameters. A 24-record
persistence baseline is also evaluated on the same chronological test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd

from data_loader import load_all_cities
from genetic_search import (
    MODEL_NAMES,
    PERSISTENCE_LAG,
    PERSISTENCE_MODEL,
    ROLLING_FOLDS,
    ROLLING_SEEDS,
    STANDARD_PARAMS,
    data_fingerprint,
    evaluate_test,
    evaluate_persistence,
    fit_candidate,
    genetic_search,
    prepare_data,
    random_search,
    search_space,
    summarize_rolling_results,
)

DEFAULT_FEATURES = ["SICAKLIK", "NISPI_NEM_%", "HIZI_m_sn", "AKTUEL_BASINC_hPa", "GSI60"]


def model_slug(model_name: str) -> str:
    return model_name.lower().replace("-", "_")


def save_trained_model(result_dir, city, model, fit_history, data, features, target,
                       lookback, parameter_info):
    """Evaluate on the test split and persist predictions, history, model and scalers."""
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    test_metrics, actual, predicted = evaluate_test(model, data)
    pd.DataFrame(
        {"datetime": data["test_times"], "y_true": actual, "y_pred": predicted}
    ).to_csv(result_dir / f"{city}_predictions.csv", index=False)
    pd.DataFrame(fit_history.history).to_csv(result_dir / f"{city}_history.csv", index=False)
    model.save(result_dir / f"{city}_model.keras")
    joblib.dump(
        {
            "x_scaler": data["x_scaler"],
            "y_scaler": data["y_scaler"],
            "features": features,
            "target": target,
            "lookback": lookback,
        },
        result_dir / f"{city}_scalers.joblib",
    )
    with (result_dir / f"{city}_parameters.json").open("w", encoding="utf-8") as file:
        json.dump(parameter_info, file, indent=2)
    return test_metrics


def run_experiments(
    city_dfs: dict,
    cfg: dict,
    output_dir: str | Path = "results/comparison",
    population_size: int = 10,
    generations: int = 5,
    elite_count: int = 2,
    mutation_rate: float = 0.2,
    lookback: int = 24,
    seed: int = 42,
    epochs: int = 30,
    patience: int = 5,
    models: tuple[str, ...] = MODEL_NAMES,
    include_standard: bool = True,
    fold: int | None = None,
) -> pd.DataFrame:
    if population_size < 2:
        raise ValueError("population_size must be at least 2.")
    if generations < 1:
        raise ValueError("generations must be at least 1.")
    if not 1 <= elite_count < population_size:
        raise ValueError("elite_count must be between 1 and population_size - 1.")
    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1.")
    unknown_models = sorted(set(models) - set(MODEL_NAMES))
    if unknown_models:
        raise ValueError(f"Unknown models: {unknown_models}")
    if not models:
        raise ValueError("At least one model must be selected.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = cfg["data"]["columns"]["target"]
    feature_candidates = cfg["data"].get("feature_candidates", DEFAULT_FEATURES)
    all_results = []

    for city, source_df in city_dfs.items():
        features = [name for name in feature_candidates if name in source_df.columns]
        if not features:
            raise ValueError(f"{city}: none of the configured feature columns exist.")
        data = prepare_data(source_df, features, target, lookback, fold=fold)
        processed_dir = output_dir / "processed"
        processed_dir.mkdir(parents=True, exist_ok=True)
        data["clean"].to_csv(processed_dir / f"{city}_clean.csv", index=False)
        with (processed_dir / f"{city}_split.json").open("w", encoding="utf-8") as file:
            json.dump(data["split_metadata"], file, indent=2)
        print(f"{city}: {len(data['clean'])} records, features={features}")

        def record(label, model_name, optimization, metrics, validation_rmse, params,
                   result_lookback=lookback, result_features=None,
                   search_evaluations=None, search_seconds=None):
            if result_features is None:
                result_features = features
            all_results.append(
                {
                    "model": label,
                    "base_model": model_name,
                    "optimization": optimization,
                    "city": city,
                    **metrics,
                    "validation_rmse": validation_rmse,
                    "search_evaluations": search_evaluations,
                    "search_seconds": search_seconds,
                    "lookback": result_lookback,
                    "features": ",".join(result_features),
                    "parameters": json.dumps(params, sort_keys=True),
                }
            )
            pd.DataFrame(all_results).sort_values(["city", "rmse"]).to_csv(
                output_dir / "partial_model_comparison.csv", index=False
            )

        metrics, actual, predicted = evaluate_persistence(data, target)
        persistence_dir = output_dir / "persistence_24"
        persistence_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"datetime": data["test_times"], "y_true": actual, "y_pred": predicted}
        ).to_csv(persistence_dir / f"{city}_predictions.csv", index=False)
        record(PERSISTENCE_MODEL, PERSISTENCE_MODEL, "baseline", metrics, None,
               {"lag_records": PERSISTENCE_LAG}, PERSISTENCE_LAG, [target])

        for model_name in models:
            if include_standard:
                print(f"\nStandard training (no GA): {city} / {model_name}")
                params = dict(STANDARD_PARAMS[model_name])
                model, fit_history, validation_rmse = fit_candidate(
                    model_name, params, data, seed, epochs, patience
                )
                metrics = save_trained_model(
                    output_dir / f"standard_{model_slug(model_name)}", city, model,
                    fit_history, data, features, target, lookback,
                    {"parameters": params, "validation_rmse": validation_rmse,
                     "seed": seed, "epochs": epochs, "patience": patience},
                )
                record(model_name, model_name, "standard", metrics, validation_rmse, params)
                del model

            print(f"\nGA optimization: {city} / {model_name}")
            space = search_space(model_name)
            search_settings = {
                "population_size": population_size,
                "generations": generations,
                "elite_count": elite_count,
                "mutation_rate": mutation_rate,
            }
            fingerprint = data_fingerprint(
                data, model_name, space, seed, epochs, patience, search_settings
            )
            search_dir = output_dir / "ga_search" / city / model_slug(model_name)
            search_dir.mkdir(parents=True, exist_ok=True)

            def fitness(params):
                candidate, _, validation_rmse = fit_candidate(
                    model_name, params, data, seed, epochs, patience
                )
                del candidate
                return validation_rmse

            ga_resumed = (search_dir / "checkpoint.json").exists()
            ga_started = perf_counter()
            best, best_score, history, cache = genetic_search(
                model_name,
                fitness,
                seed,
                population_size,
                generations,
                search_dir / "checkpoint.json",
                fingerprint,
                elite_count,
                mutation_rate,
            )
            ga_search_seconds = None if ga_resumed else perf_counter() - ga_started
            pd.DataFrame(history).to_csv(search_dir / "generations.csv", index=False)
            with (search_dir / "best.json").open("w", encoding="utf-8") as file:
                json.dump(
                    {
                        "parameters": best,
                        "search_validation_rmse": best_score,
                        **search_settings,
                        "seed": seed,
                        "epochs": epochs,
                        "patience": patience,
                        "unique_evaluations": history[-1]["unique_evaluations"],
                        "cached_candidates": len(cache),
                        "search_seconds": ga_search_seconds,
                    },
                    file,
                    indent=2,
                )

            model, fit_history, final_validation_rmse = fit_candidate(
                model_name, best, data, seed, epochs, patience
            )
            test_metrics = save_trained_model(
                output_dir / f"ga_{model_slug(model_name)}", city, model, fit_history,
                data, features, target, lookback,
                {
                    "parameters": best,
                    "search_validation_rmse": best_score,
                    "final_validation_rmse": final_validation_rmse,
                    "seed": seed,
                    "epochs": epochs,
                    "patience": patience,
                },
            )
            record(f"GA-{model_name}", model_name, "ga", test_metrics,
                   final_validation_rmse, best,
                   search_evaluations=history[-1]["unique_evaluations"],
                   search_seconds=ga_search_seconds)
            del model

            random_budget = history[-1]["unique_evaluations"]
            random_settings = {
                **search_settings,
                "method": "random",
                "evaluation_budget": random_budget,
            }
            random_fingerprint = data_fingerprint(
                data, model_name, space, seed, epochs, patience, random_settings
            )
            random_dir = output_dir / "random_search" / city / model_slug(model_name)
            random_dir.mkdir(parents=True, exist_ok=True)
            print(f"\nRandom search: {city} / {model_name} ({random_budget} unique candidates)")
            random_resumed = (random_dir / "checkpoint.json").exists()
            random_started = perf_counter()
            random_best, random_best_score, random_history, random_cache = random_search(
                model_name,
                fitness,
                seed,
                random_budget,
                random_dir / "checkpoint.json",
                random_fingerprint,
            )
            random_search_seconds = None if random_resumed else perf_counter() - random_started
            pd.DataFrame(random_history).to_csv(random_dir / "evaluations.csv", index=False)
            with (random_dir / "best.json").open("w", encoding="utf-8") as file:
                json.dump(
                    {
                        "parameters": random_best,
                        "search_validation_rmse": random_best_score,
                        "evaluation_budget": random_budget,
                        "unique_evaluations": random_history[-1]["unique_evaluations"],
                        "cached_candidates": len(random_cache),
                        "seed": seed,
                        "epochs": epochs,
                        "patience": patience,
                        "search_seconds": random_search_seconds,
                    },
                    file,
                    indent=2,
                )
            model, fit_history, final_validation_rmse = fit_candidate(
                model_name, random_best, data, seed, epochs, patience
            )
            test_metrics = save_trained_model(
                output_dir / f"random_{model_slug(model_name)}", city, model, fit_history,
                data, features, target, lookback,
                {
                    "parameters": random_best,
                    "search_validation_rmse": random_best_score,
                    "final_validation_rmse": final_validation_rmse,
                    "search_evaluations": random_budget,
                    "search_seconds": random_search_seconds,
                    "seed": seed,
                    "epochs": epochs,
                    "patience": patience,
                },
            )
            record(f"Random-{model_name}", model_name, "random", test_metrics,
                   final_validation_rmse, random_best,
                   search_evaluations=random_budget,
                   search_seconds=random_search_seconds)
            del model

    comparison = pd.DataFrame(all_results).sort_values(["city", "rmse"]).reset_index(drop=True)
    comparison_path = output_dir / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    print(f"\nComparison saved: {comparison_path}")
    print(comparison)
    return comparison


def run_rolling_experiments(city_dfs, cfg, output_dir="results/comparison", **settings):
    """Run three expanding chronological folds with three seeds per fold."""
    target = cfg["data"]["columns"]["target"]
    feature_candidates = cfg["data"].get("feature_candidates", DEFAULT_FEATURES)
    lookback = settings.get("lookback", 24)
    for city, df in city_dfs.items():
        features = [name for name in feature_candidates if name in df.columns]
        if not features:
            raise ValueError(f"{city}: none of the configured feature columns exist.")
        for fold in range(1, len(ROLLING_FOLDS) + 1):
            try:
                prepare_data(df, features, target, lookback, fold=fold)
            except ValueError as exc:
                raise ValueError(f"{city}, fold {fold}: {exc}") from exc

    root = Path(output_dir) / "rolling"
    completed = []
    for fold in range(1, len(ROLLING_FOLDS) + 1):
        for seed in ROLLING_SEEDS:
            run_dir = root / f"fold_{fold:02d}" / f"seed_{seed}"
            comparison = run_experiments(
                city_dfs, cfg, output_dir=run_dir, seed=seed, fold=fold, **settings
            ).copy()
            comparison["fold"] = fold
            comparison["seed"] = seed
            completed.append(comparison)
            pd.concat(completed, ignore_index=True).to_csv(
                root / "rolling_partial.csv", index=False
            )
    results = pd.concat(completed, ignore_index=True)
    summarize_rolling_results(results, root)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/data_paths.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/comparison"))
    parser.add_argument("--population-size", type=int, default=10)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--elite-count", type=int, default=2)
    parser.add_argument("--mutation-rate", type=float, default=0.2)
    parser.add_argument("--lookback", type=int, default=24)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--rolling", action="store_true",
                        help="Run 3 expanding folds with seeds 42, 43 and 44.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--model", choices=MODEL_NAMES, action="append", dest="models")
    parser.add_argument("--skip-standard", action="store_true",
                        help="Skip standard neural models; retain GA models and persistence.")
    args = parser.parse_args(argv)
    if args.rolling and args.seed is not None:
        parser.error("--seed cannot be combined with --rolling (uses seeds 42, 43 and 44).")

    city_dfs, cfg = load_all_cities(args.config)
    feature_candidates = cfg["data"].get("feature_candidates", DEFAULT_FEATURES)
    target = cfg["data"]["columns"]["target"]
    for city, df in city_dfs.items():
        missing = [column for column in feature_candidates if column not in df.columns]
        if missing:
            print(f"[WARN] {city}: unavailable features ignored: {missing}")
        if target not in df.columns:
            raise ValueError(f"{city}: target column '{target}' not found.")
    settings = {
        "population_size": args.population_size,
        "generations": args.generations,
        "elite_count": args.elite_count,
        "mutation_rate": args.mutation_rate,
        "lookback": args.lookback,
        "epochs": args.epochs,
        "patience": args.patience,
        "models": tuple(args.models or MODEL_NAMES),
        "include_standard": not args.skip_standard,
    }
    if args.rolling:
        return run_rolling_experiments(city_dfs, cfg, output_dir=args.output_dir, **settings)
    return run_experiments(
        city_dfs, cfg, output_dir=args.output_dir, seed=args.seed if args.seed is not None else 42,
        **settings,
    )


if __name__ == "__main__":
    main()
