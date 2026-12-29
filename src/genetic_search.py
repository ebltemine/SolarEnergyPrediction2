"""Genetic hyperparameter search and standard (non-GA) models shared with the Colab notebook."""

import hashlib
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Bidirectional, Conv1D, Dense, Dropout, Input, LSTM, MaxPooling1D


MODEL_NAMES = ("LSTM", "BiLSTM", "CNN-LSTM")
PERSISTENCE_MODEL = "Persistence-24"
PERSISTENCE_LAG = 24
ROLLING_FOLDS = ((55, 70, 80), (65, 80, 90), (75, 90, 100))
ROLLING_SEEDS = (42, 43, 44)
COMMON_SPACE = {
    "units": (32, 64, 96),
    "dropout": (0.1, 0.2, 0.3),
    "learning_rate": (0.0003, 0.001, 0.003),
    "batch_size": (32, 64, 128),
}
# Fixed hyperparameters of the GA-free (standard) models. The same configuration is
# also injected into the initial GA population so both groups share a common start.
STANDARD_PARAMS = {
    "LSTM": {"units": 64, "dropout": 0.2, "learning_rate": 0.001, "batch_size": 64},
    "BiLSTM": {"units": 64, "dropout": 0.2, "learning_rate": 0.001, "batch_size": 64},
    "CNN-LSTM": {"units": 64, "dropout": 0.2, "learning_rate": 0.001,
                 "batch_size": 64, "filters": 32},
}
GA_SEED_CANDIDATE = STANDARD_PARAMS


def search_space(model_name):
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}")
    space = dict(COMMON_SPACE)
    if model_name == "CNN-LSTM":
        space["filters"] = (16, 32, 64)
    return space


def make_sequences(x, y, lookback, target_mask=None, return_indices=False):
    if len(x) <= lookback:
        raise ValueError(f"Each split needs more than {lookback} rows; got {len(x)}.")
    indices = np.arange(lookback, len(x))
    sequences = np.array([x[i - lookback:i] for i in indices])
    labels = y[indices]
    valid = np.isfinite(sequences).all(axis=(1, 2)) & np.isfinite(labels).all(axis=1)
    if target_mask is not None:
        valid &= np.asarray(target_mask, dtype=bool)[indices]
    if not valid.any():
        raise ValueError("No valid target sequences remain after lookback and missing-value filtering.")
    result = (sequences[valid], labels[valid])
    if return_indices:
        return *result, indices[valid]
    return result


def prepare_data(df, features, target, lookback, fold=None):
    """Split chronologically; forward-fill features and never impute target labels."""
    df = df.sort_values("datetime").reset_index(drop=True).copy()
    columns = list(dict.fromkeys(features + [target]))
    n = len(df)
    if fold is None:
        train_end, val_end = int(n * 0.70), int(n * 0.85)
    else:
        if fold not in (1, 2, 3):
            raise ValueError(f"Unknown rolling fold: {fold}")
        train_percent, val_percent, test_percent = ROLLING_FOLDS[fold - 1]
        train_end, val_end, test_end = (
            n * percent // 100 for percent in (train_percent, val_percent, test_percent)
        )
        df = df.iloc[:test_end].copy()
        n = len(df)
    if min(train_end, val_end - train_end, n - val_end) <= lookback:
        raise ValueError(
            f"Every chronological split in fold {fold} must have more than {lookback} rows."
        )
    values = df[columns].apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)
    target_observed = values[target].notna().to_numpy()
    feature_columns = [column for column in features if column != target]
    if feature_columns:
        train_features = values.iloc[:train_end][feature_columns].ffill()
        if not np.isfinite(train_features.to_numpy(dtype=float)).any(axis=0).all():
            raise ValueError("A training feature has no usable past observation.")
        later_features = pd.concat(
            [train_features.iloc[[-1]], values.iloc[train_end:][feature_columns]]
        ).ffill().iloc[1:]
        values.loc[:, feature_columns] = pd.concat([train_features, later_features])
    values[target] = values[target].clip(lower=0)
    df[columns] = values
    x = values[features].to_numpy(dtype=float)
    y = values[[target]].to_numpy(dtype=float)
    train_x = x[:train_end]
    train_feature_valid = np.isfinite(train_x).all(axis=1)
    train_target_valid = target_observed[:train_end]
    if not train_feature_valid.any():
        raise ValueError("The training split has no rows with complete feature history.")
    if not train_target_valid.any():
        raise ValueError("The training split has no observed target values.")
    x_scaler, y_scaler = MinMaxScaler(), MinMaxScaler()
    x_scaler.fit(train_x[train_feature_valid])
    y_scaler.fit(y[:train_end][train_target_valid])
    x_scaled = np.full(x.shape, np.nan, dtype=float)
    feature_valid = np.isfinite(x).all(axis=1)
    x_scaled[feature_valid] = x_scaler.transform(x[feature_valid])
    y_scaled = np.full(y.shape, np.nan, dtype=float)
    y_scaled[target_observed] = y_scaler.transform(y[target_observed])
    splits = [(0, train_end), (train_end, val_end), (val_end, n)]
    sequences = []
    for start, end in splits[:2]:
        sequences.append(make_sequences(
            x_scaled[start:end],
            y_scaled[start:end],
            lookback,
            target_mask=target_observed[start:end],
        ))
    test_start, test_end = splits[2]
    persistence_history_valid = np.zeros(n, dtype=bool)
    if n > PERSISTENCE_LAG:
        persistence_history_valid[PERSISTENCE_LAG:] = (
            target_observed[PERSISTENCE_LAG:] & target_observed[:-PERSISTENCE_LAG]
        )
    if not (
        target_observed[test_start + lookback:test_end]
        & persistence_history_valid[test_start + lookback:test_end]
    ).any():
        raise ValueError(
            "No common test targets remain; Persistence-24 requires 24 prior records with observed GSI."
        )
    test_sequences, test_labels, test_indices = make_sequences(
        x_scaled[test_start:test_end],
        y_scaled[test_start:test_end],
        lookback,
        target_mask=target_observed[test_start:test_end]
        & persistence_history_valid[test_start:test_end],
        return_indices=True,
    )
    if len(test_indices) < 2:
        raise ValueError(f"Fold {fold} requires at least two test targets common to all models.")
    sequences.append((test_sequences, test_labels))
    test_indices += test_start
    test_times = df["datetime"].iloc[test_indices].reset_index(drop=True)
    return {
        "train": sequences[0], "val": sequences[1], "test": sequences[2],
        "x_scaler": x_scaler, "y_scaler": y_scaler,
        "test_indices": test_indices,
        "test_times": test_times,
        "clean": df,
        "split_metadata": {
            "train_rows": train_end,
            "validation_rows": val_end - train_end,
            "test_rows": n - val_end,
            "train_observed_target_rows": int(target_observed[:train_end].sum()),
            "train_missing_target_rows": int((~target_observed[:train_end]).sum()),
            "validation_observed_target_rows": int(target_observed[train_end:val_end].sum()),
            "validation_missing_target_rows": int((~target_observed[train_end:val_end]).sum()),
            "test_observed_target_rows": int(target_observed[val_end:n].sum()),
            "test_missing_target_rows": int((~target_observed[val_end:n]).sum()),
            "evaluated_test_rows": len(test_indices),
            "test_targets_excluded_for_missing_lag": int(
                (target_observed[test_start + lookback:test_end]
                 & ~persistence_history_valid[test_start + lookback:test_end]).sum()
            ),
            "train_start": str(df["datetime"].iloc[0]),
            "train_end": str(df["datetime"].iloc[train_end - 1]),
            "validation_start": str(df["datetime"].iloc[train_end]),
            "validation_end": str(df["datetime"].iloc[val_end - 1]),
            "test_start": str(df["datetime"].iloc[val_end]),
            "test_end": str(df["datetime"].iloc[-1]),
            "evaluated_test_start": str(test_times.iloc[0]),
            "evaluated_test_end": str(test_times.iloc[-1]),
        },
    }


def summarize_rolling_results(results, output_dir):
    """Write descriptive summaries without treating folds or seeds as independent."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "rolling_comparison.csv", index=False)
    metrics = ["mae", "rmse", "mape", "r2"]
    for keys, filename in (
        (["city", "model", "fold"], "rolling_by_fold.csv"),
        (["city", "model", "seed"], "rolling_by_seed.csv"),
        (["city", "model"], "rolling_summary.csv"),
    ):
        grouped = results.groupby(keys, as_index=False)[metrics].agg(["mean", "std", "count"])
        grouped.columns = [
            "_".join(part for part in column if part) if isinstance(column, tuple) else column
            for column in grouped.columns
        ]
        grouped.to_csv(output_dir / filename, index=False)
    keys = ["city", "base_model", "fold", "seed"]
    ga = results[results["optimization"] == "ga"]
    random_results = results[results["optimization"] == "random"]
    pairs = ga[keys + metrics].merge(
        random_results[keys + metrics], on=keys, suffixes=("_ga", "_random"),
        validate="one_to_one",
    )
    for metric in metrics:
        pairs[f"{metric}_ga_minus_random"] = pairs[f"{metric}_ga"] - pairs[f"{metric}_random"]
    pairs.to_csv(output_dir / "rolling_ga_vs_random.csv", index=False)


def build_model(name, input_shape, params):
    units, dropout = params["units"], params["dropout"]
    if name == "LSTM":
        layers = [LSTM(units, return_sequences=True), Dropout(dropout),
                  LSTM(units // 2), Dropout(dropout), Dense(1)]
    elif name == "BiLSTM":
        layers = [Bidirectional(LSTM(units, return_sequences=True)), Dropout(dropout),
                  Bidirectional(LSTM(units // 2)), Dropout(dropout), Dense(1)]
    elif name == "CNN-LSTM":
        layers = [Conv1D(params["filters"], 3, activation="relu"), MaxPooling1D(2),
                  LSTM(units), Dropout(dropout), Dense(32, activation="relu"), Dense(1)]
    else:
        raise ValueError(f"Unknown model: {name}")
    model = Sequential([Input(shape=input_shape)] + layers)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=params["learning_rate"]),
                  loss="mse")
    return model


def fit_candidate(model_name, params, data, seed, epochs, patience, verbose=0):
    x_train, y_train = data["train"]
    x_val, y_val = data["val"]
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = build_model(model_name, x_train.shape[1:], params)
    history = model.fit(
        x_train, y_train, validation_data=(x_val, y_val), epochs=epochs,
        batch_size=params["batch_size"], verbose=verbose,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True)],
        shuffle=False,
    )
    pred = data["y_scaler"].inverse_transform(model.predict(x_val, verbose=0)).ravel()
    truth = data["y_scaler"].inverse_transform(y_val).ravel()
    rmse = float(np.sqrt(mean_squared_error(truth, pred)))
    if not math.isfinite(rmse):
        raise ValueError(f"Non-finite validation RMSE for {model_name}: {params}")
    return model, history, rmse


def data_fingerprint(data, model_name, space, seed, epochs, patience, search_settings=None):
    digest = hashlib.sha256()
    settings = ["genetic-search-v2", model_name, space, seed, epochs, patience, search_settings or {}]
    digest.update(json.dumps(settings, sort_keys=True).encode())
    for split in ("train", "val"):
        for array in data[split]:
            contiguous = np.ascontiguousarray(array)
            digest.update(str(contiguous.shape).encode())
            digest.update(str(contiguous.dtype).encode())
            digest.update(contiguous.tobytes())
    digest.update(np.asarray(data["y_scaler"].scale_).tobytes())
    return digest.hexdigest()


def genetic_search(model_name, evaluate, seed, population_size, generations, cache_path, fingerprint,
                   elite_count=2, mutation_rate=0.2):
    """Minimize validation RMSE using tournament selection, uniform crossover and elitism."""
    if population_size < 2 or generations < 1:
        raise ValueError("Population must be at least 2 and generations at least 1.")
    if not 1 <= elite_count < population_size or not 0 <= mutation_rate <= 1:
        raise ValueError("Invalid elite count or mutation rate.")
    space = search_space(model_name)
    keys = list(space)
    rng = random.Random(seed)
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as file:
            checkpoint = json.load(file)
        if checkpoint["fingerprint"] != fingerprint:
            raise ValueError(f"Search checkpoint does not match data/settings: {cache_path}. Use a new output directory.")
        cache = checkpoint["scores"]
    else:
        cache = {}

    def persist():
        tmp = cache_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as file:
            json.dump({"fingerprint": fingerprint, "scores": cache}, file, indent=2)
        tmp.replace(cache_path)

    def key_for(params):
        return json.dumps(params, sort_keys=True, separators=(",", ":"))

    seen = set()

    def score(params):
        key = key_for(params)
        seen.add(key)
        if key not in cache:
            result = float(evaluate(dict(params)))
            if not math.isfinite(result):
                raise ValueError(f"Non-finite fitness: {params}")
            cache[key] = result
            persist()
        return float(cache[key])

    def random_individual():
        return {key: rng.choice(space[key]) for key in keys}

    population = [dict(GA_SEED_CANDIDATE[model_name])] + [
        random_individual() for _ in range(population_size - 1)
    ]
    history = []
    for generation in range(1, generations + 1):
        ranked = sorted(((score(ind), ind) for ind in population), key=lambda item: item[0])
        best_score, best = ranked[0]
        history.append({"generation": generation, "best_val_rmse": best_score,
                        "mean_val_rmse": sum(item[0] for item in ranked) / len(ranked),
                        "unique_evaluations": len(seen)})
        print(f"{model_name} nesil {generation}/{generations}: doğrulama RMSE={best_score:.4f}, "
              f"benzersiz aday={len(seen)}")
        if generation == generations:
            break
        next_population = [dict(ind) for _, ind in ranked[:elite_count]]

        def tournament():
            return min(rng.sample(ranked, min(3, len(ranked))), key=lambda item: item[0])[1]

        while len(next_population) < population_size:
            left, right = tournament(), tournament()
            child = {key: rng.choice((left[key], right[key])) for key in keys}
            for key in keys:
                if rng.random() < mutation_rate:
                    child[key] = rng.choice(space[key])
            next_population.append(child)
        population = next_population
    return dict(best), float(best_score), history, cache


def random_search(model_name, evaluate, seed, evaluation_budget, cache_path, fingerprint):
    """Evaluate a seeded random sample of unique candidates, including standard parameters."""
    if evaluation_budget < 1:
        raise ValueError("evaluation_budget must be at least 1.")
    space = search_space(model_name)
    keys = list(space)
    all_candidates = [
        dict(zip(keys, values))
        for values in itertools.product(*(space[key] for key in keys))
    ]
    standard = dict(STANDARD_PARAMS[model_name])
    remaining = [candidate for candidate in all_candidates if candidate != standard]
    if evaluation_budget > len(all_candidates):
        raise ValueError(
            f"evaluation_budget ({evaluation_budget}) exceeds the {len(all_candidates)} "
            f"unique candidates in the {model_name} search space."
        )
    rng = random.Random(seed)
    candidates = [standard] + rng.sample(remaining, evaluation_budget - 1)

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as file:
            checkpoint = json.load(file)
        if checkpoint["fingerprint"] != fingerprint:
            raise ValueError(
                f"Search checkpoint does not match data/settings: {cache_path}. "
                "Use a new output directory."
            )
        cache = checkpoint["scores"]
    else:
        cache = {}

    def persist():
        tmp = cache_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as file:
            json.dump({"fingerprint": fingerprint, "scores": cache}, file, indent=2)
        tmp.replace(cache_path)

    history = []
    for candidate in candidates:
        key = json.dumps(candidate, sort_keys=True, separators=(",", ":"))
        if key not in cache:
            result = float(evaluate(dict(candidate)))
            if not math.isfinite(result):
                raise ValueError(f"Non-finite fitness: {candidate}")
            cache[key] = result
            persist()
        history.append({
            "evaluation": len(history) + 1,
            "best_val_rmse": min(float(cache[json.dumps(item, sort_keys=True, separators=(",", ":"))])
                                 for item in candidates[:len(history) + 1]),
            "unique_evaluations": len(history) + 1,
        })
    best = min(candidates, key=lambda item: float(
        cache[json.dumps(item, sort_keys=True, separators=(",", ":"))]
    ))
    best_score = float(cache[json.dumps(best, sort_keys=True, separators=(",", ":"))])
    return dict(best), best_score, history, cache


def prediction_metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mape": float(np.mean(np.abs((actual - predicted) /
                                     np.clip(np.abs(actual), 1e-8, None))) * 100),
        "r2": float(r2_score(actual, predicted)),
    }


def evaluate_test(model, data):
    x_test, y_test = data["test"]
    predicted = data["y_scaler"].inverse_transform(model.predict(x_test, verbose=0)).ravel()
    actual = data["y_scaler"].inverse_transform(y_test).ravel()
    return prediction_metrics(actual, predicted), actual, predicted


def evaluate_persistence(data, target):
    """Evaluate Persistence-24 on the shared set of valid model test targets."""
    clean = data["clean"]
    indices = data["test_indices"]
    if not len(indices):
        raise ValueError(f"Persistence baseline requires {PERSISTENCE_LAG} prior records.")
    predicted = clean[target].iloc[indices - PERSISTENCE_LAG].to_numpy()
    actual = data["y_scaler"].inverse_transform(data["test"][1]).ravel()
    return prediction_metrics(actual, predicted), actual, predicted
