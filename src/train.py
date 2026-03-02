import argparse
import os
import json
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

# OneHotEncoder: в sklearn 1.2+ параметр sparse_output, в старых - sparse
from sklearn.preprocessing import OneHotEncoder

from catboost import CatBoostRegressor

from features import (
    clean_and_engineer,
    split_features_target,
    CAT_COLS_DEFAULT,
    NUM_COLS_DEFAULT,
)



def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate(name, y_true, y_pred):
    return {
        "model": name,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
    }


def log_step(msg: str):
    print(f"\n[INFO] {msg}", flush=True)


def sample_df(X, y, max_rows: int, random_state: int = 42):
    """Сэмплинг без потери соответствия X/y."""
    if max_rows is None or max_rows <= 0:
        return X, y
    if len(X) <= max_rows:
        return X, y
    idx = X.sample(n=max_rows, random_state=random_state).index
    return X.loc[idx], y.loc[idx]


def build_ohe():
    """Совместимость sklearn: sparse_output (new) / sparse (old)."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def fix_catboost_cats(df: pd.DataFrame, cat_cols: list, na_token: str = "NA") -> pd.DataFrame:
    """
    CatBoost требует, чтобы категориальные признаки были строками или int.
    Если там float (например 2.0) или NaN — будет ошибка.
    Поэтому:
      - приводим к pandas string dtype
      - заполняем NaN специальным токеном
      - аккуратно приводим "2.0" -> "2" там, где это реально целые ID
    """
    if not cat_cols:
        return df

    df = df.copy()

    for c in cat_cols:
        if c not in df.columns:
            continue

        s = df[c]

       
        if pd.api.types.is_numeric_dtype(s):
            
            s_int = pd.to_numeric(s, errors="coerce").round(0)
            
            s_int = s_int.astype("Int64")
            s_str = s_int.astype("string").fillna(na_token)
            df[c] = s_str
        else:
            
            df[c] = s.astype("string").fillna(na_token)

        
        df[c] = df[c].str.replace(r"\.0$", "", regex=True)

    return df



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to data.csv")
    ap.add_argument("--target", default="fare_amount")
    ap.add_argument("--out_dir", default="models")

    ap.add_argument("--use_gpu", action="store_true", help="Use GPU for CatBoost if available")
    ap.add_argument("--gpu_devices", default="0", help="GPU devices string for CatBoost, e.g. '0' or '0:1'")

    
    ap.add_argument(
        "--max_train_rows_cb",
        type=int,
        default=500_000,
        help="Max rows for CatBoost train (default: 500000). 0 or negative = no limit.",
    )
    ap.add_argument(
        "--max_train_rows_sklearn",
        type=int,
        default=200_000,
        help="Max rows for sklearn models train (default: 200000). 0 or negative = no limit.",
    )

    
    ap.add_argument("--skip_rf", action="store_true", help="Skip RandomForest training")
    ap.add_argument("--skip_mlp", action="store_true", help="Skip MLPRegressor training")
    ap.add_argument("--only_catboost", action="store_true", help="Train only CatBoost (fastest)")

    
    ap.add_argument("--cb_iterations", type=int, default=1200)
    ap.add_argument("--cb_depth", type=int, default=8)
    ap.add_argument("--cb_lr", type=float, default=0.08)
    ap.add_argument("--cb_early_stop", type=int, default=200)

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    log_step("Loading CSV...")
    t = time.time()
    df = pd.read_csv(args.data, low_memory=False)
    log_step(f"Loaded CSV shape: {df.shape} (time: {time.time() - t:.1f}s)")

    log_step("Cleaning & feature engineering...")
    t = time.time()
    df = clean_and_engineer(df, target=args.target)
    log_step(f"After clean shape: {df.shape} (time: {time.time() - t:.1f}s)")

    log_step("Splitting X/y...")
    X, y = split_features_target(df, args.target)

    cat_cols = [c for c in CAT_COLS_DEFAULT if c in X.columns]
    num_cols = [c for c in NUM_COLS_DEFAULT if c in X.columns]
    log_step(f"Using features -> cat: {len(cat_cols)}, num: {len(num_cols)}")

    if len(cat_cols) == 0 and len(num_cols) == 0:
        raise ValueError("No features found. Check column names and CAT_COLS_DEFAULT/NUM_COLS_DEFAULT in features.py")

    log_step("Train/Val/Test split (70/15/15)...")
    t = time.time()
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42)
    log_step(f"Split done (time: {time.time() - t:.1f}s)")
    log_step(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", build_ohe()),
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )

    results = []

    
    if not args.only_catboost:
        t = time.time()
        log_step("Training Ridge (sklearn)...")
        X_train_sk, y_train_sk = sample_df(X_train, y_train, args.max_train_rows_sklearn, 42)
        ridge = Pipeline(steps=[
            ("prep", preprocess),
            ("model", Ridge(alpha=1.0, random_state=42)),
        ])
        ridge.fit(X_train_sk, y_train_sk)
        results.append(evaluate("Ridge", y_val, ridge.predict(X_val)))
        log_step(f"Ridge done (time: {time.time() - t:.1f}s)")

    
    if (not args.only_catboost) and (not args.skip_rf):
        t = time.time()
        log_step("Training RandomForest (sklearn, optimized)...")
        X_train_sk, y_train_sk = sample_df(X_train, y_train, args.max_train_rows_sklearn, 42)

        rf = Pipeline(steps=[
            ("prep", preprocess),
            ("model", RandomForestRegressor(
                n_estimators=80,
                random_state=42,
                n_jobs=-1,
                max_depth=18,
                min_samples_leaf=10,
                max_samples=0.2,  
            )),
        ])
        rf.fit(X_train_sk, y_train_sk)
        results.append(evaluate("RandomForest", y_val, rf.predict(X_val)))
        log_step(f"RandomForest done (time: {time.time() - t:.1f}s)")

    
    if (not args.only_catboost) and (not args.skip_mlp):
        t = time.time()
        log_step("Training MLPRegressor (sklearn)...")
        X_train_sk, y_train_sk = sample_df(X_train, y_train, args.max_train_rows_sklearn, 42)

        mlp = Pipeline(steps=[
            ("prep", preprocess),
            ("model", MLPRegressor(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                learning_rate_init=1e-3,
                max_iter=20,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1,
            )),
        ])
        mlp.fit(X_train_sk, y_train_sk)
        results.append(evaluate("MLPRegressor", y_val, mlp.predict(X_val)))
        log_step(f"MLPRegressor done (time: {time.time() - t:.1f}s)")

    
    log_step("Preparing data for CatBoost...")
    X_train_cb = X_train[cat_cols + num_cols].copy()
    X_val_cb = X_val[cat_cols + num_cols].copy()
    X_test_cb = X_test[cat_cols + num_cols].copy()

    
    X_train_cb = fix_catboost_cats(X_train_cb, cat_cols, na_token="NA")
    X_val_cb = fix_catboost_cats(X_val_cb, cat_cols, na_token="NA")
    X_test_cb = fix_catboost_cats(X_test_cb, cat_cols, na_token="NA")

    
    X_train_cb, y_train_cb = sample_df(X_train_cb, y_train, args.max_train_rows_cb, 42)

    cb_params = dict(
        iterations=args.cb_iterations,
        learning_rate=args.cb_lr,
        depth=args.cb_depth,
        loss_function="MAE",
        random_seed=42,
        verbose=50,
        thread_count=-1,
    )

    if args.use_gpu:
        cb_params["task_type"] = "GPU"
        cb_params["devices"] = args.gpu_devices

    log_step(f"Training CatBoost... (gpu={args.use_gpu})")
    log_step(f"CatBoost params: {cb_params}")
    t = time.time()

    try:
        cb = CatBoostRegressor(**cb_params)
        cb.fit(
            X_train_cb, y_train_cb,
            eval_set=(X_val_cb, y_val),
            cat_features=cat_cols,
            use_best_model=True,
            early_stopping_rounds=args.cb_early_stop,
        )
    except Exception as e:
        log_step(f"CatBoost failed with GPU={args.use_gpu}. Error:\n{e}\nSwitching to CPU...")
        cb_params.pop("task_type", None)
        cb_params.pop("devices", None)
        cb = CatBoostRegressor(**cb_params)
        cb.fit(
            X_train_cb, y_train_cb,
            eval_set=(X_val_cb, y_val),
            cat_features=cat_cols,
            use_best_model=True,
            early_stopping_rounds=args.cb_early_stop,
        )

    results.append(evaluate("CatBoost", y_val, cb.predict(X_val_cb)))
    log_step(f"CatBoost done (time: {time.time() - t:.1f}s)")

    
    results_sorted = sorted(results, key=lambda d: d["MAE"])
    best_name = results_sorted[0]["model"]

    print("\n=== Validation results (sorted by MAE) ===")
    for r in results_sorted:
        print(r)

    
    if best_name == "CatBoost":
        pred_test = cb.predict(X_test_cb)
        final = evaluate("CatBoost(TEST)", y_test, pred_test)
        model_pack = {
            "model": cb,
            "cat_cols": cat_cols,
            "num_cols": num_cols,
            "target": args.target,
            "best_model": "CatBoost",
        }
    else:
        model_map = {}
        if not args.only_catboost:
            
            if "Ridge" in [r["model"] for r in results]:
                model_map["Ridge"] = ridge
            if (not args.skip_rf) and ("RandomForest" in [r["model"] for r in results]):
                model_map["RandomForest"] = rf
            if (not args.skip_mlp) and ("MLPRegressor" in [r["model"] for r in results]):
                model_map["MLPRegressor"] = mlp

        best_model = model_map[best_name]
        pred_test = best_model.predict(X_test)
        final = evaluate(f"{best_name}(TEST)", y_test, pred_test)
        model_pack = {
            "model": best_model,
            "target": args.target,
            "best_model": best_name,
        }

    model_path = os.path.join(args.out_dir, "model.joblib")
    joblib.dump(model_pack, model_path)

    print("\n=== TEST result ===")
    print(final)

    metrics_path = os.path.join(args.out_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"val": results_sorted, "test": final}, f, ensure_ascii=False, indent=2)

    print("\nSaved model to:", model_path)
    print("Saved metrics to:", metrics_path)
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
