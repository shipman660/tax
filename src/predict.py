import argparse
import os
import joblib
import pandas as pd

from features import clean_and_engineer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to CSV with trips")
    ap.add_argument("--model", default="models/model.joblib", help="Path to trained model.joblib")
    ap.add_argument("--out", default="predictions.csv", help="Output CSV path")
    ap.add_argument("--target", default="fare_amount", help="Target column name (if exists in data)")
    args = ap.parse_args()

    pack = joblib.load(args.model)
    model = pack["model"]
    best_model = pack.get("best_model", "CatBoost")
    target = pack.get("target", args.target)

    df_raw = pd.read_csv(args.data, low_memory=False)

    
    df_fe = clean_and_engineer(df_raw, target=target)

    
    if target in df_fe.columns:
        X = df_fe.drop(columns=[target])
    else:
        X = df_fe

    if best_model == "CatBoost":
        cat_cols = pack.get("cat_cols", [])
        num_cols = pack.get("num_cols", [])
        used_cols = [c for c in (cat_cols + num_cols) if c in X.columns]
        X_used = X[used_cols].copy()

        
        for c in cat_cols:
            if c in X_used.columns:
                X_used[c] = X_used[c].astype("string").fillna("NA")

        preds = model.predict(X_used)
    else:
        preds = model.predict(X)

    
    df_out = df_fe.copy()
    df_out["fare_pred"] = preds

    df_out.to_csv(args.out, index=False)
    print("Saved predictions to:", os.path.abspath(args.out))
    print("Rows in output:", len(df_out))

if __name__ == "__main__":
    main()
