import argparse
import joblib
import pandas as pd

from features import clean_and_engineer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/model.joblib", help="Path to model.joblib")

    
    ap.add_argument("--pickup_datetime", required=True, help="e.g. '2017-06-01 18:20:00'")
    ap.add_argument("--trip_distance", type=float, required=True)

    ap.add_argument("--pickup_longitude", type=float, required=True)
    ap.add_argument("--pickup_latitude", type=float, required=True)
    ap.add_argument("--dropoff_longitude", type=float, required=True)
    ap.add_argument("--dropoff_latitude", type=float, required=True)

    ap.add_argument("--passenger_count", type=int, default=1)

    
    ap.add_argument("--VendorID", default="2")
    ap.add_argument("--RatecodeID", default="1")
    ap.add_argument("--payment_type", default="1")
    ap.add_argument("--store_and_fwd_flag", default="N")

    args = ap.parse_args()

    pack = joblib.load(args.model)
    model = pack["model"]
    best_model = pack.get("best_model", "CatBoost")
    target = pack.get("target", "fare_amount")
    cat_cols = pack.get("cat_cols", [])
    num_cols = pack.get("num_cols", [])

    
    row = {
        "pickup_datetime": args.pickup_datetime,
        "trip_distance": args.trip_distance,
        "pickup_longitude": args.pickup_longitude,
        "pickup_latitude": args.pickup_latitude,
        "dropoff_longitude": args.dropoff_longitude,
        "dropoff_latitude": args.dropoff_latitude,
        "passenger_count": args.passenger_count,
        "VendorID": args.VendorID,
        "RatecodeID": args.RatecodeID,
        "payment_type": args.payment_type,
        "store_and_fwd_flag": args.store_and_fwd_flag,
    }

    df = pd.DataFrame([row])

    
    df_fe = clean_and_engineer(df, target=target)

    
    if target in df_fe.columns:
        X = df_fe.drop(columns=[target])
    else:
        X = df_fe

    if best_model == "CatBoost":
        used_cols = [c for c in (cat_cols + num_cols) if c in X.columns]
        X_used = X[used_cols].copy()

        
        for c in cat_cols:
            if c in X_used.columns:
                X_used[c] = X_used[c].astype("string").fillna("NA")

        pred = float(model.predict(X_used)[0])
    else:
        pred = float(model.predict(X)[0])

    print(f"Predicted fare: {pred:.2f}")


if __name__ == "__main__":
    main()
