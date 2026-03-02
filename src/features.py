import pandas as pd
import numpy as np

MONEY_LEAK_COLS = {
    "tip_amount", "tolls_amount", "mta_tax", "extra",
    "improvement_surcharge", "congestion_surcharge", "total_amount"
}

CAT_COLS_DEFAULT = [
    "VendorID", "RatecodeID", "store_and_fwd_flag",
    "PULocationID", "DOLocationID", "payment_type"
]

NUM_COLS_DEFAULT = [
    "passenger_count", "trip_distance",
    "trip_duration_min", "pickup_hour", "pickup_dayofweek", "pickup_month",
    "speed_mph"
]

def clean_and_engineer(df: pd.DataFrame, target: str = "fare_amount") -> pd.DataFrame:
    df = df.copy()

    pickup_col = "tpep_pickup_datetime" if "tpep_pickup_datetime" in df.columns else "pickup_datetime"
    dropoff_col = "tpep_dropoff_datetime" if "tpep_dropoff_datetime" in df.columns else "dropoff_datetime"

    df[pickup_col] = pd.to_datetime(df[pickup_col], errors="coerce")
    if dropoff_col in df.columns:
        df[dropoff_col] = pd.to_datetime(df[dropoff_col], errors="coerce")

    if dropoff_col in df.columns:
        dur = (df[dropoff_col] - df[pickup_col]).dt.total_seconds() / 60.0
        df["trip_duration_min"] = dur
    else:
        df["trip_duration_min"] = np.nan

    df["pickup_hour"] = df[pickup_col].dt.hour
    df["pickup_dayofweek"] = df[pickup_col].dt.dayofweek
    df["pickup_month"] = df[pickup_col].dt.month

    df["speed_mph"] = df["trip_distance"] / (df["trip_duration_min"] / 60.0 + 1e-6)

    if "passenger_count" in df.columns:
        mode_val = df["passenger_count"].mode(dropna=True)
        fill_val = mode_val.iloc[0] if len(mode_val) else 1
        df["passenger_count"] = df["passenger_count"].fillna(fill_val)
        df["passenger_count"] = df["passenger_count"].clip(1, 6)

    if "trip_distance" in df.columns:
        df["trip_distance"] = pd.to_numeric(df["trip_distance"], errors="coerce")
        df = df[df["trip_distance"].notna()]
        df = df[df["trip_distance"] > 0]
        q_hi = df["trip_distance"].quantile(0.995)
        df = df[df["trip_distance"] <= q_hi]

    df["trip_duration_min"] = pd.to_numeric(df["trip_duration_min"], errors="coerce")
    df = df[df["trip_duration_min"].isna() | ((df["trip_duration_min"] >= 1) & (df["trip_duration_min"] <= 180))]

    df["speed_mph"] = pd.to_numeric(df["speed_mph"], errors="coerce")
    df = df[df["speed_mph"].isna() | ((df["speed_mph"] >= 0) & (df["speed_mph"] <= 80))]

    for c in MONEY_LEAK_COLS:
        if c in df.columns and c != target:
            df = df.drop(columns=[c])

    if target in df.columns:
        df[target] = pd.to_numeric(df[target], errors="coerce")
        df = df[df[target].notna()]
        df = df[df[target] > 0]
        q_hi = df[target].quantile(0.995)
        df = df[df[target] <= q_hi]

    return df


def split_features_target(df: pd.DataFrame, target: str):
    y = df[target].astype(float)
    X = df.drop(columns=[target])
    return X, y
