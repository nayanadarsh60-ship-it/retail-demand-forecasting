from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.feature_engineering import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    add_calendar_features,
    add_lag_and_rolling_features,
    build_features_pipeline,
)


def load_featured_data(path: str | Path = "data/processed/features_sales_data.csv") -> pd.DataFrame:
    """Load pre-engineered ML dataset, or build it if missing."""
    file_path = Path(path)
    if file_path.exists():
        df = pd.read_csv(file_path)
    else:
        df, _ = build_features_pipeline()

    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values(["Date", "Store_ID", "Product_ID"]).reset_index(drop=True)


def chronological_train_test_split(
    df: pd.DataFrame,
    test_ratio: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split dataset strictly by chronological Date without shuffling."""
    if not 0.05 <= test_ratio <= 0.50:
        raise ValueError("test_ratio 0.05 aur 0.50 ke beech hona chahiye.")

    df_sorted = df.sort_values("Date").reset_index(drop=True)
    unique_dates = np.sort(df_sorted["Date"].dt.normalize().unique())
    split_idx = int(len(unique_dates) * (1.0 - test_ratio))
    split_idx = max(1, min(split_idx, len(unique_dates) - 1))

    cutoff_date = pd.Timestamp(unique_dates[split_idx])
    train_df = df_sorted[df_sorted["Date"] < cutoff_date].copy()
    test_df = df_sorted[df_sorted["Date"] >= cutoff_date].copy()

    return train_df, test_df, cutoff_date


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate MAE, RMSE, and safe MAPE (excluding zero actuals)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))

    non_zero_mask = y_true_arr > 0
    if np.any(non_zero_mask):
        mape = float(
            np.mean(
                np.abs((y_true_arr[non_zero_mask] - y_pred_arr[non_zero_mask]) / y_true_arr[non_zero_mask])
            )
            * 100.0
        )
    else:
        mape = 0.0

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "MAPE_Pct": round(mape, 2),
    }


def compute_seasonal_naive_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """7-day seasonal naive baseline per Store_ID + Product_ID (no future leakage)."""
    history = train_df[["Date", "Store_ID", "Product_ID", TARGET_COLUMN]].copy()
    history["Lookup_Date"] = history["Date"] + pd.Timedelta(days=7)
    history = history.rename(columns={TARGET_COLUMN: "Naive_Pred"})[
        ["Lookup_Date", "Store_ID", "Product_ID", "Naive_Pred"]
    ]

    merged = test_df[["Date", "Store_ID", "Product_ID"]].copy()
    merged["Lookup_Date"] = merged["Date"]
    merged = merged.merge(history, on=["Lookup_Date", "Store_ID", "Product_ID"], how="left")

    fallback = float(train_df[TARGET_COLUMN].mean())
    return merged["Naive_Pred"].fillna(fallback).clip(lower=0.0).to_numpy()


def train_and_evaluate_models(
    df: pd.DataFrame | None = None,
    test_ratio: float = 0.20,
    models_dir: str | Path = "models",
) -> dict:
    """Train Linear Regression & Random Forest on chronological split, evaluate, and save models."""
    full_df = df.copy() if df is not None else load_featured_data()
    train_df, test_df, cutoff_date = chronological_train_test_split(full_df, test_ratio=test_ratio)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].to_numpy()
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].to_numpy()

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = np.clip(lr_model.predict(X_test), 0.0, None)

    rf_model = RandomForestRegressor(
        n_estimators=80,
        max_depth=14,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=42,
    )
    rf_model.fit(X_train, y_train)
    rf_pred = np.clip(rf_model.predict(X_test), 0.0, None)

    naive_pred = compute_seasonal_naive_baseline(train_df, test_df)

    metrics_table = pd.DataFrame(
        [
            {"Model": "Seasonal Naive (7-Day)", **compute_metrics(y_test, naive_pred)},
            {"Model": "Linear Regression (Baseline)", **compute_metrics(y_test, lr_pred)},
            {"Model": "Random Forest Regressor", **compute_metrics(y_test, rf_pred)},
        ]
    )

    comparison_df = test_df[
        ["Date", "Store_ID", "Store_Name", "Product_ID", "Product_Name", "Category", "Unit_Price"]
    ].copy()
    comparison_df["Actual_Units"] = y_test
    comparison_df["LR_Predicted_Units"] = np.round(lr_pred, 2)
    comparison_df["RF_Predicted_Units"] = np.round(rf_pred, 2)
    comparison_df["RF_Error"] = np.round(comparison_df["Actual_Units"] - comparison_df["RF_Predicted_Units"], 2)

    feature_importance = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Importance": np.round(rf_model.feature_importances_, 4),
        }
    ).sort_values("Importance", ascending=False).reset_index(drop=True)

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr_model, out_dir / "baseline_lr.joblib")
    joblib.dump(rf_model, out_dir / "random_forest_demand.joblib")
    joblib.dump(
        {
            "feature_columns": FEATURE_COLUMNS,
            "cutoff_date": str(cutoff_date.date()),
            "train_rows": len(train_df),
            "test_rows": len(test_df),
        },
        out_dir / "model_metadata.joblib",
    )

    return {
        "train_df": train_df,
        "test_df": test_df,
        "cutoff_date": cutoff_date,
        "metrics": metrics_table,
        "comparison": comparison_df,
        "feature_importance": feature_importance,
        "lr_model": lr_model,
        "rf_model": rf_model,
    }


def forecast_future_demand(
    history_df: pd.DataFrame,
    rf_model: RandomForestRegressor,
    horizon_days: int = 14,
) -> pd.DataFrame:
    """Recursively forecast next N days per Store_ID + Product_ID using Random Forest."""
    if horizon_days < 1 or horizon_days > 90:
        raise ValueError("horizon_days 1 se 90 ke beech hona chahiye.")

    base = history_df.sort_values(["Store_ID", "Product_ID", "Date"]).copy()
    base["Date"] = pd.to_datetime(base["Date"])
    max_date = base["Date"].max()

    meta_cols = [
        "Store_ID",
        "Store_Name",
        "Product_ID",
        "Product_Name",
        "Category",
        "Unit_Price",
        "Store_ID_Code",
        "Product_ID_Code",
        "Category_Code",
    ]
    series_meta = base.groupby(["Store_ID", "Product_ID"], as_index=False)[meta_cols].last()

    recent_cutoff = max_date - pd.Timedelta(days=35)
    working_df = base[base["Date"] >= recent_cutoff][
        ["Date", "Store_ID", "Product_ID", "Units_Sold", "Revenue", "Is_Promo"]
    ].copy()

    future_records = []

    for step in range(1, horizon_days + 1):
        next_date = max_date + pd.Timedelta(days=step)
        step_rows = series_meta[["Store_ID", "Product_ID"]].copy()
        step_rows["Date"] = next_date
        step_rows["Units_Sold"] = np.nan
        step_rows["Revenue"] = np.nan
        step_rows["Is_Promo"] = 0

        combined = pd.concat(
            [
                working_df,
                step_rows[["Date", "Store_ID", "Product_ID", "Units_Sold", "Revenue", "Is_Promo"]],
            ],
            ignore_index=True,
        )
        combined["Date"] = pd.to_datetime(combined["Date"])
        combined["Year"] = combined["Date"].dt.year
        combined["Month"] = combined["Date"].dt.month
        combined["Month_Name"] = combined["Date"].dt.strftime("%b")
        combined["Day_Of_Week"] = combined["Date"].dt.dayofweek
        combined["Day_Name"] = combined["Date"].dt.day_name()
        combined["Is_Weekend"] = (combined["Day_Of_Week"] >= 5).astype(int)

        combined = add_calendar_features(combined)
        combined = add_lag_and_rolling_features(combined).reset_index(drop=True)

        target_day_df = combined[combined["Date"] == next_date].copy()
        meta_lookup = series_meta.drop(columns=["Store_ID", "Product_ID"], errors="ignore")
        target_day_df = target_day_df.merge(
            series_meta[["Store_ID", "Product_ID"]].assign(**meta_lookup.to_dict("list")),
            on=["Store_ID", "Product_ID"],
            how="left",
        )

        X_next = target_day_df[FEATURE_COLUMNS].fillna(0.0)
        preds = np.clip(np.round(rf_model.predict(X_next), 1), 0.0, None)

        target_day_df["Forecast_Units"] = preds
        target_day_df["Forecast_Revenue"] = np.round(preds * target_day_df["Unit_Price"], 2)

        out_cols = [
            "Date",
            "Store_ID",
            "Store_Name",
            "Product_ID",
            "Product_Name",
            "Category",
            "Forecast_Units",
            "Forecast_Revenue",
        ]
        future_records.append(target_day_df[out_cols])

        next_hist = pd.DataFrame(
            {
                "Date": next_date,
                "Store_ID": target_day_df["Store_ID"],
                "Product_ID": target_day_df["Product_ID"],
                "Units_Sold": preds,
                "Revenue": target_day_df["Forecast_Revenue"],
                "Is_Promo": 0,
            }
        )
        working_df = pd.concat([working_df, next_hist], ignore_index=True)
        trim_date = next_date - pd.Timedelta(days=35)
        working_df = working_df[pd.to_datetime(working_df["Date"]) >= trim_date]

    forecast_df = pd.concat(future_records, ignore_index=True)
    return forecast_df.sort_values(["Date", "Store_ID", "Product_ID"]).reset_index(drop=True)


if __name__ == "__main__":
    results = train_and_evaluate_models()
    print(f"Chronological Split Cutoff Date: {results['cutoff_date'].date()}")
    print(f"Train rows: {len(results['train_df']):,} | Test rows: {len(results['test_df']):,}\n")

    print("=== Model Evaluation Metrics (Test Set) ===")
    print(results["metrics"].to_string(index=False))

    print("\n=== Top 8 Most Important Features (Random Forest) ===")
    print(results["feature_importance"].head(8).to_string(index=False))

    future_14d = forecast_future_demand(results["test_df"], results["rf_model"], horizon_days=14)
    print(f"\n=== 14-Day Recursive Forecast Generated: {len(future_14d):,} rows ===")
    print(f"Forecast window: {future_14d['Date'].min().date()} to {future_14d['Date'].max().date()}")