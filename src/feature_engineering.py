from pathlib import Path
import numpy as np
import pandas as pd

from src.eda import load_cleaned_sales


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and cyclical trigonometric encoding features."""
    df = df.copy()
    dt = df["Date"]

    df["Day_Of_Year"] = dt.dt.dayofyear.astype(int)
    df["Week_Of_Year"] = dt.dt.isocalendar().week.astype(int)
    df["Quarter"] = dt.dt.quarter.astype(int)

    # Cyclical encoding taaki month aur day-of-week circular continuity samjhein
    df["Month_Sin"] = np.sin(2 * np.pi * df["Month"] / 12.0).round(6)
    df["Month_Cos"] = np.cos(2 * np.pi * df["Month"] / 12.0).round(6)
    df["Dow_Sin"] = np.sin(2 * np.pi * df["Day_Of_Week"] / 7.0).round(6)
    df["Dow_Cos"] = np.cos(2 * np.pi * df["Day_Of_Week"] / 7.0).round(6)

    return df


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    lags: tuple[int, ...] = (1, 7, 14, 28),
    windows: tuple[int, ...] = (7, 14, 28),
) -> pd.DataFrame:
    """Create leakage-free lag and rolling statistics per Store_ID + Product_ID."""
    df = df.sort_values(["Store_ID", "Product_ID", "Date"]).reset_index(drop=True).copy()
    group_cols = ["Store_ID", "Product_ID"]

    # Lag features on Units_Sold
    for lag in lags:
        df[f"Lag_{lag}"] = df.groupby(group_cols)["Units_Sold"].shift(lag)

    # Shifted series (sirf past values till t-1) rolling stats ke liye
    shifted_units = df.groupby(group_cols)["Units_Sold"].shift(1)

    for win in windows:
        grouped_shifted = shifted_units.groupby([df["Store_ID"], df["Product_ID"]])
        df[f"Rolling_Mean_{win}"] = (
            grouped_shifted.transform(lambda s: s.rolling(window=win, min_periods=1).mean()).round(4)
        )
        df[f"Rolling_Std_{win}"] = (
            grouped_shifted.transform(lambda s: s.rolling(window=win, min_periods=1).std()).fillna(0.0).round(4)
        )

    # Revenue lag bhi helpful context deta hai
    df["Rev_Lag_7"] = df.groupby(group_cols)["Revenue"].shift(7)

    return df


def add_categorical_codes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Encode Store_ID, Product_ID, and Category as clean numeric codes."""
    df = df.copy()
    encoders = {}

    for col in ["Store_ID", "Product_ID", "Category"]:
        categories = sorted(df[col].astype(str).unique().tolist())
        mapping = {val: idx for idx, val in enumerate(categories)}
        encoders[col] = mapping
        df[f"{col}_Code"] = df[col].astype(str).map(mapping).astype(int)

    return df, encoders


FEATURE_COLUMNS = [
    "Store_ID_Code",
    "Product_ID_Code",
    "Category_Code",
    "Unit_Price",
    "Is_Promo",
    "Is_Weekend",
    "Day_Of_Week",
    "Month",
    "Quarter",
    "Day_Of_Year",
    "Week_Of_Year",
    "Month_Sin",
    "Month_Cos",
    "Dow_Sin",
    "Dow_Cos",
    "Lag_1",
    "Lag_7",
    "Lag_14",
    "Lag_28",
    "Rolling_Mean_7",
    "Rolling_Std_7",
    "Rolling_Mean_14",
    "Rolling_Std_14",
    "Rolling_Mean_28",
    "Rolling_Std_28",
    "Rev_Lag_7",
]

TARGET_COLUMN = "Units_Sold"


def build_features_pipeline(
    df: pd.DataFrame | None = None,
    output_path: str | Path = "data/processed/features_sales_data.csv",
    drop_initial_na: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Run full feature engineering pipeline and save processed dataset."""
    base_df = df.copy() if df is not None else load_cleaned_sales()

    feat_df = add_calendar_features(base_df)
    feat_df = add_lag_and_rolling_features(feat_df)
    feat_df, encoders = add_categorical_codes(feat_df)

    initial_rows = len(feat_df)
    if drop_initial_na:
        # Lag_28 ki wajah se har series ke pehle 28 din mein Lag_28 NaN hoga
        feat_df = feat_df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)

    feat_df = feat_df.sort_values(["Date", "Store_ID", "Product_ID"]).reset_index(drop=True)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    save_df = feat_df.copy()
    save_df["Date"] = save_df["Date"].dt.strftime("%Y-%m-%d")
    save_df.to_csv(out_file, index=False)

    summary = {
        "rows_before_lag_drop": initial_rows,
        "rows_after_feature_prep": len(feat_df),
        "total_features": len(FEATURE_COLUMNS),
        "output_path": str(out_file),
    }
    return feat_df, summary


if __name__ == "__main__":
    features_df, report = build_features_pipeline()
    print("Feature Engineering Summary:")
    for k, v in report.items():
        print(f"  - {k}: {v}")
    print(f"Date range in ML dataset: {features_df['Date'].min().date()} to {features_df['Date'].max().date()}")