from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd


REQUIRED_SALES_COLUMNS = [
    "Date",
    "Store_ID",
    "Product_ID",
    "Units_Sold",
    "Revenue",
    "Category",
]


def load_sales_file(file_path: str | Path) -> pd.DataFrame:
    """Load sales data from a CSV or Excel (.xlsx / .xls) file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File nahi mili: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file format '{suffix}'. Sirf CSV ya Excel use karein.")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names and map common variants to expected names."""
    df = df.copy()
    df.columns = [str(col).strip().replace(" ", "_") for col in df.columns]

    rename_map = {
        "date": "Date",
        "order_date": "Date",
        "transaction_date": "Date",
        "store_id": "Store_ID",
        "store": "Store_ID",
        "store_name": "Store_Name",
        "product_id": "Product_ID",
        "sku": "Product_ID",
        "item_id": "Product_ID",
        "product_name": "Product_Name",
        "item_name": "Product_Name",
        "product_category": "Category",
        "category": "Category",
        "units_sold": "Units_Sold",
        "quantity": "Units_Sold",
        "qty": "Units_Sold",
        "sales": "Revenue",
        "revenue": "Revenue",
        "total_sales": "Revenue",
        "unit_price": "Unit_Price",
        "price": "Unit_Price",
        "is_promo": "Is_Promo",
    }

    actual_renames = {
        col: rename_map[col.lower()]
        for col in df.columns
        if col.lower() in rename_map and rename_map[col.lower()] not in df.columns
    }
    return df.rename(columns=actual_renames)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values in dates, IDs, categories, and numeric sales columns."""
    df = df.copy()

    # Date parse karein aur invalid dates hata dein
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])

    # Text / ID / Category columns fill karein
    if "Store_Name" not in df.columns:
        df["Store_Name"] = df["Store_ID"].astype(str)
    else:
        df["Store_Name"] = df["Store_Name"].fillna(df["Store_ID"].astype(str))

    if "Product_Name" not in df.columns:
        df["Product_Name"] = df["Product_ID"].astype(str)
    else:
        df["Product_Name"] = df["Product_Name"].fillna(df["Product_ID"].astype(str))

    df["Category"] = df["Category"].fillna("Uncategorized").astype(str).str.strip()
    df["Store_ID"] = df["Store_ID"].astype(str).str.strip()
    df["Product_ID"] = df["Product_ID"].astype(str).str.strip()

    # Numeric columns convert karein
    df["Units_Sold"] = pd.to_numeric(df["Units_Sold"], errors="coerce")
    df["Revenue"] = pd.to_numeric(df["Revenue"], errors="coerce")

    if "Unit_Price" in df.columns:
        df["Unit_Price"] = pd.to_numeric(df["Unit_Price"], errors="coerce")
    else:
        safe_units = df["Units_Sold"].replace(0, np.nan)
        df["Unit_Price"] = (df["Revenue"] / safe_units).round(2)

    # Agar Unit_Price missing hai to existing Unit_Price ya Revenue/Units se fill karein
    inferred_price = df["Revenue"] / df["Units_Sold"].replace(0, np.nan)
    df["Unit_Price"] = df["Unit_Price"].fillna(inferred_price)
    median_price = df["Unit_Price"].median()
    df["Unit_Price"] = df["Unit_Price"].fillna(median_price if pd.notna(median_price) else 1.0)

    # Units_Sold aur Revenue ke missing values fill karein
    df["Units_Sold"] = df["Units_Sold"].fillna(0).clip(lower=0)
    df["Revenue"] = df["Revenue"].fillna((df["Units_Sold"] * df["Unit_Price"]).round(2)).clip(lower=0.0)

    # Agar Units_Sold > 0 aur Revenue == 0 hai to Revenue recalculate karein
    zero_rev_mask = (df["Units_Sold"] > 0) & (df["Revenue"] == 0)
    df.loc[zero_rev_mask, "Revenue"] = (
        df.loc[zero_rev_mask, "Units_Sold"] * df.loc[zero_rev_mask, "Unit_Price"]
    ).round(2)

    if "Is_Promo" not in df.columns:
        df["Is_Promo"] = 0
    else:
        df["Is_Promo"] = pd.to_numeric(df["Is_Promo"], errors="coerce").fillna(0).astype(int)

    df["Units_Sold"] = df["Units_Sold"].round().astype(int)
    df["Revenue"] = df["Revenue"].round(2)
    df["Unit_Price"] = df["Unit_Price"].round(2)

    return df


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove exact rows and duplicate Date + Store_ID + Product_ID records."""
    df = df.copy()
    initial_count = len(df)

    df = df.drop_duplicates()
    df = df.sort_values(["Date", "Store_ID", "Product_ID"])
    df = df.drop_duplicates(subset=["Date", "Store_ID", "Product_ID"], keep="last")

    removed_count = initial_count - len(df)
    return df.reset_index(drop=True), removed_count


def detect_and_handle_outliers(df: pd.DataFrame, cap_outliers: bool = True) -> tuple[pd.DataFrame, int]:
    """Detect Units_Sold outliers per Product_ID using IQR and optionally cap them."""
    df = df.copy()
    df["Is_Outlier"] = 0
    df["Units_Sold_Raw"] = df["Units_Sold"]

    outlier_indices = []
    for _, group in df.groupby("Product_ID"):
        q1 = group["Units_Sold"].quantile(0.25)
        q3 = group["Units_Sold"].quantile(0.75)
        iqr = q3 - q1

        if iqr <= 0:
            continue

        upper_bound = q3 + 1.5 * iqr
        mask = group["Units_Sold"] > upper_bound
        if mask.any():
            outlier_indices.extend(group.index[mask].tolist())
            if cap_outliers:
                capped_units = int(round(upper_bound))
                df.loc[group.index[mask], "Units_Sold"] = capped_units
                df.loc[group.index[mask], "Revenue"] = (
                    df.loc[group.index[mask], "Units_Sold"] * df.loc[group.index[mask], "Unit_Price"]
                ).round(2)

    df.loc[outlier_indices, "Is_Outlier"] = 1
    return df, len(outlier_indices)


def save_to_sqlite(
    df_sales: pd.DataFrame,
    inventory_path: str | Path = "data/raw/current_inventory.csv",
    db_path: str | Path = "database/retail_analytics.db",
) -> None:
    """Save cleaned sales data and sample inventory data into SQLite."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    sales_for_db = df_sales.copy()
    sales_for_db["Date"] = pd.to_datetime(sales_for_db["Date"]).dt.strftime("%Y-%m-%d")

    with sqlite3.connect(db_file) as conn:
        sales_for_db.to_sql("sales_transactions", conn, if_exists="replace", index=False)

        inv_file = Path(inventory_path)
        if inv_file.exists():
            df_inv = pd.read_csv(inv_file)
            df_inv.to_sql("sample_inventory", conn, if_exists="replace", index=False)


def clean_sales_pipeline(
    input_path: str | Path = "data/raw/raw_sales_data.csv",
    output_csv_path: str | Path = "data/processed/cleaned_sales_data.csv",
    inventory_path: str | Path = "data/raw/current_inventory.csv",
    db_path: str | Path = "database/retail_analytics.db",
    cap_outliers: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Run the complete data cleaning and SQLite storage pipeline."""
    raw_df = load_sales_file(input_path)
    raw_rows = len(raw_df)

    df = standardize_columns(raw_df)
    missing_cols = [col for col in REQUIRED_SALES_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset mein zaroori columns missing hain: {missing_cols}")

    df = handle_missing_values(df)
    df, duplicates_removed = remove_duplicates(df)
    df, outliers_flagged = detect_and_handle_outliers(df, cap_outliers=cap_outliers)

    # Helpful calendar columns for downstream analysis
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    df["Day_Of_Week"] = df["Date"].dt.dayofweek
    df["Day_Name"] = df["Date"].dt.day_name()
    df["Is_Weekend"] = (df["Day_Of_Week"] >= 5).astype(int)

    df = df.sort_values(["Date", "Store_ID", "Product_ID"]).reset_index(drop=True)

    out_csv = Path(output_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    save_df = df.copy()
    save_df["Date"] = save_df["Date"].dt.strftime("%Y-%m-%d")
    save_df.to_csv(out_csv, index=False)

    save_to_sqlite(df, inventory_path=inventory_path, db_path=db_path)

    summary = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "outliers_flagged": outliers_flagged,
        "output_csv": str(out_csv),
        "sqlite_db": str(db_path),
    }
    return df, summary


if __name__ == "__main__":
    cleaned_df, report = clean_sales_pipeline()
    print("Data Cleaning Summary:")
    for key, value in report.items():
        print(f"  - {key}: {value}")
    print(f"Date range: {cleaned_df['Date'].min().date()} to {cleaned_df['Date'].max().date()}")