from pathlib import Path
import sqlite3
import pandas as pd


def load_cleaned_sales(
    csv_path: str | Path = "data/processed/cleaned_sales_data.csv",
    db_path: str | Path = "database/retail_analytics.db",
) -> pd.DataFrame:
    """Load cleaned sales data from CSV if present, otherwise fallback to SQLite."""
    csv_file = Path(csv_path)
    if csv_file.exists():
        df = pd.read_csv(csv_file)
    else:
        db_file = Path(db_path)
        if not db_file.exists():
            raise FileNotFoundError("Cleaned sales CSV aur SQLite DB dono nahi mile. Pehle data_cleaning.py chalayein.")
        with sqlite3.connect(db_file) as conn:
            df = pd.read_sql_query("SELECT * FROM sales_transactions", conn)

    df["Date"] = pd.to_datetime(df["Date"])
    if "Year" not in df.columns:
        df["Year"] = df["Date"].dt.year
    if "Month" not in df.columns:
        df["Month"] = df["Date"].dt.month
    if "Month_Name" not in df.columns:
        df["Month_Name"] = df["Date"].dt.strftime("%b")
    if "Day_Of_Week" not in df.columns:
        df["Day_Of_Week"] = df["Date"].dt.dayofweek
    if "Day_Name" not in df.columns:
        df["Day_Name"] = df["Date"].dt.day_name()
    if "Is_Weekend" not in df.columns:
        df["Is_Weekend"] = (df["Day_Of_Week"] >= 5).astype(int)

    return df.sort_values(["Date", "Store_ID", "Product_ID"]).reset_index(drop=True)


def get_overview_kpis(df: pd.DataFrame) -> dict:
    """Compute high-level KPIs for the dataset."""
    if df.empty:
        return {
            "total_revenue": 0.0,
            "total_units": 0,
            "unique_days": 0,
            "avg_daily_revenue": 0.0,
            "avg_daily_units": 0.0,
            "promo_revenue_share_pct": 0.0,
        }

    total_revenue = round(float(df["Revenue"].sum()), 2)
    total_units = int(df["Units_Sold"].sum())
    unique_days = int(df["Date"].dt.normalize().nunique())

    daily_totals = df.groupby(df["Date"].dt.normalize(), as_index=False).agg(
        daily_revenue=("Revenue", "sum"),
        daily_units=("Units_Sold", "sum"),
    )

    promo_rev = float(df.loc[df["Is_Promo"] == 1, "Revenue"].sum()) if "Is_Promo" in df.columns else 0.0
    promo_share = round((promo_rev / total_revenue) * 100, 2) if total_revenue > 0 else 0.0

    return {
        "total_revenue": total_revenue,
        "total_units": total_units,
        "unique_days": unique_days,
        "avg_daily_revenue": round(float(daily_totals["daily_revenue"].mean()), 2),
        "avg_daily_units": round(float(daily_totals["daily_units"].mean()), 2),
        "promo_revenue_share_pct": promo_share,
    }


def get_monthly_yearly_trends(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return monthly trend table and yearly summary table."""
    monthly = (
        df.groupby(["Year", "Month", "Month_Name"], as_index=False)
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Total_Units=("Units_Sold", "sum"),
            Avg_Unit_Price=("Unit_Price", "mean"),
        )
        .sort_values(["Year", "Month"])
        .reset_index(drop=True)
    )
    monthly["Total_Revenue"] = monthly["Total_Revenue"].round(2)
    monthly["Avg_Unit_Price"] = monthly["Avg_Unit_Price"].round(2)
    monthly["Year_Month"] = monthly["Year"].astype(str) + "-" + monthly["Month"].astype(str).str.zfill(2)

    yearly = (
        df.groupby("Year", as_index=False)
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Total_Units=("Units_Sold", "sum"),
            Active_Days=("Date", lambda s: s.dt.normalize().nunique()),
        )
        .sort_values("Year")
        .reset_index(drop=True)
    )
    yearly["Total_Revenue"] = yearly["Total_Revenue"].round(2)
    yearly["YoY_Revenue_Growth_Pct"] = yearly["Total_Revenue"].pct_change().mul(100).round(2)

    return monthly, yearly


def get_product_and_category_performance(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ranked product performance and category performance tables."""
    total_rev = float(df["Revenue"].sum())

    products = (
        df.groupby(["Product_ID", "Product_Name", "Category"], as_index=False)
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Total_Units=("Units_Sold", "sum"),
            Avg_Daily_Units=("Units_Sold", "mean"),
            Avg_Price=("Unit_Price", "mean"),
        )
        .sort_values("Total_Revenue", ascending=False)
        .reset_index(drop=True)
    )
    products["Total_Revenue"] = products["Total_Revenue"].round(2)
    products["Avg_Daily_Units"] = products["Avg_Daily_Units"].round(2)
    products["Avg_Price"] = products["Avg_Price"].round(2)
    products["Revenue_Share_Pct"] = (
        (products["Total_Revenue"] / total_rev * 100).round(2) if total_rev > 0 else 0.0
    )

    categories = (
        df.groupby("Category", as_index=False)
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Total_Units=("Units_Sold", "sum"),
            Product_Count=("Product_ID", "nunique"),
        )
        .sort_values("Total_Revenue", ascending=False)
        .reset_index(drop=True)
    )
    categories["Total_Revenue"] = categories["Total_Revenue"].round(2)
    categories["Revenue_Share_Pct"] = (
        (categories["Total_Revenue"] / total_rev * 100).round(2) if total_rev > 0 else 0.0
    )

    return products, categories


def get_store_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Return store-level sales and revenue performance."""
    total_rev = float(df["Revenue"].sum())
    stores = (
        df.groupby(["Store_ID", "Store_Name"], as_index=False)
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Total_Units=("Units_Sold", "sum"),
            Avg_Daily_Revenue=("Revenue", lambda s: s.sum() / max(1, df.loc[s.index, "Date"].dt.normalize().nunique())),
        )
        .sort_values("Total_Revenue", ascending=False)
        .reset_index(drop=True)
    )
    stores["Total_Revenue"] = stores["Total_Revenue"].round(2)
    stores["Avg_Daily_Revenue"] = stores["Avg_Daily_Revenue"].round(2)
    stores["Revenue_Share_Pct"] = (
        (stores["Total_Revenue"] / total_rev * 100).round(2) if total_rev > 0 else 0.0
    )
    return stores


def get_seasonal_and_purchasing_trends(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return seasonal demand breakdown and day-of-week customer purchasing trends."""
    season_map = {
        12: "Holiday / Peak Winter (Dec)",
        1: "Post-Holiday / Winter (Jan)",
        2: "Winter (Feb)",
        3: "Spring (Mar-May)",
        4: "Spring (Mar-May)",
        5: "Spring (Mar-May)",
        6: "Summer (Jun-Aug)",
        7: "Summer (Jun-Aug)",
        8: "Summer (Jun-Aug)",
        9: "Autumn (Sep-Nov)",
        10: "Autumn (Sep-Nov)",
        11: "Holiday / Peak Autumn (Nov)",
    }

    temp = df.copy()
    temp["Season"] = temp["Month"].map(season_map)

    seasonal = (
        temp.groupby("Season", as_index=False)
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Total_Units=("Units_Sold", "sum"),
            Avg_Daily_Units=("Units_Sold", "mean"),
        )
        .sort_values("Total_Revenue", ascending=False)
        .reset_index(drop=True)
    )
    seasonal["Total_Revenue"] = seasonal["Total_Revenue"].round(2)
    seasonal["Avg_Daily_Units"] = seasonal["Avg_Daily_Units"].round(2)

    purchasing = (
        temp.groupby(["Day_Of_Week", "Day_Name", "Is_Weekend"], as_index=False)
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Total_Units=("Units_Sold", "sum"),
            Avg_Daily_Units=("Units_Sold", "mean"),
            Promo_Share_Pct=("Is_Promo", lambda s: round(float(s.mean() * 100), 2)),
        )
        .sort_values("Day_Of_Week")
        .reset_index(drop=True)
    )
    purchasing["Total_Revenue"] = purchasing["Total_Revenue"].round(2)
    purchasing["Avg_Daily_Units"] = purchasing["Avg_Daily_Units"].round(2)

    return seasonal, purchasing


def run_eda_summary(df: pd.DataFrame | None = None) -> dict:
    """Run all EDA functions and return a structured dictionary of results."""
    sales_df = df if df is not None else load_cleaned_sales()
    monthly, yearly = get_monthly_yearly_trends(sales_df)
    products, categories = get_product_and_category_performance(sales_df)
    stores = get_store_performance(sales_df)
    seasonal, purchasing = get_seasonal_and_purchasing_trends(sales_df)

    return {
        "kpis": get_overview_kpis(sales_df),
        "monthly": monthly,
        "yearly": yearly,
        "products": products,
        "categories": categories,
        "stores": stores,
        "seasonal": seasonal,
        "purchasing": purchasing,
    }


if __name__ == "__main__":
    eda_results = run_eda_summary()
    print("=== Overview KPIs ===")
    for k, v in eda_results["kpis"].items():
        print(f"  {k}: {v}")

    print("\n=== Top 5 Products by Revenue ===")
    print(eda_results["products"].head(5).to_string(index=False))

    print("\n=== Category Performance ===")
    print(eda_results["categories"].to_string(index=False))

    print("\n=== Store Performance ===")
    print(eda_results["stores"].to_string(index=False))

    print("\n=== Day-of-Week Purchasing Trends ===")
    print(eda_results["purchasing"].to_string(index=False))