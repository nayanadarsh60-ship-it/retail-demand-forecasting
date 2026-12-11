from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd


def load_sample_inventory(
    csv_path: str | Path = "data/raw/current_inventory.csv",
    db_path: str | Path = "database/retail_analytics.db",
) -> pd.DataFrame:
    """Load clearly labeled sample inventory data from CSV or SQLite."""
    csv_file = Path(csv_path)
    if csv_file.exists():
        df = pd.read_csv(csv_file)
    else:
        db_file = Path(db_path)
        if not db_file.exists():
            raise FileNotFoundError("Sample inventory CSV aur SQLite DB dono nahi mile.")
        with sqlite3.connect(db_file) as conn:
            df = pd.read_sql_query("SELECT * FROM sample_inventory", conn)

    if "Data_Source_Type" not in df.columns:
        df["Data_Source_Type"] = "Sample_Inventory_Data"

    df["Store_ID"] = df["Store_ID"].astype(str).str.strip()
    df["Product_ID"] = df["Product_ID"].astype(str).str.strip()
    df["Current_Stock_On_Hand"] = pd.to_numeric(df["Current_Stock_On_Hand"], errors="coerce").fillna(0).astype(int)
    df["Lead_Time_Days"] = pd.to_numeric(df["Lead_Time_Days"], errors="coerce").fillna(5).clip(lower=1).astype(int)
    df["Min_Order_Qty"] = pd.to_numeric(df["Min_Order_Qty"], errors="coerce").fillna(10).clip(lower=1).astype(int)
    df["Unit_Cost"] = pd.to_numeric(df["Unit_Cost"], errors="coerce").fillna(0.0).round(2)

    return df


def build_inventory_intelligence(
    forecast_df: pd.DataFrame,
    inventory_df: pd.DataFrame | None = None,
    horizon_days: int = 14,
    safety_stock_days: int = 3,
    overstock_days_threshold: float = 45.0,
) -> pd.DataFrame:
    """Combine estimated future demand with sample inventory to produce advisory insights."""
    if forecast_df.empty:
        return pd.DataFrame()

    inv_df = inventory_df.copy() if inventory_df is not None else load_sample_inventory()
    effective_days = max(1, int(horizon_days))

    # Forecasted demand aggregate karein (Estimated Future Demand)
    demand_summary = (
        forecast_df.groupby(["Store_ID", "Product_ID"], as_index=False)
        .agg(
            Estimated_Forecast_Units=("Forecast_Units", "sum"),
            Estimated_Forecast_Revenue=("Forecast_Revenue", "sum"),
        )
    )
    demand_summary["Estimated_Daily_Demand"] = (
        demand_summary["Estimated_Forecast_Units"] / effective_days
    ).round(2)
    demand_summary["Estimated_Forecast_Units"] = demand_summary["Estimated_Forecast_Units"].round(1)
    demand_summary["Estimated_Forecast_Revenue"] = demand_summary["Estimated_Forecast_Revenue"].round(2)

    merged = inv_df.merge(demand_summary, on=["Store_ID", "Product_ID"], how="left")
    merged["Estimated_Forecast_Units"] = merged["Estimated_Forecast_Units"].fillna(0.0)
    merged["Estimated_Forecast_Revenue"] = merged["Estimated_Forecast_Revenue"].fillna(0.0)
    merged["Estimated_Daily_Demand"] = merged["Estimated_Daily_Demand"].fillna(0.0)

    # Demand velocity classification (High-Demand vs Slow-Moving vs Moderate)
    daily_vals = merged["Estimated_Daily_Demand"]
    q75 = float(daily_vals.quantile(0.75)) if len(merged) > 0 else 0.0
    q25 = float(daily_vals.quantile(0.25)) if len(merged) > 0 else 0.0

    def _classify_velocity(daily_d: float) -> str:
        if q75 > 0 and daily_d >= q75:
            return "High-Demand"
        if daily_d <= max(q25, 1.0):
            return "Slow-Moving"
        return "Moderate-Demand"

    merged["Estimated_Demand_Tier"] = merged["Estimated_Daily_Demand"].apply(_classify_velocity)

    # Days of supply based on estimated daily demand
    merged["Estimated_Days_Of_Supply"] = np.where(
        merged["Estimated_Daily_Demand"] > 0.05,
        np.round(merged["Current_Stock_On_Hand"] / merged["Estimated_Daily_Demand"], 1),
        999.0,
    )

    # Reorder point & recommended order quantity (Advisory Estimate Only)
    merged["Estimated_Reorder_Point"] = np.ceil(
        merged["Estimated_Daily_Demand"] * (merged["Lead_Time_Days"] + safety_stock_days)
    ).astype(int)

    target_horizon_stock = np.ceil(
        merged["Estimated_Daily_Demand"] * (effective_days + merged["Lead_Time_Days"])
    )
    raw_reorder_needed = np.maximum(0.0, target_horizon_stock - merged["Current_Stock_On_Hand"])

    def _round_to_moq(qty: float, moq: int) -> int:
        if qty <= 0:
            return 0
        return int(np.ceil(qty / moq) * moq)

    merged["Estimated_Reorder_Qty"] = [
        _round_to_moq(q, m) for q, m in zip(raw_reorder_needed, merged["Min_Order_Qty"])
    ]
    merged["Estimated_Reorder_Cost"] = np.round(merged["Estimated_Reorder_Qty"] * merged["Unit_Cost"], 2)

    # Risk indicators
    def _risk_status(row: pd.Series) -> str:
        if row["Current_Stock_On_Hand"] <= max(5, int(np.ceil(row["Estimated_Daily_Demand"] * row["Lead_Time_Days"]))):
            return "High Stockout Risk"
        if row["Estimated_Reorder_Qty"] > 0 or row["Current_Stock_On_Hand"] <= row["Estimated_Reorder_Point"]:
            return "Low Stock Watch"
        if row["Estimated_Days_Of_Supply"] >= overstock_days_threshold and row["Estimated_Daily_Demand"] > 0.05:
            return "Overstock Risk"
        return "Optimal"

    merged["Inventory_Risk_Indicator"] = merged.apply(_risk_status, axis=1)

    # Explicit separation between estimated recommendations and actual inventory decisions
    merged["Recommendation_Type"] = "Estimated_Recommendation_Only"
    merged["Actual_Inventory_Decision"] = "None_Recorded_In_System"
    merged["Decision_Workflow_Status"] = "Awaiting_Manual_Review_Outside_Model"

    cols_order = [
        "Store_ID",
        "Store_Name",
        "Product_ID",
        "Product_Name",
        "Category",
        "Data_Source_Type",
        "Current_Stock_On_Hand",
        "Lead_Time_Days",
        "Min_Order_Qty",
        "Estimated_Daily_Demand",
        "Estimated_Forecast_Units",
        "Estimated_Forecast_Revenue",
        "Estimated_Demand_Tier",
        "Estimated_Days_Of_Supply",
        "Estimated_Reorder_Point",
        "Estimated_Reorder_Qty",
        "Estimated_Reorder_Cost",
        "Inventory_Risk_Indicator",
        "Recommendation_Type",
        "Actual_Inventory_Decision",
        "Decision_Workflow_Status",
    ]
    existing_order = [c for c in cols_order if c in merged.columns]
    remaining = [c for c in merged.columns if c not in existing_order]

    return merged[existing_order + remaining].sort_values(
        ["Inventory_Risk_Indicator", "Estimated_Forecast_Revenue"],
        ascending=[True, False],
    ).reset_index(drop=True)


def summarize_inventory_intelligence(inv_intel_df: pd.DataFrame) -> dict:
    """Return high-level summary counts and estimated totals."""
    if inv_intel_df.empty:
        return {
            "total_skus": 0,
            "high_stockout_risk_count": 0,
            "low_stock_watch_count": 0,
            "overstock_risk_count": 0,
            "high_demand_count": 0,
            "slow_moving_count": 0,
            "total_estimated_reorder_units": 0,
            "total_estimated_reorder_cost": 0.0,
        }

    risk_counts = inv_intel_df["Inventory_Risk_Indicator"].value_counts().to_dict()
    tier_counts = inv_intel_df["Estimated_Demand_Tier"].value_counts().to_dict()

    return {
        "total_skus": int(len(inv_intel_df)),
        "high_stockout_risk_count": int(risk_counts.get("High Stockout Risk", 0)),
        "low_stock_watch_count": int(risk_counts.get("Low Stock Watch", 0)),
        "overstock_risk_count": int(risk_counts.get("Overstock Risk", 0)),
        "high_demand_count": int(tier_counts.get("High-Demand", 0)),
        "slow_moving_count": int(tier_counts.get("Slow-Moving", 0)),
        "total_estimated_reorder_units": int(inv_intel_df["Estimated_Reorder_Qty"].sum()),
        "total_estimated_reorder_cost": round(float(inv_intel_df["Estimated_Reorder_Cost"].sum()), 2),
    }


if __name__ == "__main__":
    from src.forecasting import forecast_future_demand, train_and_evaluate_models

    results = train_and_evaluate_models()
    horizon = 14
    future_forecast = forecast_future_demand(results["test_df"], results["rf_model"], horizon_days=horizon)
    intel_df = build_inventory_intelligence(future_forecast, horizon_days=horizon)
    summary = summarize_inventory_intelligence(intel_df)

    print("=== Inventory Intelligence Summary (Estimated Advisory Only) ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\n=== Top 8 Advisory Rows ===")
    preview_cols = [
        "Store_ID",
        "Product_Name",
        "Current_Stock_On_Hand",
        "Estimated_Daily_Demand",
        "Estimated_Reorder_Qty",
        "Inventory_Risk_Indicator",
        "Recommendation_Type",
        "Actual_Inventory_Decision",
    ]
    print(intel_df[preview_cols].head(8).to_string(index=False))