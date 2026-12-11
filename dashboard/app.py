from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_cleaning import clean_sales_pipeline
from src.eda import (
    get_monthly_yearly_trends,
    get_overview_kpis,
    get_product_and_category_performance,
    get_seasonal_and_purchasing_trends,
    get_store_performance,
    load_cleaned_sales,
)
from src.feature_engineering import build_features_pipeline
from src.forecasting import (
    forecast_future_demand,
    load_featured_data,
    train_and_evaluate_models,
)
from src.inventory import (
    build_inventory_intelligence,
    load_sample_inventory,
    summarize_inventory_intelligence,
)


st.set_page_config(
    page_title="Retail Demand Forecasting & Inventory Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply clean typography, card spacing, and dark/light theme-safe styling."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2rem;
            }
            [data-testid="stMetric"] {
                background-color: rgba(148, 163, 184, 0.12);
                border: 1px solid rgba(148, 163, 184, 0.25);
                padding: 0.75rem 1rem;
                border-radius: 0.6rem;
            }
            .info-banner {
                background-color: rgba(59, 130, 246, 0.12);
                border-left: 4px solid #3b82f6;
                padding: 0.75rem 1rem;
                border-radius: 0.35rem;
                margin-bottom: 1rem;
                font-size: 0.92rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Loading cleaned sales dataset...")
def cached_cleaned_sales(cache_bust: int = 0) -> pd.DataFrame:
    _ = cache_bust
    return load_cleaned_sales()


@st.cache_data(show_spinner="Loading engineered features...")
def cached_featured_data(cache_bust: int = 0) -> pd.DataFrame:
    _ = cache_bust
    return load_featured_data()


@st.cache_data(show_spinner="Loading sample inventory data...")
def cached_sample_inventory(cache_bust: int = 0) -> pd.DataFrame:
    _ = cache_bust
    return load_sample_inventory()


@st.cache_resource(show_spinner="Loading / training forecasting models...")
def cached_model_bundle(cache_bust: int = 0) -> dict:
    _ = cache_bust
    feat_df = load_featured_data()
    return train_and_evaluate_models(df=feat_df, test_ratio=0.20)


def apply_global_filters(
    df: pd.DataFrame,
    date_range: tuple,
    selected_categories: list[str],
    selected_products: list[str],
    selected_stores: list[str],
) -> pd.DataFrame:
    """Filter DataFrame safely by Date range, Category, Product, and Store."""
    if df.empty:
        return df.copy()

    filtered = df.copy()
    filtered["Date"] = pd.to_datetime(filtered["Date"])

    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_dt = pd.to_datetime(date_range[0])
        end_dt = pd.to_datetime(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        filtered = filtered[(filtered["Date"] >= start_dt) & (filtered["Date"] <= end_dt)]

    if selected_categories:
        filtered = filtered[filtered["Category"].isin(selected_categories)]

    if selected_products and "Product_Name" in filtered.columns:
        filtered = filtered[filtered["Product_Name"].isin(selected_products)]

    if selected_stores and "Store_Name" in filtered.columns:
        filtered = filtered[filtered["Store_Name"].isin(selected_stores)]

    return filtered.reset_index(drop=True)


def render_home_dashboard(filtered_df: pd.DataFrame, inv_df: pd.DataFrame, forecast_df: pd.DataFrame) -> None:
    st.title("Retail Demand Forecasting & Inventory Intelligence System")
    st.caption("Executive Overview — Historical Sales Trends, Demand Outlook & Advisory Inventory Status")

    if filtered_df.empty:
        st.warning("Selected filters ke liye koi sales records nahi mile. Sidebar filters adjust karein.")
        return

    kpis = get_overview_kpis(filtered_df)
    intel_df = build_inventory_intelligence(forecast_df, inventory_df=inv_df, horizon_days=14)
    inv_summary = summarize_inventory_intelligence(intel_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue", f"${kpis['total_revenue']:,.2f}")
    c2.metric("Total Units Sold", f"{kpis['total_units']:,}")
    c3.metric("Avg Daily Revenue", f"${kpis['avg_daily_revenue']:,.2f}")
    c4.metric("High Stockout Risk SKUs (Sample)", f"{inv_summary['high_stockout_risk_count']}")

    st.markdown(
        '<div class="info-banner"><strong>Note:</strong> Inventory metrics use clearly labeled '
        '<code>Sample_Inventory_Data</code> and represent <strong>Estimated Recommendations Only</strong>—not actual inventory decisions.</div>',
        unsafe_allow_html=True,
    )

    monthly, _ = get_monthly_yearly_trends(filtered_df)
    _, categories = get_product_and_category_performance(filtered_df)

    col_left, col_right = st.columns([1.4, 1.0])
    with col_left:
        if not monthly.empty:
            fig_trend = px.line(
                monthly,
                x="Year_Month",
                y="Total_Revenue",
                markers=True,
                title="Monthly Revenue Trend",
                labels={"Year_Month": "Month", "Total_Revenue": "Revenue ($)"},
            )
            fig_trend.update_layout(template="plotly_white", xaxis_tickangle=-35)
            st.plotly_chart(fig_trend, use_container_width=True)

    with col_right:
        if not categories.empty:
            fig_cat = px.bar(
                categories,
                x="Category",
                y="Total_Revenue",
                color="Category",
                title="Category-Wise Revenue",
                labels={"Total_Revenue": "Revenue ($)"},
            )
            fig_cat.update_layout(template="plotly_white", showlegend=False)
            st.plotly_chart(fig_cat, use_container_width=True)


def render_sales_analytics(filtered_df: pd.DataFrame) -> None:
    st.title("Sales Analytics")
    st.caption("Monthly & Yearly Growth, Store Performance, Seasonal Patterns & Customer Purchasing Behavior")

    if filtered_df.empty:
        st.warning("Selected filters ke liye koi data available nahi hai.")
        return

    monthly, yearly = get_monthly_yearly_trends(filtered_df)
    stores = get_store_performance(filtered_df)
    seasonal, purchasing = get_seasonal_and_purchasing_trends(filtered_df)

    tab1, tab2, tab3 = st.tabs(["Time & Store Trends", "Seasonal Demand", "Customer Purchasing"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig_m = px.bar(
                monthly,
                x="Year_Month",
                y="Total_Units",
                title="Monthly Units Sold",
                labels={"Year_Month": "Year-Month", "Total_Units": "Units Sold"},
            )
            fig_m.update_layout(template="plotly_white", xaxis_tickangle=-35)
            st.plotly_chart(fig_m, use_container_width=True)

        with c2:
            fig_s = px.bar(
                stores,
                x="Store_Name",
                y="Total_Revenue",
                color="Store_Name",
                title="Store-Wise Revenue Comparison",
                labels={"Total_Revenue": "Total Revenue ($)"},
            )
            fig_s.update_layout(template="plotly_white", showlegend=False)
            st.plotly_chart(fig_s, use_container_width=True)

        st.subheader("Yearly Summary & YoY Growth")
        st.dataframe(yearly, use_container_width=True, hide_index=True)

    with tab2:
        fig_seas = px.bar(
            seasonal,
            x="Season",
            y="Total_Revenue",
            color="Season",
            title="Seasonal Revenue Distribution",
            labels={"Total_Revenue": "Total Revenue ($)"},
        )
        fig_seas.update_layout(template="plotly_white", showlegend=False)
        st.plotly_chart(fig_seas, use_container_width=True)
        st.dataframe(seasonal, use_container_width=True, hide_index=True)

    with tab3:
        fig_dow = px.line(
            purchasing,
            x="Day_Name",
            y="Avg_Daily_Units",
            markers=True,
            title="Average Daily Units Sold by Day of Week",
            labels={"Day_Name": "Day of Week", "Avg_Daily_Units": "Avg Daily Units"},
        )
        fig_dow.update_layout(template="plotly_white")
        st.plotly_chart(fig_dow, use_container_width=True)
        st.dataframe(purchasing, use_container_width=True, hide_index=True)


def render_product_analytics(filtered_df: pd.DataFrame) -> None:
    st.title("Product & Category Analytics")
    st.caption("Product Revenue Rankings, Volume Contribution & Category Breakdown")

    if filtered_df.empty:
        st.warning("Selected filters ke liye koi product data nahi mila.")
        return

    products, categories = get_product_and_category_performance(filtered_df)

    c1, c2 = st.columns(2)
    with c1:
        top_n = st.slider(
            "Top N Products to Display",
            min_value=5,
            max_value=min(25, max(5, len(products))),
            value=min(10, len(products)),
        )
        top_prods = products.head(top_n)
        fig_p = px.bar(
            top_prods.sort_values("Total_Revenue", ascending=True),
            x="Total_Revenue",
            y="Product_Name",
            orientation="h",
            color="Category",
            title=f"Top {top_n} Products by Revenue",
            labels={"Total_Revenue": "Revenue ($)", "Product_Name": "Product"},
        )
        fig_p.update_layout(template="plotly_white")
        st.plotly_chart(fig_p, use_container_width=True)

    with c2:
        fig_pie = px.pie(
            categories,
            names="Category",
            values="Total_Revenue",
            title="Category-Wise Revenue Share (%)",
            hole=0.35,
        )
        fig_pie.update_layout(template="plotly_white")
        st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Product Performance Table")
    st.dataframe(products, use_container_width=True, hide_index=True)


def render_demand_forecasting(
    featured_df: pd.DataFrame,
    rf_model,
    selected_stores: list[str],
    selected_products: list[str],
    selected_categories: list[str],
) -> pd.DataFrame:
    st.title("Demand Forecasting")
    st.caption("Future Product Demand Estimation (Random Forest Regressor — Estimated Forecast Only)")

    horizon = st.slider("Forecast Horizon (Days)", min_value=7, max_value=30, value=14, step=1)

    with st.spinner(f"Generating {horizon}-day demand forecast..."):
        forecast_df = forecast_future_demand(featured_df, rf_model, horizon_days=horizon)

    view_df = forecast_df.copy()
    if selected_categories:
        view_df = view_df[view_df["Category"].isin(selected_categories)]
    if selected_products:
        view_df = view_df[view_df["Product_Name"].isin(selected_products)]
    if selected_stores:
        view_df = view_df[view_df["Store_Name"].isin(selected_stores)]

    if view_df.empty:
        st.warning("Selected filters ke liye forecast rows nahi milein.")
        return forecast_df

    daily_fc = (
        view_df.groupby("Date", as_index=False)
        .agg(
            Estimated_Forecast_Units=("Forecast_Units", "sum"),
            Estimated_Forecast_Revenue=("Forecast_Revenue", "sum"),
        )
        .sort_values("Date")
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated Forecast Units", f"{daily_fc['Estimated_Forecast_Units'].sum():,.1f}")
    m2.metric("Estimated Forecast Revenue", f"${daily_fc['Estimated_Forecast_Revenue'].sum():,.2f}")
    m3.metric("Forecast Window", f"{horizon} Days")

    fig_fc = px.line(
        daily_fc,
        x="Date",
        y="Estimated_Forecast_Units",
        markers=True,
        title=f"Estimated Daily Demand Forecast ({horizon} Days)",
        labels={"Estimated_Forecast_Units": "Estimated Units"},
    )
    fig_fc.update_layout(template="plotly_white")
    st.plotly_chart(fig_fc, use_container_width=True)

    st.subheader("Estimated Demand Forecast Details")
    st.dataframe(view_df.head(200), use_container_width=True, hide_index=True)

    return forecast_df


def render_inventory_insights(
    forecast_df: pd.DataFrame,
    inv_df: pd.DataFrame,
    selected_stores: list[str],
    selected_products: list[str],
    selected_categories: list[str],
) -> None:
    st.title("Inventory Insights (Advisory Only)")
    st.caption(
        "Estimated High-Demand & Slow-Moving Products, Reorder Recommendations & Risk Indicators"
    )

    st.markdown(
        '<div class="info-banner"><strong>Decision Boundary:</strong> Inventory stock values come from '
        '<code>Sample_Inventory_Data</code>. Reorder quantities and risk levels are '
        '<strong>Estimated Recommendations Only</strong>—actual inventory decisions remain outside the model.</div>',
        unsafe_allow_html=True,
    )

    safety_days = st.slider("Safety Stock Buffer (Days)", min_value=1, max_value=10, value=3)
    intel_df = build_inventory_intelligence(
        forecast_df,
        inventory_df=inv_df,
        horizon_days=14,
        safety_stock_days=safety_days,
    )

    if selected_categories and "Category" in intel_df.columns:
        intel_df = intel_df[intel_df["Category"].isin(selected_categories)]
    if selected_products and "Product_Name" in intel_df.columns:
        intel_df = intel_df[intel_df["Product_Name"].isin(selected_products)]
    if selected_stores and "Store_Name" in intel_df.columns:
        intel_df = intel_df[intel_df["Store_Name"].isin(selected_stores)]

    if intel_df.empty:
        st.warning("Selected filters ke liye inventory records nahi mile.")
        return

    summary = summarize_inventory_intelligence(intel_df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("High Stockout Risk", f"{summary['high_stockout_risk_count']}")
    c2.metric("Overstock Risk", f"{summary['overstock_risk_count']}")
    c3.metric("High-Demand SKUs", f"{summary['high_demand_count']}")
    c4.metric("Slow-Moving SKUs", f"{summary['slow_moving_count']}")

    risk_counts = intel_df["Inventory_Risk_Indicator"].value_counts().reset_index()
    risk_counts.columns = ["Risk_Indicator", "SKU_Count"]

    fig_risk = px.bar(
        risk_counts,
        x="Risk_Indicator",
        y="SKU_Count",
        color="Risk_Indicator",
        title="SKU Count by Inventory Risk Indicator (Estimated)",
    )
    fig_risk.update_layout(template="plotly_white", showlegend=False)
    st.plotly_chart(fig_risk, use_container_width=True)

    st.subheader("Estimated Reorder Recommendations vs. Actual Decisions")
    st.dataframe(intel_df, use_container_width=True, hide_index=True)


def render_model_performance(model_bundle: dict, selected_stores: list[str], selected_products: list[str]) -> None:
    st.title("Model Performance")
    st.caption("Chronological Train-Test Evaluation (MAE, RMSE, MAPE) & Actual vs. Predicted Comparison")

    st.info(
        f"Chronological Split Cutoff: **{model_bundle['cutoff_date'].date()}** | "
        f"Train Rows: **{len(model_bundle['train_df']):,}** | "
        f"Test Rows: **{len(model_bundle['test_df']):,}** (No random shuffle)"
    )

    st.subheader("Evaluation Metrics on Chronological Test Set")
    st.dataframe(model_bundle["metrics"], use_container_width=True, hide_index=True)

    comp = model_bundle["comparison"].copy()
    if selected_stores:
        comp = comp[comp["Store_Name"].isin(selected_stores)]
    if selected_products:
        comp = comp[comp["Product_Name"].isin(selected_products)]

    if not comp.empty:
        daily_comp = (
            comp.groupby("Date", as_index=False)
            .agg(
                Actual_Units=("Actual_Units", "sum"),
                RF_Predicted_Units=("RF_Predicted_Units", "sum"),
                LR_Predicted_Units=("LR_Predicted_Units", "sum"),
            )
            .sort_values("Date")
        )

        fig_avp = go.Figure()
        fig_avp.add_trace(go.Scatter(x=daily_comp["Date"], y=daily_comp["Actual_Units"], name="Actual Units", mode="lines"))
        fig_avp.add_trace(go.Scatter(x=daily_comp["Date"], y=daily_comp["RF_Predicted_Units"], name="Random Forest Predicted", mode="lines"))
        fig_avp.add_trace(
            go.Scatter(
                x=daily_comp["Date"],
                y=daily_comp["LR_Predicted_Units"],
                name="Linear Regression Baseline",
                mode="lines",
                line=dict(dash="dot"),
            )
        )
        fig_avp.update_layout(
            title="Actual vs. Predicted Daily Units (Test Period)",
            xaxis_title="Date",
            yaxis_title="Units",
            template="plotly_white",
        )
        st.plotly_chart(fig_avp, use_container_width=True)

    st.subheader("Top Feature Importances (Random Forest)")
    st.dataframe(model_bundle["feature_importance"].head(12), use_container_width=True, hide_index=True)


def render_data_upload() -> None:
    st.title("Data Upload & Pipeline Refresh")
    st.caption("Upload a CSV or Excel (.xlsx / .xls) retail sales file to clean, store in SQLite, and rebuild features")

    uploaded_file = st.file_uploader("Upload Sales Dataset (CSV or Excel)", type=["csv", "xlsx", "xls"])

    if uploaded_file is not None:
        raw_upload_dir = Path("data/raw")
        raw_upload_dir.mkdir(parents=True, exist_ok=True)
        save_target = raw_upload_dir / f"uploaded_{uploaded_file.name}"

        try:
            with open(save_target, "wb") as f:
                f.write(uploaded_file.getbuffer())

            with st.spinner("Cleaning uploaded dataset, updating SQLite, and engineering features..."):
                _, clean_report = clean_sales_pipeline(input_path=save_target)
                _, feat_report = build_features_pipeline()

            st.cache_data.clear()
            st.cache_resource.clear()

            st.success("Uploaded file successfully processed and pipelines refreshed!")
            st.json({"cleaning": clean_report, "feature_engineering": feat_report})
        except Exception as exc:
            st.error(f"File processing mein error aaya: {exc}")


def main() -> None:
    inject_custom_css()

    try:
        sales_df = cached_cleaned_sales()
        featured_df = cached_featured_data()
        inv_df = cached_sample_inventory()
        model_bundle = cached_model_bundle()
    except Exception as exc:
        st.error(
            f"Initial project data/model load nahi ho saka: {exc}\n\n"
            "Ensure karein ki aapne `generate_dataset.py`, `data_cleaning.py`, `feature_engineering.py`, aur `forecasting.py` chala liye hain."
        )
        return

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Section",
        [
            "Home Dashboard",
            "Sales Analytics",
            "Product Analytics",
            "Demand Forecasting",
            "Inventory Insights",
            "Model Performance",
            "Data Upload",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Global Filters")

    min_date = sales_df["Date"].min().date()
    max_date = sales_df["Date"].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    categories_all = sorted(sales_df["Category"].dropna().unique().tolist())
    selected_categories = st.sidebar.multiselect("Category", options=categories_all, default=[])

    products_all = sorted(sales_df["Product_Name"].dropna().unique().tolist()) if "Product_Name" in sales_df.columns else []
    selected_products = st.sidebar.multiselect("Product", options=products_all, default=[])

    stores_all = sorted(sales_df["Store_Name"].dropna().unique().tolist()) if "Store_Name" in sales_df.columns else []
    selected_stores = st.sidebar.multiselect("Store", options=stores_all, default=[])

    filtered_sales = apply_global_filters(
        sales_df,
        date_range=date_range,
        selected_categories=selected_categories,
        selected_products=selected_products,
        selected_stores=selected_stores,
    )

    if page == "Home Dashboard":
        fc_preview = forecast_future_demand(featured_df, model_bundle["rf_model"], horizon_days=14)
        render_home_dashboard(filtered_sales, inv_df, fc_preview)
    elif page == "Sales Analytics":
        render_sales_analytics(filtered_sales)
    elif page == "Product Analytics":
        render_product_analytics(filtered_sales)
    elif page == "Demand Forecasting":
        render_demand_forecasting(
            featured_df,
            model_bundle["rf_model"],
            selected_stores=selected_stores,
            selected_products=selected_products,
            selected_categories=selected_categories,
        )
    elif page == "Inventory Insights":
        fc_inv = forecast_future_demand(featured_df, model_bundle["rf_model"], horizon_days=14)
        render_inventory_insights(
            fc_inv,
            inv_df,
            selected_stores=selected_stores,
            selected_products=selected_products,
            selected_categories=selected_categories,
        )
    elif page == "Model Performance":
        render_model_performance(
            model_bundle,
            selected_stores=selected_stores,
            selected_products=selected_products,
        )
    elif page == "Data Upload":
        render_data_upload()


if __name__ == "__main__":
    main()