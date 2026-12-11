from pathlib import Path
import numpy as np
import pandas as pd


def create_retail_dataset(raw_dir: str = "data/raw", seed: int = 42) -> None:
    """Generate sample retail sales transactions and clearly labeled sample inventory data."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    date_range = pd.date_range(start="2024-01-01", end="2026-12-31", freq="D")

    stores = [
        ("ST001", "Metro Hypermarket", 1.35),
        ("ST002", "Downtown Express", 0.90),
        ("ST003", "Suburban Supercenter", 1.20),
        ("ST004", "Westside Mart", 0.85),
        ("ST005", "East End Retail", 1.05),
    ]

    products = [
        ("PRD001", "Smart TV 4K", "Electronics", 499.99, 14),
        ("PRD002", "Wireless Headphones", "Electronics", 89.99, 32),
        ("PRD003", "Bluetooth Speaker", "Electronics", 59.99, 26),
        ("PRD004", "Cotton T-Shirt", "Apparel", 19.99, 60),
        ("PRD005", "Denim Jeans", "Apparel", 49.99, 40),
        ("PRD006", "Running Shoes", "Apparel", 79.99, 28),
        ("PRD007", "Organic Milk 1L", "Groceries", 3.49, 135),
        ("PRD008", "Whole Wheat Bread", "Groceries", 2.99, 150),
        ("PRD009", "Ground Coffee 500g", "Groceries", 8.99, 80),
        ("PRD010", "Air Fryer 4L", "Home & Kitchen", 89.99, 16),
        ("PRD011", "Stainless Cookware Set", "Home & Kitchen", 129.99, 11),
        ("PRD012", "Memory Foam Pillow", "Home & Kitchen", 34.99, 24),
        ("PRD013", "Multivitamin Pack", "Health & Wellness", 14.99, 48),
        ("PRD014", "First Aid Kit", "Health & Wellness", 24.99, 20),
        ("PRD015", "Electric Toothbrush", "Health & Wellness", 45.99, 18),
    ]

    sales_rows = []
    for dt in date_range:
        month = dt.month
        day = dt.day
        is_weekend = dt.weekday() >= 5

        if month in (11, 12):
            season_mult = 1.40
        elif month in (6, 7):
            season_mult = 1.15
        elif month in (1, 2):
            season_mult = 0.85
        else:
            season_mult = 1.00

        day_mult = 1.30 if is_weekend else 0.92

        is_promo = int(
            (month == 11 and 24 <= day <= 28)
            or (month == 12 and 20 <= day <= 24)
            or (month == 5 and 10 <= day <= 12)
        )
        promo_mult = float(rng.choice([1.3, 1.5, 1.8])) if is_promo else 1.0

        for store_id, store_name, store_mult in stores:
            for prod_id, prod_name, category, price, base_units in products:
                noise = float(rng.normal(1.0, 0.14))
                raw_units = base_units * store_mult * season_mult * day_mult * promo_mult * noise
                units_sold = max(0, int(round(raw_units)))

                if rng.random() < 0.025:
                    units_sold = 0
                elif rng.random() < 0.005:
                    units_sold = int(round(units_sold * rng.uniform(2.4, 3.5)))

                revenue = round(units_sold * price, 2)

                sales_rows.append(
                    {
                        "Date": dt.strftime("%Y-%m-%d"),
                        "Store_ID": store_id,
                        "Store_Name": store_name,
                        "Product_ID": prod_id,
                        "Product_Name": prod_name,
                        "Category": category,
                        "Unit_Price": price,
                        "Units_Sold": units_sold,
                        "Revenue": revenue,
                        "Is_Promo": is_promo,
                    }
                )

    df_sales = pd.DataFrame(sales_rows)
    sales_path = raw_path / "raw_sales_data.csv"
    df_sales.to_csv(sales_path, index=False)

    inv_rows = []
    snapshot_date = date_range[-1].strftime("%Y-%m-%d")
    for store_id, store_name, _ in stores:
        for prod_id, prod_name, category, price, _ in products:
            stock_regime = rng.choice(["critical", "low", "normal", "high"], p=[0.12, 0.23, 0.50, 0.15])
            if stock_regime == "critical":
                stock_on_hand = int(rng.integers(3, 12))
            elif stock_regime == "low":
                stock_on_hand = int(rng.integers(15, 35))
            elif stock_regime == "normal":
                stock_on_hand = int(rng.integers(45, 110))
            else:
                stock_on_hand = int(rng.integers(140, 250))

            inv_rows.append(
                {
                    "Snapshot_Date": snapshot_date,
                    "Data_Source_Type": "Sample_Inventory_Data",
                    "Store_ID": store_id,
                    "Store_Name": store_name,
                    "Product_ID": prod_id,
                    "Product_Name": prod_name,
                    "Category": category,
                    "Current_Stock_On_Hand": stock_on_hand,
                    "Unit_Cost": round(price * float(rng.uniform(0.55, 0.65)), 2),
                    "Lead_Time_Days": int(rng.choice([2, 3, 5, 7, 10])),
                    "Min_Order_Qty": int(rng.choice([10, 20, 50])),
                }
            )

    df_inv = pd.DataFrame(inv_rows)
    inv_path = raw_path / "current_inventory.csv"
    df_inv.to_csv(inv_path, index=False)

    print(f"Sales dataset saved: {sales_path} ({len(df_sales):,} rows)")
    print(f"Sample inventory saved: {inv_path} ({len(df_inv):,} rows)")


if __name__ == "__main__":
    create_retail_dataset()