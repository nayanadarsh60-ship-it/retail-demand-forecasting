# Retail Demand Forecasting & Inventory Intelligence System

An end-to-end modular Python application for retail sales analytics, demand forecasting, and advisory inventory intelligence, built with **Streamlit**, **Pandas**, **Scikit-learn**, **Plotly**, and **SQLite**[cite: 1, 2, 4].

---

## Key Features

* **7-Section Interactive Streamlit Dashboard (`dashboard/app.py`):**
  * **Home Dashboard:** Executive KPIs, sample stockout risk count, monthly revenue trend, and category-wise revenue breakdown[cite: 1, 2].
  * **Sales Analytics:** Monthly/yearly trends, store-wise revenue comparison, seasonal demand, and day-of-week purchasing patterns[cite: 1, 2].
  * **Product & Category Analytics:** Top-N product rankings, category revenue share, and detailed product tables[cite: 1, 2].
  * **Demand Forecasting:** Configurable forecast horizon (`7–30` days) using a **Random Forest Regressor** for estimated future demand.
  * **Inventory Insights (Advisory Only):** Estimated reorder recommendations, safety stock buffer controls, and stockout/overstock risk indicators using `Sample_Inventory_Data`.
  * **Model Performance:** Chronological train-test split evaluation (MAE, RMSE, MAPE), actual vs. predicted comparison, and feature importances.
  * **Data Upload:** Upload CSV or Excel (`.xlsx` / `.xls`) files to clean data, update SQLite, and rebuild engineered features.
* **Theme-Safe Styling:** Custom CSS tuned for readability across both dark and light Streamlit themes[cite: 1, 2].
* **Decision Boundary:** Forecast outputs and inventory reorder suggestions are **estimated/advisory only** and do not replace actual operational inventory decisions[cite: 2].

---

## Project Structure

```text
retail-demand-forecasting/
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── database/
├── models/
├── src/
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── forecasting.py
│   ├── generate_dataset.py
│   └── inventory.py
├── .gitignore
├── requirements.txt
└── README.md
