"""Load the Telco churn data, fix types, add features, and save to SQLite + CSV."""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "Telco-Customer-Churn.csv"
DB = ROOT / "data" / "churn.db"

df = pd.read_csv(RAW)

# TotalCharges is text and blank for 11 brand-new customers (tenure 0): treat as 0 billed so far
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce").fillna(0.0)
df["CHURNED"] = (df["Churn"] == "Yes").astype(int)
df = df.drop(columns=["Churn"])

# Features
addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
df["NUM_ADDONS"] = (df[addons] == "Yes").sum(axis=1)
df["HAS_SUPPORT_BUNDLE"] = ((df["OnlineSecurity"] == "Yes") | (df["TechSupport"] == "Yes")).astype(int)
df["AUTO_PAY"] = df["PaymentMethod"].str.contains("automatic").astype(int)
df["TENURE_BAND"] = pd.cut(df["tenure"], [-1, 6, 12, 24, 48, 72],
                           labels=["0-6 mo", "7-12 mo", "13-24 mo", "25-48 mo", "49-72 mo"]).astype(str)
df["CHARGE_BAND"] = pd.qcut(df["MonthlyCharges"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"]).astype(str)

with sqlite3.connect(DB) as con:
    df.to_sql("customers", con, if_exists="replace", index=False)
df.to_csv(ROOT / "data" / "customers_clean.csv", index=False)
print(f"Saved {len(df):,} customers, churn rate {df['CHURNED'].mean():.1%}")
