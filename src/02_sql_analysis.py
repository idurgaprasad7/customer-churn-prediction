"""Run each query in sql/churn_analysis.sql and save the results to reports/."""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sql_text = (ROOT / "sql" / "churn_analysis.sql").read_text()
out = ROOT / "reports"
out.mkdir(exist_ok=True)

with sqlite3.connect(ROOT / "data" / "churn.db") as con:
    for block in sql_text.split("-- name: ")[1:]:
        name, query = block.split("\n", 1)
        result = pd.read_sql_query(query, con)
        result.to_csv(out / f"{name.strip()}.csv", index=False)
        print(f"\n== {name.strip()} ==\n{result.to_string(index=False)}")
