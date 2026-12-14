# Customer Churn Prediction: Who Is About to Leave, and Why?

Churn analysis and prediction for 7,043 telecom customers (IBM Telco Customer Churn dataset). The project finds the riskiest customer segments with SQL, compares three models, explains the main churn drivers, and sizes a retention campaign around the customers most likely to leave.

**Tools:** SQL (SQLite, CTEs, window functions) · Python (pandas, scikit-learn, matplotlib)

## Business questions
1. How many customers leave, and how much monthly revenue goes with them?
2. Which contracts, tenures, services and payment methods carry the most churn?
3. If the retention team can only call a slice of customers, who should they call, and how much churn would that reach?

## Results (7,043 customers; models tested on a 25% hold-out set of 1,761)

| Metric | Value |
|---|---|
| Churn rate | 26.5% (about $139K in monthly charges from customers who left) |
| Month-to-month vs two-year contracts | 42.7% vs 2.8% churn |
| New customers (0-6 months) vs long-term (49-72 months) | 52.9% vs 9.5% churn |
| Fiber customers without security/tech support vs with it | 55.0% vs 24.5% churn |
| Electronic check vs automatic card payment | 45.3% vs 15.2% churn |
| Riskiest segment (month-to-month, fiber, first 6 months) | 74.2% churn, 2.8x the average |
| Models (ROC AUC) | Logistic regression 0.846 · Random forest 0.843 · Gradient boosting 0.843 |
| Riskiest 20% of customers by score | contain 50.5% of churners and 55.5% of the lost monthly revenue |
| Top drivers | Tenure, internet service type, contract type, monthly charges |

**Key takeaways**
- Churn is concentrated early: more than half of customers in their first 6 months leave, so onboarding is where retention money works hardest.
- Moving month-to-month customers to annual contracts and bundling security/tech support with fiber are the clearest levers.
- A simple, explainable logistic regression ranked customers as well as the tree models, so it is the one used for scoring.
- Calling the riskiest 20% of customers reaches half of all churners and more than half of the revenue at risk.

## Charts

| Model comparison (ROC) | What drives churn |
|---|---|
| ![ROC curves](reports/roc_curves.png) | ![Top drivers](reports/top_drivers.png) |

## How to run
1. Download `Telco-Customer-Churn.csv` (IBM sample data, also on Kaggle as "Telco Customer Churn") into `data/`.
2. `pip install -r requirements.txt`
3. `python run_all.py` (cleaning → SQL segment analysis → models, drivers and scoring)

## Project structure
| Path | What it does |
|---|---|
| `src/01_load_and_clean.py` | fixes blank `TotalCharges`, adds features (add-on count, support bundle, auto-pay, tenure and charge bands), loads SQLite |
| `sql/churn_analysis.sql` | churn by contract, tenure, services and payment; riskiest segments ranked with a window function |
| `src/02_sql_analysis.py` | runs the SQL and saves each result to `reports/` |
| `src/03_model.py` | logistic regression vs random forest vs gradient boosting, ROC/PR AUC, permutation-importance drivers, retention targeting, scores every customer |
| `reports/` | query results, model metrics, charts, `customers_scored.csv` with churn score and risk tier |

## Notes
- Class imbalance (26.5% churn) is handled with balanced class weights for the baselines, and models are compared on ROC AUC and PR AUC instead of accuracy.
- `gender` is excluded from the model so it does not influence who gets retention offers.
