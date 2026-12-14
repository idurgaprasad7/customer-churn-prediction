"""Train churn models, compare them, explain drivers and size a retention campaign."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
SEED = 42

df = pd.read_csv(ROOT / "data" / "customers_clean.csv")
y = df["CHURNED"]

numeric = ["tenure", "MonthlyCharges", "TotalCharges", "NUM_ADDONS", "SeniorCitizen"]
categorical = ["Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
               "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
               "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
# gender is left out on purpose: it should not drive who gets retention offers
X = df[numeric + categorical]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)

prep = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), categorical),
])

# Class imbalance (about 27% churn): balanced class weights for the two baselines,
# and the model is judged on ranking metrics (ROC AUC, PR AUC), not plain accuracy.
models = {
    "Logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                            class_weight="balanced", random_state=SEED, n_jobs=-1),
    "Gradient boosting": HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_depth=3,
                                                        l2_regularization=1.0, random_state=SEED),
}

results, fitted, scores = {}, {}, {}
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)]).fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1]
    results[name] = {"roc_auc": round(roc_auc_score(y_test, p), 3),
                     "pr_auc": round(average_precision_score(y_test, p), 3)}
    fitted[name], scores[name] = pipe, p
    print(f"{name:20s} ROC AUC {results[name]['roc_auc']:.3f}  PR AUC {results[name]['pr_auc']:.3f}")

best = max(results, key=lambda k: results[k]["roc_auc"])
p_best = scores[best]

# Retention targeting: how much churn sits in the riskiest customers?
test = X_test.copy()
test["CHURNED"] = y_test.values
test["CHURN_SCORE"] = p_best
test = test.sort_values("CHURN_SCORE", ascending=False).reset_index(drop=True)
n = len(test)
total_churners = test["CHURNED"].sum()
lost_revenue = (test["MonthlyCharges"] * test["CHURNED"]).sum()
targeting = []
for share in [0.10, 0.20, 0.30]:
    top = test.head(int(n * share))
    targeting.append({
        "target_share": share,
        "customers_targeted": len(top),
        "churn_rate_in_group_pct": round(top["CHURNED"].mean() * 100, 1),
        "share_of_churners_reached_pct": round(top["CHURNED"].sum() / total_churners * 100, 1),
        "share_of_lost_monthly_revenue_reached_pct": round(
            (top["MonthlyCharges"] * top["CHURNED"]).sum() / lost_revenue * 100, 1),
    })
pd.DataFrame(targeting).to_csv(REPORTS / "retention_targeting.csv", index=False)

# Drivers: permutation importance on the original columns (drop in ROC AUC when shuffled)
imp = permutation_importance(fitted[best], X_test, y_test, scoring="roc_auc",
                             n_repeats=10, random_state=SEED, n_jobs=-1)
drivers = (pd.DataFrame({"feature": X.columns, "auc_drop": imp.importances_mean})
           .sort_values("auc_drop", ascending=False))
drivers.to_csv(REPORTS / "top_drivers.csv", index=False)

# Charts
plt.figure(figsize=(6, 5))
for name, p in scores.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, label=f"{name} (AUC {results[name]['roc_auc']:.2f})")
plt.plot([0, 1], [0, 1], "--", color="grey")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("Churn models: ROC curves (test set)"); plt.legend(loc="lower right")
plt.tight_layout(); plt.savefig(REPORTS / "roc_curves.png", dpi=120); plt.close()

top10 = drivers.head(10).iloc[::-1]
plt.figure(figsize=(7, 5))
plt.barh(top10["feature"], top10["auc_drop"], color="#4e79a7")
plt.xlabel("Drop in ROC AUC when the feature is shuffled")
plt.title(f"Top churn drivers ({best})")
plt.tight_layout(); plt.savefig(REPORTS / "top_drivers.png", dpi=120); plt.close()

# Score every customer for the retention team
full = df[["customerID", "Contract", "tenure", "MonthlyCharges", "InternetService", "PaymentMethod", "CHURNED"]].copy()
full["CHURN_SCORE"] = fitted[best].predict_proba(X)[:, 1].round(4)
full["RISK_TIER"] = pd.cut(full["CHURN_SCORE"], [0, 0.2, 0.4, 0.6, 1.0],
                           labels=["Low", "Medium", "High", "Very high"], include_lowest=True)
full.to_csv(REPORTS / "customers_scored.csv", index=False)

summary = {"models": results, "best_model": best, "test_customers": int(n),
           "test_churn_rate_pct": round(y_test.mean() * 100, 1), "targeting": targeting,
           "top_drivers": drivers.head(5)["feature"].tolist()}
(REPORTS / "model_metrics.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
