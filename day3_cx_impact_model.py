"""
Day 3: Link CX (late delivery, review score) to repeat purchases and revenue,
then build a logistic regression repeat-purchase model.
Run after day1:  python day3_cx_impact_model.py
Reads  data/clean_orders.csv
Writes outputs/
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/clean_orders.csv", parse_dates=["order_purchase_timestamp"])
df = df.sort_values("order_purchase_timestamp")

# ---------------------------------------------------------------
# 1. Customer-level table built from each customer's FIRST order
#    Target: did the customer ever place another order?
# ---------------------------------------------------------------
n_orders = df.groupby("customer_unique_id")["order_id"].nunique()
first = df.drop_duplicates("customer_unique_id").copy()
first["repeat"] = first["customer_unique_id"].map(n_orders).gt(1).astype(int)

# Remove customers whose first order is in the last 180 days: they have not had
# time to repurchase yet, which would unfairly bias the repeat rate down.
cutoff = df["order_purchase_timestamp"].max() - pd.Timedelta(days=180)
first = first[first["order_purchase_timestamp"] <= cutoff].copy()
print("Customers analysed:", len(first))
print("Repeat rate: {:.2%}".format(first["repeat"].mean()))

# ---------------------------------------------------------------
# 2. CX -> repeat purchase analysis
# ---------------------------------------------------------------
late = first.groupby("is_late")["repeat"].agg(["mean", "count"])
print("\n=== Repeat rate: on-time (0) vs late (1) ===")
print(late)

chi2, p_late, _, _ = chi2_contingency(pd.crosstab(first["is_late"], first["repeat"]))
print("Chi-square p-value (late vs repeat): {:.4g}".format(p_late))

first["review_group"] = pd.cut(
    first["review_score"], bins=[0, 2, 3, 5], labels=["Low (1-2)", "Mid (3)", "High (4-5)"]
)
rev = first.groupby("review_group", observed=True)["repeat"].agg(["mean", "count"])
print("\n=== Repeat rate by review group ===")
print(rev)
chi2, p_rev, _, _ = chi2_contingency(pd.crosstab(first["review_group"], first["repeat"]))
print("Chi-square p-value (review group vs repeat): {:.4g}".format(p_rev))

# Revenue at risk = late customers x repeat-rate gap x average order value
rate_ontime = late.loc[0, "mean"]
rate_late = late.loc[1, "mean"]
gap = rate_ontime - rate_late
n_late = int(late.loc[1, "count"])
aov = first["order_value"].mean()
revenue_at_risk = n_late * max(gap, 0) * aov
print("\n=== REVENUE AT RISK (correlation-based estimate) ===")
print(f"Repeat-rate gap (on-time minus late): {gap:.4%}")
print(f"Late-delivery customers: {n_late}")
print(f"Average order value: {aov:.2f}")
print(f"Estimated revenue at risk: {revenue_at_risk:,.0f} BRL")

# Charts
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
(late["mean"] * 100).rename({0: "On-time", 1: "Late"}).plot(kind="bar", ax=axes[0], color=["#2f855a", "#c53030"])
axes[0].set_title("Repeat purchase rate: on-time vs late")
axes[0].set_ylabel("% who purchased again")
axes[0].tick_params(axis="x", rotation=0)
(rev["mean"] * 100).plot(kind="bar", ax=axes[1], color="#2b6cb0")
axes[1].set_title("Repeat purchase rate by review score")
axes[1].set_ylabel("% who purchased again")
axes[1].tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.savefig("outputs/cx_impact.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# 3. Logistic regression: predict repeat purchase
# ---------------------------------------------------------------
top_cats = first["category"].value_counts().head(15).index
first["category"] = first["category"].where(first["category"].isin(top_cats), "other").fillna("unknown")
first["payment_type"] = first["payment_type"].fillna("unknown")

num_cols = ["delivery_days", "is_late", "review_score", "order_value", "freight_value", "n_items"]
cat_cols = ["payment_type", "category"]

X = first[num_cols + cat_cols]
y = first["repeat"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pre = ColumnTransformer(
    [
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)
model = Pipeline([("pre", pre), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000))])
model.fit(X_train, y_train)

proba = model.predict_proba(X_test)[:, 1]
pred = model.predict(X_test)
print("\n=== MODEL ===")
print("ROC-AUC: {:.3f}".format(roc_auc_score(y_test, proba)))
print(classification_report(y_test, pred, digits=3))

names = model.named_steps["pre"].get_feature_names_out()
coefs = pd.Series(model.named_steps["clf"].coef_[0], index=names).sort_values()
print("Top negative drivers (lower repeat likelihood):")
print(coefs.head(5).round(3))
print("Top positive drivers (higher repeat likelihood):")
print(coefs.tail(5).round(3))
coefs.to_csv("outputs/model_coefficients.csv", header=["coefficient"])

print("\nNote: this shows association, not proof that late delivery CAUSES lower retention.")
print("Saved charts and CSVs in outputs/")
