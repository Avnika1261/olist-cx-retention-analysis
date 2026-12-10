"""
Day 2: Cohort retention, RFM segmentation, and historical LTV.
Run after day1_clean_join.py:  python day2_retention_rfm_ltv.py
Reads  data/clean_orders.csv
Writes outputs/ (charts + CSVs for your dashboard)
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/clean_orders.csv", parse_dates=["order_purchase_timestamp"])
df["order_month"] = df["order_purchase_timestamp"].dt.to_period("M")

# ---------------------------------------------------------------
# 1. COHORT RETENTION
# Cohort = month of a customer's first purchase (using customer_unique_id)
# ---------------------------------------------------------------
cohort = df.groupby("customer_unique_id")["order_month"].min().rename("cohort_month")
df = df.join(cohort, on="customer_unique_id")
df["months_since"] = (df["order_month"].dt.year - df["cohort_month"].dt.year) * 12 + (
    df["order_month"].dt.month - df["cohort_month"].dt.month
)

counts = (
    df.groupby(["cohort_month", "months_since"])["customer_unique_id"]
    .nunique()
    .unstack(fill_value=0)
)
sizes = counts[0]
retention = counts.div(sizes, axis=0) * 100

# Drop tiny early cohorts (the dataset starts with very few orders)
retention = retention[sizes >= 300]
retention = retention.loc[:, 1:12]  # months 1-12 (month 0 is always 100%)

plt.figure(figsize=(13, 7))
sns.heatmap(retention, annot=True, fmt=".1f", cmap="Blues", cbar_kws={"label": "% of cohort"})
plt.title("Cohort retention: % of customers who purchased again (months after first order)")
plt.xlabel("Months since first purchase")
plt.ylabel("Cohort (first purchase month)")
plt.tight_layout()
plt.savefig("outputs/cohort_retention_heatmap.png", dpi=150)
plt.close()
retention.round(2).to_csv("outputs/cohort_retention.csv")
print("Average month-1..12 retention across cohorts: {:.2f}%".format(np.nanmean(retention.values)))

# ---------------------------------------------------------------
# 2. RFM SEGMENTATION (customer level)
# ---------------------------------------------------------------
snapshot = df["order_purchase_timestamp"].max() + pd.Timedelta(days=1)
rfm = df.groupby("customer_unique_id").agg(
    last_purchase=("order_purchase_timestamp", "max"),
    frequency=("order_id", "nunique"),
    monetary=("order_value", "sum"),
)
rfm["recency"] = (snapshot - rfm["last_purchase"]).dt.days

# Recency: lower is better -> reversed labels. rank(method="first") avoids qcut tie errors.
rfm["R"] = pd.qcut(rfm["recency"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
rfm["M"] = pd.qcut(rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
# Frequency is almost always 1 in Olist, so use rules instead of quantiles
rfm["F"] = np.select([rfm["frequency"] >= 3, rfm["frequency"] == 2], [5, 3], default=1)

conditions = [
    (rfm["F"] >= 3) & (rfm["R"] >= 4),
    (rfm["F"] >= 3),
    (rfm["R"] >= 4) & (rfm["M"] >= 4),
    (rfm["R"] >= 4),
    (rfm["R"] <= 2),
]
labels = [
    "Champions",
    "At Risk (repeat, lapsed)",
    "New High-Value",
    "Recent One-time",
    "Lost One-time",
]
rfm["segment"] = np.select(conditions, labels, default="One-time Buyers")

# ---------------------------------------------------------------
# 3. HISTORICAL LTV (total revenue per customer; NOT predictive LTV)
# ---------------------------------------------------------------
ltv = (
    rfm.groupby("segment")
    .agg(customers=("monetary", "size"), avg_ltv=("monetary", "mean"), total_revenue=("monetary", "sum"))
    .sort_values("avg_ltv", ascending=False)
)
ltv["pct_of_customers"] = (ltv["customers"] / ltv["customers"].sum() * 100).round(2)
ltv["pct_of_revenue"] = (ltv["total_revenue"] / ltv["total_revenue"].sum() * 100).round(2)
print("\n=== LTV BY SEGMENT ===")
print(ltv.round(2))

ltv.round(2).to_csv("outputs/ltv_by_segment.csv")
rfm.reset_index().to_csv("outputs/rfm_customers.csv", index=False)

ax = ltv["avg_ltv"].sort_values().plot(kind="barh", figsize=(9, 5), color="#2b6cb0")
ax.set_xlabel("Average historical LTV (BRL)")
ax.set_title("Average customer lifetime value by RFM segment")
plt.tight_layout()
plt.savefig("outputs/ltv_by_segment.png", dpi=150)
plt.close()

print("\nOverall repeat rate: {:.2%}".format((rfm["frequency"] > 1).mean()))
print("Average LTV per customer: {:.2f}".format(rfm["monetary"].mean()))
print("Saved charts and CSVs in outputs/")
