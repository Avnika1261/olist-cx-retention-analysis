"""
Day 1: Clean and join the Olist data into one table (one row per order).
Run from your repo root:  python day1_clean_join.py
Expects the 9 CSVs inside a folder called data/
"""
import pandas as pd

D = "data/"

# ---------- 1. Load ----------
orders = pd.read_csv(
    D + "olist_orders_dataset.csv",
    parse_dates=[
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
)
items = pd.read_csv(D + "olist_order_items_dataset.csv")
payments = pd.read_csv(D + "olist_order_payments_dataset.csv")
reviews = pd.read_csv(
    D + "olist_order_reviews_dataset.csv",
    parse_dates=["review_answer_timestamp"],
)
customers = pd.read_csv(D + "olist_customers_dataset.csv")
products = pd.read_csv(D + "olist_products_dataset.csv")
cat_tr = pd.read_csv(D + "product_category_name_translation.csv")

print("Raw orders:", orders.shape)

# ---------- 2. Keep delivered orders with a delivery date ----------
orders = orders[orders["order_status"] == "delivered"].copy()
orders = orders.dropna(subset=["order_delivered_customer_date"])
print("Delivered orders with delivery date:", orders.shape)

# ---------- 3. Reviews: some orders have multiple reviews -> keep latest ----------
n_before = len(reviews)
reviews = (
    reviews.sort_values("review_answer_timestamp")
    .drop_duplicates(subset="order_id", keep="last")[["order_id", "review_score"]]
)
print(f"Reviews: {n_before} -> {len(reviews)} after keeping one per order")

# ---------- 4. Payments: aggregate to one row per order ----------
main_payment = (
    payments.sort_values("payment_value", ascending=False)
    .drop_duplicates(subset="order_id")[["order_id", "payment_type"]]
)
pay_total = payments.groupby("order_id", as_index=False)["payment_value"].sum()
payments_agg = pay_total.merge(main_payment, on="order_id")

# ---------- 5. Items: aggregate to one row per order ----------
items_agg = items.groupby("order_id", as_index=False).agg(
    items_price=("price", "sum"),
    freight_value=("freight_value", "sum"),
    n_items=("order_item_id", "count"),
)

# Main product category per order (first item), translated to English
first_item = items.sort_values("order_item_id").drop_duplicates("order_id")[
    ["order_id", "product_id"]
]
first_item = first_item.merge(
    products[["product_id", "product_category_name"]], on="product_id", how="left"
).merge(cat_tr, on="product_category_name", how="left")
first_item = first_item[["order_id", "product_category_name_english"]].rename(
    columns={"product_category_name_english": "category"}
)

# ---------- 6. Join everything ----------
df = (
    orders.merge(customers, on="customer_id", how="left")
    .merge(items_agg, on="order_id", how="left")
    .merge(payments_agg, on="order_id", how="left")
    .merge(reviews, on="order_id", how="left")
    .merge(first_item, on="order_id", how="left")
)

# ---------- 7. Feature columns ----------
df["delivery_days"] = (
    df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
).dt.days
df["is_late"] = (
    df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]
).astype(int)
df["order_value"] = df["items_price"] + df["freight_value"]

# ---------- 8. Final cleaning ----------
before = len(df)
df = df.dropna(subset=["order_value", "review_score"])
print(f"Dropped {before - len(df)} orders with missing value or review")
df = df[df["delivery_days"] >= 0]  # remove impossible negative delivery times
df["review_score"] = df["review_score"].astype(int)

# ---------- 9. Sanity checks (write these numbers in your README) ----------
print("\n=== CHECKS ===")
print("Final shape:", df.shape)
print("Unique orders == rows?", df["order_id"].is_unique)
print("customer_id unique:", df["customer_id"].nunique())
print("customer_unique_id unique:", df["customer_unique_id"].nunique())

orders_per_customer = df.groupby("customer_unique_id")["order_id"].count()
print("Repeat purchase rate: {:.2%}".format((orders_per_customer > 1).mean()))
print("Late delivery rate: {:.2%}".format(df["is_late"].mean()))
print("Avg review score:", round(df["review_score"].mean(), 2))
print("\nRepeat rate by on-time vs late (first-order view):")
first = df.sort_values("order_purchase_timestamp").drop_duplicates(
    "customer_unique_id"
)
first["repeat"] = first["customer_unique_id"].map(orders_per_customer) > 1
print(first.groupby("is_late")["repeat"].mean().round(4))

# ---------- 10. Save ----------
df.to_csv(D + "clean_orders.csv", index=False)
print("\nSaved data/clean_orders.csv")
