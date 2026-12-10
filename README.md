# Olist Customer Experience & Retention Analysis

Does a poor delivery experience reduce repeat purchases, and how much revenue is at stake?
An end-to-end analysis of the Brazilian Olist e-commerce dataset using SQL/Python, a repeat-purchase model, and a Power BI/Tableau CX dashboard.

> Fill every `[ ]` below with your real results from the scripts' printed output. Delete this line when done.

## Business question
Late deliveries and bad reviews hurt customer experience. This project measures their link to repeat purchases and estimates the revenue impact, so a CX team knows where to focus.

## Data
[Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): about 100K orders, 2016-2018.
Raw files are not included in this repo; download them into `data/`.

## Method
1. **Cleaning and joining** (`day1_clean_join.py`): kept delivered orders only, kept the latest review per order, aggregated items and payments to one row per order, and created `delivery_days`, `is_late`, and `order_value`. Customers are identified by `customer_unique_id` because `customer_id` changes with every order.
2. **Retention, RFM, LTV** (`day2_retention_rfm_ltv.py`): monthly cohort retention, RFM segments, and historical LTV (total revenue per customer, not predictive).
3. **CX impact and model** (`day3_cx_impact_model.py`): repeat rate for on-time vs late and by review score (chi-square tested), revenue-at-risk estimate, and a logistic regression with `class_weight="balanced"`.

## Key findings
- Final dataset: **[N] delivered orders** and **[N] unique customers**.
- Repeat purchase rate is only **[X]%**, so most customers buy once.
- Late deliveries: repeat rate **[X]%** vs **[Y]%** for on-time (p = [value]).
- Customers leaving 1-2 star reviews repeat at **[X]%** vs **[Y]%** for 4-5 stars.
- Estimated revenue at risk from late deliveries: **[X] BRL** (association, not proven causation).
- Model ROC-AUC: **[X]**; strongest drivers: **[feature 1, feature 2]**.

## Dashboard
![Dashboard](dashboard/dashboard.png)
[Link to Tableau Public / Power BI file]

## Recommendations
1. [e.g. Prioritize delivery reliability in the regions with the highest late rate.]
2. [e.g. Trigger a service-recovery message when a delivery is late or a review is 1-2 stars.]
3. [e.g. Target "At Risk" repeat customers with win-back offers.]

## Limitations
- Results show correlation; late delivery may not be the only cause of lower retention.
- Repeat purchases are rare, so accuracy is misleading; ROC-AUC and recall are reported instead.
- Customers acquired in the final 180 days are excluded to avoid understating repeat rates.

## How to run
```bash
pip install -r requirements.txt
python day1_clean_join.py
python day2_retention_rfm_ltv.py
python day3_cx_impact_model.py
```
