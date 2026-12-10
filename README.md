# Olist Customer Experience & Retention Analysis

Does a poor delivery experience reduce repeat purchases, and which customer segments matter most for revenue?
An end-to-end analysis of the Brazilian Olist e-commerce dataset using Python and SQL-style joins, cohort retention, RFM segmentation, historical LTV, and a repeat-purchase model.

## Business question
Late deliveries and bad reviews hurt customer experience. This project measures their link to repeat purchases, sizes the revenue impact, and identifies the customer segments a CX team should prioritize.

## Data
[Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): about 100K orders placed in Brazil, 2016-2018. Raw files are not included in this repo; download them into a `data/` folder.

## Method
1. **Cleaning and joining** (`day1_clean_join.py`): 99,441 raw orders were reduced to **95,824** analysis-ready orders (delivered, with a delivery date, review score, and order value). Duplicate reviews were removed (one per order), and items and payments were aggregated to one row per order. Customers are identified by `customer_unique_id`, because `customer_id` changes with every order. Created `delivery_days`, `is_late`, and `order_value`.
2. **Retention, RFM, LTV** (`day2_retention_rfm_ltv.py`): monthly cohort retention, RFM segmentation, and historical LTV (total revenue per customer, not predictive).
3. **CX impact and model** (`day3_cx_impact_model.py`): repeat rate for on-time vs late deliveries and by review score (chi-square tested), a revenue-at-risk estimate, and a logistic regression (`class_weight="balanced"`, stratified 80/20 split).

## Key findings
- **92,747 unique customers**, and only **2.98%** ever ordered again, so retention is the core challenge in this marketplace.
- **Late deliveries reduce repeat purchases.** Among customers with at least 180 days to repurchase, on-time orders led to a **4.01%** repeat rate vs **3.20%** for late orders, a **~20% relative drop** (chi-square p = 0.0099). Late deliveries affected **8.0%** of orders.
- **Review score was not a significant driver** of repeat purchases (low 3.64% vs high 4.03%, p = 0.196), so delivery performance mattered more than review score in this data.
- **Revenue at risk:** about **5,469 BRL** from late-delivery customers (4,282 customers x 0.81 pp repeat-rate gap x 157.42 BRL average order value). This is a conservative first-order-value estimate based on correlation, not proof of causation.
- **Segments:** "New High-Value" customers are **15.5% of customers but 28.3% of revenue**, while "Lost One-time" customers are **38.9% of customers and 38.2% of revenue**, the largest win-back opportunity. Champions have the highest average LTV (322.67 BRL) but are only 1.3% of customers.
- **Model:** logistic regression repeat-purchase baseline with **ROC-AUC 0.596** and 57% recall on repeat buyers. Product category (for example bed/bath, furniture, cool stuff, auto) was a stronger predictor than delivery or review features, so what customers buy matters more than delivery speed for repeat behavior.

### Segment summary
| Segment | Customers | % of customers | % of revenue | Avg LTV (BRL) |
|---|---|---|---|---|
| Champions | 1,191 | 1.28% | 2.51% | 322.67 |
| New High-Value | 14,331 | 15.45% | 28.25% | 301.45 |
| At Risk (repeat, lapsed) | 1,573 | 1.70% | 3.05% | 296.35 |
| Lost One-time | 36,113 | 38.94% | 38.15% | 161.53 |
| One-time Buyers | 17,962 | 19.37% | 17.75% | 151.11 |
| Recent One-time | 21,577 | 23.26% | 10.28% | 72.85 |

## Charts
![Repeat rate by delivery and review](outputs/cx_impact.png)
![LTV by segment](outputs/ltv_by_segment.png)
![Cohort retention](outputs/cohort_retention_heatmap.png)

## Recommendations
1. **Protect delivery reliability.** Late orders cut repeat purchases by about 20%, so prioritize the carriers and regions with the highest late rates and trigger proactive service recovery (message or voucher) for late orders.
2. **Win back lapsed one-time buyers.** They make up 39% of customers and 38% of revenue; even a small reactivation rate has large upside.
3. **Nurture "New High-Value" customers early** with second-purchase incentives, since they already generate 28% of revenue.
4. **Use category-led retention.** Categories such as bed/bath and furniture show higher repeat likelihood, so cross-sell recommendations from these categories.

## Limitations
- Results show association, not causation; late delivery may correlate with other factors such as region or product type.
- Repeat purchases are rare (about 3%), so accuracy is misleading; ROC-AUC and recall are reported instead. The model is a baseline and its predictive power is modest.
- Customers whose first order was in the last 180 days are excluded from the repeat-purchase analysis to avoid understating repeat rates.
- LTV is historical (total revenue per customer), not a predictive CLV model.

## How to run
```bash
pip install -r requirements.txt
python3 day1_clean_join.py
python3 day2_retention_rfm_ltv.py
python3 day3_cx_impact_model.py
```
Charts and summary tables are written to `outputs/`.
