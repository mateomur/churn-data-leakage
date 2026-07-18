# Data Leakage in Churn Prediction

Part of my [LinkedIn statistics series](https://www.linkedin.com/in/mateomur/) — educational posts on applied statistics using Python.

---

## The problem

A churn prediction model achieves 97% accuracy in training. The team celebrates. In production, it falls apart.

The culprit: a single feature — `support_tickets_last_30_days` — that was calculated using data from *after* the churn event had already occurred. Customers who churned naturally had more support tickets because they were already in the process of leaving. The model didn't learn to predict churn. It learned to recognize customers who had already decided to leave.

That's data leakage.

---

## Visuals

### PNG 1 — Model WITH leakage
AUC near perfect. Feature importance dominated by `Support tickets`. A result that looks great and means nothing in production.

![Model with data leakage](png1_model_with_leakage.png)

### PNG 2 — Model WITHOUT leakage
AUC drops to an honest value. Feature importance distributed across legitimate variables. A model that can actually generalize.

![Model without data leakage](png2_model_without_leakage.png)

---

## Key concept

**Data leakage** occurs when information from outside the training window is used to build the model — information that would not be available at prediction time.

Common sources:
- Features computed after the target event occurred
- Target encoding calculated on the full dataset before splitting
- Future data inadvertently included in training

The fix is temporal discipline: every feature must reflect only what was known *before* the prediction moment.

```python
# Leaky: calculated over full history including post-churn period
df['support_tickets'] = df.groupby('customer_id')['tickets'].transform('sum')

# Clean: calculated only up to the observation date
df['support_tickets'] = df[df['date'] < df['churn_date']] \
    .groupby('customer_id')['tickets'].transform('sum')
```

---

## Run it

```bash
git clone https://github.com/mateomur/churn-data-leakage
cd churn-data-leakage
pip install -r requirements.txt
python churn_leakage.py
```

---

## Stack

- Python 3
- `numpy`, `matplotlib`, `scikit-learn`
