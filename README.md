# Customer Churn Prediction — IBM Telco

A machine-learning model that predicts which telecom customers are likely to **churn** (cancel their
service), and identifies the factors driving that risk.

Built with Python, pandas and scikit-learn on the IBM Telco Customer Churn dataset (7,043 customers).

---

## The business problem

Acquiring a new customer costs far more than keeping an existing one, so churn goes straight to the
bottom line. In this dataset **26.5% of customers churned** — for a telecom with millions of
subscribers, that is an enormous, recurring revenue loss.

The catch is that by the time a customer cancels, it is too late to act. The business needs to know
*who is at risk while they are still a customer*, and *why*, so retention efforts (a discount, a
contract offer, a support call) can be aimed at the right people before they leave.

This project answers two questions:

1. **Who is likely to churn?** — Rank customers by churn risk so retention budget targets the people who
   are actually about to leave, rather than being sprayed across the whole base.
2. **What drives churn?** — Identify the factors associated with leaving, so the company can address
   root causes rather than just react to symptoms.

---

## The data

The IBM Telco Customer Churn dataset: **7,043 customers, 33 columns**. Each row is one customer,
described by demographics, the services they subscribe to, their contract and billing setup, and
whether they churned.

| | |
|---|---|
| Rows | 7,043 customers |
| Features used | 19 |
| Target | `Churn Value` (1 = churned, 0 = stayed) |
| Class balance | 26.5% churned / 73.5% stayed |

**Handling data leakage.** This version of the dataset ships with several columns that would leak the
answer, and dropping them was the most important modelling decision in the project:

| Column | Why it was dropped |
|---|---|
| `Churn Label`, `Churn Value` | The target itself |
| `Churn Reason` | Only recorded *after* a customer churns — blank for everyone who stayed |
| `Churn Score` | IBM's own pre-computed churn prediction |
| `CLTV` | A derived analytical value, not an observable customer attribute |

Keeping any of these would have produced near-perfect scores that collapse on real, unseen customers.
`CustomerID` and the location columns (`Country`, `State`, `City`, `Zip Code`, `Lat Long`,
`Latitude`, `Longitude`, `Count`) were also dropped — they are unique labels or constant across the
whole dataset, so they carry no signal.

---

## What I did

**1. Cleaned the data.** Dropped the ID, location and leakage columns down to 19 honest features.
`Total Charges` arrives as text because brand-new customers have a blank in it, so I coerced it to
numeric and filled those blanks with 0.

**2. Explored it.** Checked the class balance and plotted churn against contract type, tenure and
monthly charges. Three patterns showed up immediately: month-to-month customers churn far more than
those on fixed contracts, new customers churn most, and higher monthly charges track with higher churn.

**3. Engineered the features.** Built a `ColumnTransformer` that applies `StandardScaler` to the three
numeric columns and `OneHotEncoder` to the sixteen categorical ones. One-hot rather than integer
encoding, so the model never infers a false ordering (that "Two year" is somehow three times
"Month-to-month").

**4. Split the data.** 80/20 train/test, stratified on the target so both halves keep the same 26.5%
churn rate, with a fixed `random_state` for reproducibility.

**5. Trained three models.** Logistic Regression as an interpretable baseline, Random Forest, and
Gradient Boosting. Each is wrapped in a `Pipeline` with the preprocessor, so scaling and encoding are
learned from the training fold only — the mechanism that prevents test data leaking into training.
Logistic Regression and Random Forest use `class_weight="balanced"` to counteract the class imbalance.

**6. Evaluated on the held-out 20%** using accuracy, precision, recall, F1 and ROC-AUC, plus a
confusion matrix and feature importances.

---

## Results

Measured on the 1,409 held-out customers the models never saw during training:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.743 | 0.510 | **0.781** | **0.617** | 0.849 |
| Random Forest | 0.792 | 0.633 | 0.516 | 0.568 | 0.832 |
| Gradient Boosting | **0.800** | **0.649** | 0.535 | 0.587 | **0.852** |

**Accuracy is the wrong headline here.** Because only 26.5% of customers churned, a model that
predicts "nobody ever churns" scores 73.5% accuracy while being completely useless. Gradient Boosting's
80.0% accuracy is only ~6 points above that do-nothing baseline.

**The most interesting result is the disagreement between the models.** Gradient Boosting wins on
ROC-AUC (0.852) and accuracy — but it only catches **53.5% of the customers who actually churned**.
Logistic Regression is essentially tied on ROC-AUC (0.849), meaning the two rank customers by risk
about equally well, yet it catches **78.1% of real churners** — roughly half again as many.

The difference is where each model draws its decision threshold, not how well it understands the data.
Gradient Boosting is conservative: when it flags someone, it is right 64.9% of the time (precision),
but it stays quiet about a lot of genuine churners. Logistic Regression, with balanced class weights,
casts a wider net: right only 51.0% of the time, but it misses far fewer people who are actually leaving.

**Which is better depends on the cost of each mistake:**

- Missing a churner (false negative) costs a **whole customer's lifetime value**.
- Wrongly flagging a loyal customer (false positive) costs **one retention offer** — a discount that
  probably wasn't needed.

Since a lost customer is worth far more than a wasted discount, **Logistic Regression is arguably the
better business choice here** despite losing on the leaderboard metrics — catching 78% of churners at
51% precision beats catching 53% at 65%. This is the central lesson of the project: the model that wins
on paper is not automatically the model that wins in production. The right choice depends on what each
error actually costs.

The saved `churn_model.pkl` contains the Gradient Boosting pipeline (selected by ROC-AUC). Given the
reasoning above, switching it to Logistic Regression — or tuning the decision threshold — is the first
thing I would revisit.

---

## What drives churn

Top features by Random Forest importance:

| Feature | Importance |
|---|---|
| Total Charges | 0.135 |
| Tenure Months | 0.125 |
| Monthly Charges | 0.116 |
| Contract — Month-to-month | 0.067 |
| Contract — Two year | 0.036 |
| Online Security — No | 0.036 |
| Tech Support — No | 0.031 |
| Payment Method — Electronic check | 0.027 |
| Internet Service — Fiber optic | 0.025 |

A consistent at-risk profile emerges: **new customers, on month-to-month contracts, paying high monthly
charges, without tech support or online security add-ons.** Customers on two-year contracts are
markedly stickier.

That suggests some concrete levers — incentivising month-to-month customers onto longer contracts,
and bundling tech support and online security, which both correlate with staying.

**An important caveat:** feature importance means *"useful for predicting"*, not *"causes churn."* Short
tenure is a **marker** of risk, not a reason anyone leaves. Establishing causation would require an
actual experiment (an A/B test on contract offers), not an observational model. The findings are best
read as a guide to who to target and what to test — not as proven cause and effect.

---

## Project structure

```
ML Churn Prediction Model/
├── ML Churn Prediction Model.ipynb   # Full analysis: clean → EDA → train → evaluate
├── Telco_customer_churn.xlsx         # IBM Telco dataset (7,043 customers)
├── churn_model.pkl                   # Saved Gradient Boosting pipeline
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook "ML Churn Prediction Model.ipynb"
```

Then run the cells top to bottom.

The saved model is a **full pipeline** — preprocessing is baked in, so it takes raw data in the same
shape as the source spreadsheet:

```python
import joblib
model = joblib.load("churn_model.pkl")
model.predict_proba(new_customers)[:, 1]   # probability each customer churns
```

Predicting a *probability* rather than a yes/no is deliberate: it lets the business rank customers by
risk and target, say, the riskiest 100, instead of treating a 51% risk the same as a 99% one.

---

## What I'd do next

- **Tune the decision threshold** — the highest-leverage change. Flagging anyone above ~0.35 instead of
  0.5 would push Gradient Boosting's recall up toward Logistic Regression's, trading precision for
  caught churners. This should be set from the actual cost of a lost customer vs. a retention offer.
- **Tune hyperparameters** with `GridSearchCV`.
- **Try XGBoost / LightGBM**, which typically edge out scikit-learn's Gradient Boosting.
- **Cross-validate** rather than relying on one 80/20 split, for more reliable estimates.
- **Ship it as a Streamlit app** that scores a customer from a form.

---

## Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter
