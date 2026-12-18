"""Creates a realistic SYNTHETIC dataset of loan accounts that missed an EMI.
Half of accounts were randomly called (was_called=1), half not (A/B test) -> lets us measure causal effect of calling.
"""
import os, numpy as np, pandas as pd
os.makedirs("data", exist_ok=True)
rng = np.random.default_rng(42)
N = 30000
df = pd.DataFrame({
    "account_id": np.arange(100000, 100000 + N),
    "age": rng.integers(22, 62, N),
    "monthly_income": rng.lognormal(10.6, 0.5, N).round(-2),
    "loan_type": rng.choice(["Personal", "Two-Wheeler", "Credit Card", "Home", "Business"], N, p=[.3, .2, .25, .1, .15]),
    "region_tier": rng.choice([1, 2, 3], N, p=[.4, .35, .25]),
    "bureau_score": np.clip(rng.normal(670, 70, N), 300, 900).round(),
    "days_past_due": rng.integers(1, 90, N),
    "missed_emis_6m": np.clip(rng.poisson(1.2, N) + 1, 1, 6),
    "emi_amount": rng.lognormal(8.9, 0.6, N).round(-1),
    "credit_utilization": np.clip(rng.beta(3, 2.5, N), 0, 1).round(2),
    "salary_credit_regular": rng.binomial(1, 0.65, N),
    "avg_balance_ratio": np.clip(rng.beta(2, 4, N), 0, 1).round(2),
    "promise_kept_ratio": np.clip(rng.beta(2, 2, N), 0, 1).round(2),
    "app_logins_30d": rng.poisson(5, N),
    "contacts_last_30d": rng.poisson(2, N),
})
df["overdue_amount"] = (df.emi_amount * df.missed_emis_6m.clip(upper=3)).round()
df["was_called"] = rng.binomial(1, 0.5, N)          # randomised campaign

z = lambda s: (s - s.mean()) / s.std()
base = (-0.2 + 0.7*z(df.bureau_score) - 0.6*z(df.days_past_due) + 0.5*df.salary_credit_regular
        + 0.6*z(df.promise_kept_ratio) + 0.4*z(df.avg_balance_ratio) - 0.4*z(df.credit_utilization)
        - 0.3*z(df.missed_emis_6m))
# calling helps most when customer is "on the fence"; fatigue if already contacted a lot; digital-active respond less to calls
effect = 1.5*np.exp(-(base**2)/2) - 0.15*df.contacts_last_30d - 0.05*df.app_logins_30d - 0.1
logit = base + df.was_called * effect
df["paid_in_30d"] = rng.binomial(1, 1/(1+np.exp(-logit)))
df["recovered_amount"] = df.paid_in_30d * df.overdue_amount
df.to_csv("data/collections_data.csv", index=False)
df.drop(columns=["paid_in_30d", "recovered_amount", "was_called"]).sample(500, random_state=1).to_csv("data/sample_new_accounts.csv", index=False)
print(df.shape, "pay rate called:", df[df.was_called==1].paid_in_30d.mean().round(3), "not called:", df[df.was_called==0].paid_in_30d.mean().round(3))
