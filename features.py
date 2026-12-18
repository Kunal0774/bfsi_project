import pandas as pd
CAT = ["loan_type"]
def build(df):
    X = df.drop(columns=[c for c in ["account_id","paid_in_30d","recovered_amount","was_called"] if c in df.columns]).copy()
    X["emi_to_income"] = X.emi_amount / X.monthly_income
    X["stress_score"] = X.credit_utilization * X.missed_emis_6m
    return pd.get_dummies(X, columns=CAT, dtype=int)
