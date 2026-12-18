import pandas as pd, numpy as np, joblib, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from features import build
import os
for _d in ["models","outputs"]: os.makedirs(_d, exist_ok=True)

df = pd.read_csv("data/collections_data.csv")
tr, te = train_test_split(df, test_size=0.3, random_state=7, stratify=df.was_called)
Xtr, Xte = build(tr), build(te)
cols = list(Xtr.columns)

# T-learner: one model for called customers, one for not-called
def fit(mask):
    m = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=0)
    return m.fit(Xtr[mask.values], tr.paid_in_30d[mask.values])
m1, m0 = fit(tr.was_called == 1), fit(tr.was_called == 0)

te = te.copy()
te["p_if_called"] = m1.predict_proba(Xte)[:, 1]
te["p_if_not_called"] = m0.predict_proba(Xte)[:, 1]
te["uplift"] = te.p_if_called - te.p_if_not_called
te["priority_value"] = te.uplift * te.overdue_amount       # expected EXTRA rupees recovered by one call

# Model quality
auc1 = roc_auc_score(te.paid_in_30d[te.was_called==1], te.p_if_called[te.was_called==1])
auc0 = roc_auc_score(te.paid_in_30d[te.was_called==0], te.p_if_not_called[te.was_called==0])

# Business evaluation on RANDOMISED holdout: incremental recovery if we call only top-k%
def incr_recovery(sel):
    t, c = sel[sel.was_called==1], sel[sel.was_called==0]
    return (t.recovered_amount.mean() - c.recovered_amount.mean()) * len(sel)
rng = np.random.default_rng(0)
strategies = {
    "Random": lambda d: d.sample(frac=1, random_state=1),
    "Highest risk first (lowest p_not_called)": lambda d: d.sort_values("p_if_not_called"),
    "Largest overdue amount first": lambda d: d.sort_values("overdue_amount", ascending=False),
    "Uplift x amount (ours)": lambda d: d.sort_values("priority_value", ascending=False),
}
fracs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
res = {k: [incr_recovery(f(te).head(int(len(te)*p))) for p in fracs] for k, f in strategies.items()}
plt.figure(figsize=(8,5))
for k, v in res.items(): plt.plot([p*100 for p in fracs], np.array(v)/1e5, marker="o", label=k)
plt.xlabel("% of accounts called"); plt.ylabel("Incremental recovery (Rs lakh)")
plt.title("Who should the collections team call?"); plt.legend(); plt.grid(alpha=.3)
plt.savefig("outputs/strategy_comparison.png", dpi=130, bbox_inches="tight")
pd.DataFrame(res, index=[f"{int(p*100)}%" for p in fracs]).round(0).to_csv("outputs/strategy_results.csv")

joblib.dump({"m1": m1, "m0": m0, "cols": cols}, "models/uplift_models.joblib")
imp = pd.Series(m0.feature_importances_, cols).sort_values().tail(10)
imp.plot.barh(figsize=(7,4), title="Top drivers of self-cure (not-called model)"); plt.tight_layout(); plt.savefig("outputs/feature_importance.png", dpi=130)
te.sort_values("priority_value", ascending=False).head(1000).to_csv("outputs/top_1000_call_list.csv", index=False)
out = {"auc_called_model": round(auc1,3), "auc_not_called_model": round(auc0,3),
       "incremental_recovery_Rs_at_30pct": {k: round(v[2]) for k, v in res.items()}}
json.dump(out, open("outputs/metrics.json","w"), indent=2); print(json.dumps(out, indent=2))
