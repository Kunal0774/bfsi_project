import os, subprocess, sys
from pathlib import Path
import streamlit as st, pandas as pd, joblib
BASE = Path(__file__).resolve().parent
os.chdir(BASE)                      # always run from the project folder
from features import build

@st.cache_resource(show_spinner="First run: preparing data and training model (about 1 minute)...")
def load_artifacts():
    for d in ["data", "models", "outputs"]:
        (BASE / d).mkdir(exist_ok=True)
    if not (BASE / "data/collections_data.csv").exists():
        subprocess.run([sys.executable, "generate_data.py"], check=True, cwd=BASE)
    if not (BASE / "models/uplift_models.joblib").exists():
        subprocess.run([sys.executable, "train.py"], check=True, cwd=BASE)
    return joblib.load(BASE / "models/uplift_models.joblib")
st.set_page_config(page_title="Smart Collections Prioritizer", layout="wide")
st.title("Smart Collections Prioritizer (Uplift Model)")
st.caption("Ranks overdue accounts by the EXTRA money a call is expected to recover.")
art = load_artifacts()
f = st.file_uploader("Upload overdue accounts CSV (or use sample)", type="csv")
df = pd.read_csv(f) if f else pd.read_csv("data/sample_new_accounts.csv")
X = build(df).reindex(columns=art["cols"], fill_value=0)
df["p_if_not_called"] = art["m0"].predict_proba(X)[:, 1]
df["p_if_called"] = art["m1"].predict_proba(X)[:, 1]
df["uplift"] = df.p_if_called - df.p_if_not_called
df["expected_extra_recovery"] = (df.uplift * df.overdue_amount).round()
def action(r):
    if r.p_if_not_called > 0.8: return "Skip - will self-cure (send SMS)"
    if r.uplift < 0.02: return "Skip - call unlikely to help (legal/alt. channel)"
    return "CALL"
df["action"] = df.apply(action, axis=1)
cap = st.slider("Agent call capacity today", 10, len(df), min(150, len(df)))
call = df[df.action == "CALL"].sort_values("expected_extra_recovery", ascending=False).head(cap)
c1, c2, c3 = st.columns(3)
c1.metric("Accounts scored", len(df)); c2.metric("Calls planned", len(call))
c3.metric("Expected extra recovery (Rs)", f"{call.expected_extra_recovery.sum():,.0f}")
st.dataframe(call[["account_id","loan_type","days_past_due","overdue_amount","p_if_not_called","p_if_called","uplift","expected_extra_recovery"]].round(3), use_container_width=True)
st.download_button("Download call list", call.to_csv(index=False), "todays_call_list.csv")
