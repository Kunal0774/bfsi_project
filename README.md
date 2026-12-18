# Smart Collections Prioritizer (Uplift Modelling) - BFSI Data Science Project

## 1. Business problem (WHY)
When a customer misses an EMI, the bank's collections team calls them. Calls are expensive (agent salary, dialer cost, customer annoyance)
and agents can only make N calls a day. Most banks rank customers by "who is most likely to default". That is a mistake:
- Some customers (SURE THINGS) would pay anyway -> the call is wasted.
- Some (LOST CAUSES) will not pay even if called -> the call is wasted.
- Some (PERSUADABLES) pay ONLY because someone called -> these are the ones to call.
- A few (DO-NOT-DISTURB) get irritated and pay less if called.

## 2. Objective (WHAT)
Predict for each overdue account the EXTRA probability of payment caused by a call (uplift), multiply by overdue amount,
and give agents a ranked call list that maximises incremental rupees recovered within daily capacity.

## 3. Who / When / Where
- WHO uses it: collections heads, tele-callers, risk analysts at banks, NBFCs, credit-card and 2-wheeler lenders.
- WHEN: every morning after the day's EMI bounce file is generated (DPD 1-90 buckets).
- WHERE: soft-bucket (early delinquency) collections, before legal / recovery agency stage.

## 4. Approach (HOW)
1. Data: past campaign where ~50% of overdue accounts were randomly called (A/B test) - needed to measure causal effect.
2. Features: bureau score, DPD, missed EMIs, utilisation, salary regularity, past promise-kept ratio, contact fatigue, digital activity, EMI/income.
3. Model: T-Learner. Model A trained on called customers, Model B on not-called. Uplift = P(pay | called) - P(pay | not called).
4. Priority value = uplift x overdue amount (expected extra rupees per call).
5. Evaluation on a randomised holdout: incremental recovery for top-k% under 4 strategies.
6. Streamlit app: upload accounts, set call capacity, download today's call list.

## 5. Run
pip install -r requirements.txt
python generate_data.py   # synthetic data (replace with real bank data)
python train.py
streamlit run app.py

## 6. Files
generate_data.py, features.py, train.py, app.py, data/, models/, outputs/ (charts, metrics, top_1000_call_list.csv)

## 7. Limitations
- Data is SYNTHETIC. The hidden effect pattern was designed by me, so results show the pipeline works, not real-world gains.
- Uplift needs randomised past calls; real banks must run a small A/B test first.
- Incremental recovery estimates on heavy-tailed amounts are noisy.
- Not production-validated for fairness (do not use age/region to discriminate); needs RBI Fair Practices Code compliance for call timing/conduct.
