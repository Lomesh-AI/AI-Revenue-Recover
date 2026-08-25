# Phase 3: Boundary Coverage Audit, Objective Function Ablation & Value Analysis

## 1. Boundary Coverage Audit Across Dataset Splits (|Q*_Email - Q*_Retry|)
- **Training Set (N=1,000 cases, 5,572 ER states):** < ₹1: 5.5% | ₹1–₹2: 8.9% | ₹2–₹5: 7.6% | Total < ₹5.00: **22.0% (1,222 states)**
- **Validation Set (N=500 cases, 2,765 ER states):** < ₹1: 5.6% | ₹1–₹2: 9.2% | ₹2–₹5: 8.1% | Total < ₹5.00: **22.9% (630 states)**
- **Evaluation Set (N=3,000 cases, 16,842 ER states):** < ₹1: 5.9% | ₹1–₹2: 9.4% | ₹2–₹5: 7.9% | Total < ₹5.00: **23.2% (3,899 states)**
- **Finding:** Boundary state density is identical across splits (~23% sub-₹5 states), ruling out train/eval margin distribution shift.

## 2. Objective Function Ablation (MSE vs. Huber Loss)
- **Model A0 (Pointwise MSE):** Email Recall = 0.0%, Email->Retry = 99.2%, E/R Rank Acc = 59.1%, Spearman ρ = 0.2647, Regret = ₹25.16
- **Model A1 (Pointwise Huber Loss):** Email Recall = 0.0%, Email->Retry = 99.2%, E/R Rank Acc = 39.4%, Spearman ρ = -0.0096, Regret = ₹27.56
- **Takeaway:** Huber loss flattens small gradient updates near zero error, degrading local rank correlation without improving Email recall.

## 3. Reconciled Value Metrics & Tier-Level Loss Breakdown
- **Metric A — Total Oracle Email Q Potential (V_Email):** ₹1,911,445.09
- **Metric B — Oracle Incremental Advantage (I_Oracle):** ₹5,183.72
- **Metric C — XGBoost Incremental Value Lost (L_XGB):** ₹7,587.91
- **Metric D — Uncapped Incremental Opportunity Capture:** **-46.38%** (Capped = 0.00%)
- **Metric E — Absolute Value Realization Ratio (Q_XGB / Q_Oracle):** **99.60%**
- **Metric F — Incremental Loss as % of Total Debt at Risk:** **0.3557%** (₹7.59k loss across ₹2.13M evaluated debt)

## 4. 10-Seed Replication Summary (N=400, Depth=4)
- Evaluated across Seeds 42 to 51: Mean Email Recall = **0.00%** (Std = 0.00%, CV = 0.00%), Mean Email->Retry = 99.02%, Mean Regret = ₹25.10.
- Confirms the earlier 74.8% recall was an isolated sampling artifact of a specific random slice.

## 5. Final Calibrated Conclusion
- **Root Cause Formulation:** Oracle -> XGBoost Email action fidelity is governed by an interaction between local training-data density and tree capacity on sub-₹5 margins.
- **Economic Reality:** In debts < ₹5,000 (85.0% of Email states), the true margin is negligible (median ₹1.35). As a result, defaulting to Retry incurs an incremental loss of only 0.3557% of total debt (99.60% absolute value realization), explaining why macro net recovery is economically preserved despite low action-level Email recall.
- **Deployment Status:** **Simulation-promising, not deployment-ready.**
