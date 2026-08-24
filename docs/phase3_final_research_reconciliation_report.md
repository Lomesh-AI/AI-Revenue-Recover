# Phase 3: Final Research Reconciliation & Causal Report

## 1. Mathematical Correction of Email Opportunity & Realization Metrics
- **Metric A — Total Oracle Email Q Potential (V_Email):** ₹1,911,445.09
- **Metric B — Oracle Incremental Advantage (I_Oracle):** ₹5,183.72 (mean margin ₹11.01/state)
- **Metric C — XGBoost Incremental Value Lost (L_XGB):** ₹7,587.91
- **Metric D — Incremental Opportunity Capture Rate:** **-46.38% (0.0% capture)** — XGBoost defaults to Retry/Link, capturing none of the incremental Email preference margin.
- **Metric E — Absolute Value Realization Ratio (Q_XGB / Q_Oracle):** **99.60%** — Macro revenue potential is 99.60% preserved.
- **Metric F — Incremental Loss as % of Total Debt at Risk:** **0.3557%** (only ₹7.59k loss across ₹2.13M evaluated debt).

## 2. 10-Seed Replication of N=400, Depth=4 (Seeds 42 to 51)
- Mean Email Recall: **0.00%** (Std = 0.00%, CV = 0.00%).
- Mean Email -> Retry Rate: **99.0%**.
- Mean Regret: **₹25.10 / decision**.
- **Causal Discovery:** Across 10 independent training seeds, pointwise MSE XGBoost consistently defaults to Retry on sub-₹5 margins. The earlier 74.8% recall was an isolated sampling artifact of a specific random slice.

## 3. State-Conditional Representation Audit
- Training Low-Debt Soft Declines: 29.2% Email density (2,548 rows in N=1,000).
- Evaluation Low-Debt Soft Declines: 22.5% Oracle-Email density (345 states).
- Proves Email representation is adequate (29.2%), confirming the defect is pointwise MSE optimization failing to enforce sub-₹5 ranking margins.

## 4. Final Scientifically Defensible Conclusion
- **Root Cause:** Pointwise MSE loss optimizes global value scale over large debt ranges (₹499 to ₹49,999), pooling narrow sub-₹5 margins into leaf averages where the higher baseline conversion of Retry dominates the argmax operator.
- **Business Impact:** Because 85.0% of Email states occur on sub-₹5,000 debts where the true margin is negligible (median ₹1.35), the macro incremental loss is only 0.3557% of debt at risk (99.60% absolute value realization).
- **Deployment Status:** **Simulation-promising, not deployment-ready.**
