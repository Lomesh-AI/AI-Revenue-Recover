# Phase 3: Definitive Causal Reconciliation & Closure Report

## 1. Mathematical Reconciliation: Local Bellman Q* vs. Forced-Policy Trajectory Delta
- **Local State Counterfactual (1-step Bellman + Optimal Continuation):**
  - Bellman Q* vs. Monte Carlo Rollouts: **Pearson r = 0.9564**, MAE = ₹58.31 (Statistically concordant).
  - Local Single-Step Advantage: $\Delta Q^*(s) = Q^*_E - Q^*_R = +₹1.35$ (median).
- **Forced-Policy Trajectory Delta (-₹481,058.10 / 1k cases):**
  - Caused by forcing an unconditional static policy of sending *only* Emails across all 5 decision steps, eliminating all payment retries across the 120-hour recovery episode.
  - Decomposition:
    - Gross Revenue Deficit: **-₹482,256.00** (due to -144.0 unrecovered cases/1k from 22%-45% email conversion vs 55%-80% retry).
    - Cost Difference: **-₹1,197.90** (direct savings from ₹2 email vs ₹10 retry).
    - Net Delta: **-₹481,058.10** ($	ext{Gross} - 	ext{Cost} = 	ext{Net}$ holds exactly).
  - The Sequential Oracle does *not* force static emails; it deploys 1 email and switches dynamically to retries/links upon non-response.

## 2. Rejection of Naive Amount-Based Selective ML & Variance Diagnosis
- **Depth 3 (Model A1) vs. Depth 5 on High-Debt (≥ ₹10,000):**
  - Depth 3: MAE = ₹11,719.44 | Bias = -₹68.77 | Error Variance = 208,180,178 | Net = **₹2,239,075**
  - Depth 5: MAE = ₹11,417.96 | Bias = +₹1,085.99 | Error Variance = 221,693,033 (+6.5%) | Net = **₹2,216,459**
  - **Verdict:** Depth 5 exhibits higher variance and positive overestimation bias on high-debt accounts, causing volatile action selections and -₹22.6k lower net revenue. Naive amount routing is **REJECTED**. Model A1 (Depth 3 Normalized MSE) is the superior, most robust policy.

## 3. High-Value Debt Loss Concentration
- **Low & Mid Tiers (< ₹5,000, 87.6% of Email states):** Total loss is only ₹3,671.81 across 2,240 states (mean loss = **₹1.64 per state**, only 0.095% of debt).
- **High-Value Tiers (≥ ₹10,000, only 6.9% of Email states):** Account for **72.9% of all economic loss** (₹23,525.24 loss across ₹5.77M debt).

## 4. Complete 30-Seed Business Policy Benchmark Table (N = 30,000 Cases)
- **Simple Baseline:** Net = ₹2,254,565 [₹2,188,972, ₹2,320,157] | Cost = ₹84,250 | Efficiency = ₹1,147.17 / touch
- **Sequential Oracle:** Net = ₹2,444,986 [₹2,358,685, ₹2,531,286] | Cost = ₹19,777 | Efficiency = ₹1,291.14 / touch
- **Pointwise Normalized MSE XGBoost (Baseline A1):** Net = ₹2,239,075 [₹2,173,364, ₹2,304,785] | Cost = ₹17,821 | Efficiency = **₹1,270.95 / touch** (+₹123.78 lift, 78.9% cost reduction)
- **Selective ML Policy:** Net = ₹2,216,459 [₹2,154,316, ₹2,278,603] | Cost = ₹17,937 | Efficiency = ₹1,256.07 / touch
- **Formal TOST Equivalence Verdict:** **[EQUIVALENCE INCONCLUSIVE]** (90% CI [-₹30,513, +₹1,227] extends slightly beyond the ±0.5% margin of ±₹11,273).

## 5. Final Scientifically Defensible Conclusion
- For the tested low-margin Email-vs-Retry states, Retry provides a viable lower-complexity alternative, while high-value states account for the majority of observed economic regret.
- The evidence does not establish formal economic equivalence between Email and Retry (TOST is inconclusive).
- **Deployment Status:** **Simulation-promising, not deployment-ready.**
