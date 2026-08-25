# Phase 3: Final Strict Review & Causal Diagnostic Report

## 1. Separate Margin Distributions (M_EB, M_ER, M_EL)
- **M_EB (Email vs Best Alternative, N = 2,558):** Mean = ₹9.27 | Median = **₹1.35** | P95 = ₹2.97 | **95.1% < ₹5.00** | 95.3% < ₹10.00
- **M_ER (Email vs Retry, N = 2,538):** Mean = ₹12.56 | Median = **₹1.35** | P95 = ₹2.97 | **95.8% < ₹5.00** | 95.8% < ₹10.00
- **M_EL (Email vs Link, N = 2,558):** Mean = ₹61.28 | Median = **₹27.55** | P95 = ₹198.96 | **0.0% < ₹5.00** | 13.8% < ₹10.00

## 2. Direct Reversal & Relative Error Distribution (E_ER)
- Total Oracle-Email states with Retry valid: 2,538
- D_true = Q*(Email) - Q*(Retry): Mean = +₹12.56 | Median = +₹1.35 | P95 = +₹2.97
- D_pred = Q_hat(Email) - Q_hat(Retry): Mean = -₹25.09 | Median = -₹6.17
- **False Reversal Rate (D_true > 0 & D_pred < 0):** **1,908 / 2,538 (75.2%)**
- **Decomposition:**
  - Systematic Bias-Induced Flips: **1,497 states (78.5% of reversals)**
  - Model Residual / Variance Flips: **411 states (21.5% of reversals)**
- **Full Error Distribution E_ER = D_pred - D_true:**
  - Mean: -₹37.66 | Median: -₹7.52 | Std: ₹138.63 | P10: -₹77.93 | P25: -₹13.69 | P75: -₹2.56 | P90: +₹0.75 | P95: +₹2.19
  - % Error < -₹1: 76.0% | % Error < -₹5: 64.8% | % Error < -₹10: 34.4% | % Error < -₹25: 16.9%

## 3. One-Variable Controlled Capacity Ablations (A0 to A5)
- **A0 (Depth=3, Trees=40, LR=0.10):** Email Recall = 0.0%, Email->Retry = 99.2%, E/R Rank Acc = 67.6%, Agree = 65.2%, Regret = ₹8.61
- **A1 (Depth=4, Trees=40, LR=0.10):** Email Recall = 0.0%, Email->Retry = 95.4%, E/R Rank Acc = 66.0%, Agree = 49.1%, Regret = ₹23.33
- **A2 (Depth=5, Trees=40, LR=0.10):** Email Recall = 0.0%, Email->Retry = 84.9%, E/R Rank Acc = 65.8%, Agree = 56.5%, Regret = ₹21.63
- **A3 (Depth=3, Trees=80, LR=0.10):** Email Recall = 10.6%, Email->Retry = 88.6%, E/R Rank Acc = 60.7%, Agree = 64.2%, Regret = ₹11.29
- **A4 (Depth=3, Trees=40, LR=0.05):** Email Recall = 0.0%, Email->Retry = 99.2%, E/R Rank Acc = 54.4%, Agree = 37.6%, Regret = ₹25.37
- **A5 (Depth=5, Trees=80, LR=0.05):** Email Recall = 30.8%, Email->Retry = 63.0%, E/R Rank Acc = 69.0%, Agree = 64.8%, Regret = ₹13.81
- **Model C (Action-Specific Pointwise):** Email Recall = 42.2%, Email->Retry = 30.5%, E/R Rank Acc = 71.7%, Agree = 61.3%, Regret = ₹15.88
- **Model D (Pairwise Tournament):** Regret = ₹2.48 / decision (88.2% zero-regret decisions)

## 4. Business KPI Comparison (Net Revenue across Models)
- **Model A0:** Net = ₹2,301,012 (95% CI: [₹2,017,321, ₹2,584,702]) | Cost = ₹18,315 | Efficiency = ₹1,311.77 / touch
- **Model A5:** Net = ₹2,279,618 (95% CI: [₹1,912,362, ₹2,646,874]) | Cost = ₹17,309 | Efficiency = ₹1,255.68 / touch
- **Model C:** Net = ₹2,226,606 (95% CI: [₹1,997,264, ₹2,455,948]) | Cost = ₹16,414 | Efficiency = ₹1,076.72 / touch
- **Model D:** Net = ₹2,301,012 | Cost = ₹18,315 | Efficiency = ₹1,311.77 / touch

## 5. Scientifically Defensible Conclusion
The evidence confirms that narrow Email-vs-Retry decision margins (median margin ₹1.35, with 95.8% < ₹5.00) interacting with a -₹37.66 relative regression bias account for 78.5% of Email->Retry decision reversals. Controlled capacity scaling (increasing trees and depth in Model A5 and isolating actions in Model C) recovers up to 42.2% Email recall. However, because these sub-₹5 margins represent near-tied economic alternatives, selecting Retry over Email does not compromise net revenue recovery (Net = ₹2.30M vs. ₹2.28M), confirming that the current policy is simulation-promising though channel-conservative.
