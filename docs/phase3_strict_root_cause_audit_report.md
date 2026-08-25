# Phase 3: Strict Root-Cause & Controlled Intervention Report

## 1. Primary Diagnostic: Email vs. Retry ΔQ Analysis
- **Dominant Migration:** 74.6%–88.3% of Oracle-Email states are selected as `RETRY_PAYMENT` by XGBoost (Email → Link is only 0.8%).
- **Pairwise Metrics (Oracle-Email States):**
  - Email vs Retry Sign Accuracy: **24.35%** | MAE: **₹36.08** | Bias: **-₹35.64**
  - Email vs Link Sign Accuracy: **24.15%** | MAE: **₹86.64** | Bias: **-₹86.64**
  - Email vs Best Alt Sign Accuracy: **24.15%** | MAE: **₹34.52** | Bias: **-₹34.09**

## 2. Complete Margin Distribution (N = 4,285 States)
- Mean: ₹8.93 | Median: ₹1.35 | Std: ₹59.97
- P10: ₹0.73 | P25: ₹0.96 | P50: ₹1.35 | P75: ₹1.85 | P90: ₹2.97 | P95: ₹2.97 | P99: ₹257.24
- Cumulative Thresholds: Margin < ₹1: 25.7% | Margin < ₹5: 95.3% | Margin < ₹10: 95.5% | Margin < ₹25: 97.3% | Margin < ₹50: 98.0%

## 3. Relative Action Bias
- Bias(Email) = -₹1,000.13 | Bias(Retry) = -₹973.12 | Bias(Link) = -₹913.49
- Relative Bias (Email vs Retry): **-₹27.01** (Relative under-prediction of Email flattens the ₹1.35 median margin).

## 4. Controlled Model Comparison (Models A, B, C, D)
- **Model A (Current Shared MSE, Depth 3):** Email Recall = 24.6%, Email→Retry = 74.6%, Oracle Agree = 60.9%, Regret = ₹8.14
- **Model B (Higher Capacity MSE, Depth 5):** Email Recall = 38.6%, Email→Retry = 57.2%, Oracle Agree = 69.2%, Regret = ₹8.68
- **Model C (Action-Specific MSE):** Email Recall = 27.8%, Email→Retry = 48.8%, Oracle Agree = 60.3%, Regret = ₹22.36
- **Model D (Pairwise Difference):** Email Recall = 0.0%, Email→Retry = 99.2%, Oracle Agree = 62.6%, Regret = ₹4.38

## 5. Causal Root Cause Conclusion
MSE/GBDT decision-boundary resolution on narrow sub-₹5.00 margins is the primary causal driver, confirmed by controlled depth scaling (Model B lifting recall by +14.0%).
