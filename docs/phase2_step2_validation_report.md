# Phase 2 Step 2: Final Comprehensive Validation Report

## 1. Held-Out Q-Prediction Quality & Calibration
- **MAE:** ₹1,442.82
- **RMSE:** ₹4,161.48
- **R² Score:** 0.6531
- **Top-1 Action Accuracy:** 64.68%
- **Pairwise Ranking Accuracy:** 78.82%

## 2. Train / Test Leakage Audit
- **Training Samples:** 32,728 (Seed 42, Hash: 4a847f621eaff340)
- **Validation Samples:** 10,893 (Seed 999, Hash: 949ec9091051d003)
- **Evaluation Cases:** 30,000 (Seeds 101-130, Hash: 45e1410c44d686b7)
- **Case Overlap:** Exactly 0 (Zero leakage verified).

## 3. Headroom Capture & Bootstrap 95% CI
- **Point Estimate:** 83.68%
- **Bootstrap Mean:** 84.64%
- **Bootstrap Median:** 84.15%
- **95% Bootstrap CI:** [61.05%, 110.45%]

## 4. Oracle Disagreement Q-Gap Distribution
- **Disagreements < ₹10:** 87.2%
- **Disagreements < ₹25:** 91.9%
- **Disagreements < ₹50:** 95.1%
- **Median Loss on Disagreement:** ₹1.00

## 5. Financial Reconciliation & Constraint Audits
- **Gross - Cost = Net:** Exact match (₹0.00 diff) across all 7 policies.
- **Constraint Violations:** 0 out of 90,000 evaluated decisions.
- **30-Seed Stability:** Learned model outperforms Simple Baseline in 26/30 seeds (86.7%).
