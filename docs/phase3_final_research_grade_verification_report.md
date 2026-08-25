# Phase 3: Final Research-Grade Causal Verification Report

## 1. Calibrated Causal Findings
- **Tree Depth Effect:** Tree depth is the dominant causal factor identified among the tested XGBoost hyperparameters, where increasing split capacity (Depth 4-6) enables Email recall (0.0% -> 31.0%-76.5%).
- **Bias Intervention Breakdown:** Global scalar bias subtraction improves WAIT and HUMAN agreement (+25.86% overall lift), but produces 0.00% lift on Email recall, confirming the error is local conditional boundary resolution.
- **Heavy-Tail Margin Mechanics:** 95.8% of Email-vs-Retry margins are below ₹2.97 (median ₹1.35), while rare high-debt accounts (₹25k-₹50k) at state (2, 0, 0) produce a heavy tail (P99 = ₹342.00, Max = ₹1,615.54) that pulls the mean to ₹12.56.
- **Formal TOST Equivalence Status:** Inconclusive (90% CI for paired net delta [-₹43,780, +₹992] extends beyond the ±0.5% margin of ±₹11,500).
- **Primary Business Metric:** Net Recovered Revenue remains the primary business metric, and improving Oracle action imitation at higher depths slightly increases policy regret variance without improving macro revenue.
