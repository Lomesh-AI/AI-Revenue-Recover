# Phase 3: Final Causal Closure, Direct Counterfactual & Selective ML Report

## 1. Direct Business Counterfactual (Paired State Q* vs. Trajectory Forcing)
- **Local State-Level Counterfactual (ΔQ = Q*_Email - Q*_Retry):** Mean = +₹12.56, Median = +₹1.35, P95 = +₹2.97.
- **Long-Horizon Trajectory Forcing (30,000 cases):**
  - Force CUSTOMER_EMAIL: Net = ₹1,758,863.10 / 1k cases
  - Force RETRY_PAYMENT: Net = ₹2,239,921.20 / 1k cases
  - Paired Net Loss from Forcing Email: **-₹481,058.10 / 1k cases (p = 0.0000)**.
- **Causal Understanding:** Local ΔQ shows the narrow Bellman advantage under optimal downstream continuation. However, unconditionally forcing Email across entire recovery paths causes severe revenue destruction due to customer non-response.

## 2. High-Value Debt Loss Concentration
- **Low & Mid Tiers (< ₹5,000, 87.6% of Email states):** Total loss is only ₹3,671.81 across 2,240 states (**mean loss = ₹1.64 per state**, only 0.095% of debt).
- **High-Value Tiers (≥ ₹10,000, only 6.9% of Email states):** Account for **72.9% of all economic loss** (₹23,525.24 loss across ₹5.77M debt).

## 3. Value-Aware Selective ML vs. Pointwise Baseline Benchmark (30 Seeds / 30,000 Cases)
- **Simple Baseline:** Net = ₹2,254,565 [₹2,188,972, ₹2,320,157] | Cost = ₹84,250 | Efficiency = ₹1,147.17 / touch
- **Sequential Oracle:** Net = ₹2,444,986 [₹2,358,685, ₹2,531,286] | Cost = ₹19,777 | Efficiency = ₹1,291.14 / touch
- **Pointwise Normalized MSE XGBoost (Baseline A1):** Net = ₹2,239,075 [₹2,173,364, ₹2,304,785] | Cost = ₹17,821 | Efficiency = ₹1,270.95 / touch
- **Value-Aware Selective ML Policy:** Net = ₹2,216,459 [₹2,154,316, ₹2,278,603] | Cost = ₹17,937 | Efficiency = ₹1,256.07 / touch
- **Finding:** Deploying higher-capacity models on high-debt accounts increases boundary variance without improving net revenue (-₹22.6k vs. A1). Pointwise Normalized MSE at Depth 3 (Model A1) remains the most robust, cost-effective recovery policy.

## 4. Final Calibrated Conclusion on Economic Equivalence
- On the evaluated Oracle-Email state population, unconditional replacement of Email with Retry produces substantially higher simulated net recovery. Therefore, forcing Email to improve Oracle-action fidelity is not economically justified.
- For the tested low-margin Email-vs-Retry states, the economic value at stake appears small relative to total portfolio revenue; however, formal economic equivalence has not been established (TOST is inconclusive).
- **Deployment Status:** **Simulation-promising, not deployment-ready.**
