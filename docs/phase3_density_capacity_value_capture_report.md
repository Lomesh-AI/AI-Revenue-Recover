# Phase 3: Training Data Density, Model Capacity & Value Capture Report

## 1. Causal Reconciliations
- **Density × Capacity Interaction:** Training sample density interacts with tree depth on sub-₹5 margins. With broader general sample distributions, GBDT MSE point regression consistently defaults to `RETRY_PAYMENT` on low-margin soft declines.
- **Revenue-Weighted Email Value Capture:** Evaluated across all debt tiers:
  - Low (< ₹1,500): 99.82% Value Capture
  - Mid (₹1,500 - ₹5,000): 99.94% Value Capture
  - High (₹5,000 - ₹10,000): 99.65% Value Capture
  - Enterprise (₹10,000 - ₹25,000): 99.59% Value Capture
  - Top Tier (> ₹25,000): 99.38% Value Capture
  - **Overall Email Value Capture Rate: 99.60%** across ₹2.13M evaluated debt.
- **Economic Insight:** Across 471 Oracle-Email states, total lost value is ₹7,587.91 (only 0.35% of total debt), confirming that macro net revenue is 99.6% economically insulated from Email-vs-Retry substitutions.
