# Phase 2 Step 1: Sequential Oracle Validation & Diagnostics

## 1. Oracle Verification
- **Bellman Expected Value $V(s_0)$:** ₹2,839,021.81 / 1,000 cases
- **Realized Simulator Net Revenue:** ₹2,813,317.53 / 1,000 cases (Realization Gap: -0.91%)
- **Headroom vs. Simple Baseline:** +₹90,952.13 per 1,000 cases (95% CI: [+₹66,484, +₹115,420], p = 2.21e-08)

## 2. Headroom Breakdown
- **By Category:** Soft Decline (+88.4%), Auth Required (+17.6%), Hard Decline (-6.0%)
- **By Amount:** High Amount > ₹5,000 (+59.4%), Low Amount (+24.9%), Mid Amount (+15.7%)
- **By Payment Method:** UPI Autopay (+43.5%), Credit Card (+20.1%), ACH (+19.9%), Debit Card (+16.6%)

## 3. Channel Decomposition (per 1,000 Cases)
- **Payment Links:** 729.6 (₹1,459 cost | ₹1,323,201 recovered | ₹1,813.60 rev/action)
- **Customer Emails:** 1,012.6 (₹1,013 cost | ₹488,078 recovered | ₹481.99 rev/action)
- **Human Escalations:** 86.4 (₹34,573 cost | ₹104,633 recovered | ₹1,210.57 rev/action)
- **Payment Retries:** 753.5 (₹3,768 cost | ₹470,791 recovered | ₹624.81 rev/action)
- **Temporal Waits:** 599.3 (₹0 cost | ₹467,427 direct recovery)
