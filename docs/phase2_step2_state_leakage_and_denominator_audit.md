# Phase 2 Step 2: Final Methodological Audit on State Leakage & Denominator Stability

## 1. State-Level & State-Action Leakage Audit
- **Unique Train States:** 10,500 (Seed 42)
- **Unique Validation States:** 3,500 (Seed 999)
- **Unique Evaluation States:** 960,000 (Seeds 101–130)
- **Train ∩ Evaluation State Overlap:** 0 (0.00% - ZERO LEAKAGE)
- **Validation ∩ Evaluation State Overlap:** 0 (0.00% - ZERO LEAKAGE)
- **Train ∩ Validation State Overlap:** 0 (0.00% - ZERO LEAKAGE)
- **Train ∩ Evaluation State-Action Overlap:** 0 (0.00% - ZERO LEAKAGE)
- **Verdict:** All 4 leakage tests PASS (Case-ID, State, State-Action, Target).

## 2. Headroom-Capture Denominator & Uncertainty Resolution
- **Pooled Aggregate Headroom Capture:** 83.68% (Primary descriptive ratio)
- **Positive Denominator Seeds:** 29 / 30 (96.7%)
- **Single Negative Denominator Seed (Seed 112):** Autopsy confirmed finite-sample Monte Carlo stochastic draw windfall under Simple Baseline, not an Oracle implementation defect.
- **Primary Hypothesis Test (Paired Net-Revenue Improvement Δ):**
  - Mean Δ: +₹76,108.63 / 1,000 cases
  - Median Δ: +₹65,879.00 / 1,000 cases
  - Standard Error: ₹12,982.07
  - 95% Bootstrap CI: [+₹51,851.37, +₹100,539.26]
  - Paired t-test: t = 5.863, p = 2.32e-06 (Statistically Significant)

## 3. Official Conclusion
The learned sequential policy captures 83.68% of the pooled sequential headroom estimated by the Sequential Oracle. Because per-seed Oracle-minus-Simple headroom varies substantially and is negative in one cohort, headroom capture is treated as a descriptive ratio rather than as a conventional hypothesis-testing statistic. Statistical significance is instead established using the paired net-revenue improvement between the Learned Sequential Policy and the Simple Baseline.
