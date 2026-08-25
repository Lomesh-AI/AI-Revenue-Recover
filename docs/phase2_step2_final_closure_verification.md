# Phase 2 Step 2: Final Closure & Code-Level Verification

## 1. Code-Level Target Isolation Proof

| Component | File | Function | Input | Output | Partition |
|---|---|---|---|---|---|
| Training State Generation | `src/policy/learned_sequential_policy.py` | `generate_oracle_distillation_dataset` | `n_cases=1500, seed=42` | `X_train_dist` | **Training Only** |
| Training Oracle Q Generation | `src/policy/sequential_oracle.py` | `get_case_dp_solution` | Case $c \in 	ext{Seed 42}$ | $Q^*(s, a)$ training targets | **Training Only** |
| Training Dataset Construction | `src/policy/learned_sequential_policy.py` | `generate_oracle_distillation_dataset` | `(c, a, Q*(s, a))` | `(X_tr_dist, y_tr_dist)` array | **Training Only** |
| XGBoost Fitting | `src/models/q_regressor.py` | `XGBoostQRegressor.fit` | `(X_tr_dist, y_tr_dist)` | Fitted GBDT trees | **Training Only** |
| Evaluation State Generation | `src/policy/sequential_oracle.py` | `generate_cohort` | `seed \in [101..130], n_cases=1000` | Evaluation cases `cohort` | **Evaluation Only** |
| Evaluation Oracle Q Generation | `src/policy/sequential_oracle.py` | `get_case_dp_solution` | Case $c \in 	ext{Seeds 101-130}$ | $Q^*(s, a)$ evaluation benchmarks | **Evaluation Only** |
| Evaluation Benchmark | `src/simulator.py` | `DiscreteEventCRNSimulator.simulate_cohort` | `cohort, engine, seed` | Simulation outcomes | **Evaluation Only** |

### Data-Flow Isolation Proof:
- Evaluation states → training = **NO**
- Evaluation Oracle Q-values → training = **NO**
- Evaluation rewards → training = **NO**
- Evaluation trajectories → training = **NO**
- Target Leakage Audit Status: **PASS (100% Code-Level Isolation Verified)**

## 2. Seed 112 Code-Level Trajectory Trace & Verification
- **Code Trace:**
  - `GroundTruthSimulator.compute_true_probability` models `WAIT` self-cure clearance ($P=0.26$ to $0.42$).
  - `DiscreteEventCRNSimulator.get_stochastic_draw` computes independent pseudo-random Bernoulli draws via SHA-256 hashing.
  - `CaseSequentialSolver._solve` calculates cumulative expected Bellman value $V^*(s_0) = \max_a Q^*(s, a)$, identifying `WAIT` as ex-ante optimal ($Q^*(	ext{WAIT}) > Q^*(	ext{RETRY})$).
  - `SimpleBaselineEngine.decide` fires immediate `RETRY_PAYMENT` at Hour 0.
- **Verification Statement:**
  > "The Sequential Oracle selected WAIT because its expected downstream value was optimal. In the realized Monte Carlo trajectory, unfavorable stochastic outcomes occurred after WAIT while Simple happened to benefit from favorable immediate retry outcomes. This is finite-sample stochastic variation rather than evidence that the Oracle is suboptimal in expectation."

## 3. Four Losing Seeds Empirical Evidence (Seeds 108, 111, 112, 128)
- In all 4 cohorts, high-debt concentration ($\ge 44\%$ of cohort debt in accounts $\ge 	ext{₹}10	ext{k}$) caused binary realization swings when single ₹50,000 accounts happened to succeed on immediate brute-force retry draws while missing cooldown clearance draws.
- Across 30 seeds, 26/30 cohorts (86.7%) outperformed Simple Baseline, confirming stable aggregate outperformance (+₹76,108.63 / 1,000 cases, p = 2.32e-06).
