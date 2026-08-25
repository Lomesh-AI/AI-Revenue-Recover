# AI Revenue Recovery Agent

## Project Overview

This project explores an **AI-driven revenue recovery agent for failed payments**.

The core business problem is:

> Given a failed payment, decide **what recovery action to take, when to take it, through which channel, and when to stop or escalate**, while maximizing recovered revenue and controlling operational cost, customer contact/fatigue, retry limits, and human-agent capacity.

Current actions:

- `RETRY_PAYMENT`
- `PAYMENT_LINK`
- `CUSTOMER_EMAIL`
- `WAIT`
- `HUMAN_ESCALATION`
- `TERMINATE`

The project has progressed from deterministic rules → supervised ML → sequential dynamic programming → learned sequential policies → domain-aware policy analysis.

**Current central finding:** there is meaningful sequential revenue headroom, but the current learned XGBoost policy does not yet convert that headroom into higher net revenue than the deterministic baseline.

---

# 1. Project Objectives

The project aims to build an agent that can:

1. Understand the current payment/customer state.
2. Select the best recovery action.
3. Account for future consequences of today's action.
4. Preserve valuable future recovery options.
5. Balance revenue against operational cost.
6. Control customer contact and fatigue.
7. Respect retry/touchpoint/human-capacity constraints.
8. Eventually operate as a sequential AI/RL agent rather than a one-step classifier.

The long-term formulation is:

$$
s_t \xrightarrow{\pi(a|s_t)} a_t
\xrightarrow{\text{Environment}}
(r_t,s_{t+1})
$$

with the objective of maximizing long-horizon net recovery.

---

# 2. Current Recovery Environment

## State

The simulator models:

- Debt amount
- Customer lifetime value
- Failure category
- Payment method
- Days since payment/failure
- Retry count
- Customer touchpoint count
- Wait count
- Time within the recovery horizon
- Other simulator state variables

## Failure Categories

- `SOFT_DECLINE`
- `HARD_DECLINE`
- `AUTH_REQUIRED`

## Payment Methods

- `UPI_AUTOPAY`
- `CREDIT_CARD`
- `DEBIT_CARD`
- `ACH`

## Actions

| Action | Description |
|---|---|
| `RETRY_PAYMENT` | Silent gateway payment retry |
| `PAYMENT_LINK` | Customer-facing payment link |
| `CUSTOMER_EMAIL` | Customer-facing email |
| `WAIT` | Temporal cooldown / scheduler hold |
| `HUMAN_ESCALATION` | Collections/human intervention |
| `TERMINATE` | Stop automated recovery |

---

# 3. Phase 1 — Baseline, ML Benchmark and Diagnostic Foundation

## Objective

Phase 1 established whether conventional ML could improve payment recovery over deterministic policies.

Models:

- Logistic Regression
- XGBoost

MLflow was introduced for experiment tracking.

Evaluation included:

- Holdout evaluation
- ROC-AUC
- Log Loss
- Brier Score
- Calibration
- Multi-seed Monte Carlo
- Common Random Numbers (CRN)
- Policy regret
- Oracle agreement
- Operational cost
- Subgroup analysis
- Threshold sensitivity

## ML Probability Results

| Metric | Validation | Holdout |
|---|---:|---:|
| ROC-AUC | 0.7259 | **0.7481** |
| Log Loss | 0.4712 | **0.4820** |
| Brier Score | 0.1544 | **0.1546** |

## Four-Way Benchmark

30 seeds × 1,000 cases = 30,000 cases.

| Metric | Simple Baseline | Strong Heuristic | ML Agent | Myopic Oracle |
|---|---:|---:|---:|---:|
| Case Recovery % | 72.33% | 72.27% | 71.82% | 72.49% |
| Revenue Recovery % | **71.71%** | 70.99% | 69.14% | 69.61% |
| Gross Recovered | **₹2,785,377** | ₹2,756,727 | ₹2,684,615 | ₹2,702,192 |
| Operational Cost | ₹63,011 | ₹68,421 | **₹56,341** | ₹48,150 |
| Net Recovered | **₹2,722,365** | ₹2,688,306 | ₹2,628,274 | ₹2,654,042 |
| Mean Policy Regret | ₹145 | ₹73 | **₹19** | ₹0 |
| Oracle Agreement | 42.79% | 43.47% | **62.89%** | 100% |

### Phase 1 conclusion

The ML model reduced operational cost and improved single-step regret/Oracle-agreement metrics, but **did not improve net recovered revenue**.

The simple deterministic policy remained financially stronger.

This exposed the limitation of a one-step objective for a sequential recovery problem.

## Phase 1 Statistical Comparison

### Against Simple Baseline

$$
\Delta Net = -₹94,091 / 1,000\ cases
$$

**95% CI:**

$$
[-₹123,332,\ -₹64,850]
$$

$$
p = 3.28 \times 10^{-7}
$$

The ML policy was statistically significantly worse than the Simple Baseline in Phase 1 net recovery.

## Additional Finding

The threshold analysis showed that raising the preemptive human-escalation threshold improved economics. At ₹10,000:

- Net recovery: **₹2,654,943**
- Escalations: **103.1 / 1,000**
- Cost: **₹49,336**

This established the importance of business-aware action costs.

---

# 4. Phase 2 — Sequential Dynamic Programming Oracle

## Motivation

Phase 1 raised the question:

> How much value exists if the entire recovery trajectory is optimized rather than only the immediate next action?

The recovery process was formulated as a finite-horizon sequential decision problem.

$$
V^*(s)=\max_a Q^*(s,a)
$$

$$
Q^*(s,a)
=
r(s,a)+
\sum_{s'}P(s'|s,a)V^*(s')
$$

subject to recovery constraints.

## Sequential Oracle Validation

10/10 structural/invariant tests passed, including:

- Terminal Bellman value
- Policy constraints
- Hard-decline retry restriction
- `WAIT` future option value
- Human escalation terminal behavior
- Failed retry preserving future actions
- Pre-action probability evaluation
- Analytical expectation not accessing stochastic draws
- Memoization
- Sequential value ≥ immediate best value

## Six-Way Benchmark

30 seeds × 1,000 cases = 30,000 cases.

| Policy | Gross Recovered | Cost | Net Recovered |
|---|---:|---:|---:|
| Simple Baseline | ₹2,785,377 | ₹63,011 | ₹2,722,365 |
| Strong Heuristic | ₹2,756,727 | ₹68,421 | ₹2,688,306 |
| LogReg | ₹2,684,615 | ₹56,341 | ₹2,628,274 |
| XGBoost | ₹2,732,913 | ₹54,566 | ₹2,678,347 |
| Myopic Oracle | ₹2,702,192 | ₹48,150 | ₹2,654,042 |
| **Sequential Oracle** | **₹2,854,130** | **₹40,813** | **₹2,813,318** |

Sequential Oracle headroom over Simple:

$$
₹2,813,318 - ₹2,722,365
=
\boxed{₹90,952 / 1,000}
$$

**95% CI:**

$$
[₹66,484,\ ₹115,420]
$$

$$
p = 2.21 \times 10^{-8}
$$

### Phase 2 conclusion

The Sequential Oracle demonstrated statistically significant additional net revenue headroom.

The key insight was that recovery actions have **future option value**. For example, waiting can preserve future retry opportunities instead of consuming them immediately.

---

# 5. Phase 2 — Learned XGBoost Sequential Policy

The Sequential Oracle was used as a teacher for a learned Q-policy.

The XGBoost model approximated:

$$
Q^*(s,a)
$$

and was evaluated for:

- Oracle agreement
- Q-value ranking
- Policy regret
- Channel allocation
- Boundary behavior
- Leakage
- Objective formulation
- Tree depth
- Business performance

The learned model reproduced some Oracle decisions but did not fully reproduce the optimal trajectory.

This became the main Phase 3 diagnostic problem.

---

# 6. Phase 3 — Domain-Aware Recovery Policy and Deep Audit

Phase 3 introduced and audited:

- Recovery economics
- Customer fatigue
- Capacity constraints
- Channel costs
- Recovery efficiency
- Action-specific costs
- Hard retry/touchpoint limits
- MLflow tracking
- Reconciliation invariants

Verified items included:

- Operational cost reconciliation
- Capacity gating with zero violations
- Email reconciliation
- Payment-link reconciliation
- Primary objective = net revenue
- Secondary objective = efficiency
- Frozen simulator probabilities and seeds

---

# 7. Phase 3 — Oracle Channel Allocation Reconciliation

Oracle trajectory totals:

| Channel | / 1,000 cases |
|---|---:|
| Customer Emails | **1,032.7** |
| Payment Links | **837.8** |

The amount-tier totals reconcile exactly to these global totals.

XGBoost trajectory totals:

| Channel | / 1,000 cases |
|---|---:|
| Customer Emails | **91.2** |
| Payment Links | **1,695.0** |

The large Oracle → XGBoost channel mismatch became a major Phase 3 diagnostic target.

---

# 8. Phase 3 — Boundary Distribution Audit

Boundary states were defined as:

$$
|Q^*_{EMAIL} - Q^*_{RETRY}| < ₹5
$$

Feature-level PSI values were very small:

- Debt Amount: 0.0027
- CLV: 0.0533
- Days Since Payment: 0.0163
- Retry Count: 0.0002
- Touchpoint Count: ~0

Conclusion:

> Boundary-state feature distribution shift was not a convincing explanation for the Oracle → XGBoost fidelity problem.

---

# 9. Phase 3 — Objective Ablation

| Model | E/R Rank Accuracy | Spearman ρ | Oracle Agreement | Mean Regret |
|---|---:|---:|---:|---:|
| Raw Q + MSE | 40.9% | — | 36.5% | ₹25.07 |
| Normalized Q + MSE | 59.1% | 0.2647 | 36.2% | ₹25.16 |
| Log Q + MSE | 59.6% | 0.4280 | 31.3% | ₹37.50 |
| Normalized Q + Huber | 39.4% | -0.0096 | 36.3% | ₹27.56 |
| Pairwise Ranking | 59.1% | 0.1208 | 36.5% | ₹25.07 |
| Hybrid | 58.8% | 0.2173 | **38.4%** | **₹18.12** |

The hybrid objective improved offline regret, but this did not produce superior end-to-end business performance.

---

# 10. Phase 3 — Economic Error Concentration

A major finding:

$$
6.9\%
$$

of Oracle Email states were associated with debt ≥ ₹10,000, but these states accounted for approximately:

$$
72.9\%
$$

of observed economic loss.

This showed:

> **Decision accuracy and economic accuracy are not the same objective.**

A small high-value population dominates the financial consequences of policy errors.

---

# 11. Phase 3 — Selective ML Experiment

A simple value-aware strategy routed high-value states to a deeper XGBoost model.

It failed to improve net recovery:

| Policy | Net Recovery / 1,000 |
|---|---:|
| Simple Baseline | **₹2,254,565** |
| XGBoost A1 | ₹2,239,075 |
| Selective ML | ₹2,216,459 |
| Sequential Oracle | **₹2,444,986** |

Conclusion:

> Amount-only selective routing is insufficient.

This experiment was rejected as a policy design.

---

# 12. Phase 3 — Bellman / Monte Carlo Validation

A major implementation bug was discovered.

### Bug

The Monte Carlo harness incremented `touchpoint_count` and `retry_count` before evaluating true probabilities.

Therefore MC rollouts used degraded post-action probabilities instead of the correct pre-action state probabilities.

### Fix

Correct ordering:

1. Capture pre-action state.
2. Evaluate true probability on pre-action state.
3. Sample reward/transition.
4. Mutate counters after action evaluation.

After fixing:

$$
Q^*_{Bellman}=₹962.49
$$

$$
Q_{MC,10k}=₹976.03
$$

Difference:

$$
₹13.54
$$

Relative error:

$$
1.41\%
$$

Final representative-state mean relative error was approximately:

$$
oxed{1.74\%}
$$

against a predefined numerical tolerance of:

$$
<5\%
$$

The correct interpretation is:

> Bellman and simulator agree within the predefined numerical tolerance.

This is empirical validation, not a mathematical proof of exact equality.

---

# 13. Final Phase 3 Business Benchmark

| Policy | Gross Recovered | Operational Cost | Net Recovered |
|---|---:|---:|---:|
| Simple Baseline | ₹2,338,814 | ₹84,250 | **₹2,254,565** |
| Sequential Oracle | ₹2,464,763 | ₹19,777 | **₹2,444,986** |
| XGBoost A1 | ₹2,257,695 | ₹17,788 | **₹2,239,908** |

Current ranking:

$$
oxed{
Sequential\ Oracle
>
Simple\ Baseline
>
XGBoost
}
$$

for net recovered revenue.

---

# 14. Phase 3 Statistical Equivalence

TOST comparison between XGBoost A1 and Simple Baseline:

$$
\Delta Net=-₹14,656.93
$$

90% CI:

$$
[-₹30,458.98,+₹1,145.11]
$$

Equivalence margin:

$$
\pm₹11,272.82
$$

Verdict:

$$
oxed{Equivalence\ Inconclusive}
$$

Therefore the project does not claim that XGBoost is economically equivalent to the Simple Baseline.

---

# 15. Combined Results Across All Phases

## Phase 1

**Question:** Does one-step ML beat deterministic recovery?

**Answer:** No.

$$
ML < Simple
$$

The ML policy reduced cost but lost net revenue.

---

## Phase 2

**Question:** Is there genuine sequential headroom?

**Answer:** Yes.

$$
Sequential\ Oracle > Simple
$$

with:

$$
+₹90,952/1,000
$$

net headroom and:

$$
p=2.21	imes10^{-8}
$$

---

## Phase 3

**Question:** Can the learned XGBoost policy capture the sequential Oracle's business value?

**Answer:** Not yet.

$$
XGBoost < Simple < Sequential\ Oracle
$$

The Oracle → XGBoost gap was extensively audited.

---

# 16. Overall Scientific Finding

The project has established:

### Finding 1 — Naive ML is insufficient

A one-step prediction objective does not capture the sequential nature of payment recovery.

### Finding 2 — Sequential optimization has real value

The Sequential Oracle produces statistically significant additional net recovery.

### Finding 3 — Future option value matters

`WAIT`, retry preservation, and downstream action availability materially affect the optimal trajectory.

### Finding 4 — Oracle → ML fidelity is the current bottleneck

The current XGBoost policy does not capture enough of the Oracle's trajectory-level value.

### Finding 5 — Economic errors are concentrated

A small high-value state population accounts for a disproportionate share of policy loss.

### Finding 6 — Amount-only selective ML is insufficient

Simply assigning deeper models to high-value states does not solve the problem.

### Finding 7 — The sequential environment and Oracle have undergone extensive validation

State ordering, transition handling, accounting, channel reconciliation, capacity constraints, and Bellman-vs-MC numerical behavior have been audited.

---

# 17. Current Position

The project is **not claiming that the current ML agent beats the baseline**.

The defensible conclusion is:

$$
oxed{
There\ is\ real\ sequential\ revenue\ headroom,
but\ the\ current\ learned\ policy\ does\ not\ capture\ enough\ of\ it.
}
$$

The Sequential Oracle is currently an **upper-bound / teacher benchmark**.

The XGBoost policy is a **learned sequential-policy baseline**, not the final production agent.

---

# 18. Why the Next Stage Should Be RL

The environment naturally produces:

$$
(s_t,a_t,r_t,s_{t+1})
$$

with:

- Discrete actions
- Delayed consequences
- Finite horizon
- Action costs
- Retry constraints
- Touchpoint constraints
- Human capacity
- Future option value

Therefore the next stage should move beyond one-shot Oracle imitation toward **actual sequential policy learning**.

The next question is:

> **Can a constrained sequential AI/RL agent learn a profitable recovery policy that improves end-to-end net revenue over strong deterministic rules?**

---

# 19. Current Architecture

```text
Payment Failure Event
        |
        v
   State Builder
        |
        v
   Recovery Policy
        |
   +----+----+----+----+
   |    |    |    |    |
 Retry Link Email Wait Human
   |    |    |    |    |
   +----+----+----+----+
        |
        v
 Environment / Simulator
        |
   +----+----+
   |         |
 Reward   Next State
   |         |
   +----+----+
        |
        v
 Policy Learning
```

Future architecture can add:

- Policy guardrails
- Payment gateway integration
- Email/SMS/WhatsApp tools
- Scheduler
- Human collections
- Audit logging
- MLflow
- Agentic orchestration / LLM layer

The numerical recovery policy should remain governed by the constrained decision engine.

---

# 20. Limitations

1. The environment is simulator-based.
2. XGBoost has not beaten the deterministic baseline in net recovery.
3. TOST equivalence is inconclusive.
4. The Sequential Oracle assumes the simulator transition model is correct.
5. Real customer behavior has not yet been validated.
6. Real payment-gateway and communication integrations are not yet deployed.
7. The current learned policy is not deployment-ready.
8. The RL stage has not yet been completed.

---

# 21. Phase Status

| Phase | Purpose | Status |
|---|---|---|
| Phase 1 | Baseline + ML benchmark | ✅ Complete |
| Phase 2 | Sequential Oracle + headroom analysis | ✅ Complete |
| Phase 2 Step 2 | Learned XGBoost sequential policy | ✅ Complete |
| Phase 3 | Domain-aware policy + deep audit | ✅ Frozen |
| Phase 4 | Actual sequential/RL agent | **Next** |

---

# 22. One-Line Project Summary

> **A constrained sequential AI revenue-recovery system for failed payments that optimizes recovery trajectories across retries, payment links, email, waiting, and human escalation, with the current research focus on learning a policy that converts demonstrated sequential Oracle headroom into real net-revenue improvement.**
