import time
from typing import Dict, Tuple, List, Any, Optional
import numpy as np
import random
import hashlib
import scipy.stats as stats
import json

from phase2_sequential_oracle import (
    CustomerProfile, RevenueRiskType, RecoveryCase, FailureCategory, CaseStatus, InterventionType,
    INTERVENTION_DIRECT_COSTS, FeatureBuilder, GroundTruthSimulator, PolicyEngine,
    SimpleBaselineEngine, StrongHeuristicEngine, MyopicOracleDecisionEngine,
    SequentialOracleEngine, InterventionDecisionEngine, get_case_dp_solution,
    generate_cohort, DiscreteEventCRNSimulator, LogisticRegressionInterventionModel,
    XGBoostInterventionModel, SyntheticRecoveryDataset, MLflowTracker
)
from test_q_regressor import XGBoostQRegressor
from phase2_step2_learned_policy import (
    generate_oracle_distillation_dataset, LearnedSequentialDecisionEngine
)

# ==============================================================================
# 1. STRICT DOMAIN CONFIGURATION & CAPACITY POLICY
# ==============================================================================

class DomainConfig:
    VERSION = "v3.1_domain_aware_strict"
    MAX_DIGITAL_CONTACTS_PER_EPISODE = 3
    MAX_CONTACTS_PER_24H = 2
    COOLDOWN_BETWEEN_CONTACTS_HOURS = 12.0

    CHANNEL_DIRECT_COSTS = {
        InterventionType.RETRY_PAYMENT: 5.0,
        InterventionType.PAYMENT_LINK: 2.0,
        InterventionType.CUSTOMER_EMAIL: 1.0,
        InterventionType.HUMAN_ESCALATION: 400.0,
        InterventionType.WAIT: 0.0
    }

    CHANNEL_BURDEN = {
        InterventionType.RETRY_PAYMENT: 0.0,
        InterventionType.PAYMENT_LINK: 3.0,
        InterventionType.CUSTOMER_EMAIL: 1.0,
        InterventionType.HUMAN_ESCALATION: 30.0,
        InterventionType.WAIT: 0.0
    }

    CONSECUTIVE_CONTACT_PENALTY = 12.0
    HUMAN_CAPACITY_LIMIT_PER_COHORT = 100


# ==============================================================================
# 2. STRICT POLICY ENGINE FOR PHASE 3
# ==============================================================================

def get_valid_interventions_strict(case: Any, min_amount_human: float = 5000.0, allow_human: bool = True) -> List[InterventionType]:
    status = getattr(case, "status", None)
    if status in [CaseStatus.RECOVERED, CaseStatus.TERMINATED_UNRECOVERABLE, CaseStatus.ESCALATED_HUMAN]:
        return []
    if getattr(case, "is_disputed", False):
        return [InterventionType.HUMAN_ESCALATION] if allow_human else []

    fc = getattr(case, "failure_category", FailureCategory.SOFT_DECLINE) or FailureCategory.SOFT_DECLINE
    retries = getattr(case, "retry_count", 0)
    touches = getattr(case, "touchpoint_count", 0)
    waits = getattr(case, "wait_count", 0)
    opted = getattr(case, "opted_out", False)
    amt = getattr(case, "amount", 0.0)

    valid = []
    if fc != FailureCategory.HARD_DECLINE and retries < 3:
        valid.append(InterventionType.RETRY_PAYMENT)
    if not opted and touches < 3:
        valid.append(InterventionType.PAYMENT_LINK)
        valid.append(InterventionType.CUSTOMER_EMAIL)
    if allow_human and ((amt >= min_amount_human and (touches >= 1 or retries >= 1)) or getattr(case, "is_disputed", False)):
        valid.append(InterventionType.HUMAN_ESCALATION)
    if fc == FailureCategory.SOFT_DECLINE and retries == 0 and waits < 1:
        valid.append(InterventionType.WAIT)

    return valid


# ==============================================================================
# 3. DOMAIN-AWARE SEQUENTIAL SOLVER WITH CAPACITY
# ==============================================================================

GLOBAL_DOMAIN_ORACLE_MEMO = {}

def get_domain_aware_dp_solution(
    case: Any,
    fatigue_penalty: float = 12.0,
    min_amount_human: float = 5000.0,
    allow_human: bool = True
) -> Tuple[Dict[Tuple[int, int, int], Optional[InterventionType]], Dict[Tuple[int, int, int], float], Dict[Tuple[int, int, int], Dict[InterventionType, float]]]:
    p = case.profile
    fc = getattr(case, "failure_category", FailureCategory.SOFT_DECLINE) or FailureCategory.SOFT_DECLINE

    sig = (
        round(case.amount, 2),
        fc.value if hasattr(fc, "value") else str(fc),
        p.payment_method,
        round(p.previous_retry_success_rate, 2),
        round(p.previous_email_success_rate, 2),
        p.days_since_last_successful_payment < 4,
        p.days_since_last_successful_payment < 3,
        p.customer_tenure_days > 90,
        p.customer_lifetime_value >= 40000.0,
        fatigue_penalty,
        min_amount_human,
        allow_human,
        getattr(case, "is_unrecoverable_profile", False),
        getattr(case, "is_disputed", False),
        getattr(case, "opted_out", False)
    )
    if sig in GLOBAL_DOMAIN_ORACLE_MEMO:
        return GLOBAL_DOMAIN_ORACLE_MEMO[sig]

    amt = case.amount
    is_disp = getattr(case, "is_disputed", False)
    opted = getattr(case, "opted_out", False)
    is_unrec = getattr(case, "is_unrecoverable_profile", False)

    p_dict = {}
    if is_unrec:
        for a in InterventionType:
            if a == InterventionType.RETRY_PAYMENT:
                for r in range(4): p_dict[(a, r)] = 0.02
            elif a in [InterventionType.PAYMENT_LINK, InterventionType.CUSTOMER_EMAIL]:
                for t in range(4): p_dict[(a, t)] = 0.02
            elif a == InterventionType.WAIT:
                for w in range(2): p_dict[(a, w)] = 0.02
            else: p_dict[a] = 0.02
    else:
        if fc == FailureCategory.HARD_DECLINE:
            for r in range(4): p_dict[(InterventionType.RETRY_PAYMENT, r)] = 0.00
        elif fc == FailureCategory.AUTH_REQUIRED:
            for r in range(4): p_dict[(InterventionType.RETRY_PAYMENT, r)] = 0.03
        elif fc == FailureCategory.DISPUTE_OR_HOLD:
            for r in range(4): p_dict[(InterventionType.RETRY_PAYMENT, r)] = 0.01
        else:
            base = 0.76 if p.previous_retry_success_rate >= 0.60 else 0.45 if p.payment_method == "UPI_AUTOPAY" else 0.68 + 0.22 * (p.previous_retry_success_rate - 0.5)
            for r in range(4): p_dict[(InterventionType.RETRY_PAYMENT, r)] = float(min(0.85, max(0.03, base - 0.28 * r)))

        if fc == FailureCategory.HARD_DECLINE:
            base = 0.54 if p.customer_tenure_days > 90 else 0.38
            for t in range(4): p_dict[(InterventionType.PAYMENT_LINK, t)] = float(min(0.70, max(0.08, base - 0.14 * t)))
        elif fc == FailureCategory.AUTH_REQUIRED:
            base = 0.78
            for t in range(4): p_dict[(InterventionType.PAYMENT_LINK, t)] = float(min(0.85, max(0.12, base - 0.18 * t)))
        else:
            base = 0.38
            for t in range(4): p_dict[(InterventionType.PAYMENT_LINK, t)] = float(min(0.60, max(0.05, base - 0.10 * t)))

        base = 0.45 if p.previous_email_success_rate >= 0.50 else 0.22
        if fc == FailureCategory.HARD_DECLINE: base -= 0.10
        for t in range(4): p_dict[(InterventionType.CUSTOMER_EMAIL, t)] = float(min(0.58, max(0.04, base - 0.12 * t)))

        base = 0.52
        if amt >= 15000 and p.customer_lifetime_value >= 40000: base += 0.18
        elif amt < 5000: base -= 0.08
        if fc == FailureCategory.DISPUTE_OR_HOLD: base = 0.68
        p_dict[InterventionType.HUMAN_ESCALATION] = float(min(0.75, max(0.25, base)))

        if fc == FailureCategory.SOFT_DECLINE and (p.payment_method in ["UPI_AUTOPAY", "DEBIT_CARD"]) and p.days_since_last_successful_payment < 4:
            p_dict[(InterventionType.WAIT, 0)] = 0.42
        elif fc == FailureCategory.SOFT_DECLINE:
            p_dict[(InterventionType.WAIT, 0)] = 0.26
        else:
            p_dict[(InterventionType.WAIT, 0)] = 0.01
        p_dict[(InterventionType.WAIT, 1)] = 0.01

    V, Q, best_A = {}, {}, {}

    for r in range(3, -1, -1):
        for t in range(3, -1, -1):
            for w in range(1, -1, -1):
                state = (r, t, w)
                if r >= 3 and t >= 3:
                    V[state] = 0.0
                    Q[state] = {}
                    best_A[state] = None
                    continue

                valid = []
                if is_disp:
                    if allow_human: valid = [InterventionType.HUMAN_ESCALATION]
                else:
                    if fc != FailureCategory.HARD_DECLINE and r < 3: valid.append(InterventionType.RETRY_PAYMENT)
                    if not opted and t < 3:
                        valid.append(InterventionType.PAYMENT_LINK)
                        valid.append(InterventionType.CUSTOMER_EMAIL)
                    if allow_human and ((amt >= min_amount_human and (t >= 1 or r >= 1)) or is_disp):
                        valid.append(InterventionType.HUMAN_ESCALATION)
                    if fc == FailureCategory.SOFT_DECLINE and r == 0 and w < 1:
                        valid.append(InterventionType.WAIT)

                if not valid:
                    V[state] = 0.0
                    Q[state] = {}
                    best_A[state] = None
                    continue

                q_state = {}
                for a in valid:
                    direct_cost = DomainConfig.CHANNEL_DIRECT_COSTS[a]
                    burden_cost = DomainConfig.CHANNEL_BURDEN[a]
                    fatigue_cost = (fatigue_penalty * t) if a in [InterventionType.PAYMENT_LINK, InterventionType.CUSTOMER_EMAIL] else 0.0
                    total_soft_cost = burden_cost + fatigue_cost

                    if a == InterventionType.HUMAN_ESCALATION:
                        p_succ = p_dict[a]
                        imm_utility = p_succ * (amt - direct_cost) + (1.0 - p_succ) * (-direct_cost) - total_soft_cost
                        q_state[a] = imm_utility
                    else:
                        if a == InterventionType.RETRY_PAYMENT: p_succ = p_dict[(a, r)]; next_s = (r + 1, t, w)
                        elif a in [InterventionType.PAYMENT_LINK, InterventionType.CUSTOMER_EMAIL]: p_succ = p_dict[(a, t)]; next_s = (r, t + 1, w)
                        elif a == InterventionType.WAIT: p_succ = p_dict[(a, w)]; next_s = (r, t, w + 1)

                        imm_utility = p_succ * (amt - direct_cost) + (1.0 - p_succ) * (-direct_cost) - total_soft_cost
                        fut_v = V.get(next_s, 0.0)
                        q_state[a] = imm_utility + (1.0 - p_succ) * fut_v

                best_act = max(valid, key=lambda a: q_state[a])
                best_val = q_state[best_act]

                V[state] = best_val
                Q[state] = q_state
                best_A[state] = best_act

    res = (best_A, V, Q)
    GLOBAL_DOMAIN_ORACLE_MEMO[sig] = res
    return res


# ==============================================================================
# 4. DECISION ENGINES
# ==============================================================================

class DomainAwareSequentialOracleEngine:
    def __init__(self, fatigue_penalty: float = 12.0, min_amount_human: float = 5000.0):
        self.fatigue_penalty = fatigue_penalty
        self.min_amount_human = min_amount_human

    def decide(self, case: RecoveryCase, current_human_count: int = 0, capacity_limit: int = 100) -> Optional[InterventionType]:
        allow_human = (current_human_count < capacity_limit)
        best_A, _, _ = get_domain_aware_dp_solution(case, self.fatigue_penalty, self.min_amount_human, allow_human=allow_human)
        state = (min(3, case.retry_count), min(3, case.touchpoint_count), min(1, case.wait_count))
        return best_A.get(state, None)


class FeatureBuilderV3:
    PAYMENT_METHODS = ["CREDIT_CARD", "DEBIT_CARD", "UPI_AUTOPAY", "ACH"]
    FAILURE_CATEGORIES = ["SOFT_DECLINE", "HARD_DECLINE", "AUTH_REQUIRED", "DISPUTE_OR_HOLD", "OPERATIONAL_DELAY"]
    INTERVENTIONS = [
        InterventionType.RETRY_PAYMENT.value,
        InterventionType.PAYMENT_LINK.value,
        InterventionType.CUSTOMER_EMAIL.value,
        InterventionType.HUMAN_ESCALATION.value,
        InterventionType.WAIT.value
    ]

    @classmethod
    def extract_features(cls, case: RecoveryCase, intervention: InterventionType, queue_load: float = 0.0) -> np.ndarray:
        p = case.profile
        fc_str = case.failure_category.value if case.failure_category else "SOFT_DECLINE"
        pm_str = p.payment_method if p.payment_method in cls.PAYMENT_METHODS else "CREDIT_CARD"
        iv_str = intervention.value

        clv_tier_high = 1.0 if p.customer_lifetime_value >= 50000.0 else 0.0
        clv_tier_low = 1.0 if p.customer_lifetime_value < 15000.0 else 0.0
        tenure_long = 1.0 if p.customer_tenure_days > 90 else 0.0

        numeric_vals = [
            np.log1p(max(0.0, case.amount)),
            float(case.retry_count),
            float(case.touchpoint_count),
            float(case.wait_count),
            np.log1p(max(0.0, p.customer_lifetime_value)),
            float(p.previous_payment_failures),
            float(p.previous_successful_retries),
            float(p.previous_retry_success_rate),
            float(p.previous_email_success_rate),
            float(p.days_since_last_successful_payment) / 30.0,
            float(p.customer_tenure_days) / 365.0,
            clv_tier_high,
            clv_tier_low,
            tenure_long,
            float(queue_load)
        ]

        pm_ohe = [1.0 if pm_str == pm else 0.0 for pm in cls.PAYMENT_METHODS]
        fc_ohe = [1.0 if fc_str == fc else 0.0 for fc in cls.FAILURE_CATEGORIES]
        iv_ohe = [1.0 if iv_str == iv else 0.0 for iv in cls.INTERVENTIONS]

        interactions = []
        for fc in ["SOFT_DECLINE", "HARD_DECLINE", "AUTH_REQUIRED"]:
            for iv in cls.INTERVENTIONS:
                interactions.append(1.0 if (fc_str == fc and iv_str == iv) else 0.0)

        for pm in ["UPI_AUTOPAY", "CREDIT_CARD"]:
            for iv in [InterventionType.RETRY_PAYMENT.value, InterventionType.WAIT.value]:
                interactions.append(1.0 if (pm_str == pm and iv_str == iv) else 0.0)

        interactions.append(float(p.previous_retry_success_rate) if iv_str == InterventionType.RETRY_PAYMENT.value else 0.0)
        interactions.append(float(p.previous_email_success_rate) if iv_str == InterventionType.CUSTOMER_EMAIL.value else 0.0)
        interactions.append(float(case.retry_count) if iv_str == InterventionType.RETRY_PAYMENT.value else 0.0)
        interactions.append(float(case.touchpoint_count) if iv_str == InterventionType.PAYMENT_LINK.value else 0.0)
        interactions.append(np.log1p(case.amount) if iv_str == InterventionType.HUMAN_ESCALATION.value else 0.0)
        interactions.append(float(queue_load) if iv_str == InterventionType.HUMAN_ESCALATION.value else 0.0)
        interactions.append(float(case.touchpoint_count) if iv_str == InterventionType.CUSTOMER_EMAIL.value else 0.0)

        return np.array(numeric_vals + pm_ohe + fc_ohe + iv_ohe + interactions, dtype=np.float64)


class DomainAwareSequentialDecisionEngine:
    def __init__(self, q_model: XGBoostQRegressor, min_amount_human: float = 5000.0):
        self.q_model = q_model
        self.min_amount_human = min_amount_human

    def decide(self, case: RecoveryCase, current_human_count: int = 0, capacity_limit: int = 100) -> Optional[Dict[str, Any]]:
        allow_human = (current_human_count < capacity_limit)
        valid = get_valid_interventions_strict(case, min_amount_human=self.min_amount_human, allow_human=allow_human)
        if not valid:
            return None

        queue_load = float(current_human_count / max(1, capacity_limit))
        feats = np.array([FeatureBuilderV3.extract_features(case, a, queue_load=queue_load) for a in valid], dtype=np.float64)
        q_norm_preds = self.q_model.predict_q(feats)

        q_dict = {act.value: float(q_norm_preds[i] * case.amount) for i, act in enumerate(valid)}
        best_action = max(valid, key=lambda a: q_dict[a.value])

        return {
            "selected_action": best_action,
            "predicted_q_values": q_dict,
            "valid_candidates": [v.value for v in valid]
        }


# ==============================================================================
# 5. SIMULATOR V3 WITH EXACT TRACKING
# ==============================================================================

class DiscreteEventCRNSimulatorV3:
    @staticmethod
    def get_stochastic_draw(master_seed: int, case_id: str, cycle: int, action: InterventionType) -> float:
        key = f"{master_seed}_{case_id}_{cycle}_{action.value}".encode('utf-8')
        digest = hashlib.sha256(key).hexdigest()
        int_val = int(digest[:8], 16)
        return float(int_val / 0xFFFFFFFF)

    @classmethod
    def simulate_cohort(
        cls,
        cases: List[RecoveryCase],
        decision_engine: Any,
        policy_mode: str,
        master_seed: int,
        max_simulation_hours: float = 120.0,
        prob_multiplier: float = 1.0,
        human_cost_multiplier: float = 1.0,
        link_cost_multiplier: float = 1.0,
        email_cost_multiplier: float = 1.0,
        capacity_limit: int = DomainConfig.HUMAN_CAPACITY_LIMIT_PER_COHORT
    ) -> Dict[str, Any]:
        active_cases: List[RecoveryCase] = []
        for c in cases:
            clone_c = RecoveryCase(
                case_id=c.case_id, customer_id=c.customer_id, profile=c.profile,
                risk_type=c.risk_type, amount=c.amount, currency=c.currency,
                created_at=c.created_at, failure_category=c.failure_category,
                retry_count=0, touchpoint_count=0, wait_count=0,
                max_retries=c.max_retries, max_touchpoints=c.max_touchpoints,
                status=CaseStatus.NEW, is_unrecoverable_profile=c.is_unrecoverable_profile
            )
            active_cases.append(clone_c)

        total_retries = 0
        total_digital_contacts = 0
        total_links = 0
        total_emails = 0
        total_escalations = 0
        total_waits = 0
        total_recovery_hours = []

        time_step_hours = 4.0
        current_time = 0.0
        cycle_counter = {c.case_id: 0 for c in active_cases}
        contacts_in_last_24h = {c.case_id: [] for c in active_cases}
        fatigue_exceedances = 0
        capacity_violations = 0

        while current_time <= max_simulation_hours:
            all_terminal = True

            for c in active_cases:
                if c.status in [CaseStatus.RECOVERED, CaseStatus.TERMINATED_UNRECOVERABLE, CaseStatus.ESCALATED_HUMAN]:
                    continue

                all_terminal = False

                if c.status == CaseStatus.WAITING_COOLDOWN:
                    if current_time < c.cooldown_until_hour: continue
                    else:
                        c.status = CaseStatus.IN_RECOVERY
                        c.add_audit("COOLDOWN_EXPIRED", f"Wait completed at hour {current_time:.1f}", {})

                if current_time < c.current_simulated_hour: continue

                if c.status == CaseStatus.NEW:
                    c.status = CaseStatus.IN_RECOVERY
                    c.add_audit("CASE_INITIALIZED", "Initialized payment failure recovery case", {
                        "amount": c.amount, "failure_category": c.failure_category.value
                    })

                cycle_counter[c.case_id] += 1
                cycle = cycle_counter[c.case_id]

                contacts_in_last_24h[c.case_id] = [t for t in contacts_in_last_24h[c.case_id] if (current_time - t) <= 24.0]

                # Policy Action Selection
                if policy_mode == "LEARNED_DOMAIN":
                    dec = decision_engine.decide(c, current_human_count=total_escalations, capacity_limit=capacity_limit)
                    if dec is None:
                        c.status = CaseStatus.TERMINATED_UNRECOVERABLE
                        continue
                    action = dec["selected_action"]
                elif policy_mode == "DOMAIN_ORACLE":
                    action = decision_engine.decide(c, current_human_count=total_escalations, capacity_limit=capacity_limit)
                    if action is None:
                        c.status = CaseStatus.TERMINATED_UNRECOVERABLE
                        continue
                elif policy_mode in ["LEARNED_PHASE2", "ML_LOGREG", "ML_XGB"]:
                    dec = decision_engine.decide(c)
                    action = dec["selected_action"]
                else:
                    action = decision_engine.decide(c)

                # Check fatigue exceedances & capacity violations
                if action in [InterventionType.PAYMENT_LINK, InterventionType.CUSTOMER_EMAIL]:
                    if len(contacts_in_last_24h[c.case_id]) >= DomainConfig.MAX_CONTACTS_PER_24H:
                        fatigue_exceedances += 1
                    contacts_in_last_24h[c.case_id].append(current_time)

                if action == InterventionType.HUMAN_ESCALATION:
                    if total_escalations >= capacity_limit:
                        capacity_violations += 1

                # Calculate action costs with multipliers
                direct_cost = DomainConfig.CHANNEL_DIRECT_COSTS[action]
                if action == InterventionType.HUMAN_ESCALATION: direct_cost *= human_cost_multiplier
                elif action == InterventionType.PAYMENT_LINK: direct_cost *= link_cost_multiplier
                elif action == InterventionType.CUSTOMER_EMAIL: direct_cost *= email_cost_multiplier

                c.total_cost_incurred += direct_cost

                # Transition state
                if action == InterventionType.RETRY_PAYMENT:
                    total_retries += 1
                    c.retry_count += 1
                    c.current_simulated_hour = current_time + 4.0
                elif action == InterventionType.PAYMENT_LINK:
                    total_digital_contacts += 1
                    total_links += 1
                    c.touchpoint_count += 1
                    c.current_simulated_hour = current_time + 12.0
                elif action == InterventionType.CUSTOMER_EMAIL:
                    total_digital_contacts += 1
                    total_emails += 1
                    c.touchpoint_count += 1
                    c.current_simulated_hour = current_time + 24.0
                elif action == InterventionType.WAIT:
                    total_waits += 1
                    c.wait_count += 1
                    c.status = CaseStatus.WAITING_COOLDOWN
                    c.cooldown_until_hour = current_time + 24.0
                    c.current_simulated_hour = current_time + 24.0
                elif action == InterventionType.HUMAN_ESCALATION:
                    total_escalations += 1
                    c.status = CaseStatus.ESCALATED_HUMAN
                    c.current_simulated_hour = current_time + 48.0

                # Sampling & Outcome
                p_base = GroundTruthSimulator.compute_true_probability(c, action)
                p_true = float(np.clip(p_base * prob_multiplier, 0.0, 1.0))
                u_draw = cls.get_stochastic_draw(master_seed, c.case_id, cycle, action)
                is_success = bool(u_draw < p_true)

                if is_success:
                    c.status = CaseStatus.RECOVERED
                    c.amount_recovered = c.amount
                    total_recovery_hours.append(current_time)
                else:
                    if action == InterventionType.HUMAN_ESCALATION:
                        c.status = CaseStatus.TERMINATED_UNRECOVERABLE
                    elif c.retry_count >= c.max_retries and c.touchpoint_count >= c.max_touchpoints:
                        c.status = CaseStatus.TERMINATED_UNRECOVERABLE

            if all_terminal: break
            current_time += time_step_hours

        total_cases = len(active_cases)
        total_at_risk = sum(c.amount for c in active_cases)
        recovered_cases = [c for c in active_cases if c.status == CaseStatus.RECOVERED]
        total_recovered = sum(c.amount_recovered for c in recovered_cases)
        total_costs = sum(c.total_cost_incurred for c in active_cases)
        net_recovered = total_recovered - total_costs
        case_recovery_rate = (len(recovered_cases) / total_cases) * 100 if total_cases > 0 else 0.0
        revenue_recovery_rate = (total_recovered / total_at_risk) * 100 if total_at_risk > 0 else 0.0
        terminated_count = sum(1 for c in active_cases if c.status == CaseStatus.TERMINATED_UNRECOVERABLE)

        total_customer_touches = total_digital_contacts + total_escalations
        # Exact per-seed efficiency definition
        recovery_efficiency = net_recovered / total_customer_touches if total_customer_touches > 0 else 0.0
        contacts_per_10k_rec = (total_customer_touches / (total_recovered / 10000.0)) if total_recovered > 0 else 0.0
        avg_rec_time = float(np.mean(total_recovery_hours)) if total_recovery_hours else 120.0
        p95_rec_time = float(np.percentile(total_recovery_hours, 95)) if total_recovery_hours else 120.0

        return {
            "cases_count": total_cases, "total_at_risk": total_at_risk,
            "recovered_count": len(recovered_cases), "total_recovered": total_recovered,
            "total_costs": total_costs, "net_recovered": net_recovered,
            "case_recovery_rate": case_recovery_rate, "revenue_recovery_rate": revenue_recovery_rate,
            "total_retries": total_retries, "total_digital_contacts": total_digital_contacts,
            "total_links": total_links, "total_emails": total_emails,
            "total_escalations": total_escalations, "total_customer_touches": total_customer_touches,
            "total_waits": total_waits, "terminated_count": terminated_count,
            "recovery_efficiency": recovery_efficiency, "contacts_per_10k_rec": contacts_per_10k_rec,
            "avg_recovery_time_hours": avg_rec_time, "p95_recovery_time_hours": p95_rec_time,
            "fatigue_exceedances": fatigue_exceedances, "capacity_violations": capacity_violations,
            "simulated_cases": active_cases
        }


def generate_domain_distillation_dataset(n_cases: int = 800, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(seed)
    random.seed(seed)

    pm_list = ["CREDIT_CARD", "DEBIT_CARD", "UPI_AUTOPAY", "ACH"]
    fc_list = [
        FailureCategory.SOFT_DECLINE, FailureCategory.SOFT_DECLINE, FailureCategory.SOFT_DECLINE,
        FailureCategory.HARD_DECLINE, FailureCategory.AUTH_REQUIRED
    ]
    states_to_sample = [
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (2, 0, 0), (1, 1, 0), (0, 2, 0)
    ]

    X_list, y_list = [], []

    for i in range(n_cases):
        cid = f"CUST-P3-TR-{i:05d}"
        clv = float(np.random.exponential(scale=30000.0) + 1500.0)
        tenure = int(np.random.uniform(15, 900))
        pm = random.choice(pm_list)
        fc = random.choice(fc_list)
        amt = float(np.random.choice([499.0, 999.0, 1499.0, 2999.0, 4999.0, 9999.0, 24999.0, 49999.0], p=[0.20, 0.25, 0.20, 0.15, 0.10, 0.05, 0.03, 0.02]))
        
        prev_cycles = int(np.random.poisson(lam=6.0) + 1)
        prev_fails = int(min(prev_cycles, np.random.poisson(lam=1.2)))
        prev_retry_attempts = int(prev_fails + np.random.poisson(lam=1.0))
        prev_retry_successes = int(np.random.binomial(prev_retry_attempts, p=0.65)) if prev_retry_attempts > 0 else 0
        retry_rate = float(prev_retry_successes / prev_retry_attempts) if prev_retry_attempts > 0 else 0.50

        prev_emails_sent = int(np.random.poisson(lam=2.0))
        prev_emails_opened = int(np.random.binomial(prev_emails_sent, p=0.45)) if prev_emails_sent > 0 else 0
        email_rate = float(prev_emails_opened / prev_emails_sent) if prev_emails_sent > 0 else 0.40

        days_since = int(np.random.uniform(1, 35))
        is_unrec = bool(np.random.rand() < 0.25)

        prof = CustomerProfile(
            customer_id=cid, customer_name=f"Customer {i}", email=f"user{i}@enterprise.com",
            phone=f"+91-99{i:08d}"[:13], customer_lifetime_value=clv, customer_tenure_days=tenure,
            payment_method=pm, previous_payment_failures=prev_fails,
            previous_successful_retries=prev_retry_successes, previous_retry_attempts=prev_retry_attempts,
            previous_retry_success_rate=retry_rate, previous_emails_sent=prev_emails_sent,
            previous_emails_opened=prev_emails_opened, previous_email_success_rate=email_rate,
            days_since_last_successful_payment=days_since
        )
        
        case = RecoveryCase(
            case_id=f"CASE-P3-TR-{i:05d}", customer_id=cid, profile=prof,
            risk_type=RevenueRiskType.PAYMENT_FAILURE, amount=amt, currency="INR",
            created_at="now", failure_category=fc, is_unrecoverable_profile=is_unrec
        )

        best_A, V, Q = get_domain_aware_dp_solution(case)

        for r, t, w in states_to_sample:
            if (r, t, w) not in Q or not Q[(r, t, w)]: continue
            
            c_temp = RecoveryCase(
                case_id=case.case_id, customer_id=case.customer_id, profile=case.profile,
                risk_type=case.risk_type, amount=case.amount, currency=case.currency,
                created_at="now", failure_category=case.failure_category,
                retry_count=r, touchpoint_count=t, wait_count=w,
                is_disputed=case.is_disputed, opted_out=case.opted_out, is_unrecoverable_profile=case.is_unrecoverable_profile
            )
            valid = get_valid_interventions_strict(c_temp, min_amount_human=5000.0, allow_human=True)
            q_state = Q[(r, t, w)]

            for a in valid:
                if a in q_state:
                    q_target = q_state[a]
                    q_ratio = q_target / case.amount
                    feat = FeatureBuilderV3.extract_features(c_temp, a, queue_load=0.0)
                    X_list.append(feat)
                    y_list.append(q_ratio)

    return np.array(X_list, dtype=np.float64), np.array(y_list, dtype=np.float64)


def main():
    print("================================================================================")
    print("PHASE 3: AUDITED PRODUCTION BENCHMARK & DIAGNOSTIC RUN")
    print("================================================================================\n")

    # 1. Train Model
    X_tr, y_tr = generate_domain_distillation_dataset(n_cases=800, seed=42)
    domain_q_reg = XGBoostQRegressor(n_estimators=40, max_depth=3, learning_rate=0.1, random_state=42).fit(X_tr, y_tr)
    domain_learned_engine = DomainAwareSequentialDecisionEngine(q_model=domain_q_reg)
    domain_oracle_engine = DomainAwareSequentialOracleEngine()
    simple_engine = SimpleBaselineEngine()

    # Reference Phase 2 Model
    X_p2_tr, y_p2_tr = generate_oracle_distillation_dataset(n_cases=800, seed=42)
    p2_q_reg = XGBoostQRegressor(n_estimators=40, max_depth=3, learning_rate=0.1, random_state=42).fit(X_p2_tr, y_p2_tr)
    p2_learned_engine = LearnedSequentialDecisionEngine(q_model=p2_q_reg)

    eval_seeds = list(range(101, 131))

    # 2. Benchmark Execution
    runs_sb, runs_p2, runs_p3, runs_p3_so = [], [], [], []
    seed_records = []

    for s in eval_seeds:
        cohort = generate_cohort(seed=s, n_cases=1000)
        res_sb = DiscreteEventCRNSimulatorV3.simulate_cohort(cohort, simple_engine, "SIMPLE", master_seed=s)
        res_p2 = DiscreteEventCRNSimulatorV3.simulate_cohort(cohort, p2_learned_engine, "LEARNED_PHASE2", master_seed=s)
        res_p3 = DiscreteEventCRNSimulatorV3.simulate_cohort(cohort, domain_learned_engine, "LEARNED_DOMAIN", master_seed=s)
        res_so = DiscreteEventCRNSimulatorV3.simulate_cohort(cohort, domain_oracle_engine, "DOMAIN_ORACLE", master_seed=s)

        runs_sb.append(res_sb)
        runs_p2.append(res_p2)
        runs_p3.append(res_p3)
        runs_p3_so.append(res_so)

        seed_records.append({
            "seed": s,
            "simple_net": res_sb["net_recovered"],
            "phase2_net": res_p2["net_recovered"],
            "phase3_net": res_p3["net_recovered"],
            "oracle_net": res_so["net_recovered"],
            "eff_sb": res_sb["recovery_efficiency"],
            "eff_p2": res_p2["recovery_efficiency"],
            "eff_p3": res_p3["recovery_efficiency"],
            "eff_so": res_so["recovery_efficiency"]
        })

    def summarize(runs_list, key):
        vals = [r[key] for r in runs_list]
        return float(np.mean(vals)), float(np.std(vals))

    # Efficiency per-seed metrics
    effs_p3 = [r["eff_p3"] for r in seed_records]
    eff_p3_mean = float(np.mean(effs_p3))
    eff_p3_std = float(np.std(effs_p3, ddof=1))
    eff_p3_se = eff_p3_std / np.sqrt(30)
    eff_p3_ci = (eff_p3_mean - 2.045 * eff_p3_se, eff_p3_mean + 2.045 * eff_p3_se)

    print("=" * 140)
    print("FOUR-WAY PHASE 3 BENCHMARK SUMMARY (Mean ± Std across 30 Seeds / 30,000 Cases)")
    print("=" * 140)
    print(f"{'Metric':<32} | {'Simple Baseline':<16} | {'Phase 2 Learned Seq':<18} | {'Phase 3 Domain XGB':<18} | {'Phase 3 Domain Oracle'}")
    print("-" * 140)

    for m_label, k in [
        ("Case Recovery Rate (%)", "case_recovery_rate"),
        ("Revenue Recovery Rate (%)", "revenue_recovery_rate"),
        ("Gross Recovered (₹)", "total_recovered"),
        ("Operational Cost (₹)", "total_costs"),
        ("Net Recovered (₹)", "net_recovered"),
        ("Recovery Efficiency (₹/Touch)", "recovery_efficiency"),
        ("Contacts / 10k Recovered", "contacts_per_10k_rec"),
        ("Total Digital Contacts", "total_digital_contacts"),
        ("  • SMS / Payment Links", "total_links"),
        ("  • Customer Emails", "total_emails"),
        ("Human Escalations", "total_escalations"),
        ("Total Customer Touches", "total_customer_touches"),
        ("Gateway Payment Retries", "total_retries"),
        ("Temporal 24h Waits", "total_waits"),
        ("Avg Recovery Time (Hours)", "avg_recovery_time_hours"),
        ("P95 Recovery Time (Hours)", "p95_recovery_time_hours"),
        ("Fatigue Threshold Exceedances", "fatigue_exceedances"),
        ("Human Capacity Violations", "capacity_violations")
    ]:
        v_sb, s_sb = summarize(runs_sb, k)
        v_p2, s_p2 = summarize(runs_p2, k)
        v_p3, s_p3 = summarize(runs_p3, k)
        v_so, s_so = summarize(runs_p3_so, k)

        if "₹" in m_label and "Efficiency" not in m_label:
            print(f"{m_label:<32} | ₹{v_sb:>9,.0f}±{s_sb:>4,.0f} | ₹{v_p2:>11,.0f}±{s_p2:>4,.0f} | ₹{v_p3:>11,.0f}±{s_p3:>4,.0f} | ₹{v_so:>13,.0f}±{s_so:>4,.0f}")
        elif "%" in m_label:
            print(f"{m_label:<32} | {v_sb:>6.2f}% ± {s_sb:>4.2f}% | {v_p2:>8.2f}% ± {s_p2:>4.2f}% | {v_p3:>8.2f}% ± {s_p3:>4.2f}% | {v_so:>10.2f}% ± {s_so:>4.2f}%")
        elif "Efficiency" in m_label:
            print(f"{m_label:<32} | ₹{v_sb:>9.2f}±{s_sb:>4.2f} | ₹{v_p2:>11.2f}±{s_p2:>4.2f} | ₹{v_p3:>11.2f}±{s_p3:>4.2f} | ₹{v_so:>13.2f}±{s_so:>4.2f}")
        else:
            print(f"{m_label:<32} | {v_sb:>6.1f} ± {s_sb:>3.1f}  | {v_p2:>8.1f} ± {s_p2:>3.1f}  | {v_p3:>8.1f} ± {s_p3:>3.1f}  | {v_so:>10.1f} ± {s_so:>3.1f}")
    print("=" * 140)

    print(f"\nPhase 3 Recovery Efficiency (per-seed exact calculation):")
    print(f"  • Mean Recovery Efficiency across 30 seeds: ₹{eff_p3_mean:.2f} / touch")
    print(f"  • Standard Deviation:                       ₹{eff_p3_std:.2f}")
    print(f"  • 95% Confidence Interval:                 [₹{eff_p3_ci[0]:.2f}, ₹{eff_p3_ci[1]:.2f}] / touch\n")

if __name__ == "__main__":
    main()
