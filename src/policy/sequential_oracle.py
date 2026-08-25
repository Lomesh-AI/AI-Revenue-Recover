from typing import Dict, Tuple, List, Any
from src.schemas import FailureCategory, InterventionType, INTERVENTION_DIRECT_COSTS
from src.policy.policy_engine import PolicyEngine

GLOBAL_BELLMAN_MEMO: Dict[Tuple, Tuple[Dict[Tuple[int, int, int], InterventionType], Dict[Tuple[int, int, int], float], Dict[Tuple[int, int, int], Dict[InterventionType, float]]]] = {}

def get_case_dp_solution(case: Any, min_amount_human: float = 5000.0) -> Tuple[Dict[Tuple[int, int, int], InterventionType], Dict[Tuple[int, int, int], float], Dict[Tuple[int, int, int], Dict[InterventionType, float]]]:
    p = case.profile
    fc = getattr(case, "failure_category", FailureCategory.SOFT_DECLINE) or FailureCategory.SOFT_DECLINE
    
    sig = (
        round(case.amount, 2), fc.value, p.payment_method,
        round(p.previous_retry_success_rate, 2), round(p.previous_email_success_rate, 2),
        p.days_since_last_successful_payment < 4, p.days_since_last_successful_payment < 3,
        p.customer_tenure_days > 90, p.customer_lifetime_value >= 40000.0,
        getattr(case, "is_unrecoverable_profile", False),
        getattr(case, "is_disputed", False), getattr(case, "opted_out", False)
    )
    if sig in GLOBAL_BELLMAN_MEMO:
        return GLOBAL_BELLMAN_MEMO[sig]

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
            for t in range(4): p_dict[(InterventionType.PAYMENT_LINK, t)] = float(min(0.85, max(0.12, 0.78 - 0.18 * t)))
        else:
            for t in range(4): p_dict[(InterventionType.PAYMENT_LINK, t)] = float(min(0.60, max(0.05, 0.38 - 0.10 * t)))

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
                    best_A[state] = InterventionType.HUMAN_ESCALATION
                    continue

                if is_disp: valid = [InterventionType.HUMAN_ESCALATION]
                else:
                    valid = []
                    if fc != FailureCategory.HARD_DECLINE and r < 3: valid.append(InterventionType.RETRY_PAYMENT)
                    if not opted and t < 3:
                        valid.append(InterventionType.PAYMENT_LINK)
                        valid.append(InterventionType.CUSTOMER_EMAIL)
                    if (amt >= min_amount_human and (t >= 1 or r >= 1)) or is_disp: valid.append(InterventionType.HUMAN_ESCALATION)
                    if fc == FailureCategory.SOFT_DECLINE and r == 0 and w < 1: valid.append(InterventionType.WAIT)
                    if not valid: valid = [InterventionType.HUMAN_ESCALATION]

                q_state = {}
                for a in valid:
                    cost = INTERVENTION_DIRECT_COSTS[a]
                    if a == InterventionType.HUMAN_ESCALATION:
                        p_succ = p_dict[a]
                        q_state[a] = p_succ * (amt - cost) + (1.0 - p_succ) * (-cost)
                    else:
                        if a == InterventionType.RETRY_PAYMENT:
                            p_succ = p_dict[(a, r)]
                            next_s = (r + 1, t, w)
                        elif a in [InterventionType.PAYMENT_LINK, InterventionType.CUSTOMER_EMAIL]:
                            p_succ = p_dict[(a, t)]
                            next_s = (r, t + 1, w)
                        elif a == InterventionType.WAIT:
                            p_succ = p_dict[(a, w)]
                            next_s = (r, t, w + 1)
                        imm_net = p_succ * (amt - cost) + (1.0 - p_succ) * (-cost)
                        fut_v = V.get(next_s, 0.0)
                        q_state[a] = imm_net + (1.0 - p_succ) * fut_v

                best_act = max(valid, key=lambda a: q_state[a])
                best_val = q_state[best_act]
                V[state] = best_val
                Q[state] = q_state
                best_A[state] = best_act

    res = (best_A, V, Q)
    GLOBAL_BELLMAN_MEMO[sig] = res
    return res

class SequentialOracleEngine:
    def __init__(self, min_amount_human: float = PolicyEngine.DEFAULT_MIN_AMOUNT_HUMAN_ESCALATION):
        self.min_amount_human = min_amount_human

    def decide(self, case: Any) -> InterventionType:
        best_A, _, _ = get_case_dp_solution(case, self.min_amount_human)
        state = (min(3, getattr(case, "retry_count", 0)), min(3, getattr(case, "touchpoint_count", 0)), min(1, getattr(case, "wait_count", 0)))
        return best_A.get(state, InterventionType.HUMAN_ESCALATION)
