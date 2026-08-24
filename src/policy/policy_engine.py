from typing import List, Any
from src.schemas import CaseStatus, FailureCategory, InterventionType

class PolicyEngine:
    DEFAULT_MIN_AMOUNT_HUMAN_ESCALATION = 5000.0

    @classmethod
    def get_valid_interventions(cls, case: Any, min_amount_human: float = DEFAULT_MIN_AMOUNT_HUMAN_ESCALATION) -> List[InterventionType]:
        status = getattr(case, "status", None)
        if status in [CaseStatus.RECOVERED, CaseStatus.TERMINATED_UNRECOVERABLE, CaseStatus.ESCALATED_HUMAN]:
            return []
        if getattr(case, "is_disputed", False):
            return [InterventionType.HUMAN_ESCALATION]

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
        if (amt >= min_amount_human and (touches >= 1 or retries >= 1)) or getattr(case, "is_disputed", False):
            valid.append(InterventionType.HUMAN_ESCALATION)
        if fc == FailureCategory.SOFT_DECLINE and retries == 0 and waits < 1:
            valid.append(InterventionType.WAIT)
        return valid if valid else [InterventionType.HUMAN_ESCALATION]
