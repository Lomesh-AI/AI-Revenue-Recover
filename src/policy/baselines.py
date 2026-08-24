from src.schemas import RecoveryCase, FailureCategory, InterventionType
from src.policy.policy_engine import PolicyEngine

class SimpleBaselineEngine:
    @staticmethod
    def decide(case: RecoveryCase) -> InterventionType:
        valid = PolicyEngine.get_valid_interventions(case)
        fc = case.failure_category or FailureCategory.SOFT_DECLINE

        if fc == FailureCategory.HARD_DECLINE:
            if InterventionType.PAYMENT_LINK in valid:
                return InterventionType.PAYMENT_LINK
            return InterventionType.HUMAN_ESCALATION
        elif fc == FailureCategory.AUTH_REQUIRED:
            if InterventionType.PAYMENT_LINK in valid:
                return InterventionType.PAYMENT_LINK
            return InterventionType.HUMAN_ESCALATION
        else:
            if InterventionType.RETRY_PAYMENT in valid:
                return InterventionType.RETRY_PAYMENT
            elif InterventionType.PAYMENT_LINK in valid:
                return InterventionType.PAYMENT_LINK
            elif InterventionType.CUSTOMER_EMAIL in valid:
                return InterventionType.CUSTOMER_EMAIL
            return InterventionType.HUMAN_ESCALATION

class StrongHeuristicEngine:
    @staticmethod
    def decide(case: RecoveryCase) -> InterventionType:
        valid = PolicyEngine.get_valid_interventions(case)
        fc = case.failure_category or FailureCategory.SOFT_DECLINE
        p = case.profile

        if case.amount >= 15000 and case.retry_count >= 2 and InterventionType.HUMAN_ESCALATION in valid:
            return InterventionType.HUMAN_ESCALATION

        if fc == FailureCategory.HARD_DECLINE:
            if case.amount >= 10000 and InterventionType.HUMAN_ESCALATION in valid:
                return InterventionType.HUMAN_ESCALATION
            if InterventionType.PAYMENT_LINK in valid:
                return InterventionType.PAYMENT_LINK
            return InterventionType.HUMAN_ESCALATION
        elif fc == FailureCategory.AUTH_REQUIRED:
            if InterventionType.PAYMENT_LINK in valid:
                return InterventionType.PAYMENT_LINK
            return InterventionType.HUMAN_ESCALATION
        else:
            if p.previous_retry_success_rate >= 0.60 and case.retry_count < 2 and InterventionType.RETRY_PAYMENT in valid:
                return InterventionType.RETRY_PAYMENT
            if p.days_since_last_successful_payment < 3 and case.wait_count == 0 and InterventionType.WAIT in valid:
                return InterventionType.WAIT
            if InterventionType.RETRY_PAYMENT in valid:
                return InterventionType.RETRY_PAYMENT
            if InterventionType.PAYMENT_LINK in valid:
                return InterventionType.PAYMENT_LINK
            return InterventionType.HUMAN_ESCALATION
