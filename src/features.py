import numpy as np
from src.schemas import RecoveryCase, InterventionType

class FeatureBuilder:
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
    def get_feature_schema(cls):
        names = [
            "log1p_amount", "retry_count", "touchpoint_count", "wait_count",
            "log1p_clv", "previous_failures", "previous_successful_retries",
            "previous_retry_success_rate", "previous_email_success_rate",
            "days_since_last_payment_norm", "tenure_years"
        ]
        for pm in cls.PAYMENT_METHODS: names.append(f"pm_{pm}")
        for fc in cls.FAILURE_CATEGORIES: names.append(f"fc_{fc}")
        for iv in cls.INTERVENTIONS: names.append(f"act_{iv}")
        for fc in ["SOFT_DECLINE", "HARD_DECLINE", "AUTH_REQUIRED"]:
            for iv in cls.INTERVENTIONS: names.append(f"interact_{fc}_{iv}")
        for pm in ["UPI_AUTOPAY", "CREDIT_CARD"]:
            for iv in [InterventionType.RETRY_PAYMENT.value, InterventionType.WAIT.value]: names.append(f"interact_{pm}_{iv}")
        names.extend([
            "cont_retry_rate_act_retry", "cont_email_rate_act_email",
            "cont_retries_act_retry", "cont_touches_act_link", "cont_amount_act_human"
        ])
        return names

    @classmethod
    def extract_features(cls, case: RecoveryCase, intervention: InterventionType) -> np.ndarray:
        p = case.profile
        fc_str = case.failure_category.value if case.failure_category else "SOFT_DECLINE"
        pm_str = p.payment_method if p.payment_method in cls.PAYMENT_METHODS else "CREDIT_CARD"
        iv_str = intervention.value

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

        return np.array(numeric_vals + pm_ohe + fc_ohe + iv_ohe + interactions, dtype=np.float64)

    @classmethod
    def extract_features_all_actions(cls, case: RecoveryCase) -> np.ndarray:
        return np.array([cls.extract_features(case, a) for a in list(InterventionType)], dtype=np.float64)
