from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Optional
from datetime import datetime

class RevenueRiskType(str, Enum):
    PAYMENT_FAILURE = "PAYMENT_FAILURE"
    CHECKOUT_ABANDONMENT = "CHECKOUT_ABANDONMENT"
    OVERDUE_RECEIVABLE = "OVERDUE_RECEIVABLE"

class FailureCategory(str, Enum):
    SOFT_DECLINE = "SOFT_DECLINE"
    HARD_DECLINE = "HARD_DECLINE"
    AUTH_REQUIRED = "AUTH_REQUIRED"
    DISPUTE_OR_HOLD = "DISPUTE_OR_HOLD"
    OPERATIONAL_DELAY = "OPERATIONAL_DELAY"

class CaseStatus(str, Enum):
    NEW = "NEW"
    IN_RECOVERY = "IN_RECOVERY"
    WAITING_COOLDOWN = "WAITING_COOLDOWN"
    PAUSED_PROMISE_TO_PAY = "PAUSED_PROMISE_TO_PAY"
    ESCALATED_HUMAN = "ESCALATED_HUMAN"
    RECOVERED = "RECOVERED"
    TERMINATED_UNRECOVERABLE = "TERMINATED_UNRECOVERABLE"

class InterventionType(str, Enum):
    RETRY_PAYMENT = "RETRY_PAYMENT"
    PAYMENT_LINK = "PAYMENT_LINK"
    CUSTOMER_EMAIL = "CUSTOMER_EMAIL"
    HUMAN_ESCALATION = "HUMAN_ESCALATION"
    WAIT = "WAIT"

INTERVENTION_DIRECT_COSTS: Dict[InterventionType, float] = {
    InterventionType.RETRY_PAYMENT: 5.0,
    InterventionType.PAYMENT_LINK: 2.0,
    InterventionType.CUSTOMER_EMAIL: 1.0,
    InterventionType.HUMAN_ESCALATION: 400.0,
    InterventionType.WAIT: 0.0
}

@dataclass(frozen=True)
class CustomerProfileFrozen:
    customer_id: str
    customer_name: str
    email: str
    phone: str
    customer_lifetime_value: float
    customer_tenure_days: int
    payment_method: str
    previous_payment_failures: int
    previous_successful_retries: int
    previous_retry_attempts: int
    previous_retry_success_rate: float
    previous_emails_sent: int
    previous_emails_opened: int
    previous_email_success_rate: float
    days_since_last_successful_payment: int

@dataclass
class CustomerProfile:
    customer_id: str
    customer_name: str
    email: str
    phone: str
    customer_lifetime_value: float
    customer_tenure_days: int
    payment_method: str
    previous_payment_failures: int
    previous_successful_retries: int
    previous_retry_attempts: int
    previous_retry_success_rate: float
    previous_emails_sent: int
    previous_emails_opened: int
    previous_email_success_rate: float
    days_since_last_successful_payment: int

    def to_frozen(self) -> CustomerProfileFrozen:
        return CustomerProfileFrozen(
            customer_id=self.customer_id, customer_name=self.customer_name,
            email=self.email, phone=self.phone, customer_lifetime_value=self.customer_lifetime_value,
            customer_tenure_days=self.customer_tenure_days, payment_method=self.payment_method,
            previous_payment_failures=self.previous_payment_failures,
            previous_successful_retries=self.previous_successful_retries,
            previous_retry_attempts=self.previous_retry_attempts,
            previous_retry_success_rate=self.previous_retry_success_rate,
            previous_emails_sent=self.previous_emails_sent,
            previous_emails_opened=self.previous_emails_opened,
            previous_email_success_rate=self.previous_email_success_rate,
            days_since_last_successful_payment=self.days_since_last_successful_payment
        )

@dataclass
class AuditLogEntry:
    timestamp: str
    simulated_hour: float
    action: str
    reason: str
    details: Dict[str, Any]

@dataclass
class RecoveryCase:
    case_id: str
    customer_id: str
    profile: CustomerProfile
    risk_type: RevenueRiskType
    amount: float
    currency: str
    created_at: str
    error_code: Optional[str] = None
    raw_error_message: Optional[str] = None
    status: CaseStatus = CaseStatus.NEW
    failure_category: Optional[FailureCategory] = None
    retry_count: int = 0
    max_retries: int = 3
    touchpoint_count: int = 0
    max_touchpoints: int = 3
    wait_count: int = 0
    max_waits: int = 1
    current_simulated_hour: float = 0.0
    cooldown_until_hour: float = 0.0
    promise_to_pay_date: Optional[str] = None
    audit_trail: List[AuditLogEntry] = field(default_factory=list)
    amount_recovered: float = 0.0
    total_cost_incurred: float = 0.0
    is_disputed: bool = False
    opted_out: bool = False
    is_unrecoverable_profile: bool = False

    def add_audit(self, action: str, reason: str, details: Dict[str, Any]):
        entry = AuditLogEntry(
            timestamp=datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            simulated_hour=self.current_simulated_hour,
            action=action,
            reason=reason,
            details=details
        )
        self.audit_trail.append(entry)
