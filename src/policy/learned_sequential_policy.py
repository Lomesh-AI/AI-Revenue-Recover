import numpy as np
from typing import Dict, Any
from src.schemas import RecoveryCase, InterventionType
from src.features import FeatureBuilder
from src.policy.policy_engine import PolicyEngine
from src.models.q_regressor import XGBoostQRegressor

class LearnedSequentialDecisionEngine:
    def __init__(self, q_model: XGBoostQRegressor, min_amount_human: float = 5000.0):
        self.q_model = q_model
        self.min_amount_human = min_amount_human

    def decide(self, case: RecoveryCase) -> Dict[str, Any]:
        valid_candidates = PolicyEngine.get_valid_interventions(case, self.min_amount_human)
        all_actions = list(InterventionType)

        valid_candidate_objs = [act for act in all_actions if act in valid_candidates]
        if not valid_candidate_objs:
            valid_candidate_objs = [InterventionType.HUMAN_ESCALATION]

        feats = np.array([FeatureBuilder.extract_features(case, a) for a in valid_candidate_objs], dtype=np.float64)
        q_norm_preds = self.q_model.predict_q(feats)

        q_dict = {act.value: float(q_norm_preds[i] * case.amount) for i, act in enumerate(valid_candidate_objs)}
        best_action = max(valid_candidate_objs, key=lambda a: q_dict[a.value])

        return {
            "selected_action": best_action,
            "predicted_q_values": q_dict,
            "valid_candidates": [v.value for v in valid_candidates],
            "policy_approved": True
        }
