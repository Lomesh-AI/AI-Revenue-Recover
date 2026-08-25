import numpy as np
from typing import Dict

class BaseInterventionModel:
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseInterventionModel":
        raise NotImplementedError
    def predict_p_recovery(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
