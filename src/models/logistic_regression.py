import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from src.models.base import BaseInterventionModel

class LogisticRegressionInterventionModel(BaseInterventionModel):
    def __init__(self, l2_reg: float = 0.5):
        self.l2_reg = l2_reg
        self.mean = None
        self.std = None
        self.weights = None
        self.bias = 0.0
        self.is_fitted = False

    def _standardize_fit(self, X: np.ndarray):
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)
        self.std[self.std < 1e-8] = 1.0

    def _standardize_transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionInterventionModel":
        self._standardize_fit(X)
        X_scaled = self._standardize_transform(X)
        n_samples, n_features = X_scaled.shape

        def loss_and_grad(params):
            w = params[:-1]
            b = params[-1]
            z = np.clip(X_scaled @ w + b, -25.0, 25.0)
            p = expit(z)
            p = np.clip(p, 1e-15, 1.0 - 1e-15)
            
            bce = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
            l2 = (self.l2_reg / (2.0 * n_samples)) * np.sum(w ** 2)
            total_loss = bce + l2
            
            error = p - y
            grad_w = (X_scaled.T @ error) / n_samples + (self.l2_reg / n_samples) * w
            grad_b = np.mean(error)
            grad = np.append(grad_w, grad_b)
            return total_loss, grad

        init_params = np.zeros(n_features + 1, dtype=np.float64)
        res = minimize(loss_and_grad, init_params, jac=True, method='L-BFGS-B', options={'maxiter': 350, 'ftol': 1e-7})
        self.weights = res.x[:-1]
        self.bias = float(res.x[-1])
        self.is_fitted = True
        return self

    def predict_p_recovery(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X_scaled = self._standardize_transform(X)
        z = np.clip(X_scaled @ self.weights + self.bias, -25.0, 25.0)
        return expit(z).ravel()
