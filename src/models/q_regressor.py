import numpy as np
import time
from typing import Dict, Tuple, List, Any

# Let's test XGBoost Regressor for Q-value regression
class XGBoostRegTreeNode:
    def __init__(self, depth=0):
        self.depth = depth
        self.is_leaf = False
        self.leaf_value = 0.0
        self.split_feature = None
        self.split_threshold = None
        self.left = None
        self.right = None

class XGBoostRegTree:
    def __init__(self, max_depth=4, min_child_weight=5.0, reg_lambda=1.0, reg_alpha=0.1):
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.root = None

    def _calc_leaf_weight(self, G, H):
        if self.reg_alpha > 0:
            if G > self.reg_alpha: G_reg = G - self.reg_alpha
            elif G < -self.reg_alpha: G_reg = G + self.reg_alpha
            else: G_reg = 0.0
        else: G_reg = G
        return -G_reg / (H + self.reg_lambda + 1e-10)

    def _calc_split_gain(self, G_L, H_L, G_R, H_R, G_tot, H_tot):
        score_L = (G_L ** 2) / (H_L + self.reg_lambda + 1e-10)
        score_R = (G_R ** 2) / (H_R + self.reg_lambda + 1e-10)
        score_tot = (G_tot ** 2) / (H_tot + self.reg_lambda + 1e-10)
        return 0.5 * (score_L + score_R - score_tot)

    def fit(self, X, g, h, col_indices=None):
        self.root = self._build_tree(X, g, h, depth=0, col_indices=col_indices)
        return self

    def _build_tree(self, X, g, h, depth, col_indices):
        node = XGBoostRegTreeNode(depth=depth)
        G_tot = np.sum(g)
        H_tot = np.sum(h)

        if depth >= self.max_depth or H_tot < self.min_child_weight or len(X) <= 6:
            node.is_leaf = True
            node.leaf_value = self._calc_leaf_weight(G_tot, H_tot)
            return node

        n_samples, n_features = X.shape
        best_gain = 0.0
        best_feat = None
        best_thresh = None

        cols_to_check = col_indices if col_indices is not None else range(n_features)

        for f in cols_to_check:
            x_col = X[:, f]
            if len(np.unique(x_col)) <= 1: continue
            thresholds = np.percentile(x_col, np.linspace(10, 90, 8))
            thresholds = np.unique(thresholds)

            for th in thresholds:
                left_mask = x_col <= th
                right_mask = ~left_mask

                H_L = np.sum(h[left_mask])
                H_R = np.sum(h[right_mask])
                if H_L < self.min_child_weight or H_R < self.min_child_weight: continue

                G_L = np.sum(g[left_mask])
                G_R = np.sum(g[right_mask])

                gain = self._calc_split_gain(G_L, H_L, G_R, H_R, G_tot, H_tot)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thresh = th

        if best_gain <= 1e-5 or best_feat is None:
            node.is_leaf = True
            node.leaf_value = self._calc_leaf_weight(G_tot, H_tot)
            return node

        node.split_feature = best_feat
        node.split_threshold = best_thresh
        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask
        node.left = self._build_tree(X[left_mask], g[left_mask], h[left_mask], depth + 1, col_indices)
        node.right = self._build_tree(X[right_mask], g[right_mask], h[right_mask], depth + 1, col_indices)
        return node

class FastCompiledRegTree:
    def __init__(self, node):
        self.tuple_tree = self._compile(node)

    def _compile(self, node):
        if node.is_leaf:
            return (node.leaf_value,)
        else:
            return (node.split_feature, node.split_threshold, self._compile(node.left), self._compile(node.right))

    def predict_row(self, x):
        curr = self.tuple_tree
        while len(curr) == 4:
            if x[curr[0]] <= curr[1]: curr = curr[2]
            else: curr = curr[3]
        return curr[0]

class XGBoostQRegressor:
    """
    XGBoost GBDT Regressor for Q-value estimation.
    Loss: 0.5 * (y_hat - y)^2  => gradient g = y_hat - y, hessian h = 1.0
    """
    def __init__(self, n_estimators=80, max_depth=4, learning_rate=0.1,
                 subsample=0.8, colsample_bytree=0.8, min_child_weight=5.0,
                 reg_lambda=1.0, reg_alpha=0.1, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.random_state = random_state
        self.trees = []
        self.compiled_trees = []
        self.base_score = 0.0
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBoostQRegressor":
        rng = np.random.RandomState(self.random_state)
        n_samples, n_features = X.shape
        self.base_score = float(np.mean(y))

        raw_preds = np.full(n_samples, self.base_score, dtype=np.float64)
        self.trees = []
        self.compiled_trees = []

        # Hessian is constant 1.0 for MSE regression
        h = np.ones(n_samples, dtype=np.float64)

        for i in range(self.n_estimators):
            # Gradient for MSE: y_hat - y
            g = raw_preds - y

            sample_idx = rng.choice(n_samples, size=int(self.subsample * n_samples), replace=False)
            col_idx = rng.choice(n_features, size=max(1, int(self.colsample_bytree * n_features)), replace=False)

            tree = XGBoostRegTree(
                max_depth=self.max_depth,
                min_child_weight=self.min_child_weight,
                reg_lambda=self.reg_lambda,
                reg_alpha=self.reg_alpha
            )
            tree.fit(X[sample_idx], g[sample_idx], h[sample_idx], col_indices=col_idx)

            comp_tree = FastCompiledRegTree(tree.root)
            tree_preds = np.array([comp_tree.predict_row(row) for row in X], dtype=np.float64)
            raw_preds += self.learning_rate * tree_preds
            self.trees.append(tree)
            self.compiled_trees.append(comp_tree)

        self.is_fitted = True
        return self

    def predict_q(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted: raise RuntimeError("Model not fitted")
        if X.ndim == 1: X = X.reshape(1, -1)
        n = len(X)
        preds = np.full(n, self.base_score, dtype=np.float64)
        for comp_tree in self.compiled_trees:
            for idx in range(n):
                preds[idx] += self.learning_rate * comp_tree.predict_row(X[idx])
        return preds

print("XGBoostQRegressor class defined.")
