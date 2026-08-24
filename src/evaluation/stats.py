import numpy as np
import scipy.stats as stats
from typing import List, Dict, Any

def holm_bonferroni_correction(p_values: List[float]) -> List[float]:
    m = len(p_values)
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]
    adj_p = np.zeros(m)
    current_max = 0.0
    for i, p in enumerate(sorted_p):
        step_adj = (m - i) * p
        current_max = max(current_max, step_adj)
        adj_p[i] = min(1.0, current_max)
    final_adj_p = np.zeros(m)
    final_adj_p[sorted_indices] = adj_p
    return [float(p) for p in final_adj_p]

def compute_roc_auc_exact(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    if n_pos == 0 or n_neg == 0: return 0.5
    ranks = stats.rankdata(y_prob, method='average')
    rank_sum_pos = np.sum(ranks[y_true == 1])
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))

def compute_ece_exact(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        b_low, b_high = bin_edges[i], bin_edges[i+1]
        mask = (y_prob >= b_low) & (y_prob <= b_high) if i == n_bins - 1 else (y_prob >= b_low) & (y_prob < b_high)
        count = int(np.sum(mask))
        if count > 0:
            mean_pred = float(np.mean(y_prob[mask]))
            empirical_acc = float(np.mean(y_true[mask]))
            ece += (count / len(y_true)) * abs(mean_pred - empirical_acc)
    return float(ece)
