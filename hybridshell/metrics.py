"""Classification, ranking and collapse-path metrics."""
from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, rankdata


def f1_score(y, yhat) -> float:
    y = np.asarray(y).astype(bool)
    yhat = np.asarray(yhat).astype(bool)
    tp = np.sum(y & yhat)
    fp = np.sum(~y & yhat)
    fn = np.sum(y & ~yhat)
    if tp == 0:
        return 0.0
    return float(2 * tp / (2 * tp + fp + fn))


def roc_auc(y, score) -> float:
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def failure_order_tau(stage_ref, stage_pred) -> float:
    """Kendall tau between two failure sequences over the members that fail
    in either; members that never fail are ranked last."""
    stage_ref = np.asarray(stage_ref)
    stage_pred = np.asarray(stage_pred)
    m = (stage_ref >= 0) | (stage_pred >= 0)
    if m.sum() == 0:
        return 1.0
    big = max(stage_ref.max(), stage_pred.max()) + 1
    a = np.where(stage_ref[m] >= 0, stage_ref[m], big)
    b = np.where(stage_pred[m] >= 0, stage_pred[m], big)
    if np.all(a == a[0]) or np.all(b == b[0]):
        return 1.0 if np.array_equal(a, b) else 0.0
    t = kendalltau(a, b).statistic
    return float(0.0 if np.isnan(t) else t)


def criticality(ri_values) -> np.ndarray:
    """Member criticality I_e of Equation (18)."""
    loss = 1.0 - np.asarray(ri_values, float)
    return loss / max(loss.max(), 1e-12)


def top_k_hit(ri_ref, ri_pred, k: int = 10) -> float:
    ri_ref = np.asarray(ri_ref)
    ri_pred = np.asarray(ri_pred)
    k = min(k, len(ri_ref))
    a = set(np.argsort(ri_ref, kind="stable")[:k])
    b = set(np.argsort(ri_pred, kind="stable")[:k])
    return len(a & b) / k
