"""Allocations and metrics.

Allocation x is a boolean m x n matrix (x[i,j] = token i activates expert j).

Two metric families:
  - balance:   MaxVio (max/min/avg normalized load deviation; 0 == perfect balance)
  - quality proxy: router-score retained vs the unconstrained free top-k allocation.
                   Primary measure = mean per-token regret (router score units, >=0).
"""
import numpy as np


def topk_alloc(s, k):
    """Boolean m x n with exactly k True per row (the top-k of each row)."""
    m, n = s.shape
    if k >= n:
        return np.ones_like(s, dtype=bool)
    idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
    x = np.zeros_like(s, dtype=bool)
    np.put_along_axis(x, idx, True, axis=1)
    return x


def threshold_alloc(s, beta):
    """Dynamic activation: activate where s - beta > 0 (variable count per row)."""
    return (s - beta) > 0


def loads(x):
    """Per-expert activation count (length n, float)."""
    return x.sum(axis=0).astype(float)


def vio(x):
    """Normalized load deviation. f_j = count_j / total * n - 1.
    max_vio>=0, -1<=min_vio<=0, avg_vio>=0; all 0 == perfectly balanced."""
    f = loads(x)
    tot = f.sum()
    n = x.shape[1]
    if tot == 0:
        return dict(max_vio=float("inf"), min_vio=-1.0, avg_vio=float("inf"))
    fn = f / tot * n - 1.0
    return dict(max_vio=float(fn.max()), min_vio=float(fn.min()),
                avg_vio=float(np.abs(fn).mean()))


def total_score(x, s):
    return float((x * s).sum())


def free_topk_score(s, k):
    return total_score(topk_alloc(s, k), s)


def mean_regret(x, s, k):
    """Mean per-token router-score given up vs the free (unconstrained) top-k.
    Defined for top-k allocations (k per row). >= 0; 0 == no distortion."""
    return (free_topk_score(s, k) - total_score(x, s)) / s.shape[0]


def avg_active(x):
    """Average number of activated experts per token (== k for top-k methods)."""
    return float(x.sum() / x.shape[0])


def summarize(x, s, k):
    out = vio(x)
    out["mean_regret"] = mean_regret(x, s, k)
    out["avg_active"] = avg_active(x)
    out["total_score"] = total_score(x, s)
    return out
