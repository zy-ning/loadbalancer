"""Synthetic router-score distributions.

Each generator returns s in R^{m x n} of *router logits* (pre-activation).
Scenarios are chosen to span the regimes the literature stresses:

  - uniform            : ~symmetric logits; free top-k already near-balanced (easy)
  - expert_biased      : per-expert preference offsets -> global imbalance (typical)
  - first_layer_extreme: heavy-tailed expert bias -> a few experts dominate (the
                         pathological first-MoE-layer case QB/MQB target)
  - heterogeneous      : per-token temperature -> peaky(easy)/flat(hard) rows; for
                         the dynamic-k "harder tokens need more experts" probe
"""
import numpy as np


def _rng(seed):
    return np.random.default_rng(seed)


def uniform(m, n, seed=0):
    return _rng(seed).standard_normal((m, n))


def expert_biased(m, n, bias_scale=1.5, seed=0):
    g = _rng(seed)
    bias = g.standard_normal(n) * bias_scale
    return g.standard_normal((m, n)) + bias


def first_layer_extreme(m, n, alpha=1.3, seed=0):
    """Heavy-tailed per-expert bias: a handful of experts are hugely preferred."""
    g = _rng(seed)
    z = g.standard_normal(n)
    bias = np.sign(z) * (np.exp(np.abs(z) * alpha) - 1.0)  # heavy tail
    return g.standard_normal((m, n)) + bias


def heterogeneous(m, n, seed=0):
    """Per-token temperature. low temp -> peaky row (easy, few experts dominate);
    high temp -> flat row (hard, many experts comparable)."""
    g = _rng(seed)
    base = g.standard_normal((m, n))
    temp = g.uniform(0.3, 3.0, size=(m, 1))
    return base / temp


SCENARIOS = {
    "uniform": uniform,
    "expert_biased": expert_biased,
    "first_layer_extreme": first_layer_extreme,
    "heterogeneous": heterogeneous,
}


def make(scenario, m, n, seed=0):
    return SCENARIOS[scenario](m, n, seed=seed)


def apply_activation(s, kind="none"):
    if kind == "none":
        return s
    if kind == "sigmoid":
        return 1.0 / (1.0 + np.exp(-s))
    if kind == "softmax":
        z = s - s.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
    raise ValueError(f"unknown activation {kind!r}")
