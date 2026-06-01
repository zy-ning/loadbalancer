"""C1 — Partial QB: capacity-targeted partial balancing as a deployable online method.

This is QB (Su, article 6/7) generalized from c=1 (perfect balance) to c>=1
(deliberate *partial* balance). The optimal bias for "each expert <= c*mk/n" is the
capacity-c LP dual (alternating quantile) — sparse (only overloaded experts biased)
and certified Pareto-optimal (Phase-1 Part A). Strictly better than scaling the full
QB bias by lambda (the common knob), at ~the same cost as QB.

Online recipe mirrors QB: decide routing with the OLD beta, then EMA-update beta from
the current batch (no information leak). A target-max_vio controller adapts c.
"""
import numpy as np

from .metrics import topk_alloc, vio, mean_regret


def capacity_bias(s, k, c, T=8):
    """Capacity-c dual bias (subtract convention). c=1 -> full balance (=QB)."""
    m, n = s.shape
    q_row = 1.0 - k / n
    q_col = float(np.clip(1.0 - c * k / n, 0.0, 1.0))
    beta = np.zeros(n)
    for _ in range(T):
        alpha = np.quantile(s - beta, q_row, axis=1, keepdims=True)
        beta = np.maximum(0.0, np.quantile(s - alpha, q_col, axis=0))
    return beta


class PartialQB:
    """Online capacity-targeted balancer.

    knob = capacity factor c (>=1): c=1 perfect balance, larger c = looser/cheaper.
    Optionally pass target_vio to auto-adapt c by a feedback controller.
    """

    def __init__(self, n, k, c=1.0, ema=0.9, inner_T=3, target_vio=None,
                 ctrl_lr=0.1):
        self.n, self.k = n, k
        self.c = float(c)
        self.ema = ema
        self.inner_T = inner_T
        self.target_vio = target_vio
        self.ctrl_lr = ctrl_lr
        self.beta = np.zeros(n)

    def route(self, s):
        """Routing decision with the CURRENT (old) beta."""
        return topk_alloc(s - self.beta, self.k)

    def update(self, s, realized_max_vio=None):
        """EMA-update beta toward the capacity-c dual on this batch (call AFTER route)."""
        if self.target_vio is not None and realized_max_vio is not None:
            # tighten (lower c) if too imbalanced, loosen otherwise; c>=1
            self.c = max(1.0, self.c - self.ctrl_lr * (realized_max_vio - self.target_vio))
        b = capacity_bias(s, self.k, self.c, T=self.inner_T)
        self.beta = self.ema * self.beta + (1 - self.ema) * b

    def step(self, s):
        """Route with old beta, then update. Returns the allocation."""
        x = self.route(s)
        self.update(s, realized_max_vio=vio(x)["max_vio"])
        return x


class LambdaQB:
    """Baseline online balancer: scale the FULL QB bias by lambda (the common knob)."""

    def __init__(self, n, k, lam=1.0, ema=0.9, inner_T=3):
        self.n, self.k, self.lam, self.ema, self.inner_T = n, k, lam, ema, inner_T
        self.beta_full = np.zeros(n)

    def route(self, s):
        return topk_alloc(s - self.lam * self.beta_full, self.k)

    def update(self, s):
        b = capacity_bias(s, self.k, 1.0, T=self.inner_T)   # full QB bias
        self.beta_full = self.ema * self.beta_full + (1 - self.ema) * b

    def step(self, s):
        x = self.route(s)
        self.update(s)
        return x
