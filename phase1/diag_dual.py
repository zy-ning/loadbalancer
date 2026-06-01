"""Diagnostic: certify the capacity-constrained dual is (near-)optimal via the
LP duality gap, and check convergence vs iterations / damping.

Capacity LP:  max sum x_ij s_ij  s.t. sum_j x_ij = k, sum_i x_ij <= C, x in [0,1].
Dual obj:     D(a,b) = sum_ij max(0, s_ij - a_i - b_j) + k*sum a_i + C*sum b_j,  b>=0
Primal(x*):   P = sum_ij s_ij * 1{s_ij - a_i - b_j > 0}
At optimum P == D (gap 0). Small relative gap => dual b is optimal => the frontier
point routed on s-b is the true score-vs-balance optimum.
"""
import numpy as np
from . import distributions as dist
from .metrics import topk_alloc, vio, mean_regret


def dual_capacity(s, k, c, T, damp):
    m, n = s.shape
    q_row = 1.0 - k / n
    q_col = float(np.clip(1.0 - c * k / n, 0.0, 1.0))
    beta = np.zeros(n)
    for _ in range(T):
        alpha = np.quantile(s - beta, q_row, axis=1, keepdims=True)
        target = np.maximum(0.0, np.quantile(s - alpha, q_col, axis=0))
        beta = (1 - damp) * beta + damp * target
    alpha = np.quantile(s - beta, q_row, axis=1, keepdims=True)
    return alpha, beta


def gap(s, k, c, alpha, beta):
    m, n = s.shape
    C = c * m * k / n
    resid = s - alpha - beta
    D = np.maximum(0.0, resid).sum() + k * alpha.sum() + C * beta.sum()
    xstar = resid > 0
    P = float((xstar * s).sum())
    return D, P, (D - P), xstar.sum(1).mean()  # last = avg degree of x* (should ~k)


if __name__ == "__main__":
    s = dist.make("expert_biased", 20000, 64, seed=0)
    k = 8
    print(f"{'c':>5}{'T':>5}{'damp':>6}{'max_vio':>10}{'regret':>10}"
          f"{'relgap':>10}{'deg*':>7}")
    for c in [1.0, 1.5, 2.0, 3.0]:
        for (T, damp) in [(40, 0.5), (150, 1.0), (300, 1.0)]:
            a, b = dual_capacity(s, k, c, T, damp)
            D, P, g, deg = gap(s, k, c, a, b)
            x = topk_alloc(s - b, k)
            v = vio(x)["max_vio"]
            r = mean_regret(x, s, k)
            print(f"{c:>5.1f}{T:>5}{damp:>6.1f}{v:>10.4f}{r:>10.4f}"
                  f"{g/abs(P):>10.2e}{deg:>7.2f}")
