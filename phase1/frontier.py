"""The balance<->quality frontier.

Two curves over the (imbalance, router-score-distortion) plane:

  optimal_frontier  -- the *provably optimal* score retention at each imbalance
                       level, via the capacity-constrained LP dual (equality
                       token-degree k + inequality expert-capacity <= c*mk/n).
                       Each point carries an LP duality-gap certificate (relgap
                       ~ 0 == certified optimal). Sweeping c>=1 traces the bound.

  lambda_frontier   -- the practical knob: route on s - lambda*beta_QB, sweeping
                       lambda in [0,1] (this is MQB's lambda blend). A *method*
                       curve; its gap to optimal_frontier = the method's quality
                       inefficiency at a given balance level.

knee_point finds the elbow -> a principled balance strength.
"""
import numpy as np

from .metrics import topk_alloc, vio, mean_regret
from .balancers import beta_qb_static


def dual_capacity(s, k, c, T=300, damp=1.0):
    """Optimal (alpha, beta) for max sum(x*s) s.t. row-degree=k, col<=c*mk/n.
    Alternating quantile dual (alpha free, beta>=0). damp=1.0 (no damping) +
    large T converges to a zero duality gap for c>~1.5; the c->1 corner is the
    hard case (the BIP-clip slows perfect balance, cf. Su article 6)."""
    m, n = s.shape
    q_row = 1.0 - k / n
    q_col = float(np.clip(1.0 - c * k / n, 0.0, 1.0))   # 1 - C/m, C = c*mk/n
    beta = np.zeros(n)
    for _ in range(T):
        alpha = np.quantile(s - beta, q_row, axis=1, keepdims=True)
        target = np.maximum(0.0, np.quantile(s - alpha, q_col, axis=0))
        beta = (1 - damp) * beta + damp * target
    alpha = np.quantile(s - beta, q_row, axis=1, keepdims=True)
    return alpha, beta


def duality_relgap(s, k, c, alpha, beta):
    """|D - P| / |P| for the capacity LP; ~0 certifies (alpha,beta) optimal."""
    m, n = s.shape
    C = c * m * k / n
    resid = s - alpha - beta
    D = float(np.maximum(0.0, resid).sum() + k * alpha.sum() + C * beta.sum())
    P = float(((resid > 0) * s).sum())
    return abs(D - P) / (abs(P) + 1e-12)


def optimal_frontier(s, k, caps=None, T=300):
    if caps is None:
        n = s.shape[1]
        c_max = n / k                       # beyond this, capacity is non-binding
        caps = np.concatenate([[1.0, 1.25, 1.5],
                               np.linspace(1.75, 4.0, 8),
                               np.linspace(4.5, min(7.0, c_max), 4),
                               [c_max]])
    pts = []
    for c in caps:
        alpha, beta = dual_capacity(s, k, float(c), T=T)
        x = topk_alloc(s - beta, k)
        v = vio(x)
        pts.append(dict(c=float(c), max_vio=v["max_vio"], avg_vio=v["avg_vio"],
                        mean_regret=mean_regret(x, s, k),
                        relgap=duality_relgap(s, k, float(c), alpha, beta)))
    return pts


def lambda_frontier(s, k, lambdas=None, beta_full=None):
    """Route on s - lambda*beta_full (beta_full defaults to QB-static full bias)."""
    if beta_full is None:
        beta_full = beta_qb_static(s, k)
    if lambdas is None:
        lambdas = np.linspace(0.0, 1.0, 21)
    pts = []
    for lam in lambdas:
        x = topk_alloc(s - lam * beta_full, k)
        v = vio(x)
        pts.append(dict(lam=float(lam), max_vio=v["max_vio"], avg_vio=v["avg_vio"],
                        mean_regret=mean_regret(x, s, k)))
    return pts


def knee_point(xs, ys):
    """Kneedle-style elbow: index of max perpendicular distance to the end-to-end
    chord, after min-max normalization (orientation-independent)."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    xn = (xs - xs.min()) / (np.ptp(xs) + 1e-12)
    yn = (ys - ys.min()) / (np.ptp(ys) + 1e-12)
    x0, y0, x1, y1 = xn[0], yn[0], xn[-1], yn[-1]
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy) + 1e-12
    dist = np.abs(dy * (xn - x0) - dx * (yn - y0)) / L
    return int(np.argmax(dist))


def interp_regret_at_vio(pts, target_vio):
    """Linear-interpolate mean_regret at a given max_vio along a frontier curve."""
    v = np.array([p["max_vio"] for p in pts])
    r = np.array([p["mean_regret"] for p in pts])
    order = np.argsort(v)
    return float(np.interp(target_vio, v[order], r[order]))
