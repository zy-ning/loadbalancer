"""Load-balancing methods, all in the subtract-bias convention.

Each returns a bias beta in R^n; routing is top-k(s - beta) (static) or
(s - beta > 0) (dynamic). All are *global* (one bias vector for the whole token
set) -- sequence-level methods (MQB/CB/CDB) live in sequence_balancers.py (P3).
"""
import numpy as np

from .metrics import topk_alloc, loads


# --- QB family (Su, articles 6 & 7): bias = (1-k/n) quantile, no learning rate --

def beta_qb_dynamic(s, k):
    """Article 7: one-step closed form. beta_j = (1-k/n)-quantile of column j.
    Optimal bias for the dynamic-activation objective (each expert ~ mk/n)."""
    n = s.shape[1]
    return np.quantile(s, 1.0 - k / n, axis=0)


def beta_qb_static(s, k, T=8):
    """Article 6: alternating quantile for the top-k objective.
    alpha_i = (1-k/n)-quantile over experts; beta_j = (1-k/n)-quantile over tokens."""
    m, n = s.shape
    beta = np.zeros(n)
    q = 1.0 - k / n
    for _ in range(T):
        alpha = np.quantile(s - beta, q, axis=1, keepdims=True)   # (m,1)
        beta = np.quantile(s - alpha, q, axis=0)                  # (n,)
    return beta


# --- Loss-Free (DeepSeek, article 3): hand-crafted bias update -----------------

def beta_loss_free(s, k, gamma=0.01, steps=3000, batch=4096, update="rms",
                   seed=0):
    """Simulate online Loss-Free bias training by streaming resampled minibatches
    from the (fixed) score distribution s until beta converges.

    Subtract convention: select top-k(s - beta); if expert j is overloaded
    (F_j > 1/n) we *raise* beta_j. update in {'sign','rms'}.
    Order matters: select with current beta, then update (no info leak)."""
    g = np.random.default_rng(seed)
    m, n = s.shape
    beta = np.zeros(n)
    Q = 1.0 / n
    bs = min(batch, m)
    for _ in range(steps):
        idx = g.integers(0, m, size=bs)
        sb = s[idx]
        x = topk_alloc(sb - beta, k)        # decide with current beta
        f = loads(x)
        f = f / f.sum()                     # current load distribution F
        d = f - Q
        if update == "sign":
            beta = beta + gamma * np.sign(d)
        elif update == "rms":
            rms = np.sqrt((d * d).mean()) + 1e-12
            beta = beta + gamma * d / rms
        else:
            raise ValueError(update)
        beta -= beta.mean()                 # remove the redundant DoF
    return beta


def loss_free_trace(s, k, gamma=0.01, steps=3000, batch=4096, update="rms",
                    seed=0, eval_every=25):
    """Same as beta_loss_free but also returns the MaxVio-vs-step trace (on the
    held-out full matrix) for convergence-speed comparison (reproduces Su's
    first-layer MaxVio plots)."""
    from .metrics import vio
    g = np.random.default_rng(seed)
    m, n = s.shape
    beta = np.zeros(n)
    Q = 1.0 / n
    bs = min(batch, m)
    trace = []
    for t in range(steps):
        idx = g.integers(0, m, size=bs)
        sb = s[idx]
        x = topk_alloc(sb - beta, k)
        f = loads(x); f = f / f.sum()
        d = f - Q
        if update == "sign":
            beta = beta + gamma * np.sign(d)
        else:
            rms = np.sqrt((d * d).mean()) + 1e-12
            beta = beta + gamma * d / rms
        beta -= beta.mean()
        if t % eval_every == 0:
            trace.append((t, vio(topk_alloc(s - beta, k))["max_vio"]))
    return beta, trace


# --- registry of named global operating points --------------------------------

def beta_sparsify(beta_full, keep_frac):
    """Cheap sparse partial balance: keep only the largest `keep_frac` of the QB
    bias (the most-overloaded experts), zero the rest. No dual re-solve.
    Centered at the median so 'zero' == the neutral (constant-shift-invariant) level.
    keep_frac=1 -> full QB; keep_frac=0 -> free top-k."""
    b = beta_full - np.median(beta_full)
    n = len(b)
    nkeep = int(round(keep_frac * n))
    if nkeep <= 0:
        return np.zeros_like(b)
    if nkeep >= n:
        return b
    thr = np.sort(b)[::-1][nkeep - 1]      # nkeep-th largest value
    return np.where(b >= thr, b, 0.0)


def named_betas(s, k):
    """Return {name: beta} for the standard global methods."""
    return {
        "loss_free_sign": beta_loss_free(s, k, update="sign"),
        "loss_free_rms": beta_loss_free(s, k, update="rms"),
        "qb_static": beta_qb_static(s, k),
        "qb_dynamic": beta_qb_dynamic(s, k),
    }
