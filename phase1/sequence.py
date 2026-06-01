"""Phase-1 Part B: sequence-level balancing methods on the frontier.

Score tensor s in [0,1]^{B x L x n} (B sequences, length L, n experts), sigmoid-
activated. Sequences are *topic-skewed*: each has its own per-expert preference so
within a sequence a few experts dominate -> global balance != sequence balance
(the regime where sequence-level balancing matters).

Methods (each maps s -> corrected score shat; route = per-token top-k of shat):
  free            : shat = s
  global_qb       : subtract the global (1-k/n)-quantile bias
  perseq_qb       : subtract the per-sequence quantile bias  (= non-causal Expert
                    Choice within a sequence; the optimal-sequence-balance ORACLE)
  mqb (Su)        : causal histogram-EMA quantile bias per token
  cb  (Chang)     : causal EMA pressure  p_t=gamma p_{t-1}+s_{t-1}; shat=s-lam*p
  cdb (Chang)     : causal dual RNN  beta += eta*(f_{t-1}-1/n); shat=s-beta

Metrics: global MaxVio, per-sequence MaxVio (mean & p95 tail), mean per-token
regret vs free top-k.
"""
import numpy as np

from .metrics import vio


# ---------- top-k helpers ----------

def _topk_rows(a, k):
    """a: (..., n) -> bool same shape, top-k along last axis."""
    n = a.shape[-1]
    if k >= n:
        return np.ones_like(a, dtype=bool)
    idx = np.argpartition(-a, k - 1, axis=-1)[..., :k]
    x = np.zeros_like(a, dtype=bool)
    np.put_along_axis(x, idx, True, axis=-1)
    return x


# ---------- data ----------

def sequence_topic(B, L, n, topic_skew=2.5, tok_noise=1.0, seed=0):
    g = np.random.default_rng(seed)
    topic = g.standard_normal((B, 1, n)) * topic_skew     # per-seq expert preference
    noise = g.standard_normal((B, L, n)) * tok_noise
    logits = topic + noise
    return 1.0 / (1.0 + np.exp(-logits))                  # sigmoid -> [0,1]


# ---------- balancers (return shat = corrected score) ----------

def m_global_qb(s, k):
    B, L, n = s.shape
    beta = np.quantile(s.reshape(B * L, n), 1 - k / n, axis=0)
    return s - beta


def m_perseq_qb(s, k):
    """Non-causal per-sequence quantile (Expert-Choice-in-sequence) oracle."""
    n = s.shape[2]
    beta = np.quantile(s, 1 - k / n, axis=1, keepdims=True)   # (B,1,n)
    return s - beta


def perseq_capacity(s, k, c, T=15):
    """Per-sequence capacity dual -> optimal sequence-balance frontier (oracle).
    Returns shat = s - beta(c) per sequence."""
    B, L, n = s.shape
    q_row = 1 - k / n
    q_col = float(np.clip(1 - c * k / n, 0.0, 1.0))
    beta = np.zeros((B, 1, n))
    for _ in range(T):
        alpha = np.quantile(s - beta, q_row, axis=2, keepdims=True)   # (B,L,1)
        beta = np.maximum(0.0, np.quantile(s - alpha, q_col, axis=1, keepdims=True))
    return s - beta


def m_mqb(s, k, gamma=0.99, bins=100, lam=1.0):
    """Su MQB: causal histogram-EMA quantile bias."""
    B, L, n = s.shape
    q = 1 - k / n
    idx = np.clip((s * bins).astype(np.int64), 0, bins - 1)           # (B,L,n)
    hbar = np.zeros((B, n, bins))
    beta = np.empty((B, L, n))
    bb, nn = np.meshgrid(np.arange(B), np.arange(n), indexing="ij")
    for t in range(L):
        h = np.zeros((B, n, bins))
        h[bb, nn, idx[:, t, :]] = 1.0
        hbar = gamma * hbar + (1 - gamma) * h
        cdf = np.cumsum(hbar, axis=2)
        tot = cdf[:, :, -1:]
        mstar = np.argmax(cdf >= q * tot, axis=2)                     # (B,n)
        beta[:, t, :] = (mstar + 0.5) / bins
    return s - lam * beta


def m_cb(s, gamma=0.9, lam=None):
    """Chang CB: causal EMA pressure."""
    B, L, n = s.shape
    if lam is None:
        lam = 1 - gamma
    p = np.zeros((B, L, n))
    for t in range(1, L):
        p[:, t, :] = gamma * p[:, t - 1, :] + s[:, t - 1, :]
    return s - lam * p


def m_cdb(s, k, eta=0.05):
    """Chang CDB: causal dual RNN (top-k inside the loop)."""
    B, L, n = s.shape
    beta = np.zeros((B, n))
    shat = np.empty((B, L, n))
    inv_n = 1.0 / n
    for t in range(L):
        st = s[:, t, :] - beta
        shat[:, t, :] = st
        x = _topk_rows(st, k)
        f = x / k
        beta = beta + eta * (f - inv_n)
    return shat


# ---------- metrics ----------

def window_vio(x, w):
    """Running/local balance: max_vio over non-overlapping windows of w tokens,
    per sequence. Returns (mean, p95) over all (sequence, window) pairs.
    Aggregate seq balance can be good while running balance is bad (prefix collapse)."""
    B, L, n = x.shape
    nb = L // w
    vios = []
    for b in range(B):
        for wi in range(nb):
            seg = x[b, wi * w:(wi + 1) * w, :]
            vios.append(vio(seg)["max_vio"])
    vios = np.array(vios)
    return float(vios.mean()), float(np.percentile(vios, 95))


def seq_metrics(shat, s, k):
    B, L, n = shat.shape
    x = _topk_rows(shat, k)                       # routing from corrected score
    gv = vio(x.reshape(B * L, n))["max_vio"]      # global
    pv = np.array([vio(x[b])["max_vio"] for b in range(B)])   # per-seq
    xf = _topk_rows(s, k)
    regret = float((s * xf).sum() - (s * x).sum()) / (B * L)
    return dict(global_vio=float(gv), seq_vio_mean=float(pv.mean()),
                seq_vio_p95=float(np.percentile(pv, 95)),
                regret=regret, avg_active=float(x.sum() / (B * L)))
