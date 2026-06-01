"""Diagnostic: where along the sequence do causal methods place their balancing
distortion? Tests the hypothesis that CDB (and causal per-token bias generally)
lets sequence PREFIXES route near-freely and concentrates correction on later
tokens -> good aggregate per-seq balance but poor prefix balance.

For each method, split each sequence into Q quarters and report, per quarter:
  - local max_vio  (balance among the tokens in that quarter, per-seq, averaged)
  - regret/token   (router score given up in that quarter)
"""
import numpy as np

from .sequence import (sequence_topic, _topk_rows, m_perseq_qb, m_mqb, m_cb, m_cdb)
from .metrics import vio

B, L, N, K = 256, 256, 64, 8
Q = 4


def quarter_profile(shat, s, k, q=Q):
    x = _topk_rows(shat, k)
    xf = _topk_rows(s, k)
    edges = np.linspace(0, L, q + 1, dtype=int)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        xx = x[:, a:b, :]
        loc_vio = np.mean([vio(xx[i])["max_vio"] for i in range(B)])
        reg = float((s[:, a:b, :] * xf[:, a:b, :]).sum()
                    - (s[:, a:b, :] * xx).sum()) / (B * (b - a))
        rows.append((loc_vio, reg))
    return rows


if __name__ == "__main__":
    s = sequence_topic(B, L, N, seed=0)
    methods = {
        "perseq_qb(oracle)": m_perseq_qb(s, K),
        "mqb(lam=1)": m_mqb(s, K, lam=1.0),
        "cb(default)": m_cb(s),
        "cdb(eta=.05)": m_cdb(s, K, eta=0.05),
    }
    print(f"\nPrefix->suffix distortion profile (B={B}, L={L}, n={N}, k={K}, "
          f"{Q} quarters)\n" + "=" * 72)
    for nm, shat in methods.items():
        prof = quarter_profile(shat, s, K)
        print(f"\n[{nm}]")
        print("   quarter:      " + "".join(f"{i+1:>10}" for i in range(Q)))
        print("   local max_vio:" + "".join(f"{lv:>10.3f}" for lv, _ in prof))
        print("   regret/token: " + "".join(f"{rg:>10.4f}" for _, rg in prof))
