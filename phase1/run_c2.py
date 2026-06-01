"""C2: aggregate vs running sequence balance.

Makes B3/B4 precise. For each method, report:
  - aggregate per-seq balance  (max_vio over the whole sequence, mean over seqs)
  - running balance            (max_vio over local windows of w tokens)
  - regret
A method can have great aggregate balance but poor running balance (CDB) -> it lets
sequence prefixes/stretches collapse while the per-sequence totals look balanced.

Run:  python3 -m phase1.run_c2
"""
import json
import os

import numpy as np

from .sequence import (sequence_topic, _topk_rows, window_vio, vio,
                       m_global_qb, m_perseq_qb, m_mqb, m_cb, m_cdb)

B, L, N, K = 256, 256, 64, 8
WINDOWS = [128, 64, 32]
RESULTS = os.path.join(os.path.dirname(__file__), "results")


def profile(shat, s, k):
    x = _topk_rows(shat, k)
    xf = _topk_rows(s, k)
    agg = np.mean([vio(x[b])["max_vio"] for b in range(x.shape[0])])
    regret = float((s * xf).sum() - (s * x).sum()) / (x.shape[0] * x.shape[1])
    run = {w: window_vio(x, w)[0] for w in WINDOWS}
    return dict(aggregate_vio=float(agg), regret=regret,
                **{f"run_w{w}": run[w] for w in WINDOWS})


def main():
    os.makedirs(RESULTS, exist_ok=True)
    s = sequence_topic(B, L, N, seed=0)
    methods = {
        "free": s,
        "global_qb": m_global_qb(s, K),
        "perseq_qb(oracle)": m_perseq_qb(s, K),
        "mqb(lam=1)": m_mqb(s, K, lam=1.0),
        "cb(default)": m_cb(s),
        "cdb(eta=.05)": m_cdb(s, K, eta=0.05),
    }
    res = {nm: profile(sh, s, K) for nm, sh in methods.items()}
    json.dump(res, open(os.path.join(RESULTS, "c2_running.json"), "w"), indent=2)

    print(f"\nC2: aggregate vs running balance  (B={B}, L={L}, n={N}, k={K})\n" + "=" * 78)
    hdr = f"  {'method':<20}{'aggregate':>11}" + "".join(f"{'run_w'+str(w):>9}" for w in WINDOWS) + f"{'regret':>10}"
    print(hdr)
    for nm, r in res.items():
        print(f"  {nm:<20}{r['aggregate_vio']:>11.3f}"
              + "".join(f"{r[f'run_w{w}']:>9.3f}" for w in WINDOWS)
              + f"{r['regret']:>10.4f}")
    print("\n  (lower vio = more balanced; 'aggregate' = whole-seq, 'run_wK' = local "
          "windows of K tokens)")
    print(f"\nsaved -> {RESULTS}/c2_running.json")


if __name__ == "__main__":
    main()
