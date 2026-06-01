"""Phase-1 Part B run: sequence-level methods on the (seq-imbalance, regret) frontier.

Question: do the published causal sequence methods (Su MQB, Chang CB/CDB) sit near
the per-sequence optimal frontier, or do they leave the same gap that global
lambda-scaling did? And how do they rank against each other?

Run:  python3 -m phase1.run_sequence
"""
import json
import os

import numpy as np

from .sequence import (sequence_topic, seq_metrics, perseq_capacity,
                       m_global_qb, m_perseq_qb, m_mqb, m_cb, m_cdb)

B, L, N, K = 256, 256, 64, 8
RESULTS = os.path.join(os.path.dirname(__file__), "results")


def interp_at(curve, xkey, ykey, xt):
    xs = np.array([p[xkey] for p in curve])
    ys = np.array([p[ykey] for p in curve])
    o = np.argsort(xs)
    return float(np.interp(xt, xs[o], ys[o]))


def main():
    os.makedirs(RESULTS, exist_ok=True)
    s = sequence_topic(B, L, N, seed=0)

    # ---- named operating points ----
    named = {}
    named["free"] = seq_metrics(s, s, K)
    named["global_qb"] = seq_metrics(m_global_qb(s, K), s, K)
    named["perseq_qb(oracle)"] = seq_metrics(m_perseq_qb(s, K), s, K)
    named["mqb(lam=1)"] = seq_metrics(m_mqb(s, K, lam=1.0), s, K)
    named["mqb(lam=.3)"] = seq_metrics(m_mqb(s, K, lam=0.3), s, K)
    named["cb(default)"] = seq_metrics(m_cb(s), s, K)
    named["cdb(eta=.05)"] = seq_metrics(m_cdb(s, K, eta=0.05), s, K)

    # ---- frontiers (strength sweeps) ----
    fr = {}
    fr["oracle"] = [dict(param=c, **seq_metrics(perseq_capacity(s, K, c, T=60), s, K))
                    for c in [1.0, 1.25, 1.5, 2.0, 3.0, 4.0]]
    fr["mqb"] = [dict(param=l, **seq_metrics(m_mqb(s, K, lam=l), s, K))
                 for l in [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]]
    fr["cb"] = [dict(param=l, **seq_metrics(m_cb(s, lam=l), s, K))
                for l in [0.05, 0.1, 0.2, 0.4, 0.8, 1.5]]
    fr["cdb"] = [dict(param=e, **seq_metrics(m_cdb(s, K, eta=e), s, K))
                 for e in [0.01, 0.02, 0.05, 0.1, 0.2]]

    json.dump(dict(named=named, frontiers=fr),
              open(os.path.join(RESULTS, "phase1_sequence.json"), "w"), indent=2)

    # ---- print ----
    print(f"\nPhase-1 Part B: sequence methods  (B={B}, L={L}, n={N}, k={K})\n" + "=" * 78)
    print(f"  {'method':<20}{'global_vio':>11}{'seq_vio_mean':>14}"
          f"{'seq_vio_p95':>13}{'regret':>11}")
    for nm, mv in named.items():
        print(f"  {nm:<20}{mv['global_vio']:>11.4f}{mv['seq_vio_mean']:>14.4f}"
              f"{mv['seq_vio_p95']:>13.4f}{mv['regret']:>11.5f}")

    # efficiency vs oracle at matched per-seq balance
    print(f"\n  regret vs per-seq-OPTIMAL oracle at matched seq_vio_mean:")
    print(f"  {'seq_vio':>9}{'oracle':>10}{'mqb':>10}{'cb':>10}{'cdb':>10}")
    sv_lo = min(p["seq_vio_mean"] for p in fr["oracle"])
    sv_hi = max(p["seq_vio_mean"] for p in fr["oracle"])
    for frac in [0.2, 0.4, 0.6, 0.8]:
        tv = sv_lo + frac * (sv_hi - sv_lo)
        ro = interp_at(fr["oracle"], "seq_vio_mean", "regret", tv)
        rm = interp_at(fr["mqb"], "seq_vio_mean", "regret", tv)
        rc = interp_at(fr["cb"], "seq_vio_mean", "regret", tv)
        rd = interp_at(fr["cdb"], "seq_vio_mean", "regret", tv)
        print(f"  {tv:>9.4f}{ro:>10.5f}{rm:>10.5f}{rc:>10.5f}{rd:>10.5f}")
    print(f"\nsaved -> {RESULTS}/phase1_sequence.json")


if __name__ == "__main__":
    main()
