"""Phase-1 Part A: partial-balance knobs.

Three ways to trade balance for quality, all starting from the full QB bias:
  - lambda-scale  : s - lambda*beta_QB           (dense shrink; current practice)
  - sparsify      : keep top-r of beta_QB, zero rest (cheap sparse; no re-solve)
  - capacity dual : s - beta(c)                   (re-solve dual; certified optimal)

Question: does cheap sparsification recover the optimal frontier that dense
lambda-scaling misses? Reuses the cached optimal/lambda frontiers from
phase1_global.json (no slow dual re-solve).

Run:  python3 -m phase1.run_partial
"""
import json
import os

import numpy as np

from . import distributions as dist
from .metrics import topk_alloc, vio, mean_regret
from .balancers import beta_qb_static, beta_sparsify
from .frontier import interp_regret_at_vio

M, N, K = 20000, 64, 8
SCEN = ["expert_biased", "first_layer_extreme"]
RESULTS = os.path.join(os.path.dirname(__file__), "results")


def sparsify_frontier(s, k, beta_full, keeps=None):
    if keeps is None:
        keeps = np.linspace(0.0, 1.0, 33)
    pts = []
    for kf in keeps:
        b = beta_sparsify(beta_full, kf)
        x = topk_alloc(s - b, k)
        v = vio(x)
        pts.append(dict(keep=float(kf), max_vio=v["max_vio"],
                        mean_regret=mean_regret(x, s, k)))
    return pts


def main():
    cached = json.load(open(os.path.join(RESULTS, "phase1_global.json")))
    out = {}
    print(f"\nPhase-1 Part A: partial-balance knobs  (m={M}, n={N}, k={K})\n" + "=" * 74)
    for name in SCEN:
        s = dist.make(name, M, N, seed=0)
        bfull = beta_qb_static(s, k=K)
        opt = cached[name]["optimal_frontier"]
        lam = cached[name]["lambda_frontier"]
        spr = sparsify_frontier(s, K, bfull)
        out[name] = dict(sparsify_frontier=spr)

        free_vio = cached[name]["points"]["topk_free"]["max_vio"]
        print(f"\n[{name}]  (regret vs certified-optimal at matched max_vio)")
        print(f"  {'max_vio':>9}{'optimal':>10}{'sparsify':>10}{'lambda':>10}"
              f"{'  spars/opt':>11}{'  lam/opt':>10}")
        for frac in [0.1, 0.25, 0.5, 0.75]:
            tv = frac * free_vio
            ro = interp_regret_at_vio(opt, tv)
            rs = interp_regret_at_vio(spr, tv)
            rl = interp_regret_at_vio(lam, tv)
            print(f"  {tv:>9.3f}{ro:>10.4f}{rs:>10.4f}{rl:>10.4f}"
                  f"{rs/(ro+1e-12):>11.2f}{rl/(ro+1e-12):>10.2f}")

    # save sparsify curves
    with open(os.path.join(RESULTS, "partial_sparsify.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {RESULTS}/partial_sparsify.json")


if __name__ == "__main__":
    main()
