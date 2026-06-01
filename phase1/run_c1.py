"""C1 validation: does online Partial-QB land on the certified-optimal frontier,
and beat online lambda-scaling at matched balance?

Streams resampled minibatches from a fixed score pool, runs each balancer online
(no-leak: route with old beta, EMA-update after), then evaluates the converged beta
on the full pool. Compares to the static optimal capacity frontier.

Run:  python3 -m phase1.run_c1
"""
import json
import os

import numpy as np

from . import distributions as dist
from .metrics import topk_alloc, vio, mean_regret
from .partial_qb import PartialQB, LambdaQB, capacity_bias

M, N, K = 20000, 64, 8
STEPS, BATCH = 250, 4096
RESULTS = os.path.join(os.path.dirname(__file__), "results")


def stream(balancer, s_pool, steps=STEPS, batch=BATCH, seed=1):
    g = np.random.default_rng(seed)
    m = s_pool.shape[0]
    for _ in range(steps):
        idx = g.integers(0, m, size=batch)
        balancer.step(s_pool[idx])
    return balancer


def evaluate(beta, s, k):
    x = topk_alloc(s - beta, k)
    return vio(x)["max_vio"], mean_regret(x, s, k)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    out = {}
    for scen in ["expert_biased", "first_layer_extreme"]:
        s = dist.make(scen, M, N, seed=0)
        # online Partial-QB across capacity targets
        pqb = []
        for c in [1.0, 1.5, 2.0, 3.0, 4.0]:
            b = stream(PartialQB(N, K, c=c, ema=0.9, inner_T=3), s).beta
            mv, rg = evaluate(b, s, K)
            pqb.append(dict(c=c, max_vio=mv, regret=rg))
        # online lambda-scaling across lambda
        lqb = []
        for lam in [1.0, 0.85, 0.7, 0.5, 0.3]:
            b = stream(LambdaQB(N, K, lam=lam, ema=0.9, inner_T=3), s)
            beta = lam * b.beta_full
            mv, rg = evaluate(beta, s, K)
            lqb.append(dict(lam=lam, max_vio=mv, regret=rg))
        # static optimal reference at the Partial-QB max_vios
        opt = []
        for p in pqb:
            b = capacity_bias(s, K, p["c"], T=40)
            mv, rg = evaluate(b, s, K)
            opt.append(dict(c=p["c"], max_vio=mv, regret=rg))
        out[scen] = dict(partial_qb=pqb, lambda_qb=lqb, optimal=opt)

        print(f"\n[{scen}]  online Partial-QB vs online lambda vs static-optimal")
        print(f"  {'c':>5}{'pqb_vio':>10}{'pqb_reg':>10}{'opt_vio':>10}"
              f"{'opt_reg':>10}   (lambda curve below)")
        for p, o in zip(pqb, opt):
            print(f"  {p['c']:>5.1f}{p['max_vio']:>10.4f}{p['regret']:>10.4f}"
                  f"{o['max_vio']:>10.4f}{o['regret']:>10.4f}")
        print(f"  {'lam':>5}{'lqb_vio':>10}{'lqb_reg':>10}")
        for l in lqb:
            print(f"  {l['lam']:>5.2f}{l['max_vio']:>10.4f}{l['regret']:>10.4f}")

    json.dump(out, open(os.path.join(RESULTS, "c1_online.json"), "w"), indent=2)
    print(f"\nsaved -> {RESULTS}/c1_online.json")


if __name__ == "__main__":
    main()
