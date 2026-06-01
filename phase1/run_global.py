"""Phase-1 global experiment.

For each synthetic scenario:
  1. named-method operating points (top-k baseline, Loss-Free sign/rms, QB static/dynamic)
  2. the optimal capacity-constrained Pareto frontier (certified via LP duality gap)
  3. the lambda-frontier (route on s - lambda*beta_QB) + knees
  4. efficiency: at matched max_vio, optimal regret vs lambda-scaling regret (the
     quality cost of using the naive lambda knob instead of re-targeting capacity)
  5. a Loss-Free convergence trace (MaxVio vs step) vs QB's one-shot

Outputs CSV/JSON to phase1/results/ and prints a summary table.
Run:  python3 -m phase1.run_global
"""
import json
import os

import numpy as np

from . import distributions as dist
from .metrics import topk_alloc, summarize, vio
from .balancers import loss_free_trace, beta_qb_static, beta_qb_dynamic
from .frontier import (optimal_frontier, lambda_frontier, knee_point,
                       interp_regret_at_vio)

M, N, K = 20000, 64, 8
LF_STEPS = 1500
SCENARIOS = ["uniform", "expert_biased", "first_layer_extreme"]
RESULTS = os.path.join(os.path.dirname(__file__), "results")


def run_scenario(name, m=M, n=N, k=K, seed=0):
    s = dist.make(name, m, n, seed=seed)

    # 1. named operating points (subtract-bias convention: top-k(s - beta))
    pts = {"topk_free": summarize(topk_alloc(s, k), s, k)}
    b_sign, tr_sign = loss_free_trace(s, k, update="sign", steps=LF_STEPS)
    b_rms, tr_rms = loss_free_trace(s, k, update="rms", steps=LF_STEPS)
    pts["loss_free_sign"] = summarize(topk_alloc(s - b_sign, k), s, k)
    pts["loss_free_rms"] = summarize(topk_alloc(s - b_rms, k), s, k)
    b_qbs = beta_qb_static(s, k)
    pts["qb_static"] = summarize(topk_alloc(s - b_qbs, k), s, k)
    b_qbd = beta_qb_dynamic(s, k)
    pts["qb_dynamic"] = summarize(topk_alloc(s - b_qbd, k), s, k)

    # 2 + 3. frontiers
    opt = optimal_frontier(s, k)
    lam = lambda_frontier(s, k, beta_full=b_qbs)
    ok = knee_point([p["max_vio"] for p in opt], [p["mean_regret"] for p in opt])
    lk = knee_point([p["max_vio"] for p in lam], [p["mean_regret"] for p in lam])

    # 4. efficiency: lambda-scaling vs optimal at matched max_vio
    free_vio = pts["topk_free"]["max_vio"]
    eff = []
    for frac in [0.1, 0.25, 0.5, 0.75]:
        tv = frac * free_vio
        ro = interp_regret_at_vio(opt, tv)
        rl = interp_regret_at_vio(lam, tv)
        eff.append(dict(target_vio=tv, opt_regret=ro, lam_regret=rl,
                        ratio=rl / (ro + 1e-12)))

    return dict(scenario=name, m=m, n=n, k=k, points=pts,
                optimal_frontier=opt, lambda_frontier=lam,
                opt_knee=opt[ok], lam_knee=lam[lk],
                max_relgap=float(max(p["relgap"] for p in opt)),
                efficiency=eff,
                traces=dict(loss_free_sign=tr_sign, loss_free_rms=tr_rms,
                            qb_oneshot_max_vio=vio(topk_alloc(s - b_qbd, k))["max_vio"]))


def save_csv(path, header, rows):
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x)
                             for x in r) + "\n")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    allres, summary_rows = {}, []
    for name in SCENARIOS:
        res = run_scenario(name)
        allres[name] = res
        for mname, mv in res["points"].items():
            summary_rows.append([name, mname, mv["max_vio"], mv["min_vio"],
                                 mv["avg_vio"], mv["mean_regret"], mv["avg_active"]])
        fr_rows = [("optimal", p["c"], p["max_vio"], p["avg_vio"], p["mean_regret"],
                    p["relgap"]) for p in res["optimal_frontier"]]
        fr_rows += [("lambda", p["lam"], p["max_vio"], p["avg_vio"], p["mean_regret"],
                     0.0) for p in res["lambda_frontier"]]
        save_csv(os.path.join(RESULTS, f"frontier_{name}.csv"),
                 ["curve", "param", "max_vio", "avg_vio", "mean_regret", "relgap"],
                 fr_rows)

    save_csv(os.path.join(RESULTS, "global_summary.csv"),
             ["scenario", "method", "max_vio", "min_vio", "avg_vio",
              "mean_regret", "avg_active"], summary_rows)
    with open(os.path.join(RESULTS, "phase1_global.json"), "w") as f:
        json.dump(allres, f, indent=2)

    # ---- pretty print ----
    print(f"\nPhase-1 global  (m={M}, n={N}, k={K})\n" + "=" * 74)
    for name in SCENARIOS:
        res = allres[name]
        print(f"\n[{name}]   (optimal-frontier max duality relgap = "
              f"{res['max_relgap']:.1e})")
        print(f"  {'method':<16}{'max_vio':>10}{'min_vio':>10}"
              f"{'avg_vio':>10}{'mean_regret':>13}")
        for mname, mv in res["points"].items():
            print(f"  {mname:<16}{mv['max_vio']:>10.4f}{mv['min_vio']:>10.4f}"
                  f"{mv['avg_vio']:>10.4f}{mv['mean_regret']:>13.5f}")
        ok, lk = res["opt_knee"], res["lam_knee"]
        print(f"  knee(optimal): c={ok['c']:.2f}  max_vio={ok['max_vio']:.4f}  "
              f"regret={ok['mean_regret']:.5f}")
        print(f"  knee(lambda):  l={lk['lam']:.2f}  max_vio={lk['max_vio']:.4f}  "
              f"regret={lk['mean_regret']:.5f}")
        print(f"  efficiency (lambda-scaling vs certified-optimal, matched max_vio):")
        for e in res["efficiency"]:
            print(f"     @max_vio={e['target_vio']:.4f}: opt={e['opt_regret']:.5f} "
                  f"lambda={e['lam_regret']:.5f}  ->  {e['ratio']:.2f}x")
    print(f"\nsaved -> {RESULTS}/")


if __name__ == "__main__":
    main()
