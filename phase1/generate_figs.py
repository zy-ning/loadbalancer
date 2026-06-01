"""Generate Phase-1 figures (SVG, no matplotlib) into phase1/results/figs/.

Run:  python3 -m phase1.generate_figs
"""
import json
import os

from .plot_svg import LinePlot, BarPlot

RES = os.path.join(os.path.dirname(__file__), "results")
FIGS = os.path.join(RES, "figs")


def _load(name):
    return json.load(open(os.path.join(RES, name)))


def fig_global_frontier(scen):
    g = _load("phase1_global.json")[scen]
    sp = _load("partial_sparsify.json")[scen]["sparsify_frontier"]
    p = LinePlot(xlabel="max_vio (imbalance ->)", ylabel="mean regret (quality cost ->)",
                 title=f"Global frontier — {scen}")
    opt = g["optimal_frontier"]
    p.add([d["max_vio"] for d in opt], [d["mean_regret"] for d in opt],
          "optimal (capacity dual)", color="#2ca02c")
    p.add([d["max_vio"] for d in sp], [d["mean_regret"] for d in sp],
          "sparsify (top-r)", color="#ff7f0e")
    lam = g["lambda_frontier"]
    p.add([d["max_vio"] for d in lam], [d["mean_regret"] for d in lam],
          "lambda-scale", color="#d62728")
    return p.save(os.path.join(FIGS, f"global_frontier_{scen}.svg"))


def fig_c1_online(scen):
    c = _load("c1_online.json")[scen]
    p = LinePlot(xlabel="max_vio (imbalance ->)", ylabel="mean regret (quality cost ->)",
                 title=f"C1 online — {scen}")
    p.add([d["max_vio"] for d in c["optimal"]], [d["regret"] for d in c["optimal"]],
          "static optimal", color="#2ca02c", dash=True)
    p.add([d["max_vio"] for d in c["partial_qb"]], [d["regret"] for d in c["partial_qb"]],
          "Partial-QB (online)", color="#1f77b4")
    p.add([d["max_vio"] for d in c["lambda_qb"]], [d["regret"] for d in c["lambda_qb"]],
          "lambda-QB (online)", color="#d62728")
    return p.save(os.path.join(FIGS, f"c1_online_{scen}.svg"))


def fig_c2_running():
    r = _load("c2_running.json")
    methods = ["perseq_qb(oracle)", "mqb(lam=1)", "cb(default)", "cdb(eta=.05)"]
    b = BarPlot(ylabel="max_vio (lower = more balanced)",
                title="Sequence balance: aggregate vs running (local windows)")
    b.set_categories([m.replace("(", "\n(") for m in methods])
    b.add_group("aggregate (whole seq)", [r[m]["aggregate_vio"] for m in methods], "#1f77b4")
    b.add_group("running w=64", [r[m]["run_w64"] for m in methods], "#ff7f0e")
    b.add_group("running w=32", [r[m]["run_w32"] for m in methods], "#d62728")
    return b.save(os.path.join(FIGS, "c2_running.svg"))


def fig_cdb_profile():
    from .sequence import sequence_topic, m_perseq_qb, m_mqb, m_cdb
    from .diag_seq import quarter_profile, B, L, N, K
    s = sequence_topic(B, L, N, seed=0)
    series = {
        "perseq_qb (oracle)": (m_perseq_qb(s, K), "#2ca02c"),
        "mqb (lam=1)": (m_mqb(s, K, lam=1.0), "#1f77b4"),
        "cdb (eta=.05)": (m_cdb(s, K, eta=0.05), "#d62728"),
    }
    pv = LinePlot(xlabel="sequence quarter (1=prefix .. 4=suffix)",
                  ylabel="local max_vio", title="Where distortion lands (per-quarter balance)")
    pr = LinePlot(xlabel="sequence quarter (1=prefix .. 4=suffix)",
                  ylabel="regret / token", title="Where distortion lands (per-quarter regret)")
    for nm, (sh, col) in series.items():
        prof = quarter_profile(sh, s, K)
        xs = [1, 2, 3, 4]
        pv.add(xs, [lv for lv, _ in prof], nm, color=col)
        pr.add(xs, [rg for _, rg in prof], nm, color=col)
    return (pv.save(os.path.join(FIGS, "cdb_profile_vio.svg")),
            pr.save(os.path.join(FIGS, "cdb_profile_regret.svg")))


def main():
    os.makedirs(FIGS, exist_ok=True)
    paths = []
    for scen in ["expert_biased", "first_layer_extreme"]:
        paths.append(fig_global_frontier(scen))
        paths.append(fig_c1_online(scen))
    paths.append(fig_c2_running())
    paths += list(fig_cdb_profile())
    print("Generated figures:")
    for p in paths:
        print("  ", os.path.relpath(p, os.path.dirname(__file__)))


if __name__ == "__main__":
    main()
