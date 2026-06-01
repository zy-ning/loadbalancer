# Phase 1 — The Price of Balance in MoE Load Balancing (toy-harness report)

**One line.** Balancing MoE routing has a *quality cost* that is computable without training
(router-score "regret" = the LP-dual gap), and viewing balancing through this lens shows that
(i) the standard partial-balance knob (λ-scaling the bias) is 1.5–5× Pareto-suboptimal and the
fix is ~free, and (ii) "sequence-level balance" is two different things (aggregate vs running)
that the literature conflates — which flips the ranking of the published causal methods.

All results are from a pure-numpy harness on synthetic router scores (`phase1/`,
data in `phase1/results/`). They motivate two concrete contributions to test on real MoE
training (Phase 2), and stand on a falsifiable central hypothesis.

---

## Setup & metrics

Router scores `s ∈ R^{m×n}` (m tokens, n=64 experts, top-k=8). Three regimes: `uniform`
(symmetric), `expert_biased` (global skew), `first_layer_extreme` (heavy-tailed — the
pathological first-MoE-layer case). Two metrics:

- **MaxVio** — balance; max normalized expert-load deviation (0 = perfect).
- **regret** — *training-free quality-cost proxy*: mean per-token router score given up vs the
  unconstrained free top-k, `(S_free − S_method)/m`. Rationale: the optimal-allocation LP
  objective `Σ x·s` literally *is* router score retained, so the gap from free top-k is the
  router score sacrificed for balance.

The **optimal frontier** is the capacity-constrained LP (each token k experts, each expert
≤ c·mk/n), solved by the alternating-quantile dual and **certified by the LP duality gap**
(relgap ≈ 0 ⇒ provably Pareto-optimal). Sweeping the capacity factor c≥1 traces it.

---

## Part 1 — The price of balance (global)

![global frontier — expert_biased](../phase1/results/figs/global_frontier_expert_biased.svg)
![global frontier — first_layer_extreme](../phase1/results/figs/global_frontier_first_layer_extreme.svg)

1. **The price of *perfect* balance is scenario-dependent — ~5 orders.** Regret to fully
   balance: 0.0006 (uniform) / 9.27 (expert_biased) / 43.1 (first_layer_extreme). The cost
   scales with how skewed the router intrinsically is; the first-layer case pays the most.
2. **At full balance the method barely affects quality.** All full-balance methods (Loss-Free
   sign/rms, QB static/dynamic) land at ~the same regret; they differ in *tightness*
   (qb_static max_vio 0.0016 ≪ loss_free ~0.05) and speed. The constraint, not the algorithm,
   sets the quality cost.
3. **Headline: λ-scaling is Pareto-suboptimal.** Routing on `s − λ·β_QB` (MQB's blend, the
   generic "dial down balance" knob) costs **1.5–5.4×** more regret than the certified optimum
   at matched balance — and the gap is *largest in the loose-balance regime* (Su's no-loss-drop
   λ≈0.3), i.e. exactly where you want to operate. See the red (λ) curve sitting well above the
   green (optimal) curve in the figures.
4. **Why: optimal partial balance is sparse.** At matched balance the optimal bias touches only
   the overloaded experts (17/64), while λ-scaling biases all 64 at 4× the magnitude — uselessly
   distorting experts that were already fine. That sparse-vs-dense difference *is* the gap.

---

## Part 2 (Contribution C1) — Capacity-targeted partial balancing

Finding 4 says: don't scale the bias, **re-target the capacity**. Part A showed the cheap
shortcuts both fail — λ-scaling is too *broad*; naive sparsification (keep top-r at full
magnitude) is too *strong* (up to 56× worse at loose balance, the orange curve). The optimal
partial bias is sparse **and** reduced-magnitude — specifically the capacity-c dual.

**C1 = Partial-QB:** QB generalized from c=1 (perfect balance) to c≥1 (deliberate partial
balance). Same no-leak online recipe as QB (decide with old β, EMA-update after), same cost,
with a capacity knob (or a target-MaxVio controller). `phase1/partial_qb.py`.

![C1 online — first_layer_extreme](../phase1/results/figs/c1_online_first_layer_extreme.svg)

**Validated online** (`run_c1.py`): streamed Partial-QB lands on the certified-optimal frontier
(blue ≈ dashed-green) and beats online λ-scaling (red) by 1.4–2.1× at matched balance. Bonus:
in the extreme case **λ-scaling has almost no usable middle range** (MaxVio jumps 1.2→5.0 as
λ goes 1.0→0.85), while the capacity knob gives smooth control — Partial-QB is both optimal and
better-conditioned.

---

## Part 3 (Contribution C2) — Aggregate vs running sequence balance

On topic-skewed sequences (each sequence prefers a few experts), global balancing does nothing
for per-sequence balance (seq MaxVio 6.84 ≈ free 6.85) — confirming why sequence methods exist.
We place Su **MQB** and Chang **CB/CDB** on the frontier vs a per-sequence optimal oracle.

**The aggregate ranking matches Chang (CDB ≫ CB ≈ MQB)** — but it is misleading. CDB's bias
grows along the sequence, so it routes prefixes ~freely and dumps all correction on late tokens:

![where distortion lands — vio](../phase1/results/figs/cdb_profile_vio.svg)
![where distortion lands — regret](../phase1/results/figs/cdb_profile_regret.svg)

CDB's prefix (quarter 1) stays near-collapsed (local MaxVio 2.88) while its suffix is balanced;
the oracle and MQB apply ~uniform correction at every position. Measuring balance over *local
windows* instead of the whole sequence makes this precise:

![aggregate vs running balance](../phase1/results/figs/c2_running.svg)

| method | aggregate | run w=64 | run w=32 | regret | local/agg |
|---|---|---|---|---|---|
| perseq_qb (oracle) | 1.43 | 1.50 | 1.67 | 2.24 | 1.17 |
| **mqb (λ=1)** | 2.82 | 2.86 | 2.93 | 2.14 | **1.04** (honest local balance) |
| cb (default) | 1.25 | 1.55 | 1.87 | 2.04 | 1.50 |
| **cdb (η=.05)** | **1.32** | 1.81 | 2.21 | **0.42** | **1.67** (fake-local) |

**The ranking flips with the metric.** By *aggregate* balance + regret, CDB wins (cheapest,
tightest) — Chang's result. By *running* balance, MQB and the oracle win and CDB degrades 67%
locally. The literature reports only aggregate, so it systematically flatters CDB.

**C2 = the distinction itself, plus its consequence.** *Aggregate* sequence balance (per-expert
totals over the whole sequence; allows prefix collapse) and *running* balance (balanced at every
window; the real "don't collapse to a small model" goal) are different objectives. Which one
actually helps model quality is the open question for Phase 2.

---

## What Phase 2 must answer

The whole framework rests on one **falsifiable central hypothesis**: *LM-loss degradation is
(approximately) monotone in router-score regret.* If true, the cheap regret frontier predicts
the expensive quality frontier, and:

1. **(C1)** Partial-QB at a target capacity should beat λ-scaled MQB/Loss-Free at matched
   balance on real LM loss — and the frontier "knee" should give a principled balance strength
   (auto-capacity), replacing hand-tuned λ.
2. **(C2)** Running balance (MQB) vs aggregate balance (CDB) at matched regret: does prefix
   collapse actually hurt LM quality? If yes, the aggregate-only metric is dangerous and MQB-type
   uniform balance is preferable; if no, CDB's cheapness is a real win.

Phase 2 = small real MoE, **fixed top-k**, on the 4×GB200 / 8×H200 server.

---

## Caveats

- Synthetic scores; regret is a proxy, not LM loss (the hypothesis Phase 2 tests). `uniform` is
  degenerate (balance ≈ free).
- The optimal/oracle dual is under-converged only at the perfectly-balanced corner (c→1; the
  known BIP-clip-slow corner). All efficiency comparisons sit in the certified region.
- Sequence experiments use a single topic-skew level; sweep in Phase 2.

## Reproduce

```
python3 -m phase1.run_global      # Part 1 frontier + named methods
python3 -m phase1.run_partial     # Part A partial-balance knobs (uses cached optimal)
python3 -m phase1.run_c1          # C1 online Partial-QB validation
python3 -m phase1.run_sequence    # Part B sequence methods
python3 -m phase1.run_c2          # C2 aggregate vs running
python3 -m phase1.diag_dual       # duality-gap certification
python3 -m phase1.generate_figs   # all SVG figures -> results/figs/
```
