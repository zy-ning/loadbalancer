# Phase 1 — Global balance↔quality frontier: findings

**Setup.** Synthetic router logits `s ∈ R^{m×n}`, m=20000 tokens, n=64 experts, k=8.
Three score regimes: `uniform` (symmetric, ~free to balance), `expert_biased` (per-expert
offsets → global imbalance), `first_layer_extreme` (heavy-tailed bias → the pathological
first-MoE-layer case QB/MQB target). No training.

**Metrics.**
- **MaxVio** — balance (max normalized load deviation; 0 = perfect). Also min/avg.
- **mean regret** — *quality-cost proxy*: per-token router score given up vs the
  unconstrained free top-k, `(S_free − S_method)/m`, in logit units. ≥0; 0 = no distortion.
  Justification: the LP objective `Σ x_{ij} s_{ij}` *is* router score retained; the gap from
  free top-k is the router score sacrificed for balance.

**Methods** (subtract-bias convention, select = `top-k(s − β)`): free top-k baseline,
Loss-Free SignSGD & RMS, QB static (alternating), QB dynamic (one-step quantile).
**Optimal frontier** = capacity-constrained LP dual (token-degree=k, expert ≤ c·mk/n),
swept over capacity factor c≥1, **certified by the LP duality gap** (relgap≈0 ⇒ provably
Pareto-optimal). Code: `phase1/`. Raw: `phase1/results/`.

---

## Finding 1 — The price of *perfect* balance is scenario-dependent, spanning ~5 orders.

Regret to reach near-perfect balance (qb_static, max_vio≈0.0016):

| scenario | regret to fully balance |
|---|---|
| uniform | **0.0006** (≈ free) |
| expert_biased | **9.27** |
| first_layer_extreme | **43.1** |

The quality cost of balancing scales with how intrinsically skewed the router wants to be.
When scores are symmetric, balance is essentially free; the pathological first-layer case
(exactly the one QB/MQB exist to fix) pays the most. → *Balance is not uniformly "cheap";
forcing it where the router is strongly opinionated is expensive.*

## Finding 2 — At full balance, the method barely affects quality; it affects tightness & speed.

All full-balance methods land at ~the same regret (expert_biased: loss_free_sign 9.24,
loss_free_rms 9.29, qb_static 9.27, qb_dynamic 9.27). They differ in **how tight** the balance
is: qb_static max_vio **0.0016** ≪ loss_free ~0.05. So QB reaches tighter balance at equal
quality ⇒ **QB (weakly) dominates Loss-Free** on the balance–quality plane (consistent with Su),
and qb_dynamic gives the lowest regret at moderate balance. At the perfectly-balanced corner,
*which* method you use is almost irrelevant to quality — the constraint sets the cost.

## Finding 3 (headline) — The practical λ-knob is Pareto-suboptimal, worst exactly where quality matters.

λ-scaling = route on `s − λ·β_QB` (MQB's blend, and the generic "dial down balance" knob).
Ratio of λ-scaling regret to **certified-optimal** regret at matched max_vio:

| scenario | @low vio | | | @high vio |
|---|---|---|---|---|
| expert_biased | 1.53× | 2.09× | 3.67× | **5.39×** |
| first_layer_extreme | 1.31× | 1.55× | 2.32× | **4.69×** |

The looser the balance you allow, the more wasteful λ-scaling becomes. **The quality-optimal
operating point is at loose balance** (Su found λ≈0.3, i.e. high residual imbalance, is the
no-loss-drop setting) — which is *exactly* where λ-scaling throws away the most router score
(3–5×). So the standard knob is most inefficient precisely in its intended operating regime.

## Finding 4 — Mechanism: optimal partial balance is SPARSE; λ-scaling is dense.

At matched max_vio = 1.39 (expert_biased):

| | experts biased | mean \|β\| | regret |
|---|---|---|---|
| **certified-optimal** (capacity c=2.39) | **17 / 64** | 0.235 | **1.99** |
| λ-scaling (λ=0.76) | **64 / 64** | 0.991 | 4.28 (2.15×) |

The optimal partial-balance bias penalizes **only the over-capacity experts** and leaves the
rest untouched. λ-scaling shrinks the *whole* QB bias vector, so it keeps penalizing experts
that were already within capacity — pure wasted routing distortion. **This is the entire gap.**

→ **Concrete proposal (carry to Phase 2): capacity-targeted (sparse) partial balancing** — pick
a target imbalance / capacity and re-solve the dual (biasing only overloaded experts) instead of
scaling the full bias. Predicted to recover the same balance at 1.5–5× less quality cost in the
loose-balance regime.

---

## Caveats / validity

- **Proxy, not loss.** Regret is a router-score proxy for quality, not LM loss. The central
  hypothesis (regret ⇒ LM-loss degradation) is what Phase 2 tests.
- **uniform is degenerate** (balance ≈ free; regrets at 1e-4 noise floor). Its efficiency ratios
  (<1) are coarse-c-grid interpolation artifacts — ignore.
- **Certification.** Optimal frontier relgap ≈ 0 except the c→1 perfectly-balanced corner
  (relgap up to 4.7% on first_layer) — the known BIP-clip slow corner (Su, article 6). All
  efficiency comparison points (c≥1.5) are certified optimal (relgap ~0; see `diag_dual.py`).
- Synthetic scores (i.i.d. tokens, no sequence structure). Real captured router scores = P5.
- Runtime ~2 min/scenario (T=300 dual); reduce T for faster iteration.

---

# Part A — partial-balance knobs (which knob traces the optimal frontier?)

Three ways to dial *partial* balance from the full QB bias (`phase1/run_partial.py`,
`results/partial_sparsify.json`). Regret vs certified-optimal at matched max_vio:

| scenario | knob | @tight | | | @loose |
|---|---|---|---|---|---|
| expert_biased | λ-scale (dense) | 1.53× | 2.09× | 3.67× | 5.39× |
| expert_biased | sparsify (top-r, full mag) | 1.06× | 2.19× | 10.95× | **56×** |
| first_layer | λ-scale | 1.31× | 1.55× | 2.32× | 4.69× |
| first_layer | sparsify | 1.03× | 1.56× | 3.44× | 11× |

**Result (refines Finding 4):** the cheap shortcuts both fail, in *opposite* ways. λ-scaling is
too **broad** (penalizes already-fine experts); naive sparsification (keep top-r at full
magnitude) is too **strong** (over-suppresses the kept experts) — catastrophic at loose balance
(up to 56×). The optimal partial bias is sparse **and** small-magnitude — i.e. specifically the
capacity-c dual, with *no* trivial one-knob shortcut from the full bias.

**Takeaway:** to trace the optimal partial-balance frontier, **re-solve the dual for a capacity
target** (`dual_capacity(s,k,c)`), which costs ~the same as QB. "Target an imbalance level"
is the right knob; "scale the bias" (Su's λ, common practice) is Pareto-suboptimal.

---

# Part B — sequence-level methods on the frontier

Topic-skewed sequences (`B=256, L=256, n=64, k=8`, sigmoid scores; each sequence strongly
prefers a few experts → free per-seq max_vio ≈ 6.85, near-collapse). Methods: global QB,
per-seq QB (non-causal oracle), Su **MQB**, Chang **CB** / **CDB**. Code `phase1/sequence.py`,
diag `phase1/diag_seq.py`, data `results/phase1_sequence.json`.

| method | global_vio | seq_vio_mean | seq_vio_p95 | regret |
|---|---|---|---|---|
| free | 0.242 | 6.85 | 7.00 | 0 |
| global_qb | 0.069 | **6.84** | 7.00 | 0.004 |
| perseq_qb (oracle) | 0.047 | 1.43 | 2.35 | 2.24 |
| mqb (λ=1) | 0.072 | 2.82 | 4.84 | 2.14 |
| cb (default) | 0.119 | 1.25 | 1.53 | 2.04 |
| cdb (η=.05) | 0.163 | 1.32 | 1.72 | **0.42** |

**B1 — Global balance does nothing for sequence balance.** global_qb seq_vio 6.84 ≈ free 6.85.
Confirms *why* sequence-level methods exist (the gap global Loss-Free/QB cannot close).

**B2 — Aggregate ranking matches Chang: CDB ≫ CB ≈ MQB.** At matched aggregate per-seq balance,
CDB's regret is far lower (0.42 at seq_vio 1.32) than CB/MQB (~2.0). Mirrors Chang's "CDB
strongest in live training."

**B3 (key, novel) — CDB's edge is a causal WARM-UP artifact; it sacrifices PREFIX balance.**
Distortion profile across sequence quarters (`diag_seq.py`):

| method | Q1 vio | Q2 | Q3 | Q4 | Q1 regret | Q4 regret |
|---|---|---|---|---|---|---|
| perseq_qb (oracle) | 1.50 | 1.52 | 1.48 | 1.51 | 2.24 | 2.24 |
| mqb (λ=1) | 3.02 | 2.83 | 2.81 | 2.77 | 2.21 | 2.13 |
| cdb (η=.05) | **2.88** | 1.68 | 1.40 | **1.26** | **0.13** | **0.66** |

CDB's β starts at 0 and grows along the sequence → early tokens route ~freely (cheap, but the
**prefix stays near-collapsed**, vio 2.88) and late tokens absorb all correction. The oracle and
MQB apply ~**uniform** correction at every position. So CDB buys cheap *aggregate* per-seq balance
by giving up *running/local* balance — which the aggregate seq-max_vio metric hides.

**B4 (conceptual) — "sequence-level balance" is ambiguous: aggregate vs running.** Aggregate =
each expert gets ~equal total tokens over the whole sequence (allows prefix collapse). Running =
balanced at every prefix/window (the real "don't collapse to a small model" goal). CDB optimizes
*aggregate* cheaply; MQB/oracle deliver *running* balance at higher cost. The standard metric
reports only aggregate → it flatters CDB. **Which one actually helps quality is a Phase-2 question.**

Caveat: the per-seq oracle dual is under-converged at the tight corner (clip-slow, cf. global
Finding); at loose balance (converged) it correctly dominates CDB.

---

## Open / next

1. **Capacity-targeted partial balancing** (Part A) — package as a deployable online method
   (EMA, like QB) and confirm it ≈ the optimal curve. Candidate contribution #1.
2. **Aggregate-vs-running sequence balance** (Part B4) — make the distinction precise, add a
   running-balance metric, and ask which predicts quality. Candidate contribution #2.
3. **Phase 2** — small real MoE (fixed top-k): does regret predict LM loss? Does prefix collapse
   (CDB) actually hurt quality vs uniform balance (MQB)? Is the loose-balance knee the quality
   optimum? (P6)
