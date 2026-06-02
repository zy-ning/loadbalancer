# MoE Load Balancing

## Pipeline Status
<!-- Update after every major action. Read this first on session recovery. -->
- **Stage**: PHASE 2 — framework: **nanochat fork + ScatterMoE kernels** (recipes cherry-picked from OLMo-core/TorchTitan); design agreed, setup next
- **Active TODO**: P6a setup — fork nanochat, add a ScatterMoE MoE block + fully-owned router, tiny smoke train. Full spec: `notes/phase2_spec.md`.
- **Last action**: 2026-06-02 — wrote **`notes/phase2_spec.md`** (Phase-2 engineering spec) after framework **pivot** to nanochat (harness) + ScatterMoE (dropless Triton experts; external router ⇒ ideal for LB research) + borrowed loss-free/shared-expert/seq-granularity/MaxVio recipes
- **Next action**: stand up nanochat + scattermoe on **4×GB200** (straight to Blackwell); first gate = ScatterMoE Triton on sm_100 else fallback backend; build MoE block + instrumented router (scores→regret, load→MaxVio)
- **Blocked on**: environment setup needs go-ahead (clone nanochat + pip scattermoe + deps on 4×GB200) — write-start, awaiting user

## Supervision Policy
<!-- Optional. If omitted, current confirmation-first behavior remains unchanged. -->
- **Preset**: checkpointed
- **Persistence**: project

### Notify
- approval-required
- failure
- completion
- improvement
- strategy-pivot

### Approve
- todo-adjustments
- bfs-start
- write-start
- compromises
- risky-actions

### Stop
- **Target**: queue-and-continue
- **Max steps**: —
- **Max errors**: —
- **Timeout minutes**: —

### Pending Approvals
- (record queued approvals here when allowed work can continue)

### Resources
- **Escalation beyond granted**: forbid

#### Service / API
- **Mode**: approve
- **Allowed**: web reads (WebFetch / curl for papers & blogs)
- **Forbidden**: —

#### Compute
- **Mode**: approve
- **Allowed**: —
- **Forbidden**: —

#### Human / Physical
- **Mode**: approve
- **Allowed**: —
- **Forbidden**: —

### Idea Changes
- **Improvements**: notify
- **Strategy pivots**: notify
- **Compromises**: approve

### Wild Mode
- **Enabled**: no
- **Requires explicit risk confirmation**: yes
- **Completion criteria**: —

## Goal

Characterize and predict the **balance ↔ quality tradeoff** in MoE load balancing. Balance
itself is essentially solved (QB gives the exact optimal bias); what is *not* solved is how much
model quality you pay for a given amount of balance, at a given granularity (global / sequence /
owner), and how to set the balance strength without expensive full training.

**Core reframe (the angle):** the optimal-allocation LP objective `Σ x_{i,j} s_{i,j}` is exactly
*router-score retained by the allocation*. Unconstrained top-k maximizes it (no balance);
balanced allocation maximizes it subject to the balance constraint. The gap is *router-score
sacrificed for balance* — a cheap, per-batch, training-free proxy for the quality cost. QB (the
equality-constrained LP optimum) is by construction the **minimum-distortion** perfectly-balanced
allocation, i.e. the Pareto-optimal point at full balance. Relaxing the constraint (allow
ε-imbalance, or blend strength λ) traces a computable Pareto frontier of *score-distortion vs
imbalance*.

**Central hypothesis:** LM-loss degradation is (approximately) monotone in router-score
distortion → the cheap synthetic/score-retention frontier predicts the expensive LM-quality
frontier, and the frontier's "knee" yields a principled balance strength (auto-λ).

**Plan:** Phase 1 (toy NumPy + captured real router scores, no training) — build the
score-distortion frontier, place each method (SignSGD / QB / MQB-λ / CB / CDB) on it, derive
auto-λ. Phase 2 (small real MoE training) — validate that score-distortion predicts LM loss,
measure the real balance↔quality frontier, test auto-λ.

## State

CONSOLIDATED — Phase 1 complete & packaged; ready for Phase 2.

## TODOs

- [x] P0: Sign-off on framing/hypothesis ✓
- [x] P1: Phase-1 global harness ✓ (phase1/)
- [x] P2: Phase-1 frontier: certified-optimal capacity dual vs λ; knees ✓
- [x] P3: Phase-1 sequence methods (MQB/CB/CDB) ✓ (B1-B4)
- [x] P3b: capacity-targeted partial balancing ✓ (Part A)
- [x] C1: Partial-QB deployable online method, validated ✓ (partial_qb.py, run_c1.py)
- [x] C2: running-balance metric + aggregate-vs-running ✓ (run_c2.py)
- [x] Plots (dependency-free SVG) + Phase-1 report ✓ (plot_svg.py, notes/phase1_report.md)
- [ ] P4: (optional) dynamic-k vs fixed-k compute-allocation probe on synthetic scores
- [ ] P5: (optional Phase-2 bridge) capture real router scores from open MoE (OLMoE/Qwen-MoE)
- [ ] P6: (Phase 2) small real MoE training (FIXED top-k) on 4×GB200/8×H200 — **framework: nanochat fork + ScatterMoE**
  - [ ] P6a: fork nanochat; MoE block = owned Router + ScatterMoE `MLP`/`ParallelExperts` (dropless); optional shared FFN; MoE every P-th layer. Tiny `debug` smoke train on 4×GB200 — first gate = ScatterMoE Triton on sm_100, else `_grouped_mm`/`bmm` fallback backend.
  - [ ] P6b: instrument the router — per-batch scores → regret (vs free top-k); load counts → MaxVio (batch + windowed/seq for C2). Cheap forward hooks.
  - [ ] P6c: balancers as pluggable router-bias modules (shared interface: scores+state → pre-topk bias [+ optional aux loss]): loss-free `bias_gamma`, QB, Partial-QB, λ-MQB, MQB(hist-EMA), CB, CDB, aux-loss+z-loss baseline.
  - [ ] P6d: experiments — Exp1 central hyp regret→loss [FIRST, cheapest gate], Exp2 C1 Partial-QB vs λ-MQB, Exp3 C2 running(MQB) vs aggregate(CDB) at batch-vs-seq granularity, Exp4 shared-expert ablation (on-vs-off, matched active params/token).
  - borrow recipes (not code) from OLMo-core/TorchTitan: loss-free update+init, shared-expert wiring, z-loss, sigmoid-gate+topk-norm, seq-granularity lb, MaxVio defn. Experts→AdamW (nanochat Muon is 2D-only). At this scale FSDP suffices; EP only if scaled later.

## Blocked

- Phase 2 needs go-ahead (training stack + model/data choice). Awaiting user.

## Context

- 2026-06-01 — Read 6 sources (Su Jianlin "MoE环游记" #2/3/6/7/8 + Jonathan Chang "Causal
  Routing Bias"). Full synthesis in `notes/lit_moe_load_balance.md`. Key map:
  - **Aux Loss** (GShard): inject gradient via STE; weight hard to tune.
  - **Loss-Free** (DeepSeek): input-independent bias `b`, `argtopk(ρ+b)`, SignSGD update;
    innovation = isolate balance params from LM-loss params. Su adds RMS-norm update.
  - **QB / Quantile Balancing** (Su, from optimal-allocation LP dual): bias = `(1−k/n)`-quantile
    of scores; no learning rate; fast; great on extreme (first-layer) imbalance. Improves on BIP.
  - **Dynamic one-step QB** (Su): drop per-token-k constraint → closed-form `β=quantile(s,1−k/n,
    axis=0)`; causal reformulation of Expert Choice; analytic init.
  - **MQB / Moving Quantile Balancing** (Su): sequence-level Loss-Free balance via
    histogram-bucketed EMA of scores; `λ` blends balance strength. λ=1 perfect balance but
    loss +0.06; λ≈0.3 no loss drop. Scheme MQB+QB for top-k.
  - **CB / CDB** (Chang): causal per-sequence bias; CDB strongest in live training; proposes
    owner/device-level balancing.
- 2026-06-01 — Candidate research directions surfaced (all flagged as open by the authors):
  1. **Balance↔quality tradeoff** at scale — measure quality, not just MaxVio (the unanimous gap).
  2. **Need for sequence-level balance** — test the "sequence collapses to a small model" hypothesis.
  3. **Owner/device-level balancing** (Chang's proposal) — hierarchical owner+expert bias, barely explored.
  4. **MQB bucketing** — adaptive vs uniform-[0,1]-after-sigmoid.
  5. **Head-to-head CDB vs QB vs MQB** on identical setup (posthoc-vs-live discrepancy in Chang's results).
- 2026-06-01 — **DECISION (user):** direction = #1 balance↔quality tradeoff; substrate = toy
  NumPy/synthetic sim first, then small real MoE training. Sharpened into the score-distortion
  frontier framing (see Goal). Central hypothesis: LM-loss degradation ≈ monotone in
  router-score distortion → cheap frontier predicts expensive one + gives auto-λ.
- 2026-06-01 — **Discussion: "Expert Choice breaks causality".** EC sets a per-expert capacity
  threshold (quantile over the token axis) computed over the *whole sequence/batch incl. future
  tokens* → token t's routing depends on tokens >t → (a) future leakage in training, (b)
  train/infer mismatch (can't compute the threshold at autoregressive inference / batch-size
  dependent). The QB/Loss-Free cure = reformulate EC as Token-Choice with a *frozen old* bias
  (decide with old β, update β after) → local & causal. Global Loss-Free is causal trivially; the
  hard case is sequence-level (MQB/CB/CDB exist for exactly this).
- 2026-06-01 — **Discussion: sequence-level balance.** Pros: prevents per-sequence collapse to a
  "small model", robust to homogeneous inputs, per-request throughput guarantee, lower-variance
  signal. Cons: measurably hurts quality (Su: λ=1 → +0.06 loss), constraint near-infeasible for
  short seq / large n, causal version is a non-parallel RNN or needs MQB histogram-EMA + extra
  inference state, often unnecessary. Key separation: *throughput* wants device/owner-level
  balance on the current micro-batch; *quality* wants (light) global balance. Conflating them
  → paying a quality tax for a throughput goal.
- 2026-06-01 — **Discussion: dynamic-k MoE (article 7, avg-k via threshold).** Quality: plausibly
  improves the compute↔quality frontier (adaptive compute / "harder tokens need more experts"),
  but modest & unsettled; caveats = zero-expert tokens, output-norm variance, stability. Su's
  actual claim is about *balancing* simplicity (closed-form β), not quality. Systems: doesn't
  kill CUDA graphs (handle like normal MoE: fixed capacity + pad/drop) but worsens conditioning
  (loses exact-mk total → more padding or drops); real pain = EP all-to-all variable buffers +
  grouped-GEMM utilization. Mitigation = bounded dynamic-k (clamp [1,k_max], floor 1), à la
  Mixture-of-Depths (dynamic routing, static compute).
- 2026-06-01 — **DECISION:** Phase 2 real MoE = **fixed top-k** (clean comparison, matches
  production, avoids confounding balance↔quality with compute-allocation). Dynamic-k kept as an
  *optional cheap probe* in the Phase-1 toy harness only (P4).
- 2026-06-01 — **PHASE-1 GLOBAL RESULTS** (m=20000,n=64,k=8; full writeup
  `notes/phase1_findings.md`, raw `phase1/results/`). Optimal frontier certified via LP duality
  gap (relgap≈0 except c→1 corner). Four findings:
  1. **Price of perfect balance is scenario-dependent**, ~5 orders: regret to fully balance =
     0.0006 (uniform) / 9.27 (expert_biased) / 43.1 (first_layer_extreme). Cost ∝ router skew.
  2. **At full balance, method ≈ irrelevant to quality** (all ~same regret); differs in tightness
     (qb_static max_vio 0.0016 ≪ loss_free ~0.05) & speed → QB weakly dominates Loss-Free.
  3. **HEADLINE: λ-scaling (s−λβ_QB, the practical/MQB knob) is Pareto-suboptimal**, 1.5–5.4×
     more regret than certified-optimal at matched balance — *worst in the loose-balance regime*
     where you actually want to operate (Su's λ≈0.3).
  4. **Mechanism: optimal partial balance is SPARSE** — biases only overloaded experts (17/64 at
     max_vio 1.39) vs λ-scaling's dense 64/64; that's the whole 2.15× gap.
- 2026-06-01 — **NEW METHOD IDEA (from Finding 4):** *capacity-targeted sparse partial balancing*
  — bias only over-capacity experts (re-solve dual for a capacity/imbalance target) instead of
  scaling the full bias. Predicted 1.5–5× quality saving at matched balance. Candidate Phase-2
  contribution. Tracked as P3b.
- 2026-06-01 — **PHASE-1 PART A (partial-balance knobs):** capacity-target dual = certified optimal
  and ~free (QB-cost). λ-scaling 1.5–5.4× worse (too broad). Naive sparsify (top-r at full
  magnitude) even worse at loose balance (up to 56×, too strong). ⇒ no trivial shortcut from the
  full bias; "target an imbalance" (re-solve dual) is the right knob. (run_partial.py)
- 2026-06-01 — **PHASE-1 PART B (sequence methods):**
  - B1: global QB does nothing for per-seq balance (seq_vio 6.84 ≈ free).
  - B2: aggregate ranking CDB ≫ CB ≈ MQB (regret 0.42 vs ~2.0 at matched aggregate balance) —
    matches Chang ("CDB strongest").
  - **B3 (novel):** CDB's edge is a causal WARM-UP artifact — β grows along the sequence, so
    prefixes route ~free (Q1 local vio 2.88, near-collapse) and late tokens absorb all
    correction (Q4 vio 1.26). MQB/oracle apply ~uniform correction. CDB buys cheap *aggregate*
    balance by sacrificing *running/local* balance; the standard seq-max_vio metric hides this.
  - **B4 (conceptual):** "sequence-level balance" is ambiguous — *aggregate* (per-expert total
    over the seq; allows prefix collapse) vs *running* (balanced at every prefix; the real
    anti-collapse goal). Which one helps quality is a Phase-2 question.
  - (run_sequence.py, diag_seq.py)
- 2026-06-01 — **Two candidate contributions crystallized for Phase 2:** (C1) capacity-targeted
  partial balancing (Part A); (C2) aggregate-vs-running sequence balance + does prefix collapse
  hurt quality (Part B3/B4). Central hypothesis still: router-score regret predicts LM-loss
  degradation.
- 2026-06-01 — **CONSOLIDATION (user chose "consolidate Phase 1 first"):**
  - **C1 Partial-QB** (`phase1/partial_qb.py`): QB generalized to capacity factor c≥1, online
    no-leak EMA update, optional target-MaxVio controller. **Validated online** (`run_c1.py`):
    lands on the certified-optimal frontier, beats online λ-scaling 1.4–2.1× at matched balance;
    bonus — in first_layer_extreme λ has almost no usable mid-range (MaxVio 1.2→5.0 over λ
    1.0→0.85) while the capacity knob is smooth ⇒ optimal AND better-conditioned.
  - **C2 running-balance metric** (`phase1/sequence.py:window_vio`, `run_c2.py`): aggregate vs
    local-window MaxVio. CDB best aggregate (1.32)/cheapest (0.42) but worst local degradation
    (run_w32 2.21, ratio 1.67 = fake-local); MQB flattest (ratio 1.04 = honest local balance).
    Ranking flips with the metric; literature reports only aggregate ⇒ flatters CDB.
  - **Figures**: dependency-free SVG (matplotlib has no py3.14 wheel) — `phase1/plot_svg.py`,
    `phase1/generate_figs.py` → `phase1/results/figs/*.svg`.
  - **Report**: `notes/phase1_report.md` (polished synthesis w/ embedded figures + C1/C2 framing).
- 2026-06-01 — Compute confirmed for Phase 2: user server **4×GB200 or 8×H200**. (saved to memory)
- 2026-06-02 — **FRAMEWORK EXPLORATION + DECISION: OLMo-core.** Evaluated against user criteria
  (1: up-to-date techniques built-in, 2: lightweight/fast like nanochat, 3: broadly used) + a 4th
  decisive criterion for *this* project: router must be cheap to subclass for ~7 custom balancers
  and to capture per-batch scores for regret. Landscape:
  - **OLMo-core (CHOSEN):** `MoERouter` base + abstract `get_expert_logits` (clean subclass hook);
    `bias_gamma`=DeepSeek loss-free, `shared_mlp`=shared experts, aux-loss, z-loss,
    `lb_loss_granularity` local-batch *or sequence* (maps to C2), dropless grouped-GEMM, EP; logs
    load-imbalance (≈MaxVio). Reproducible OLMoE recipe ⇒ citable. One codebase: tiny config for
    cheap regret→loss probe, scale same code on GB200/H200. `MoEConfig(num_experts, hidden_size,
    router, shared_mlp=Optional[FeedForwardConfig], lb_loss_weight, z_loss_weight)`.
  - TorchTitan: PyTorch-official, scales best on GB200/H200, MXFP8, DeepSeek-V3/Llama4 MoE
    (shared+loss-free); rejected for now — router entangled w/ DTensor/EP/grouped_mm ⇒ harder to
    inject exotic per-seq balancers + capture scores. (Fallback if scale/standardization dominates.)
  - nanoMoE/nanochat-MoE: max-hackable single-file, but aux+z-loss only (build loss-free+shared
    yourself), single-node, not serious-results. (Fallback for ultra-fast iteration only.)
- 2026-06-02 — **PIVOT (user): build on nanochat + ScatterMoE instead of adopting OLMo-core wholesale.**
  Rationale: for LB research the router *is* the object of study, and ScatterMoE's router is **external** —
  you pass top-k weights+idxs into `scattermoe.mlp.MLP(input,hidden,act,num_experts,top_k)` (`Y=mlp(X,
  k_weights,k_idxs)`); it only does the fast dropless grouped-GEMM (Triton `scatter2scatter`, ~700 LOC,
  torch.compile-able, FSDP-ok). So we OWN 100% of the router/balancer and get fast experts free, inside
  nanochat's hackable single-node harness (tokenizer/data/train-loop/eval/`--depth` dial). Borrow *recipes*
  (not the codebase) from OLMo-core/TorchTitan: loss-free bias update+init, shared-expert (`shared_mlp`),
  z-loss, sigmoid-gate, seq-granularity lb, MaxVio metric. Notes:
  • ScatterMoE is kernel-layer only — no EP/multi-node infra; pure-FSDP is suboptimal for *big* MoE but
    OUR models are small ⇒ FSDP fine, EP unnecessary (revisit only if scaling credible runs).
  • Risks to clear in smoke test: ScatterMoE Triton on Blackwell/sm_100 (**straight to 4×GB200 per
    user — no H200 stage**; mitigate w/ recent Triton+nightly + a `_grouped_mm`/`bmm` fallback backend
    behind a switch, gated at P6a); nanochat Muon optimizer is 2D-only ⇒ put 3D expert weights on AdamW;
    nanochat `--depth` auto-HPs assume dense param/flop ratio ⇒ set MoE HPs explicitly. Dropless = no
    capacity confound (clean regret).
  • Used-in-anger check: ScatterMoE backs JetMoE (real model) ⇒ not a toy kernel.
- 2026-06-02 — **DECISIONS (user):** (1) shared expert **default OFF but must be ablated** (added as
  Exp 4, shared on-vs-off at matched active params/token); (2) go **straight to 4×GB200** (no H200
  de-risk stage) ⇒ ScatterMoE-Blackwell becomes the first P6a gate w/ fallback backend.
- 2026-06-02 — **SPEC written: `notes/phase2_spec.md`** — full Phase-2 engineering spec: stack
  rationale, repo layout (`moe/` package), MoEBlock/Router design, Balancer interface + 8 methods,
  regret/MaxVio instrumentation, optimizer param groups, 4×GB200/FSDP/kernel-fallback, config tiers
  (debug/small/main), 4 experiments + matched-X protocol, P6a–d milestones w/ acceptance criteria.

## History

- 2026-06-01 — Project initialized via `/research`. Sources fetched through Jina reader / Wayback
  (kexue.fm blocks direct scraping with a JS cookie challenge). Supervision preset: checkpointed.
