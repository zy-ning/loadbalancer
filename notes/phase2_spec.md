# Phase 2 Spec — Small MoE training harness for the balance↔quality study

**Status:** draft v1 (2026-06-02). Target: small fixed-top-k MoE on **4×GB200**.
**Stack:** fork of **nanochat** (harness) + **ScatterMoE** (dropless expert kernels) + a
fully-owned **router/balancer** package; recipes (not code) borrowed from OLMo-core / TorchTitan.
**Ground truth:** `RESEARCH.md`. This spec implements TODO **P6**.

---

## 0. Why this stack

The research *is* load balancing, so the router must be 100% ours and trivial to swap. ScatterMoE's
router is **external** — it does only the fast dropless grouped-GEMM and takes `(k_weights, k_idxs)`
as input — so we own all routing/balancing while getting efficient experts for free, inside
nanochat's hackable single-node pipeline (tokenizer, data, train loop, eval). See `RESEARCH.md`
Context 2026-06-02 for the full rationale and the rejected alternatives (OLMo-core wholesale,
TorchTitan, nanoMoE).

---

## 1. Objectives (what Phase 2 must answer)

1. **Central hypothesis (linchpin):** LM-loss degradation is ~monotone in router-score **regret**.
   ⇒ the cheap training-free regret frontier predicts the expensive LM-quality frontier.
2. **C1 — Partial-QB:** at matched balance (equal MaxVio), capacity-targeted Partial-QB beats
   λ-scaled MQB / loss-free on real val loss; the frontier knee yields an auto-capacity (replaces
   hand-tuned λ).
3. **C2 — running vs aggregate sequence balance:** at matched regret, does prefix collapse (CDB's
   aggregate-but-not-running balance) actually hurt LM quality vs uniform running balance (MQB)?
4. **Shared-expert ablation:** does a DeepSeek-style always-on shared expert change the
   balance↔quality frontier (and the C1/C2 conclusions)? Default off; ablated explicitly.

Primary quality metric = **validation loss / bpb**. Balance metric = **MaxVio** (Phase-1 defn,
below). Quality-cost proxy = **regret** (Phase-1 defn, below). All three logged per MoE layer.

---

## 2. Repo / file layout

Fork nanochat into its own repo (it is a full repo); add one research-owned package. The portable,
reviewable part is `moe/` — keep nanochat edits minimal and localized.

```
nanochat-moe/                    # fork of karpathy/nanochat
  moe/                           # <-- research-owned, the whole contribution
    block.py                     # MoEBlock (router + scattermoe experts + optional shared)
    router.py                    # Router: gate -> balancer bias -> top-k select; emits stats
    balancers/
      base.py                    # Balancer interface
      loss_free.py               # DeepSeek bias_gamma (sign/EMA)  [baseline]
      qb.py                      # QB + Partial-QB (C1)
      mqb.py                     # lambda-MQB + MQB (histogram-EMA)  [seq-level]
      causal.py                  # CB + CDB  [seq-level]
      aux.py                     # aux load-balance loss + z-loss   [baseline]
    experts.py                   # expert backend: scattermoe | fallback (_grouped_mm/bmm)
    metrics.py                   # regret, maxvio (batch + windowed/seq), logging hooks
    config.py                    # MoE config dataclass + tiers (debug/small/main)
  <nanochat files>               # model wiring edited to insert MoEBlock every P-th layer
```

Balancer math ports directly from Phase 1: `phase1/balancers.py`, `phase1/partial_qb.py`,
`phase1/frontier.py` (dual), `phase1/sequence.py` (mqb/cb/cdb), `phase1/metrics.py` (regret/maxvio).

---

## 3. Model architecture

Base transformer = nanochat as-is (attention, norm, embeddings, `--depth` backbone). **Edit:**
replace the dense MLP with `MoEBlock` in every `P`-th block (`P=1` → all blocks MoE; `P=2` → every
other, nanoMoE-style). Fixed top-k throughout (no dynamic-k — see RESEARCH decision 2026-06-01).

### 3.1 MoEBlock
```
MoEBlock(d_model, n_experts, top_k, d_ff_expert, shared=None, balancer):
  router  : Router(d_model, n_experts, top_k, balancer)
  experts : Experts(n_experts, d_model, d_ff_expert)      # scattermoe backend
  shared  : MLP(d_model, d_ff_shared) or None             # default None; ablatable
  forward(x):                                             # x: (B, L, d) -> flatten to (T, d)
    s, k_w, k_idx, stats = router(x)
    y = experts(x, k_w, k_idx)
    if shared: y = y + shared(x)
    return y, stats
```

### 3.2 Router (the heart)
```
Router(d_model, n_experts, top_k, balancer):
  Wg : Linear(d_model, n_experts, bias=False)            # gate
  forward(x):
    logits = x @ Wg
    s = sigmoid(logits)                                  # gate score (DeepSeek-V3 style); knob: softmax
    b = balancer.bias(s, state)                          # per-expert bias, added BEFORE top-k
    k_idx = topk(s + b, k).indices                       # selection uses biased score
    k_w   = normalize(gather(s, k_idx))                  # WEIGHTS use unbiased s (loss-free property)
    stats = collect(s, k_idx)                            # for regret + maxvio (see §5)
    return s, k_w, k_idx, stats
```
Key invariant (loss-free family): **bias affects selection only, never the weight multiplied into the
expert output**, so task-loss gradients stay uncontaminated. Bias `b` is **not** an optimizer
parameter — it is state updated by the balancer rule (no autograd).

### 3.3 Shared expert (ablatable)
- Config: `shared_d_ff` (0 = off, default). Always-on dense FFN added to routed output.
- Ablation fairness: when on, hold **active params/token roughly constant** by reducing routed
  `top_k` or `d_ff_expert` to offset the shared FFN's always-on cost, so the comparison isolates the
  shared-expert *effect* rather than added capacity. Record both matched-active and matched-total
  variants.
- Regret/MaxVio are always computed over the **routed** experts only.

---

## 4. Balancer framework

One interface; swap by config flag `--moe.balancer=<name>`.

```python
class Balancer:
    def bias(self, s, state) -> Tensor | 0:        # per-expert bias added before top-k (no_grad)
    def aux_loss(self, s, k_idx) -> Tensor | None: # optional differentiable balance loss
    def update(self, loads, s, k_idx) -> None:     # post-step state update (EMA / bias step / hist)
```

| name | family | mechanism | role | seq-level? |
|---|---|---|---|---|
| `loss_free` | bias | DeepSeek `bias_gamma`: `b -= γ·sign(load_i − mean)` (or RMS) | **baseline** | no |
| `qb` | bias | `b = (1−k/n)`-quantile of `s` (full balance) | reference optimum @ c=1 | no |
| `partial_qb` | bias | capacity-c dual; online no-leak EMA; target-MaxVio controller | **C1** | no |
| `lambda_mqb` | bias | `s − λ·β_QB` (the practical/MQB blend knob) | C1 comparator | no |
| `mqb` | bias | histogram-EMA of scores, λ blends strength | **C2 (running)** | yes |
| `cb` | bias | causal per-seq EMA pressure | C2 comparator | yes |
| `cdb` | bias | causal dual (RNN-style) per-seq | **C2 (aggregate)** | yes |
| `aux_loss` | loss | GShard/Switch load-balance loss (+ `z_loss`) | **baseline** | granularity knob |

- `aux_loss` granularity = **local-batch** or **sequence** (`--moe.lb_granularity`) — this is the
  C2 knob on the loss side, mirroring OLMo-core's `lb_loss_granularity`.
- Seq-level balancers need the `(B, L)` layout preserved into the router (don't pre-flatten before
  routing state is computed). They are the C2 subjects.
- Strength knobs per family (for frontier sweeps): `loss_free.γ`, `partial_qb.c` (or target MaxVio),
  `lambda_mqb.λ`, `mqb.λ`, `cdb.η`, `aux_loss.weight`.

---

## 5. Instrumentation & metrics

Computed in the router, logged per MoE layer every `log_every` steps. Cheap (argmax/topk + counts).

- **regret** (quality-cost proxy; matches `phase1/metrics.py`):
  `regret = (Σ_t top_k(s_t) − Σ_t s_t[chosen_t]) / T`
  = mean per-token gate score given up vs. the unbiased free top-k. Computed on the raw gate score
  `s` (same object the Phase-1 LP objective used). Report per-layer and model-mean.
- **MaxVio** (balance; matches Phase-1): `f_i = (count_i / total)·n − 1`; `MaxVio = max_i f_i`.
  - **batch-level** (aggregate over the global batch).
  - **windowed / running** (C2): MaxVio over sliding windows of `W` tokens within each sequence,
    for `W ∈ {32, 64, full=aggregate}`. The running/aggregate gap is the C2 measurement.
- **load entropy / min-vio / dropped-tokens(=0, dropless)** as secondary diagnostics.
- Logged together with **val loss/bpb** → the (regret, MaxVio, loss) triples that test the
  hypothesis and place each method on the real frontier. Keep MaxVio/regret formulas byte-identical
  to Phase-1 so synthetic↔real numbers are directly comparable.

---

## 6. Optimizer & parameter groups

nanochat's **Muon is 2D-only** → split param groups:
- **AdamW:** expert weights (3D `[E, d, d_ff]`), embeddings/unembedding (nanochat already).
- **Muon:** 2D matrices — attention projections, gate `Wg`, shared-expert FFN (or AdamW; pick one
  and keep fixed across all runs).
- **No optimizer:** router bias `b` (balancer-updated, no grad), and any EMA/histogram state
  (buffers).

Keep optimizer config **identical across all balancer runs** — only the balancer changes — so loss
differences are attributable to balancing, not optimization.

---

## 7. Hardware, parallelism, kernels

- **Target: 4×GB200** (going straight to Blackwell, no H200 de-risk stage).
- **Parallelism:** nanochat's existing data/model-parallel path (**FSDP**); shard normally. Models
  are small ⇒ **no expert parallelism** needed (revisit only if credible runs scale up). ScatterMoE
  is FSDP-compatible (kernel layer only).
- **Kernel risk (promoted to first gate):** ScatterMoE's Triton kernels are **unverified on
  Blackwell/sm_100** in our sources. Mitigations:
  1. recent **Triton** (Blackwell-capable) + recent **PyTorch nightly**;
  2. `experts.py` exposes a **backend switch**: `scattermoe` | `fallback`, where `fallback` is a
     correctness-equivalent path on `torch._grouped_mm` (or sorted `bmm`). Smoke-test must pass on a
     backend before any science runs.
- Precision: **bf16** (match nanochat). MXFP8 is out of scope for v1 (optional later, like TorchTitan).

---

## 8. Configs (tiers)

Concrete starting points (tunable). Fixed top-k; fine-grained experts (`d_ff_expert < d_model`).

| tier | d_model | n_layers | n_experts | top_k | d_ff_expert | P (MoE every) | tokens | use |
|---|---|---|---|---|---|---|---|---|
| `debug` | 256 | 4 | 8 | 2 | 256 | 1 | ~0.1B | smoke / kernel test |
| `small` | 512 | 8 | 32 | 4 | 256 | 2 | ~2–5B | **Exp 1 regret→loss sweep** |
| `main` | 768–1024 | 12 | 64 | 8 | 384–512 | 2 | ~10–30B | **C1 / C2 headline** |

Sizing rationale: runs must be cheap enough to do 6–12 of them (a frontier sweep per method), so
`small` is the workhorse for the hypothesis test; `main` confirms the headline. All runs share data,
tokenizer, optimizer, schedule — only balancer/strength varies.

---

## 9. Experiments & protocols

**Matched-X protocol** (reused from Phase 1): sweep each method's strength knob; to compare "at
matched balance," interpolate each method's (MaxVio → val_loss) curve and read off val_loss at equal
MaxVio. "At matched regret" analogously.

- **Exp 1 — regret→loss (run FIRST, cheapest).** `small` tier. Pick one method (e.g. `loss_free`,
  and separately `lambda_mqb`); sweep strength to span loose→tight balance; train each to fixed
  tokens; plot **val_loss vs regret** and **val_loss vs MaxVio**. *Pass = val_loss is monotone &
  well-correlated with regret.* If it fails, C1/C2 framing needs rethinking — stop and reassess.
- **Exp 2 — C1 Partial-QB vs λ.** `main` tier. Frontier sweep of `partial_qb` (capacity c / target
  MaxVio) vs `lambda_mqb` vs `loss_free`. Compare val_loss at matched MaxVio; check the knee gives a
  usable auto-capacity. *Pass = Partial-QB ≤ comparators in val_loss at matched balance, esp. loose.*
- **Exp 3 — C2 running vs aggregate.** `main` tier. `mqb` (running) vs `cdb` (aggregate) vs
  `aux_loss` at local-batch vs sequence granularity. Match regret; report val_loss **and** windowed
  MaxVio (W=32/64). *Question: does prefix collapse cost real quality?*
- **Exp 4 — shared-expert ablation.** `main` tier. Best balancer from Exp 2, shared on vs off at
  matched active params/token; re-check the frontier and whether C1/C2 orderings hold.

Each experiment: log (regret, MaxVio batch+windowed, val_loss/bpb) per layer + model-mean; save raw
to `phase2/results/` mirroring the Phase-1 layout; regenerate frontier plots with the existing SVG
plotter (`phase1/plot_svg.py`) for continuity.

---

## 10. Build milestones (acceptance criteria)

- **P6a — harness up.** Fork nanochat; implement `MoEBlock` + `Router` + `experts.py` (scattermoe +
  fallback); wire into the model; `debug` smoke train on 4×GB200. *Accept:* loss decreases; a
  backend (scattermoe **or** fallback) runs on Blackwell; shapes/grads correct.
- **P6b — instrumentation.** regret + MaxVio (batch + windowed) logging; sanity-check vs a brute
  force numpy recompute on one batch (must match Phase-1 formulas). *Accept:* numbers match the
  offline recompute.
- **P6c — balancers.** Port all 8 as `Balancer` modules; unit-test each `bias`/`aux_loss`/`update`
  against the Phase-1 numpy implementations on identical inputs. *Accept:* parity with Phase-1.
- **P6d — experiments.** Run Exp 1 → (gate) → Exp 2/3 → Exp 4. Update `RESEARCH.md` + report.

---

## 11. Risks & mitigations

| risk | mitigation |
|---|---|
| ScatterMoE Triton fails on Blackwell/sm_100 | backend switch → `_grouped_mm`/`bmm` fallback; recent Triton+nightly; gate at P6a |
| Muon ⊥ 3D expert weights | experts on AdamW (§6) |
| nanochat `--depth` auto-HPs assume dense ratio | set MoE HPs explicitly; don't rely on the dial |
| Balancer port bugs | unit-test parity vs Phase-1 numpy (P6c) |
| Seq-level balancers need layout | keep `(B,L)` into the router; don't pre-flatten routing state |
| Shared-expert confounds capacity | match active params/token in Exp 4 |
| Runs too expensive for a sweep | `small` tier for Exp 1; only `main` for headline |

---

## 12. Locked decisions / open

**Locked:** fixed top-k; nanochat+ScatterMoE+owned-router; straight to 4×GB200 (no H200 stage);
sigmoid gate + top-k-normalized weights (default; softmax is a knob); shared expert default-off **but
ablated** (Exp 4); experts→AdamW; bf16; FSDP, no EP at this scale; MaxVio/regret formulas identical
to Phase-1.

**Open (decide before P6d):** exact tier sizes/token budgets (tune after P6a timing); whether the
aux-loss baseline uses softmax-prob (classic) vs sigmoid-gate probs; auto-capacity knee selection
rule for C1; data mixture (default = nanochat's).
