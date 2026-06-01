# MoE Load Balancing — Literature Synthesis

Sources: 苏剑林 (Jianlin Su) "MoE环游记" (MoE Journey) series, articles 2/3/6/7/8, plus
Jonathan Chang's "Causal Routing Bias" post (referenced by article 8).
Read 2026-06-01.

| # | URL | Title | Core contribution |
|---|-----|-------|-------------------|
| 2 | kexue.fm/archives/10735 | 不患寡而患不均 | Aux Loss + a general STE recipe for deriving it |
| 3 | kexue.fm/archives/10757 | 换个思路来分配 | Loss-Free (DeepSeek bias) re-derived from Aux Loss; RMS-norm update |
| 6 | kexue.fm/archives/11619 | 最优分配促均衡 | Optimal-allocation LP → **Quantile Balancing (QB)** |
| 7 | kexue.fm/archives/11626 | 动态激活极简解 | Drop per-token-k constraint → **one-step QB**, causal Expert-Choice |
| 8 | kexue.fm/archives/11760 | 强制序列级均衡 | **Moving Quantile Balancing (MQB)** for sequence-level balance |
| — | jonathanc.net/blog/causal-routing-bias | Causal Routing Bias | **CB / CDB** causal per-sequence bias methods |

(Articles 1/4/5 of the series are referenced but were not in the reading list: #1 geometric
MoE 10699, #4 dynamic-activation MoE 10815, #5 not cited here.)

---

## 0. The problem

MoE forward: `y = Σ_{i∈argtopk ρ} ρ_i e_i`, where `ρ` are router scores (not necessarily a
distribution) and `e_i` is expert `i`'s output. Although the formula reads "for each token,
find its experts", training does the reverse: **pre-allocate compute per expert, then route
tokens to experts** — hence `ρ` is the "Router".

Imbalance is costly:
- **Dead experts** sit idle → paid for large-param memory, got small-param quality.
- **Overloaded experts** can't keep up → **token drop**.

So balance matters for both training throughput and realizing the parameter-count potential.

### Notation (consistent across the series)
- `p = ρ / Σρ` normalized router; `p_i` its components.
- `f_i = 1/k` if `i ∈ argtopk`, else `0`. (per-token top-k indicator)
- `F = E[f]` — **current load distribution** over all tokens.
- `P = E[p]` — smooth (differentiable) approximation of `F`.
- `Q = (1/n, …, 1/n)` — uniform target.
- **MaxVio** — max violation metric (load max/expected − 1); `max_vio≥0, avg_vio≥0,
  −1≤min_vio≤0`; closer to 0 = more balanced. Used in all experiments.

---

## 1. Aux Loss (article 2; GShard 2020, arXiv 2006.16668)

Classic form (literature usually ×n):
```
L_aux = F·P = Σ_i F_i P_i
```

**Su's derivation via STE** (he notes the classic aux loss is always cited without proof):
Want to minimize `½‖F−Q‖²`, but `F` comes from `argtopk` → non-differentiable. `P` is a
differentiable surrogate with the same monotonic trend. Replace `F → P + sg[F−P]`:
```
L_aux = ½‖P + sg[F−P] − Q‖²
∇θ L_aux = Σ_i (F_i − 1/n) ∇θ P_i = ∇θ (Σ_i F_i P_i)   # recovers the classic form
```
where `sg[·]` is stop-gradient.

**General recipe**: build any sensible loss on `F`, then implement with `F → P + sg[F−P]`.
E.g. negative-entropy version → `∇θ Σ_i P_i log F_i`. Can push toward *any* target `Q`
(not just uniform), and can use unnormalized `E[ρ]` as `P` (matters for signed `ρ` that
can't be normalized).

**Caveats**
- The classic `Σ F_i P_i` has only *gradient* meaning, not *loss* meaning (its min is not at `F=P`).
- Can be applied at sequence / device-group / global granularity (more global = more comms).
  Forcing local balance may hurt final quality (newer experiments).
- **Main drawback**: the weight is hard to tune — too small → no balance, too large → hurts LM loss.

---

## 2. Loss-Free (article 3; DeepSeek 2024, arXiv 2408.15664)

**Insight**: there always exists an input-independent bias `b` such that `argtopk(ρ+b)` is
balanced. So change the *allocation*, not the scores:
```
y = Σ_{i∈argtopk(ρ)} ρ_i e_i   →   y = Σ_{i∈argtopk(ρ+b)} ρ_i e_i
```
Crucially `b` only affects **selection**, the gate weight stays `ρ_i` (not `ρ_i+b_i`). So no
sign constraint on `b`, and `b` injects **no gradient** into the model. Train/infer consistent
(`b` is frozen after training).

**Training `b`** (Su re-derives DeepSeek's hand-crafted rule from Aux Loss): with `b` as the
STE surrogate (raising `b_i` raises `F_i`), `L = ½‖b + sg[F−b] − Q‖²` gives `∇_b L = F − Q`.
- GD: `b ← b − γ(F − Q)`
- DeepSeek's **SignSGD**: `b ← b − γ·sign(F − Q)`, default `γ=0.001` (coupled to Sigmoid router).
- **Su's improvement — RMS-norm update (Normalized SGD)**:
  `b ← b − γ (F−Q)/RMS(F−Q)`, `RMS(F−Q)=√(mean (F_i−Q_i)²)`.
  Both sign and RMS-norm have RMS=1 → same `γ` usable. RMS-norm keeps relative magnitudes →
  more adaptive, less oscillation, usually better.

**The real innovation** (Su's reading): not "no aux loss" but **isolating the parameters that
optimize balance (only `b`) from those that optimize LM loss (everything else)**. Standard aux
loss uses *all* params for balance, conflicting with LM loss; Loss-Free decouples them.

**Practical details**
- Update model params (LM loss) **first**, then `b` — else risk leaking future info via `b`.
- `γ=0.001` is bound to Sigmoid. Su suggests **decoupling gate and bias activations**:
  add `b` to the Sigmoid-activated score, use any monotone non-negative activation for the gate.
- `b` has a redundant DoF: adding a constant to all `b_i` leaves `argtopk` unchanged.
- Generalizes to VQ-VAE **codebook collapse**; mathematically = solving the assignment problem
  by gradient descent (`f(i)=argmin_j c_{i,j}+b_j`, update `b` by frequency until bijection).

---

## 3. Quantile Balancing — QB (article 6, 11619; improves on BIP, arXiv 2502.15451)

**View balance as an equality-constrained LP** (`m` tokens, `n` experts, scores `s_{i,j}`):
```
max_{x∈{0,1}} Σ x_{i,j} s_{i,j}
  s.t.  Σ_j x_{i,j} = k        (each token picks k experts)
        Σ_i x_{i,j} = mk/n     (each expert gets exactly mk/n tokens)
```
Relax `x∈[0,1]` (LP), Lagrangian, swap max/min (minimax theorem):
```
min_{α,β} Σ_{i,j} max(0, s_{i,j} − α_i − β_j) + k Σ_i α_i + (mk/n) Σ_j β_j
```
Optimal `x*_{i,j} = 1` iff `s_{i,j} − α_i − β_j > 0` (LP optimum = integer optimum here).

**Alternating minimization** (each subproblem is a quantile):
- `α_i` = (k+1)-th largest of `{s_{i,j}−β_j}_j`  = `(1−k/n)`-quantile along **axis=1**
- `β_j` = (mk/n+1)-th largest of `{s_{i,j}−α_i}_i` = `(1−k/n)`-quantile along **axis=0**

**Inference uses only `β`** (each token → top-k of `s_i − β`). `α` is an `m`-sized intermediate
(`m`=global batch, dynamic) so it can't be an inference format; `β` is `n`-sized and fixed.
→ QB is just **a more accurate way to compute the Loss-Free bias** ("Quantile Bias").

**The trap (critical)**: must select with the *old* `β`, **then** update `β`. Otherwise
information leak + train/infer inconsistency. BIP got this wrong (updated `β` then selected).

**Practical form**: start from previous `β`, **iterate once per step** (not from zero × T) →
avoids overfitting the batch, near-free (you already do a top-k; now top-(k+1) + one axis-0
quantile). Exact quantile over `m≈millions` is infeasible under parallelism/grad-accum → split
into largest acceptable mini-batches, compute `β` per chunk, **average**.

**Advantages**: no learning-rate hyperparameter; very fast balancing; excellent on extreme
cases (even the notoriously-imbalanced first MoE layer balances). For layers SignSGD already
balances, QB isn't necessarily better.

**vs BIP**: BIP uses *inequality* constraints (`≤`) → extra `α,β ≥ 0` clipping. Su found the
clip slows balancing and can only "rob the rich" not "save the poor" → QB uses *equality*
constraints, dropping the clip. (BIP also commits the leak error above.)

**Gradient-descent middle ground** (between Loss-Free and QB): given `α`, optimize `β` by
SignSGD with `∂ℓ/∂β_j = mk/n − Σ_i χ(s_{i,j}−α_i−β_j>0)`. Cost ≈ Loss-Free, quality between
the two. **Provably equals Loss-Free** if the k-th and (k+1)-th elements of each row differ.

Related work named: BASE Layers (2103.16716), Maximum Score Routing (2508.12801), Selective
Sinkhorn Routing (2511.08972), MicroMoE (2511.16947), Theoretical framework (2512.03915).

---

## 4. Dynamic-activation one-step QB (article 7, 11626)

**Observation**: the per-token constraint `Σ_j x_{i,j}=k` is *not* needed for training/inference;
only `Σ_i x_{i,j}=mk/n` (per-expert balance) matters → "on average each token activates k".
```
max_{x∈{0,1}} Σ x_{i,j} s_{i,j}   s.t.  Σ_i x_{i,j} = mk/n
```
Relax + minimax → `min_β Σ max(0, s_{i,j}−β_j) + (mk/n) Σ_j β_j` (**no `α`**).
Activate expert iff `s_{i,j} − β_j > 0` (dynamic count). This matches the dynamic-activation
MoE of article 4, here *derived* rather than guessed.

**Closed form, one step** (no alternating iteration):
```
β_j = (mk/n+1)-th largest of {s_{i,j}}_i  =  quantile(s, 1−k/n, axis=0)
```

**This is Expert Choice in disguise** (each expert picks top-`mk/n` tokens) but reformulated as
**Token Choice** (activate if `s−β>0`) with `β` updated **after** the decision → fixes Expert
Choice's two flaws (breaks causality; train/infer depends on batch size). The bias form falls
out of the LP dual — elegant.

**Practice**: EMA `β` over history (`λ=0.9`) to avoid overfitting the batch; update after
activation (no leak); mini-batch average the quantile.
```
QB dynamic version:
  1: x_{i,j} = 1 if s_{i,j} − β_j > 0 else 0
  2: β ← λβ + (1−λ)·desc_sort(s, axis=0)[mk/n : mk/n+1]
  3: output x, β
```

**Analytic initialization**: optimal `β` = `(1−k/n)`-quantile. If logits `~ N(0,σ²)`:
`β_init = σ·Φ⁻¹(1−k/n)` (`Φ⁻¹` = inverse normal CDF). Apply the router activation on top
(sigmoid: just apply it; softmax: a more complex exp/normalize formula). Estimate
`σ ≈ σ̃·√d` (router weights `~N(0,σ̃²)`, input dim `d`, RMSNorm input).
Matters because with `β` zero-init and all-positive `s`, step 1 would activate *all* experts.

**Gradient-descent option**: `∂ℓ/∂β_j = mk/n − Σ_i χ(s_{i,j}−β_j>0)`, SignSGD — this *is*
article 4's eq (9), re-derived from optimal-allocation + dual + GD.

---

## 5. Sequence-level balance — Moving Quantile Balancing, MQB (article 8, 11760)

**Gap**: all Loss-Free methods so far use a **globally shared** bias → only **global** balance.
Aux loss can be applied per-sequence; what's the Loss-Free analog for **sequence-level** balance?

### 5a. Jonathan Chang's Causal Routing Bias (the prior work article 8 builds on)
Two ideas (`s∈ℝ^{l×n}` = one sequence's router output):
1. **EMA subtraction (CB-style)**: `ŝ_i = s_i − s̄_i`, `s̄_i = γ s̄_{i−1} + (1−γ) s_i`; route on `ŝ`.
   Intuition: penalize experts whose local average score is high. Empirical, no guarantee;
   Su tested it — **no real help** on extreme first-layer imbalance.
2. **TTT-style (test-time training)**: per-token bias `β_i`, updated along the sequence:
   `β_i = β_{i−1} + η·sign(f_{≤i−1} − 1/n)`; final version drops sign and uses `f_{i−1}`:
   `β_i = β_{i−1} + η(f_{i−1} − 1/n)`. Causal + near-perfect sequence balance, but it's a
   **nonlinear RNN** (top-k inside the loop) → not parallelizable → bottleneck at long seq.
   Chunked (mini-batch TTT) possible but inelegant.

### 5b. Su's MQB
QB's optimal `β` can be written **directly from `s`** without knowing activations → opens up
parallelism along the sequence.
- Naive **CQB** (Cumulative QB): `β_i = quantile(s_{[:i]}, 1−k/n, axis=0)`. Causal & balanced up
  to `i`, but quantile isn't incrementally updatable → O(L²).
- **Moving** window `w`: `β_i = quantile(s_{[i−w:i]}, 1−k/n, axis=0)` — like SWA, linear & parallel,
  but per-step quantile still costly.
- **Key trick — linearize quantile via histogram/bucketing**: quantile via CDF, and a
  distribution *is* incrementally updatable. Assume `s∈[0,1]` (sigmoid); split `[0,1]` into `b`
  buckets, one-hot each value → `l×n×b`; EMA along the sequence → local per-token distribution →
  read off the `(1−k/n)`-quantile. EMA is linear & parallelizable.
```
MQB:  input s ∈ [0,1]^{l×n},  output ŝ ∈ ℝ^{l×n}
  1: h_{i,j} = one_hot(⌊s_{i,j}·b⌋) ∈ {0,1}^b
  2: h̄_{i,j} = γ h̄_{i−1,j} + (1−γ) h_{i,j}            # EMA along sequence
  3: m*_{i,j} = min{ m | Σ_{t=0}^m h̄_{i,j,t} ≥ 1−k/n }  # quantile from CDF
  4: β_{i,j} = (m*_{i,j} + ½)/b
  5: ŝ_i = s_i − β_i
```
- **vs Chang's EMA**: Chang EMAs the raw `l×n` scores; MQB EMAs the expanded `l×n×b` → more
  memory capacity (like linear attention via outer product), and QB optimality *guarantees*
  sequence balance instead of being empirical.
- **Top-k MoE** (no closed-form `β`): MQB flattens local peaks so residual imbalance is at most
  *global* → append a global QB step. **Scheme: MQB + QB** (SignSGD also fine).
- **Quality tradeoff** (it's a *real* tradeoff): perfect sequence balance (`λ=1`) hurts —
  loss **+0.06** (sizeable). Weaken via blend `λ(s_i−β_i)+(1−λ)s_i = s_i − λβ_i`, `λ∈[0,1]`.
  `λ≈0.3` → ~no loss degradation while still improving balance. (With `λ<1`, append QB for
  global balance, both dynamic and top-k versions.)
- **Inference**: store an `n×b` EMA state; `b=100` works well.
- Like all Loss-Free: the **gate uses the original pre-bias `ρ`**; the bias only affects the
  activation decision, minimizing impact on the main model.

**Experiment**: ~3B total params, 128-choose-4 MoE, EMA coef 0.99, `b=100`, MaxVio, first layer
(most imbalanced). `λ=1` → near-perfect balance but loss +0.06; `λ≈0.3` → no loss drop while
improving balance.

**Open question (flagged by both Su and Chang)**: *whether / why / how much* sequence-level
balance is actually needed. Working hypothesis: extreme per-sequence imbalance may collapse the
sequence into a small model. Other Loss-Free seq-balance routes exist (e.g. Hash Routing,
2106.04426) but redefine routing.

---

## 6. Causal Routing Bias — Jonathan Chang (the standalone 6th source)

A family of **causal, router-side, per-sequence** balancing methods for aux-loss-free MoE.

**Motivation**: tried DeepSeek-V3 aux-loss-free + a momentum variant; Su's QB helped but left
two issues: (1) **inter-example noise** — batch statistics are noisy, a batchwise bias doesn't
guarantee each sequence is balanced; (2) **inter-batch parameter drift** — bias estimated at
step `t` is applied at `t+1`, but router params have moved. Goal: compute a bias *within* each
sequence, causally, applied immediately. ("Expert Choice breaks causality.")

**Heuristic Causal Bias (CB)** — push down experts that recently got high score mass:
- pressure `p_t = (1 − b_t)(γ·p_{t−1} + s_{t−1})`, `b_t` = sequence-start mask
- route `s̃_t = s_t − λ·p_t`, then top-k
- steady state `p* = s/(1−γ)` → natural default `λ = 1−γ`; default `γ=0.9` (half-life ~7 tokens)
- pressure path is stop-grad; direct Triton recurrence, O(T) depth.

**Causal Dual Bias (CDB)** — principled online dual descent:
- route `s̃_t = s_t − β_t`; update `β_{t+1,j} = β_{t,j} + η(x_{t,j} − k/N)`
- per-sequence dual variable, reset at sequence boundaries
- updates from **realized routing decisions** (not a score EMA); costlier (top-k inside the
  recurrence, ~1.7–2.2× slower than CB+QB in microbench, but only ~1% end-to-end step).
- better-init variant seeds each batch with the previous batch's mean end-of-sequence bias.

**Findings**: post-hoc on TinyStories — **CB+QB is a strong, low-noise baseline**; CDB not
obviously dominant. Live nanochat training — **CDB (η=0.05, 0.01) drove max_vio an order of
magnitude lower** than QB or CB+QB; QB had the highest tail imbalance.

**Summary**: CB = the useful heuristic causal idea; CB+QB = strong practical baseline; CDB =
principled alternative, strongest in live training. **Open: quality** — loss curves too close
at small scale to settle the balance/quality tradeoff.

**Owner-level balancing (his proposal)**: per-expert balance may not be the best objective when
experts are sharded across devices; the throughput bottleneck is the overloaded *owner* (device):
- owner load `O_g = Σ_t Σ_{j:g(j)=g} x_{t,j}`, average `Ō = Mk/G`
- route `s̃_{t,j} = s_{t,j} − μ_{g(j)}`; update `μ_g ← [μ_g + η_owner(z_{t,g} − k/G)]_+`
- targets owner overload, not expert symmetry → suggests a **hierarchical** scheme (coarse
  owner-level bias + weaker expert-level bias).

---

## 7. Unifying view & open threads

**Two axes** of the design space:
- *Mechanism*: **Aux-Loss** (inject gradient) vs **Loss-Free** (bias-only, no gradient).
  Loss-Free splits into **SignSGD** (DeepSeek) and **QB** (Su, exact dual solution).
- *Granularity*: **global** (all current Loss-Free) vs **sequence-level** (MQB / CB / CDB / TTT)
  vs **owner/device-level** (Chang's proposal) vs group/local.
- *Routing*: **static top-k** vs **dynamic activation** (`s−β>0`, count varies).

**Throughline**: "one bias vector suffices for balance" (Loss-Free) → "the optimal bias is the
`(1−k/n)`-quantile of scores" (QB) → "make that quantile causal & local" (MQB). The dual of the
optimal-allocation LP keeps producing the bias form.

**Open questions worth attacking**
1. **Quality, not just balance.** Every author flags this: balance is solved, but the
   balance↔quality tradeoff (esp. sequence-level, `λ`) is unresolved at scale. Loss curves too
   close at small scale.
2. **Do we even need sequence-level balance?** When / why / how much. The "sequence collapses to
   a small model" hypothesis is untested.
3. **Owner/device-level balance** (Chang) — barely explored; hierarchical owner+expert bias.
4. **MQB bucketing** — better/adaptive bucketing than uniform-on-[0,1]-after-sigmoid (`b=100`).
5. **CDB vs QB vs MQB head-to-head** on the *same* setup, measuring both max_vio tail and
   downstream quality — the live-vs-posthoc discrepancy in Chang's results is suggestive.
6. **Interaction with first-k-dense / early layers** — first MoE layer is the recurring stress
   test; QB & MQB both target it.

---

## 8. Reproducible code snippets (from the posts)

Static QB (article 6):
```python
def quantile_bias(s, k, T=5):
    m, n = s.shape
    beta = np.zeros((1, n))
    for _ in range(T):
        alpha = np.quantile(s - beta, 1 - k / n, axis=1, keepdims=True)
        beta  = np.quantile(s - alpha, 1 - k / n, axis=0, keepdims=True)
    return beta            # inference: select top-k of s - beta
```
Dynamic one-step QB (article 7):
```python
def quantile_bias_dyn(s, k):
    m, n = s.shape
    return np.quantile(s, 1 - k / n, axis=0)   # activate experts where s - beta > 0
# analytic init: b0 = norm.ppf(1 - k/n) * sigma   (sigma ≈ sigma_w * sqrt(d))
```
MaxVio (both):
```python
def max_min_avg_vio(s, k):     # top-k version
    topk = np.argsort(-s, axis=1)[:, :k]
    f = np.bincount(topk.reshape(-1), minlength=s.shape[1]).astype(float)
    f = f / f.sum() * s.shape[1] - 1
    return f.max(), f.min(), np.abs(f).mean()
```
