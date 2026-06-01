# MoE Load Balancing — balance↔quality tradeoff

Research on Mixture-of-Experts load balancing, studying the **balance↔quality tradeoff**
through a training-free "router-score regret" proxy.

## Start here
- **`RESEARCH.md`** — project ground truth (status, decisions, TODOs, full log). Read the
  *Pipeline Status* first to see where we are.
- **`notes/phase1_report.md`** — Phase-1 results with embedded figures.
- **`notes/lit_moe_load_balance.md`** — literature synthesis (Su's MoE环游记 + Chang's CB/CDB).
- **`notes/phase1_findings.md`** — detailed findings log.

## Phase-1 harness (pure numpy, no deps beyond numpy)
```
python3 -m phase1.run_global      # global frontier + named methods (certified optimal)
python3 -m phase1.run_partial     # partial-balance knobs (capacity vs lambda vs sparsify)
python3 -m phase1.run_c1          # C1 online Partial-QB validation
python3 -m phase1.run_sequence    # sequence methods MQB/CB/CDB
python3 -m phase1.run_c2          # C2 aggregate vs running balance
python3 -m phase1.diag_dual       # LP duality-gap certification
python3 -m phase1.generate_figs   # SVG figures -> phase1/results/figs/
```
Outputs land in `phase1/results/` (JSON/CSV) and `phase1/results/figs/` (SVG).

## Two contributions (to validate in Phase 2 on real MoE training)
- **C1 — Partial-QB** (`phase1/partial_qb.py`): QB generalized to a capacity-factor knob;
  optimal partial balance at ~QB cost, beats lambda-scaling 1.4–2.1× at matched balance.
- **C2 — aggregate vs running sequence balance**: the distinction the literature conflates;
  CDB's aggregate win is "fake-local" (sacrifices prefix balance).

**Central hypothesis (Phase 2):** LM-loss degradation is ~monotone in router-score regret.
Phase 2 = small fixed-top-k MoE training.
