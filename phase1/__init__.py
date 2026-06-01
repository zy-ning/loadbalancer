"""Phase-1 toy harness for the MoE balance<->quality tradeoff study.

Pure-numpy. No training. Operates on synthetic (and later, captured) router-score
matrices s in R^{m x n} (m tokens, n experts), top-k = k.

Convention: every balancer produces a *subtract* bias beta in R^n; the routing
decision is top-k(s - beta) (static) or (s - beta > 0) (dynamic). Loss-Free's
additive bias b maps to beta = -b.
"""
