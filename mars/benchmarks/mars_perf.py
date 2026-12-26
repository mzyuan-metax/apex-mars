#!/usr/bin/env python3
"""apex-mars perf baseline (fused kernel latency vs torch primitives)."""
import statistics
import time

import torch
import torch.nn as nn
from apex.normalization import FusedLayerNorm
from apex.optimizers import FusedAdam

DT = torch.float16
M, N = 4096, 4096
x = torch.randn(M, N, device="cuda", dtype=DT)

fln = FusedLayerNorm(N).to(device="cuda", dtype=DT)
tln = nn.LayerNorm(N, device="cuda", dtype=DT)

def med(fn, iters=50):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)

t_fln = med(lambda: fln(x))
t_tln = med(lambda: tln(x))

P = 1024 * 1024
params = [nn.Parameter(torch.randn(P, device="cuda", dtype=torch.float32))]
grad = torch.randn(P, device="cuda", dtype=torch.float32)
fa = FusedAdam(params, lr=1e-4)
ta = torch.optim.AdamW(params, lr=1e-4)

def step(opt, g):
    for p in params:
        p.grad = g
    opt.step()

t_fa = med(lambda: step(fa, grad), iters=20)
t_ta = med(lambda: step(ta, grad), iters=20)

print(f"FusedLayerNorm {M}x{N} {DT}: {t_fln:.3f} ms vs torch LN {t_tln:.3f} ms ({t_fln/t_tln:.2f}x)")
print(f"FusedAdam step {P} params: {t_fa:.3f} ms vs AdamW {t_ta:.3f} ms ({t_fa/t_ta:.2f}x)")
print("APEX_PERF_OK")
