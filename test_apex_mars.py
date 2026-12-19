"""apex-mars 真卡功能测试：FusedLayerNorm / FusedRMSNorm / FastLayerNorm / FusedAdam / FusedSGD。

判过标准（与 flash-attention-mars 测试范式一致）：
- fp16 前向 vs 参考实现 max|diff| < 2e-2
- 反向梯度 vs 参考梯度非 NaN 且在精度内
- 优化器 20 步后参数 vs torch 原生优化器 max|diff| 在精度内、loss 下降、参数有限
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

RESULTS = []


def check(name, cond, info=""):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {info}", flush=True)


def main():
    import apex
    from apex.normalization import FusedLayerNorm, FusedRMSNorm
    from apex.optimizers import FusedAdam, FusedSGD

    print(f"apex={getattr(apex, '__version__', '?')} torch={torch.__version__} "
          f"device={torch.cuda.get_device_name(0)}", flush=True)
    torch.manual_seed(0)
    dev = "cuda"

    # ---------- 1. FusedLayerNorm fp16 前向 + 反向 ----------
    B, S, H = 4, 128, 256
    x0 = torch.randn(B, S, H, device=dev, dtype=torch.float16)
    ln = FusedLayerNorm(H).to(dev).half()

    x = x0.clone().requires_grad_(True)
    y = ln(x)
    ref = F.layer_norm(x0.float(), (H,), eps=ln.eps)
    d = (y.float() - ref).abs().max().item()
    check("fused_layer_norm fwd fp16", d < 2e-2, f"maxdiff={d:.3e}")

    y.float().pow(2).sum().backward()
    # 参考梯度（fp32 计算参考前向再反传）
    xr = x0.float().clone().requires_grad_(True)
    F.layer_norm(xr, (H,), eps=ln.eps).float().pow(2).sum().backward()
    gdiff = (x.grad.float() - xr.grad).abs().max().item()
    gok = torch.isfinite(x.grad).all().item() and gdiff < 5e-2
    check("fused_layer_norm bwd fp16", gok, f"maxgradiff={gdiff:.3e} finite={torch.isfinite(x.grad).all().item()}")

    # ---------- 2. FusedLayerNorm fp32 前向 ----------
    x32 = torch.randn(B, S, H, device=dev, dtype=torch.float32)
    ln32 = FusedLayerNorm(H).to(dev)
    y32 = ln32(x32)
    ref32 = F.layer_norm(x32, (H,), eps=ln32.eps)
    d32 = (y32 - ref32).abs().max().item()
    check("fused_layer_norm fwd fp32", d32 < 1e-4, f"maxdiff={d32:.3e}")

    # ---------- 3. FusedRMSNorm fp16 前向 ----------
    xn = x0.clone()
    rms = FusedRMSNorm(H).to(dev).half()
    yr = rms(xn)
    # 参考 RMSNorm（无 affine 时 weight 默认全 1）
    w = rms.weight.detach().float() if rms.weight is not None else torch.ones(H, device=dev)
    var = xn.float().pow(2).mean(-1, keepdim=True)
    ref_rms = (xn.float() * torch.rsqrt(var + rms.eps)) * w
    dr = (yr.float() - ref_rms).abs().max().item()
    check("fused_rms_norm fwd fp16", dr < 2e-2, f"maxdiff={dr:.3e}")

    # ---------- 4. FastLayerNorm（contrib，前向 smoke） ----------
    try:
        from apex.contrib.layer_norm import FastLayerNorm
        fln = FastLayerNorm(H, eps=1e-5).to(dev).half()
        yf = fln(x0)
        dref = F.layer_norm(x0.float(), (H,), eps=1e-5)
        df = (yf.float() - dref).abs().max().item()
        check("fast_layer_norm fwd fp16", df < 2e-2, f"maxdiff={df:.3e}")
    except ImportError:
        # 可选扩展：htcc 工具链暂不支持其 PTX 屏障 asm（'l' 约束），未纳入交付
        print("[SKIP] fast_layer_norm fwd fp16  (extension not built: toolchain asm constraint)", flush=True)
    except Exception as e:  # noqa: BLE001
        check("fast_layer_norm fwd fp16", False, f"exception: {e}")

    # ---------- 5. FusedAdam vs torch.optim.Adam ----------
    torch.manual_seed(42)
    wa = torch.randn(64, 64, device=dev, dtype=torch.float32, requires_grad=True)
    wb = wa.detach().clone().requires_grad_(True)
    opt_a = FusedAdam([wa], lr=1e-2)
    opt_b = torch.optim.Adam([wb], lr=1e-2)
    loss_a = loss_b = None
    for _ in range(20):
        la = (wa ** 2).sum()
        la.backward()
        opt_a.step()
        opt_a.zero_grad()
        lb = (wb ** 2).sum()
        lb.backward()
        opt_b.step()
        opt_b.zero_grad()
        loss_a, loss_b = la.item(), lb.item()
    od = (wa.detach() - wb.detach()).abs().max().item()
    ok = od < 1e-3 and loss_a < loss_b + 1e-6 and torch.isfinite(wa).all().item()
    check("fused_adam vs torch_adam", ok,
          f"param_maxdiff={od:.3e} loss {loss_a:.6f} vs {loss_b:.6f}")

    # ---------- 6. FusedSGD vs torch.optim.SGD ----------
    torch.manual_seed(7)
    wa = torch.randn(64, 64, device=dev, dtype=torch.float32, requires_grad=True)
    wb = wa.detach().clone().requires_grad_(True)
    opt_a = FusedSGD([wa], lr=0.1)
    opt_b = torch.optim.SGD([wb], lr=0.1)
    for _ in range(20):
        la = (wa ** 2).sum()
        la.backward()
        opt_a.step()
        opt_a.zero_grad()
        lb = (wb ** 2).sum()
        lb.backward()
        opt_b.step()
        opt_b.zero_grad()
    od = (wa.detach() - wb.detach()).abs().max().item()
    check("fused_sgd vs torch_sgd", od < 1e-4 and torch.isfinite(wa).all().item(),
          f"param_maxdiff={od:.3e}")

    n_pass = sum(1 for _, ok in RESULTS if ok)
    print(f"\n==== {n_pass}/{len(RESULTS)} PASS ====", flush=True)
    sys.exit(0 if n_pass == len(RESULTS) else 1)


if __name__ == "__main__":
    main()