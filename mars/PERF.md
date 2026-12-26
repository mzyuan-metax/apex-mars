# PERF — apex-mars 性能台账（2026-12-26 优化轮 #19）

> 方法：`mars/benchmarks/mars_perf.py`（融合核时延中位 n=50/20 vs torch 原语等价路径，
> fp16/fp32 口径分列）。真机：Mars GPU0 pin，fa-venv（apex mars 构建 + torch 2.13+mars）。
> 复现：`CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。

## 基线（2026-12-26 实测）

| 面 | apex ms | torch ms | 比值 |
|---|---|---|---|
| FusedLayerNorm 4096×4096 fp16 | 0.196 | 0.114（nn.LayerNorm） | **1.72x**（apex 慢） |
| FusedAdam step（1M params fp32） | 0.142 | 0.289（AdamW） | **0.49x**（apex 快 2x） |

## 解读与优化结论

1. **FusedAdam 在 mars 栈兑现融合收益**（0.49x）：单 kernel 更新 vs AdamW 多 kernel
   路径——优化器面融合核价值成立。
2. **FusedLayerNorm 反慢 1.72x**：torch 原生 LN 路径（hcDNN/torch 内核）在 mars 栈
   快于 apex 移植核——融合 LN 的价值面需按栈内核库对照复评（诚实入档：移植核非
   栈内最优 LN 路径；功能判据以仓内 pytest 对拍门禁为准）。
3. 两核时延均亚毫秒级——apex 面非服务瓶颈；选型结论：优化器用 FusedAdam、
   LN 走栈内 torch 路径（除非功能契约要求 apex 语义）。
4. group_norm/fast_layer_norm 缺口（htcc 'l' 寄存器约束）维持 AGENTS 在档口径。

## 复现命令

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=<torch/lib>:/opt/hpcc/ompi/lib:...
CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py
```
