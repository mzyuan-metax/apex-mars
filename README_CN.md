# apex-mars

[English](README.md)

## 1. 概述

apex 是 PyTorch 的混合精度与分布式训练工具库，提供融合优化器（FusedAdam / FusedSGD）、
融合归一化层（FusedLayerNorm / FusedRMSNorm）、融合 MLP/Dense 与融合 softmax 等训练加速组件。
本仓库是 apex 的 Mars HTHPCC（hpcc）源码移植版：保持 apex 算法与接口，完成到 hpcc 工具链
（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[NVIDIA/apex](https://github.com/NVIDIA/apex)（BSD-3-Clause）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.1 | 当前版本线：完整融合算子移植 + 真卡功能验证 + 性能基线 |
| `2.25.2` | 2.25.2 | 源线存档 |

> 版本线与发布标识见 [AGENTS.md](AGENTS.md) 与 tags；本表只记上游版本。

## 2. 特性

**支持**：

1. 融合归一化层：FusedLayerNorm（前向/反向，fp16/fp32）与 FusedRMSNorm（前向，fp16），
   真卡验证。
2. 融合优化器：FusedAdam / FusedSGD，与 torch.optim 参考 20 步参数对齐，真卡验证。
3. 12 个融合扩展模块：`amp_C`、`apex_C`、`fused_dense_cuda`、`fused_layer_norm_cuda`、
   `fused_rotary_positional_embedding`、`fused_weight_gradient_mlp_cuda`、
   `generic_scaled_masked_softmax_cuda`、`mlp_cuda`、`scaled_masked_softmax_cuda`、
   `scaled_softmax_cuda`、`scaled_upper_triang_masked_softmax_cuda`、`syncbn`。

**不支持 / 已知限制**：

1. `group_norm_cuda`、`fast_layer_norm`（contrib 扩展）未纳入：其内核内联汇编使用
   64 位寄存器约束，当前 htcc 工具链不支持（细节见 [AGENTS.md](AGENTS.md)）。
2. `grouped_gemm_cuda`、`fused_swiglu_cuda` 不在本仓库源码范围内（上游较新快照才引入）。
3. `syncbn` 扩展已编译，但 SyncBatchNorm 功能验证需多卡分布式环境，未覆盖。

## 3. 功能

核心功能 / 使用场景：

1. 训练循环即插即用的融合优化器（FusedAdam / FusedSGD 替代 torch.optim）。
2. transformer 类模型的融合 LayerNorm / RMSNorm 层。
3. 融合 MLP / Dense 层与融合 dense 权重梯度路径。
4. 缩放掩码 softmax 家族（含上三角掩码变体）与旋转位置编码。
5. 经 `amp_C` 扩展的混合精度支持。

**测试覆盖**（项目有什么测什么）：

| 覆盖类别 | 覆盖率 | 明细 |
|---|---|---|
| 算子 / 融合核 | 6/6（100%） | `test_apex_mars.py` 真卡验证项全部通过 |
| 函数 API | 4/4（100%） | FusedLayerNorm / FusedRMSNorm / FusedAdam / FusedSGD 已验证 |

> 逐项判过标准与实测值见 [AGENTS.md](AGENTS.md)；性能基线见
> [mars/PERF.md](mars/PERF.md)。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见 [mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境安装并验证 apex-mars，按序执行、每步报告结果、失败即止：
1. 检测运行环境：检查 GPU 驱动与 HTHPCC SDK 是否在位；
2. 下载源码：clone 本仓库；
3. 编译：导出 HPCC_PATH / CUDA_HOME / APEX_TORCH_LOCATION 后执行
   `python setup.py bdist_wheel --cpp_ext --cuda_ext`；
4. 安装：`pip install --no-index --find-links <wheels-dir> dist/apex-*.whl`；
5. 运行 Demo 并验证：`CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py`。
```

## 5. 编译

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export APEX_TORCH_LOCATION=<torch 包目录路径>
python setup.py bdist_wheel --cpp_ext --cuda_ext
```

> 完整构建环境、依赖与注意事项见 [mars/QUICK_START.md](mars/QUICK_START.md) 与
> [AGENTS.md](AGENTS.md)；依赖见第 8 节。

## 6. 验证

```bash
pip install --no-index --find-links <wheels-dir> dist/apex-*.whl
CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py
```

> 详细验证条件与用法见 [mars/QUICK_START.md](mars/QUICK_START.md)；逐项数据见
> [AGENTS.md](AGENTS.md)。

## 7. 运行（Demo）

```bash
pip install dist/apex-*.whl
CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py
```

> 上游训练示例（ImageNet / DCGAN / simple DDP）在 `examples/`；详细运行说明见
> [mars/QUICK_START.md](mars/QUICK_START.md)。

## 8. Requirements

**硬件**：Mars GPU。

**软件**：

1. Linux x86_64，GCC ≤ 9.4（更高版本可能触发头文件兼容问题）。
2. HTHPCC SDK（提供 `htcc` 与 `tools/cu-bridge`；确切构建版本见
   [AGENTS.md](AGENTS.md)）。
3. Python 3.12 venv + Mars 版 PyTorch（CUDA DispatchKey，`device='cuda'` 即 GPU）。

**构建依赖**：`packaging`、`wheel`、`ninja`、`setuptools`。

> 依赖清单：[requirements.txt](requirements.txt)（上游）与本仓构建脚本。

## 9. Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.