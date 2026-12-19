# apex-mars

## 概述

apex 是 PyTorch 的混合精度与分布式训练工具库，提供融合优化器（FusedAdam/FusedSGD 等）、
融合归一化层（FusedLayerNorm/FusedRMSNorm）、融合 MLP/Dense 与融合 softmax 等训练加速组件。
本仓库是 apex 的 Mars HTHPCC（hpcc）源码移植版：保持 apex 算法与接口，完成到 hpcc 工具链
（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[NVIDIA/apex](https://github.com/NVIDIA/apex)（BSD-3-Clause）。
> **Mars 版本**：`apex0.1-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 融合归一化层：FusedLayerNorm（前向/反向，fp16/fp32）与 FusedRMSNorm（前向，fp16），真卡验证
- 融合优化器：FusedAdam / FusedSGD（与 torch.optim 参考 20 步对齐，真卡验证）
- 融合扩展模块：`amp_C`、`apex_C`、`fused_dense_cuda`、`fused_layer_norm_cuda`、
  `fused_rotary_positional_embedding`、`fused_weight_gradient_mlp_cuda`、
  `generic_scaled_masked_softmax_cuda`、`mlp_cuda`、`scaled_masked_softmax_cuda`、
  `scaled_softmax_cuda`、`scaled_upper_triang_masked_softmax_cuda`、`syncbn`（12 个扩展）

**不支持 / 已知限制**：
- `group_norm_cuda`、`fast_layer_norm`（contrib 扩展）未纳入：内核内联汇编的 64 位寄存器
  约束当前 htcc 工具链不支持（细节见 AGENTS.md）
- `grouped_gemm_cuda`、`fused_swiglu_cuda` 不在本仓库源码范围内（上游较新快照才引入）
- `syncbn` 扩展已编译，但 SyncBatchNorm 功能验证需多卡分布式环境，未覆盖

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.1 | 当前版本线：完整融合算子移植 + 真卡功能验证 |
| `2.25.2` | 2.25.2 | 源线存档 |

## 编译

前置条件：HPCC SDK（`htcc` + `tools/cu-bridge`）、Mars 版 PyTorch（Python venv）、
构建依赖 packaging/wheel/ninja/setuptools；完整环境与包装目录见 AGENTS.md。

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export APEX_TORCH_LOCATION=<torch 包目录路径>
python setup.py bdist_wheel --cpp_ext --cuda_ext
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py
```

测试条件：Mars GPU 真卡；FusedLayerNorm/FusedRMSNorm 前反向与 FusedAdam/FusedSGD 均与
参考实现精度内一致；逐项测试数据在 [AGENTS.md](AGENTS.md)。

## 运行

部署、Demo、模型与算子性能信息见 [AGENTS.md](AGENTS.md)。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause）；若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.