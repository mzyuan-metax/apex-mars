# apex-mars 构建与验证指南（HPCC 栈）

本仓库是 NVIDIA [apex](https://github.com/NVIDIA/apex) 面向 Mars HTHPCC（hpcc）软件栈的适配版本，
编译链为 `nvcc/gnu → cu-bridge(cucc) → htcc`。本文档描述构建、测试过程与已知边界。


> **Mars 版本**：`apex0.1-hpcc3.10.2.6`。

## 环境要求

- Linux x86_64，GCC ≤ 9.4（更高版本可能触发头文件兼容问题）
- HPCC SDK（提供 `htcc` 与 `tools/cu-bridge`），路径通过 `HPCC_PATH` 指定
- cu-bridge（随 SDK 提供；`CUDA_HOME` 指向 `<HPCC_PATH>/tools/cu-bridge`）
- Python 3.12 venv + Mars 版 PyTorch（CUDA DispatchKey，`device='cuda'` 即 GPU）
- 构建依赖：`packaging`、`wheel`、`ninja`、`setuptools`（`packaging.version` 直接使用，
  不依赖已废弃的 `pkg_resources`）

## 构建

```bash
export HPCC_PATH=/path/to/hpcc
export HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge     # 含 bin/cucc、include、lib
export PATH=$CUDA_HOME/bin:$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3         # 共享/无卡环境防探测挂起
export MAX_JOBS=32

# APEX_TORCH_LOCATION 指向 torch 包目录（含 include/ 与 lib/），
# 供构建扩展模块定位 torch/extension.h 与 libtorch
export APEX_TORCH_LOCATION=$VIRTUAL_ENV/lib/python3.12/site-packages/torch

# 版本号（可选）：默认 0.1+<git-sha>
export BUILD_VERSION="0.1+mars<SDK版本>torch<torch版本>"

python setup.py bdist_wheel --cpp_ext --cuda_ext
# 产物：dist/apex-*.whl（12 个扩展 .so）
```

构建的扩展（`--cpp_ext --cuda_ext`）：
`amp_C`、`apex_C`、`fused_dense_cuda`、`fused_layer_norm_cuda`、
`fused_rotary_positional_embedding`、`fused_weight_gradient_mlp_cuda`、
`generic_scaled_masked_softmax_cuda`、`mlp_cuda`、`scaled_masked_softmax_cuda`、
`scaled_softmax_cuda`、`scaled_upper_triang_masked_softmax_cuda`、`syncbn`。

## 真卡功能验证

```bash
pip install --no-index --find-links <wheels-dir> dist/apex-*.whl
CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py
```

验证项与判过标准（Mars GPU 真卡实测全部通过）：

| 项目 | 判过标准 | 实测 |
|---|---|---|
| FusedLayerNorm 前向 fp16 | max\|diff\| vs 参考 < 2e-2 | 1.8e-3 |
| FusedLayerNorm 反向 fp16 | 梯度有限且 vs 参考 < 5e-2 | 3.3e-3 |
| FusedLayerNorm 前向 fp32 | max\|diff\| < 1e-4 | 7.2e-7 |
| FusedRMSNorm 前向 fp16 | max\|diff\| vs 参考 < 2e-2 | 1.9e-3 |
| FusedAdam vs torch.optim.Adam（20 步） | 参数 max\|diff\| < 1e-3 | 4.8e-7 |
| FusedSGD vs torch.optim.SGD（20 步） | 参数 max\|diff\| < 1e-4 | 0 |

## 已知边界（相对上游/官方发行物的差距）

1. **`group_norm_cuda`、`fast_layer_norm`（contrib 扩展）未纳入**：其内核使用
   `red.release.gpu` / `ld.global.acquire` 屏障内联汇编与 `"l"`（64 位）寄存器约束，
   当前 htcc 工具链不支持该约束（`invalid input constraint 'l' in asm`），
   需工具链侧支持或内核级移植后再纳入。
2. **`grouped_gemm_cuda`、`fused_swiglu_cuda` 不在本仓库源码范围内**（上游较新快照才引入）。
3. `syncbn` 扩展已编译，但 SyncBatchNorm 功能验证需要多卡分布式环境，未在本指南覆盖。

## 相对上游的主要修改

- `setup.py` / `hpcc_fake_torch_extension.py`：构建扩展模块适配 hpcc 栈
  （`CUDA_HOME` 探测 cu-bridge、`cucc` 编译器、`HPCC_PATH` 环境变量口径、
  `APEX_TORCH_LOCATION` 定位 torch 头文件/库）。
- `hpcc_fake_torch_extension.py`：`pkg_resources.packaging` 改为直接 `import packaging.version`
  （兼容 setuptools ≥ 82 / Python 3.12）。
- `csrc/mlp.cpp`：dispatch 宏参数 `Tensor.type()` → `Tensor.scalar_type()`
  （torch 2.x 已移除隐式转换）。
- 版本号后缀：`BUILD_VERSION` 环境变量（如 `0.1+mars<SDK>torch<ver>`）。

## 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-31 | 全树审计（推送前） | docs/readme-align-105 | AUDIT PASS | 真命中 2：README SDK 版本号、AGENTS.md X 系型号；误报 0 | 均已修复后重扫通过 |