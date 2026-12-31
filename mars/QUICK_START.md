# QUICK_START — apex-mars 详细编译 / 验证 / 运行

> 根 README 第 5/6/7 节的详细版。环境口径与逐数据见仓库根 [AGENTS.md](../AGENTS.md)。

## 1. 环境准备

1. Linux x86_64，GCC ≤ 9.4（更高版本可能触发头文件兼容问题）。
2. HTHPCC SDK：提供 `htcc` 与 `tools/cu-bridge`，路径经 `HPCC_PATH` 指定。
3. Python 3.12 venv + Mars 版 PyTorch（CUDA DispatchKey，`device='cuda'` 即 GPU）。
4. 构建依赖：`packaging`、`wheel`、`ninja`、`setuptools`。

## 2. 编译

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

构建的 12 个扩展：`amp_C`、`apex_C`、`fused_dense_cuda`、`fused_layer_norm_cuda`、
`fused_rotary_positional_embedding`、`fused_weight_gradient_mlp_cuda`、
`generic_scaled_masked_softmax_cuda`、`mlp_cuda`、`scaled_masked_softmax_cuda`、
`scaled_softmax_cuda`、`scaled_upper_triang_masked_softmax_cuda`、`syncbn`。

## 3. 安装与验证

```bash
pip install --no-index --find-links <wheels-dir> dist/apex-*.whl
CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py
```

验证项与判过标准（Mars GPU 真卡实测全部通过，逐项数据见 AGENTS.md）：

| 项目 | 判过标准 |
|---|---|
| FusedLayerNorm 前向 fp16 | max\|diff\| vs 参考 < 2e-2 |
| FusedLayerNorm 反向 fp16 | 梯度有限且 vs 参考 < 5e-2 |
| FusedLayerNorm 前向 fp32 | max\|diff\| < 1e-4 |
| FusedRMSNorm 前向 fp16 | max\|diff\| vs 参考 < 2e-2 |
| FusedAdam vs torch.optim.Adam（20 步） | 参数 max\|diff\| < 1e-3 |
| FusedSGD vs torch.optim.SGD（20 步） | 参数 max\|diff\| < 1e-4 |

## 4. 运行（Demo）

1. 功能验证 Demo：`CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py`（上节）。
2. 上游训练示例：`examples/`（ImageNet / DCGAN / simple DDP），按各示例 README
   与上游用法运行；分布式示例需多卡环境。

## 5. 性能基线复现

```bash
CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py
```

结果解读与选型结论见 [PERF.md](PERF.md)。

## 6. 已知限制（调用方须知）

1. `group_norm_cuda`、`fast_layer_norm` 未纳入（htcc 不支持内核内联汇编的 64 位寄存器
   约束），细节见 AGENTS.md。
2. `syncbn` 已编译；SyncBatchNorm 功能验证需多卡分布式环境，未覆盖。
3. GCC > 9.4 可能触发头文件兼容问题——构建前确认 GCC 版本。