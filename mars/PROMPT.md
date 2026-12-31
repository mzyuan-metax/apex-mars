# PROMPT — apex-mars 完整提示词与约束

> 根 README「提示词」节的完整版。给 AI agent 在 Mars HTHPCC 真机环境执行
> apex-mars 的安装与验证。

## 完整提示词

```text
在 Mars HTHPCC 真机环境安装并验证 apex-mars，按序执行、每步报告结果、失败即止：
1. 检测运行环境：检查 GPU 驱动与 HTHPCC SDK 是否在位（htcc、tools/cu-bridge）；
2. 下载源码：clone 本仓库（Mars HTHPCC 移植版 apex）；
3. 编译：导出 HPCC_PATH / HPCC_CLANG_PATH / CUDA_HOME / PATH / LD_LIBRARY_PATH /
   HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3 / MAX_JOBS / APEX_TORCH_LOCATION 后执行
   `python setup.py bdist_wheel --cpp_ext --cuda_ext`，确认 dist/apex-*.whl 产出；
4. 安装：`pip install --no-index --find-links <wheels-dir> dist/apex-*.whl`；
5. 运行 Demo 并验证：`CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py`，
   确认 6 项验证全 PASS（判过标准见 mars/QUICK_START.md）。
```

## 约束

1. 编译链为 `nvcc/gnu → cu-bridge(cucc) → htcc`，不直接调用 nvcc。
2. GCC ≤ 9.4；更高版本可能触发头文件兼容问题。
3. `APEX_TORCH_LOCATION` 必须指向 torch 包目录（含 `include/` 与 `lib/`）。
4. 共享/无卡环境设 `HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3` 防探测挂起。
5. 零真机操作之外的一切环境细节（完整 export 块、踩坑、已知边界）见仓库根
   [AGENTS.md](../AGENTS.md)；详细步骤见 [QUICK_START.md](QUICK_START.md)。
6. `group_norm_cuda` / `fast_layer_norm` 缺口与 `syncbn` 多卡限制为已知边界，
   验证不覆盖属预期，不判失败。