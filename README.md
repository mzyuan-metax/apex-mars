# apex-mars

[中文版](README_CN.md)

## 1. Overview

apex is a PyTorch utility library for mixed-precision and distributed training, providing
fused optimizers (FusedAdam / FusedSGD), fused normalization layers (FusedLayerNorm /
FusedRMSNorm), fused MLP / dense layers and fused softmax kernels for training acceleration.
This repository is the Mars HTHPCC (hpcc) source port of apex: it keeps the apex algorithms
and interfaces, adapts the build to the hpcc toolchain (`htcc` compiler + `cu-bridge` CUDA
compatibility layer), and has been built and functionally verified on a real Mars GPU.

> Upstream source: [NVIDIA/apex](https://github.com/NVIDIA/apex) (BSD-3-Clause).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 0.1 | Current version line: full fused-operator port + on-device functional verification + performance baseline |
| `2.25.2` | 2.25.2 | Source-line archive |

> Version line and release identifiers are recorded in [AGENTS.md](AGENTS.md) and in tags;
> this table lists upstream versions only.

## 2. Features

**Supported**:

1. Fused normalization layers: FusedLayerNorm (forward / backward, fp16 / fp32) and
   FusedRMSNorm (forward, fp16), verified on a real Mars GPU.
2. Fused optimizers: FusedAdam / FusedSGD, 20-step parameter alignment against the
   torch.optim reference, verified on a real Mars GPU.
3. Twelve fused extension modules: `amp_C`, `apex_C`, `fused_dense_cuda`,
   `fused_layer_norm_cuda`, `fused_rotary_positional_embedding`,
   `fused_weight_gradient_mlp_cuda`, `generic_scaled_masked_softmax_cuda`, `mlp_cuda`,
   `scaled_masked_softmax_cuda`, `scaled_softmax_cuda`,
   `scaled_upper_triang_masked_softmax_cuda`, `syncbn`.

**Not supported / known limits**:

1. `group_norm_cuda` and `fast_layer_norm` (contrib extensions) are not included: their
   kernels use a 64-bit register constraint in inline assembly that the current htcc
   toolchain does not support (details in [AGENTS.md](AGENTS.md)).
2. `grouped_gemm_cuda` and `fused_swiglu_cuda` are out of scope for this repository
   (introduced only in newer upstream snapshots).
3. The `syncbn` extension builds, but SyncBatchNorm functional verification requires a
   multi-GPU distributed environment and is not covered.

## 3. Functionality

Core capabilities / use cases:

1. Drop-in fused optimizers for training loops (FusedAdam / FusedSGD as torch.optim
   replacements).
2. Fused LayerNorm / RMSNorm layers for transformer-style models.
3. Fused MLP / dense layers and fused dense weight-gradient paths.
4. Scaled masked softmax family (including upper-triangular masked variants) and rotary
   positional embeddings.
5. Mixed-precision support via the `amp_C` extension.

**Test coverage** (what the project has, what is tested):

| Category | Coverage | Detail |
|---|---|---|
| Operators / fused kernels | 6/6 (100%) | All on-device verification items in `test_apex_mars.py` pass |
| Function API | 4/4 (100%) | FusedLayerNorm / FusedRMSNorm / FusedAdam / FusedSGD verified |

> Per-item pass criteria and measured values: [AGENTS.md](AGENTS.md);
> performance baseline: [mars/PERF.md](mars/PERF.md).

## 4. Prompts

Copy the prompt below to an AI agent (full version and constraints:
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify apex-mars on a Mars HTHPCC real-device environment. Execute the steps
in order, report the result of each step, and stop on the first failure:
1. Detect the environment: check the GPU driver and HTHPCC SDK presence;
2. Fetch the source: clone this repository;
3. Build: export HPCC_PATH / CUDA_HOME / APEX_TORCH_LOCATION, then
   `python setup.py bdist_wheel --cpp_ext --cuda_ext`;
4. Install: `pip install --no-index --find-links <wheels-dir> dist/apex-*.whl`;
5. Run the demo and verify: `CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py`.
```

## 5. Build

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HPCC_PATH/tools/cu-bridge
export APEX_TORCH_LOCATION=<path to the torch package directory>
python setup.py bdist_wheel --cpp_ext --cuda_ext
```

> Full build environment, dependencies and caveats: [mars/QUICK_START.md](mars/QUICK_START.md)
> and [AGENTS.md](AGENTS.md); dependencies: section 8.

## 6. Verification

```bash
pip install --no-index --find-links <wheels-dir> dist/apex-*.whl
CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py
```

> Detailed verification conditions and usage: [mars/QUICK_START.md](mars/QUICK_START.md);
> per-item data: [AGENTS.md](AGENTS.md).

## 7. Run (Demo)

```bash
pip install dist/apex-*.whl
CUDA_VISIBLE_DEVICES=0 python test_apex_mars.py
```

> Upstream training examples (ImageNet / DCGAN / simple DDP) live in `examples/`;
> detailed run notes: [mars/QUICK_START.md](mars/QUICK_START.md).

## 8. Requirements

**Hardware**: a Mars GPU.

**Software**:

1. Linux x86_64 with GCC ≤ 9.4 (newer GCC may hit header compatibility issues).
2. HTHPCC SDK providing `htcc` and `tools/cu-bridge` (the exact build version is recorded
   in [AGENTS.md](AGENTS.md)).
3. Python 3.12 venv with the Mars build of PyTorch (CUDA DispatchKey; `device='cuda'`
   is the GPU).

**Build dependencies**: `packaging`, `wheel`, `ninja`, `setuptools`.

> Dependency lists: [requirements.txt](requirements.txt) (upstream) and this repository's
> build scripts.

## 9. Release

Each version is published as a tag with prebuilt wheel attachments; see the
[Releases](../../releases) page.
License and citation: see [LICENSE](LICENSE) (BSD-3-Clause); if this work helps your
research, please cite the original work.

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.