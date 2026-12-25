# InfiniTrain CIFAR-10 Vision Training & PyTorch Alignment

This directory provides end-to-end convolutional vision model training (`ResNet-18` and `MobileNetV2`), PyTorch numerical alignment, stateless functional vision APIs (`nn::function::{Conv2d, BatchNorm2d, MaxPool2d, AdaptiveAvgPool2d, Flatten}`), checkpointing, native `.safetensors` / `.ckpt` / `.bin` weight import & export, `BF16` and `FP16 + GradScaler` mixed-precision Tensor Core training, and 2-GPU DistributedDataParallel (DDP) support (with automatic BN buffer synchronization and unwrapped `StateDict` export) on InfiniTrain.

## 1. Environment & Build

- Tested toolchain:
  - Target `2 × RTX 5090` Phase 3 acceptance: Ubuntu 24.04, GCC 13.3, CMake 4.5.1, CUDA Toolkit 13.2 (`V13.2.86`, `sm_120`), Driver 620.70.10, NCCL (`nvidia.nccl` cu132), Python 3.14 + PyTorch `2.14.0+cu132`.
  - Local dev (`RTX 5060 Laptop 8 GB`): WSL2 Linux, GCC 13.4, CMake 4.5.1, CUDA Toolkit 12.8, NCCL 2.30.7, Python 3.12 + PyTorch `2.11+cu128`.
- Blackwell (`sm_120`, e.g., RTX 5090 / RTX 5060) is included automatically in the root `CMakeLists.txt` default `CMAKE_CUDA_ARCHITECTURES` when CUDA >= 12.8 is detected, and can also be overridden explicitly:

```bash
# CPU build + tests
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBUILD_TEST=ON -DUSE_CUDA=OFF -DUSE_NCCL=OFF
cmake --build build/cpu -j 12 --target cifar10 test_vision_cpu

# CUDA + NCCL build + tests (set CMAKE_CUDA_ARCHITECTURES for your GPU, e.g. 120 for RTX 5090/5060)
cmake -S . -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBUILD_TEST=ON -DUSE_CUDA=ON -DUSE_NCCL=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/cuda -j 12 --target cifar10 test_vision_cuda
```

## 2. CIFAR-10 Dataset Preparation

Place the official CIFAR-10 C binary distribution files under `data/cifar10/cifar-10-batches-bin/` (containing `data_batch_1.bin` .. `data_batch_5.bin`, `test_batch.bin`, and `batches.meta.txt`):

```bash
mkdir -p data/cifar10
curl -L https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz -o data/cifar10/cifar-10-binary.tar.gz
tar -xzf data/cifar10/cifar-10-binary.tar.gz -C data/cifar10
```

## 3. Single-Source Model Definition

Both C++ (`example/cifar10/models.{h,cc}`) and Python (`example/cifar10/scripts/export_and_align.py`) construct `ResNet-18` (CIFAR `3x3 stride=1` stem) and `MobileNetV2` (`width_mult=1.0`, CIFAR `stride=1` stem) from the shared schema in [`model_config.json`](model_config.json).

## 4. Training, Checkpointing, Autocast & DDP Commands

### Baseline 20-Epoch FP32 Training (CUDA)

```bash
# ResNet-18
./build/cuda/cifar10 --model=resnet18 --device=cuda --dtype=float32 \
  --data_dir=data/cifar10 --config_path=example/cifar10/model_config.json \
  --batch_size=128 --epochs=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --augment=true --seed=42 --save=checkpoints/resnet18 --save_epoch=10

# MobileNetV2
./build/cuda/cifar10 --model=mobilenet_v2 --device=cuda --dtype=float32 \
  --data_dir=data/cifar10 --config_path=example/cifar10/model_config.json \
  --batch_size=128 --epochs=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --augment=true --seed=42
```

### Checkpoint Resume

```bash
./build/cuda/cifar10 --model=resnet18 --device=cuda --dtype=float32 \
  --data_dir=data/cifar10 --config_path=example/cifar10/model_config.json \
  --batch_size=128 --epochs=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --augment=true --load=checkpoints/resnet18/epoch_10
```

### Mixed-Precision Training (`BF16` & `FP16 + GradScaler`)

```bash
# FP16 Autocast + automatic dynamic GradScaler (Tensor Core Winograd F(2x2, 3x3))
./build/cuda/cifar10 --model=resnet18 --device=cuda --dtype=float16 \
  --data_dir=data/cifar10 --config_path=example/cifar10/model_config.json \
  --batch_size=128 --epochs=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --augment=true --save=resnet18_fp16.safetensors

# BF16 Autocast
./build/cuda/cifar10 --model=resnet18 --device=cuda --dtype=bfloat16 \
  --data_dir=data/cifar10 --config_path=example/cifar10/model_config.json \
  --batch_size=128 --epochs=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --augment=true
```

### CPU Execution & Verification

```bash
./build/cpu/cifar10 --model=resnet18 --device=cpu \
  --data_dir=data/cifar10 --config_path=example/cifar10/model_config.json \
  --batch_size=16 --epochs=1 --max_steps=3 --log_interval=1
```

### 2-GPU DDP & Shard Verification

```bash
# Verify non-overlapping full-coverage shards and 2-shard averaged gradient equivalence
./build/cuda/cifar10 --verify_shards --model=resnet18 --device=cuda \
  --data_dir=data/cifar10 --config_path=example/cifar10/model_config.json

# Launch 2-GPU NCCL DDP training on a 2-GPU host (per-rank bs=64 -> global_bs=128;
# on cross-socket / VFIO cloud VMs, prefix with NCCL_P2P_DIRECT_DISABLE=1 NCCL_IB_DISABLE=1
# or NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1, auto-probed by run_5090_full_suite.sh)
./build/cuda/cifar10 --model=resnet18 --device=cuda --nthread_per_process=2 \
  --data_dir=data/cifar10 --config_path=example/cifar10/model_config.json \
  --batch_size=64 --epochs=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --augment=true
```

## 5. PyTorch Numerical Alignment, Weight Export & Kernel Comparison

```bash
# Full CPU & CUDA numerical alignment suite vs PyTorch (177 assertions, TF32 disabled)
python3 example/cifar10/scripts/export_and_align.py --align --devices cpu cuda

# Export PyTorch weights into standard .safetensors (or native .ckpt / .bin) and evaluate
python3 example/cifar10/scripts/export_and_align.py --model=resnet18 --export_weights=/tmp/resnet18.safetensors
./build/cuda/cifar10 --model=resnet18 --device=cuda --eval_only --load=/tmp/resnet18.safetensors \
  --data_dir=data/cifar10 --config_path=example/cifar10/model_config.json

# Compare 5-tier CUDA Conv2d kernels (naive / strided_gemm / gemm / default winograd+1x1 / optional -DUSE_CUDNN=ON cudnn)
INFINITRAIN_CONV2D_ALGO=naive        ./build/cuda/cifar10 --model=resnet18 --device=cuda --bench_steps=5
INFINITRAIN_CONV2D_ALGO=strided_gemm ./build/cuda/cifar10 --model=resnet18 --device=cuda --bench_steps=20
INFINITRAIN_CONV2D_ALGO=gemm         ./build/cuda/cifar10 --model=resnet18 --device=cuda --bench_steps=20
INFINITRAIN_CONV2D_ALGO=winograd     ./build/cuda/cifar10 --model=resnet18 --device=cuda --bench_steps=20

# Toggle fused BatchNorm2d + ReLU/ReLU6 kernel (enabled by default: 1)
INFINITRAIN_FUSE_BN_ACT=0 ./build/cuda/cifar10 --model=mobilenet_v2 --device=cuda --bench_steps=20 --bench_synthetic=true

# PyTorch compute benchmark comparing cudnn.benchmark=False vs True (allow_tf32=False)
python3 example/cifar10/scripts/export_and_align.py --config example/cifar10/model_config.json \
  --benchmark --compare_cudnn_benchmark --bench_steps=30

# Pure device compute benchmark (32x32 CIFAR stem vs 224x224 ImageNet stem, pinned async prefetcher enabled by default)
./build/cuda/cifar10 --model=resnet18 --device=cuda --bench_steps=20 --bench_synthetic=true --prefetch=true
./build/cuda/cifar10 --model=resnet18 --device=cuda --image_size=224 --cifar_stem_override=0 --bench_steps=20 --bench_synthetic=true

# Steady-state pure-training operator profiling (-DPROFILE_MODE=ON build; skips warmup and eval)
./build/cuda_prof/cifar10 --model=mobilenet_v2 --device=cuda --dtype=float16 --batch_size=128 \
  --bench_steps=50 --bench_synthetic=true --profile_prefix=results/prof_mv2_fp16

# PyTorch 20-epoch Apple-to-Apple training baseline (vectorized multi-worker DataLoader)
python3 example/cifar10/scripts/export_and_align.py --config example/cifar10/model_config.json \
  --data_dir data/cifar10 --train_pytorch --model=mobilenet_v2 --dtype=float16 --epochs=20 --batch_size=128 --num_workers=4
```

> **Note on Phase 3 Kernel, Multi-Tensor Optimizer, Numerical Stability & DDP Upgrades**: `Conv2d` (`auto` / `winograd`) uses tile-chunked `Winograd F(2x2, 3x3)` for both backward data (`dX`) and backward weight (`dW`) with exact `2^-2` (`0.25f`) `FP16` input/grad-output pre-scaling (compensated by cuBLAS `alpha = 4.0 / 16.0` in `FP32` workspace accumulation) to prevent high-scale `GradScaler` overflow, plus zero-transpose strided batched GEMMs for `1x1` convolutions (`N > 1, out_HW >= 256`); low-precision (`FP16`/`BF16`) `Conv2dBackward` accumulates `grad_weight`/`grad_bias` directly in `FP32`; `BatchNorm2d` uses Chan's parallel Welford algorithm (`Pack128` packet-centered `FP32` + `double` block/Split-K reduction), centered `(x - mean) * scale + beta` apply, and `NaN` propagation across fused `ReLU`/`ReLU6` and `MaxPool2d`; `GradScaler` and `optimizers::SGD` use constant-parameter-pack multi-tensor kernels (`GradUnscaleAndCheckFiniteMulti` / `SGDAccumulateGradMulti`, `kMaxMultiTensors = 64`, `float4` 128-bit vectorization, warp `__any_sync` overflow check, cached pinned host `found_inf` flag), reducing per-step optimizer + unscale kernel launches from `316` to `6` on MobileNetV2 and `124` to `2` on ResNet-18 while keeping deduplicated FP32 loss scaling and 2-stage all-or-nothing overflow safety; `AsyncBatchPrefetcher` releases slots immediately after `Backward()` with GPU `StreamWaitEvent(h2d_stream_, compute_done)` and caps OpenMP augmentation threads (`<= 4`); `DistributedDataParallel` exposes `SyncBuffers` (syncing floating-point averages and `int64` `num_batches_tracked`) plus optional `broadcast_buffers`; and CIFAR-10 evaluation covers all `10,000 / 10,000` test samples via strided indices with device-side epoch loss accumulation during training. All unit tests (`test_vision_cuda` `21 / 21`, CPU CTest `331 / 331`, CUDA CTest `357 / 357`), 177-item PyTorch alignment, and 50-step multi-tensor profiling (`50` launches per op on MobileNetV2 FP16) are verified on both local `RTX 5060` and `2 × RTX 5090` (`CUDA 13.2`, `5090_results_phase3.tar.gz`) at HEAD.

## 6. Turnkey Full-Suite Reproduction & Summary (`2 × RTX 5090` / Multi-GPU / Single-GPU)

Run the turnkey end-to-end suite script from the repository root to execute CPU/CUDA/PROFILE builds, CTest, 177-item PyTorch alignment, `32x32` & `224x224` benchmarks, 8-stage Waterfall ablation, steady-state operator profiling, 2-GPU NCCL DDP scaling (with automatic `nvidia-nccl-cu12` / `NCCL_P2P_DIRECT_DISABLE=1` probe and `OMP_NUM_THREADS=16` cap), 20-epoch training + resume + PyTorch baselines, and Markdown table aggregation:

```bash
# Default: CUDA_ARCH=120, EPOCHS=20, OUT_DIR=./results_5090
bash example/cifar10/scripts/run_5090_full_suite.sh

# Re-generate Markdown summary tables from any results directory
python3 example/cifar10/scripts/summarize_5090_results.py --results_dir results_5090 --out_md results_5090/summary_5090.md
```
