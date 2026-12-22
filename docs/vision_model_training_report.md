# InfiniTrain 小型视觉模型训练支持技术报告

> 对应赛题：2026 秋季启元人工智能大赛 · 训练系统赛道 · 赛题 2-2《InfiniTrain 小型视觉模型训练支持》  
> 开发分支：`2026-fall-maclejc-T2-2-2`  
> 目标验收双卡平台：Ubuntu 24.04 + GCC 13.3.0 + CUDA 12.8 (`V12.8.93`, `sm_120`) + **2 × NVIDIA GeForce RTX 5090 (32 GB × 2)** + Driver 610.43.02 + NCCL 2.30 + PyTorch 2.6.0+nv25.01 *(Phase 2 最新双卡全量实测)*  
> 本地开发与验证平台：WSL2 (Linux) + GCC 13.4.0 + CMake 4.5.1 + CUDA 12.8.2 (`sm_120`, NVIDIA GeForce RTX 5060 Laptop GPU 8 GB) + NCCL 2.30.7 + PyTorch 2.11.0+cu128 *(Phase 2 最新全量重测)*

---

## 第一部分：设计文档

### 1.1 总体架构与文件组织

本次扩展在不破坏 InfiniTrain 现有 LLM（`gpt2`、`llama3`、`mixtral`、`qwen3`）与 `mnist` 公开接口及回归测试的前提下，为框架补充了完整的二维卷积神经网络前反向算子、无状态 `nn::function` 函数式接口、训练/推理模式切换、参数与缓冲分离、动量 SGD 与余弦退火调度、端到端 CIFAR-10 训练/断点续训/双卡 DDP 能力，以及与 PyTorch 共享单源配置的数值对齐体系。

```mermaid
flowchart TB
    A["example/cifar10 (main.cc, models.cc, dataset.cc, AsyncBatchPrefetcher)"] --> B["nn::Module / Functional (Train/Eval, Buffers, nn::function::*)"]
    B --> C["Autograd + AMP (Conv2d, BatchNorm2d+Act, MaxPool2d, AdaptiveAvgPool2d, GradScaler)"]
    C --> D["Dispatcher (DeviceGuard, EnsureContiguous)"]
    D --> E1["CPU Kernels (OpenMP, BF16/FP16/FP32)"]
    D --> E2["CUDA Kernels (Chunked Winograd F(2x2,3x3) Fwd/dX/dW, Zero-Transpose 1x1, Pack128 BN+Act)"]
    A --> F["DDP + Checkpoint (AllReduce Grads & BN Buffers Sync, raw_model StateDict, safetensors/CKPT)"]
```

| 模块层级 | 主要文件 | 核心职责 |
| :--- | :--- | :--- |
| 框架核心与生命周期 | `infini_train/include/nn/modules/module.h`、`infini_train/src/nn/modules/module.cc`、`container.cc`、`parallel_functional.cc`、`include/dataset.h`、`src/dataloader.cc` | 递归 `Train(bool)`/`Eval()` 模式切换；`NamedBuffers()`/`buffer()` 与参数严格分离；`Module::To(DataType)` 保护整型缓冲；`Sequential` 输入非破坏复制；`Replicate` 模式同步；`Dataset::GetBatchRange` 批量取样抽象 |
| 连续性与混合精度 | `infini_train/include/{tensor,autocast,grad_scaler,datatype}.h`、`src/{tensor,grad_scaler,datatype}.cc`、`kernels/{cpu,cuda}/{accumulate_grad,elementwise}.*` | 集中式 `Tensor::EnsureContiguous()`；**原生 AMP `BatchNorm2d`（`BF16`/`FP16` 激活 I/O + `FP32` 统计量与参数）**；`Conv2d`/`Linear` (`kLowerPrecision`) 接入 `Autocast`；**框架级 `GradScaler` 支持可选 `ProcessGroup *pg` 跨卡 `AllReduce(kMax)` 溢出标志同步**；补齐 CUDA `FP16` 与 CPU `BF16`/`FP16` `elementwise`/`AccumulateGrad` |
| 设备内存管理与异步预取 | `core/runtime/{device_guard,cuda/cuda_guard_impl,cpu/cpu_guard_impl}.{h,cc}`、`example/cifar10/dataset.*`、`example/cifar10/main.cc` | 新增跨后端 `MallocHost`/`FreeHost` 页锁定（Pinned）主机内存接口；**双缓冲 `AsyncBatchPrefetcher` + 独立 H2D CUDA Stream + Event 同步**，将 CPU 批量增广与 H2D DMA 与 GPU 计算重叠；OpenMP 批量预抽样 RNG |
| 优化器、调度器与续训 | `infini_train/include/optimizer.h`、`src/optimizer.cc`、`lr_scheduler.{h,cc}`、`src/checkpoint/{checkpoint,save_planner}.cc`、`kernels/{cpu,cuda}/accumulate_grad.*` | `optimizers::SGD` 支持 `momentum` / `dampening` / `weight_decay` / `nesterov` 及 `sgd.*` 状态持久化；`lr_schedulers::CosineAnnealingLR` 与 `GradScaler` 状态持久化 |
| 视觉 Autograd、Module 与 Functional | `include/autograd/{conv,pooling,normalization,activations}.h`、`src/autograd/*.cc`、`include/nn/modules/{conv,pooling,flatten,normalization,activations}.h`、`src/nn/modules/*.cc`、`include/nn/functional.h`、`src/nn/functional.cc` | `Conv2d`（通用 `dilation` 与倍增深度卷积）、**可融合 `BatchNorm2d(BnActivation::{kNone,kRelu,kRelu6}, affine, track_running_stats)`（`INFINITRAIN_FUSE_BN_ACT=1` 默认开启，低精度量化精确门控）**、`MaxPool2d`（支持 `stride <= 0` 回退 `kernel_size` 与 `padding <= kernel_size / 2` 校验）、`AdaptiveAvgPool2d`、`Flatten`、`ReLU`、`ReLU6`；新增 `nn::function::{Conv2d, BatchNorm2d, MaxPool2d, AdaptiveAvgPool2d, Flatten}` 函数式接口 |
| CPU / CUDA 内核 | `src/kernels/cpu/{conv2d,batchnorm2d,pooling,relu,elementwise,accumulate_grad}.cc`、`src/kernels/cuda/{conv2d,batchnorm2d,pooling,relu,linear,elementwise,accumulate_grad}.cu` | CUDA：**`FP32`/`BF16`/`FP16` Tensor Core 分块 `Winograd F(2x2,3x3)`（同时覆盖前向 `Y`、反向 `dX` 与反向 `dW`）**、**大空间 `1×1` 零转置 Strided Batched GEMM**、**`FP16`/`BF16` 权重/偏置梯度直出 `FP32` 累加（避免 `Cast` 损失）**、`32x33` 共享内存无 Bank Conflict 转置、`BatchNorm2d` 内循环 `FP32` 累加 + 展平 `Pack128<T>` 全分支向量化、`Depthwise 3×3 (s=1,2)` 循环展开；CPU：补齐 `BF16`/`FP16`/混合精度 `SGDAccumulateGrad` 分发、提升 `DispatchCpuFunc` 至像素循环外部 |
| 单元测试 | `tests/vision/CMakeLists.txt`、`tests/vision/test_vision_ops.cc` | **16 组** CPU/CUDA 参数化单元测试（新增 `FunctionalVisionOps`、低精度 `LowPrecisionSgdMomentumNesterov` 与多块 `MultiChunkWinogradVsNaiveConv2d` 对拍测试） |
| CIFAR-10 应用与对齐工具 | `example/cifar10/{model_config.json,dataset.{h,cc},models.{h,cc},main.cc,README.md}`、`example/cifar10/scripts/{export_and_align.py,run_5090_full_suite.sh,summarize_5090_results.py}` | 单源 JSON 构建、DDP 评估/存盘前跨卡同步 BN `Buffers()`（`AllReduce` 均值）并基于未包装 `raw_model` 导出 `StateDict`、**177 项** PyTorch 对齐（含 AMP Winograd `dX+dW` 验证）、稳态 Profiling 与一键全套回归脚本 |
| 构建、规范与合规文件 | `CMakeLists.txt`、`tests/CMakeLists.txt`、`.gitignore`、`HONOR_CODE.md`、`REFERENCE.md` | CUDA >= 12.8 默认补充 Blackwell `sm_120`、可选 `USE_CUDNN`、全量通过 `clang-format-16` / `Black` / `clang-tidy-18` (`InfiniTrainTidy.so`, 216 TUs) / `IWYU` (192 TUs) |

---

### 1.2 `nn::Module` 模式管理、Parameter/Buffer 分离与连续性契约

1. **递归模式切换（`Train` / `Eval`）**：  
   在 `nn::Module` 中新增 `virtual void Train(bool mode = true)`、`void Eval()` 与 `bool is_training() const`，默认 `training_ = true`。`Train(mode)` 递归遍历 `modules_` 子模块并同步状态；`parallel::function::Replicate` 在复制参数后同步将源模块的 `is_training()` 状态传递至各副本，保证 DDP/DP 多卡副本与主模型处于一致的训练/推理模式。
2. **Parameter 与 Buffer 严格分离**：  
   在 `Module` 新增 `Buffers()`、`NamedBuffers()`、`has_buffer()`、`buffer()` 与 `mutable_buffer()`：
   - `Optimizer` 仅接收 `Parameters()` / `NamedParameters()`，确保 `BatchNorm2d` 的 `running_mean`、`running_var`、`num_batches_tracked` 绝不进入 `Optimizer::Step()`。
   - `Module::To(Device)` 同时迁移 `parameters_` 和 `buffers_`；而 `Module::To(DataType)` 仅转换浮点型 tensor，保护 `kINT64` 类型的 `num_batches_tracked` 在切换为 `bfloat16` 时不被误转换。
   - `Module::StateDict()`、`Module::BuildShardedStateDict()` 与 `LoadStateDict()` 统一包含 `parameters_` 与 `buffers_`，使本地/分布式 Checkpoint 自动完整保存并恢复 BN 统计量。
3. **集中式连续性契约（`EnsureContiguous`）**：  
   在 `Tensor` 中集中实现 `Tensor::EnsureContiguous()`（位于 `infini_train/include/tensor.h` 与 `src/tensor.cc`），由上层视觉算子（`Conv2d`、`BatchNorm2d`、`MaxPool2d`、`AdaptiveAvgPool2d`、`ReLU`、`ReLU6`）在入口统一调用；内核默认输入为连续内存，同时修正了 `Tensor::Flatten` 上界越界问题。

---

### 1.3 视觉算子前反向设计（CPU & CUDA）

#### (1) `Conv2d`（5 级渐进式高性能 CUDA 体系：`FP32/BF16/FP16 Winograd` / 合并 CNHW 单次 GEMM / Split-K Depthwise / Naive / 可选 cuDNN）
- **支持特性**：通用 `kernel_size`、`stride`、`padding`、**任意空洞率 `dilation = (dH, dW)` ($d_H, d_W \ge 1$)**、通用 `groups`（含 `groups == 1`、`1 < groups < C_in` 及**任意通道倍增因子 $K = C_{\text{out}} / C_{\text{in}} \ge 1$ 的深度卷积 `groups == in_channels`**）、可选 `bias`。
- **前向/反向多级优化设计（支持 `INFINITRAIN_CONV2D_ALGO=winograd|gemm|strided_gemm|naive|cudnn`，默认 `auto = winograd` 自研内核）**：
  1. **自研全精度 + Tensor Core 混合精度分块 `Winograd F(2x2, 3x3)`（前向 `Y` + 反向 `dX` + 反向 `dW`）及大空间 `1×1` 零转置 GEMM（`winograd` / 默认 `auto`）**：  
     针对视觉主干最核心的 `3x3, stride=1, padding=1, dilation=1, groups=1` 卷积（`auto` 模式下对 $C_{\text{in}}, C_{\text{out}} \ge 16$ 的主干残差层自动启用，而首层 `conv1` $C_{\text{in}}=3$ 自动走 `K=27` 的合并 `CNHW` 单次 GEMM 以规避 $134\text{ MB}$ 频域扩张流量），统一模板化支持 **`FP32`、`BF16` 与 `FP16`** 的 Lavin & Gray 最小滤波变换：
     - **分块频域切片 (`ChooseWinogradChunkN`, $k_{\text{target}} = 4096$)**：将长批大小/大特征图按空间 tile 流式切块执行，将频域缓冲封顶在 L2/显存甜点区间；
     - `WinogradFilterTransformKernel<T>` 与 `WinogradInputTransformKernel<T>` 在寄存器内以 FP32 精度完成 $G g G^T$ 与 $B^T d B$ 变换，并以目标精度 `T`（`FP32` / `BF16` / `FP16`）存储频域张量 $U \in \mathbb{R}^{16 \times C_{\text{dst}} \times C_{\text{src}}}$ 与 $V \in \mathbb{R}^{16 \times C_{\text{src}} \times P}$；反向 `dX` 通过空间 $180^\circ$ 翻转与输入/输出通道转置直接复用同一管线；
     - **Phase 2 反向权重 `dW` 全 Winograd 化（`WinogradGradOutputTransformKernel`、`WinogradWeightInverseTransformKernel`、`RunWinograd3x3S1P1WeightGrad`）**：通过 $G^T [\sum_p (A \delta_p A^T) \odot (B^T d_p B)] G$ 在频域经单次 16-batch `cublasGemmStridedBatchedEx` 直接累加输出 `FP32` `grad_weight`，**彻底省去原 `Im2ColCNHWKernel` + 独立 `dW` GEMM**；
     - **大空间 `1×1` 零转置 GEMM (`out_HW >= 256, N > 1`)** 与 **低精度直出 `FP32` `grad_weight`/`grad_bias`**：在非 `gemm`/`strided_gemm` 模式下直接对大特征图 `1×1` 卷积执行无转置 Strided Batched GEMM（前向与 `dX`），并将 `FP16`/`BF16` 卷积 `dW`/`dBias` 直接以 `FP32` 累加写出（由 `autograd::Conv2d` 按 `orig_weight_dtype_` 还原）；全视觉内核统一补齐 `DeviceGuard` 与 `CUDA_CHECK(cudaGetLastError())`。
  2. **共享内存无 Bank Conflict `NCHW <-> CNHW` 转置 + 合并 `CNHW` 单次大矩阵 GEMM + 持久工作区（`gemm`）**：  
     在 `conv2d.cu` 为 `TransposeNCHWToCNHW` 与 `TransposeCNHWToNCHWBias` 引入 `32x33` 共享内存 tile 并支持 128-bit 向量化合并访存，消除高分辨率/大通道下的跨步带宽损失；同时通过支持通用 `dilation` 的 `Im2ColCNHWKernel` 将空间与批大小合并为 $M_{\text{sp}} = N \cdot H_{\text{out}} \cdot W_{\text{out}}$，使前向 `Y`、反向 `dW`（$dY_{\text{cnhw}} \cdot \text{Col}_{\text{cnhw}}^T$，**零 `dw_ws` 额外缓冲、零归约核开销**）与反向 `dX` 全部收敛为 **单次 `batch_count = 1` 满载大矩阵 GEMM**，并融合 `TransposeCNHWToNCHWBiasKernel`；通过每设备 `thread_local` 持久复用的 `DeviceWorkspace` 彻底消除训练步内显存重分配。
  3. **支持通道倍增与 2D Split-K 确定性归约的 Depthwise 专用内核**：当 `groups == C_in`（支持 $C_{\text{out}} = K \cdot C_{\text{in}}, K \ge 1$）时直接调度 `3x3` 循环展开的 `DepthwiseConv2dForwardKernel` / `InputGradKernel`；反向权重梯度在 $N \cdot H_{\text{out}} \cdot W_{\text{out}} \ge 4096$ 时启动 **两阶段确定性 Split-K 归约**（`dim3(C_out * kH * kW, splits)` 双精度分块归约 + 单 Warp `__shfl_down_sync` 汇总），将浅层低通道（$C=32 \Rightarrow 288$ blocks）并行度放大最高 $32\times$（$9216$ blocks）喂满全部 SM，且零原子竞争、100% 确定性。
  4. **基线对照与可选 `cuDNN` 参考层**：保留 `naive` 与 `strided_gemm` 用于逐级消融；同时提供默认关闭的 `-DUSE_CUDNN=ON`（显式指定 `INFINITRAIN_CONV2D_ALGO=cudnn` 才启用），实测 `ResNet-18 FP32` 自研 `Winograd` 已达 `cuDNN` 速度的 **92.9%**。
- **Autocast 混合精度梯度类型还原**：`Conv2d` 与 `Linear` 在 `autocast.h` 中标记为 `CastPolicy::kLowerPrecision`（`kernels/cuda/linear.cu` 补齐 `DataType::kFLOAT16` 支持，且 `cuda/elementwise.cu` 补齐全部 4 个 `DataType::kFLOAT16` 分发开关），同时 `autograd::Conv2d` / `BatchNorm2d` / `MaxPool2d` / `AdaptiveAvgPool2d` 在上下文中显式记录 `orig_input_dtype_` / `orig_weight_dtype_`，保证 `Autocast` 退栈后反向梯度严格写回原精度张量。

#### (2) 原生 AMP `BatchNorm2d`、融合 `BN + ReLU(6)`、`Pack128<T>` 向量化与页锁定 `AsyncBatchPrefetcher`
- **原生低精度 AMP `BatchNorm2d`（`BF16`/`FP16` I/O + `FP32` 归约与统计量）**：  
  在 `autocast.h` 移除 `"BatchNorm2d"` 的强制 FP32 降级约束（尊重输入精度，并在 `BatchNorm2d` 前反向核内以 FP32 累加均值/方差、缩放偏置及 `running_mean`/`running_var` 更新，辅以 `EnsureFloat32Param` 防御性保障），使残差主干特征图全程保留 16-bit。实测混合精度整网训练峰值显存较前版 AMP-FP32-BN 再降 **`39.5%`（`ResNet-18`: `1134 MB -> 686 MB` 稳态，`693 MB` 首轮）** 与 **`49.4%`（`MobileNetV2`: `1784 MB -> 903 MB`）**！
- **`BatchNorm2d + ReLU / ReLU6` 算子融合与量化精确反向门控（`INFINITRAIN_FUSE_BN_ACT=0|1`，默认 `1`）**：  
  扩展 `nn::BatchNorm2d` 与 `autograd::BatchNorm2d` 支持 `BnActivation::{kNone, kRelu, kRelu6}` 与可配置 `affine` / `track_running_stats`；在 `ResNet-18` 与 `MobileNetV2` 倒残差块自动把 `BatchNorm2d -> ReLU/ReLU6` 融合为单个前向核与单个反向核，并保持与 PyTorch 一致的 `NaN` 传播语义。在 `BF16`/`FP16` 下前向写出截断后的低精度值 `T`，反向采用量化后值门控 `static_cast<float>(static_cast<T>(y_raw))` 与未融合路径严格对齐，直接**消除 `MobileNetV2` 50 步内全部 `3,500` 次 `ReLU6Forward`/`ReLU6Backward` 启动与访存（占原设备耗时 `22.83% -> 0%`），BN+Act 联合设备耗时立降 `31.0%`**。
- **两阶段确定性 2D Split-K 并行归约（Chan 并行 Welford）+ `Pack128<T>` 跨精度 128-bit 向量化**：  
  在 `MobileNetV2` 浅层（$C = 16, 24, 32$）采用 `dim3(C, splits)` 两阶段确定性 Split-K 归约，并将 `float4` 向量化扩展为模板化 **`Pack128<T>`**（每指令单线程吞吐 4 个 `FP32` 或 8 个 `BF16`/`FP16`），覆盖 `BatchNorm2d` 与 `ReLU(6)` 前反向全部 3 种精度。统计归约采用 **Chan 并行 Welford 算法**（`Pack128` 包内 `FP32` 中心化累加 + `cub::BlockReduce` / Split-K `double` 合并，并以 `m2 < 0.0 ? 0.0 : m2` 替代 `fmax` 避免吞掉 `NaN`），且前向/融合掩码采用中心化仿射 `(x - mean) * scale + beta`，消除高均值低方差场景下的灾难性相消误差；同时在 `conv2d.cu` 的 `FP16` `Winograd F(2x2, 3x3)` 输入/梯度变换核中引入精确 $2^{-2}=0.25$ 预缩放（由 `cuBLAS` `CUBLAS_COMPUTE_32F` `alpha = 4.0 / 16.0` 无损补偿），彻底防止高 `GradScaler` 缩放因子下的 `FP16` 反向频域溢出。反向严格实现 PyTorch 等价公式：
  $$
  \frac{\partial \mathcal{L}}{\partial x_i} = \frac{\gamma \cdot \text{inv\_std}}{M} \left( M \cdot dy_i - \sum_j dy_j - \hat{x}_i \sum_j dy_j \hat{x}_j \right), \quad M = N \cdot H \cdot W
  $$
- **Phase 2 DDP Buffer 同步、未包装导出与低精度 `SGDAccumulateGrad` 修复**：  
  `example/cifar10/main.cc` 保留 `DistributedDataParallel` 包装前的 `raw_model` 句柄，在 `evaluate()` 与存盘前通过 `SyncDdpBatchNormBuffers` 对浮点 BN Buffers 执行跨卡 `AllReduce` 均值同步，并用 `raw_model->StateDict()` 导出 `.safetensors`/`.ckpt`/`.bin`（规避 `module.` 前缀并在存盘后补充 `DdpBarrier` 避免竞态）；同时重写 CPU 版 `SGDAccumulateGrad`（全浮点类型及混合梯度模板）与 CUDA 版 `<GradT, ParamT>` 异构模板分发，彻底修复低精度参数更新隐患。
- **页锁定（Pinned）主机内存 + 双缓冲异步预取器 `AsyncBatchPrefetcher`（`--prefetch=true`）**：  
  在 `DeviceGuardImpl` 新增 `MallocHost`/`FreeHost`（CUDA 后端映射至 `cudaMallocHost`/`cudaFreeHost`）；`AsyncBatchPrefetcher` 在后台线程使用 OpenMP 并行组装批次写入双缓冲 Pinned 内存（配合 `CIFAR10Dataset::ReadBatchInto` 零额外分配），经独立 `h2d_stream_` 与 `cudaEvent_t` 信号同步实现与 GPU 训练步完全异步重叠。
- **确定性 CPU OpenMP `Conv2dBackward` 与全低精度 CPU 支持**：  
  重构 `cpu/conv2d.cc` 的 `1x1`（按输出通道 `oc` 分块）与 `Im2Col`（固定批次片区并按序累加 `dW`）反向并行归约，消除 `#pragma omp critical` 调度竞态；并补齐 `cpu/{accumulate_grad,elementwise,conv2d,batchnorm2d,pooling,relu}.cc` 的 `BF16`/`FP16` 分发。

#### (3) `ReLU` / `ReLU6` 前向输出复用省显存优化 + `float4` 向量化，以及 `MaxPool2d`、`AdaptiveAvgPool2d`、`Flatten`、`Add`
- **`ReLU` / `ReLU6` 激活复用显存优化与 `float4` 向量化**：利用单调分段线性函数的充要等价关系 $y = \max(0, x) > 0 \iff x > 0$ 与 $0 < \min(\max(0, x), 6) < 6 \iff 0 < x < 6$，在 `autograd/activations.cc` 的 `SetupContext` 中**改为保存前向输出 `output_tensors[0]` 而非输入 `input_tensors[0]`**。由于 `output_tensors[0]` 恰好也是紧随其后的下一层（如 `Conv2d` / `BatchNorm2d`）在反向计算中必须保存的输入张量，二者共享同一底层存储引用，**彻底消除了全网所有 `ReLU`/`ReLU6` 层的独立激活缓存开销**——实测 `MobileNetV2 (bs=128)` 峰值显存从 `2507 MB` 骤降至 **`1784 MB`（立省 `723 MB` / `-28.8%`，甚至比同配置 PyTorch `nn.ReLU6(inplace=False)` 的 `2386.5 MB` 低 `-25.2%`！）**，`ResNet-18 (bs=128)` 从 `1355 MB` 降至 **`1098 MB`（`-19.0%`）**；同时在 `relu.cu` 对 16 字节对齐 FP32 张量启用 `float4` 向量化前反向核。
- **`MaxPool2d`**：支持非对称/对称 `kernel_size`、`stride`（`-1` 时默认等于 `kernel_size`）与 `padding`；前向记录最大值索引 `indices`（多个相等最大值严格取最小线性窗口下标），反向通过原子加（CUDA `atomicAdd`）或串行索引累加（CPU）将梯度路由至对应输入位置，并支持 BF16 输入转 FP32 原子累加或原生支持。
- **`AdaptiveAvgPool2d`**：前向按 PyTorch `start_index = floor(i * in_dim / out_dim)`、`end_index = ceil((i + 1) * in_dim / out_dim)` 计算自适应窗口均值（完美涵盖 `output_size = (1, 1)` 全局平均池化及任意空间目标尺寸）；反向将 `grad_output / window_area` 均匀分摊回源窗口。
- **`Flatten` & 残差 `Add`**：`Flatten(start_dim, end_dim)` 复用带自动微分的 `View` 实现；残差连接复用框架原生 `Add`（`elementwise`）算子，并在 `ResNet-18` 与 `MobileNetV2` 中经由 `Sequential` 与分支张量相加构建。

---

### 1.4 优化器、调度器、Checkpoint、DDP 与单源模型配置

1. **动量 `SGD` 与 `CosineAnnealingLR`**：  
   在 `optimizers::SGD` 中按照 PyTorch 语义实现 `weight_decay`（$g \leftarrow g + \lambda \theta$）、`momentum`（$b_t = \mu b_{t-1} + (1 - \tau) g$）、`nesterov`（$g \leftarrow g + \mu b_t$），CPU/CUDA 内核 `SGDAccumulateGrad` 统一承担更新。为保持对旧版 `momentum=0` 无状态测试用例的向后兼容，仅当 `momentum != 0` 时写入 `sgd.buf.<name>` 与 `sgd.t` 到 `StateDict()`。调度器新增 `lr_schedulers::CosineAnnealingLR(optimizer, T_max, eta_min)` 并完整接入 `StateDict()` / `LoadStateDict()` 及 Checkpoint `SavePlanner`。
2. **完整断点续训设计**：  
   保存点同时由 InfiniTrain `Checkpoint::Save` 落盘模型权重、BN 缓冲、`sgd.buf.*` 动量缓冲、`sgd.t`、`lr_scheduler`（`last_epoch`、`base_lrs`、`T_max`、`eta_min`），并伴随 `cifar10_extra_state.txt` 记录 `epoch`、`global_step`、训练集当前 `order_` 排列与 `std::mt19937` RNG 内部序列化状态，确保断点续训后的学习率序列、数据增广随机数与 batch 顺序与不中断训练逐 step 完全等价。
3. **2-GPU NCCL DDP 设计**：  
   在 `example/cifar10/main.cc` 通过 `global::InitAllEnv(FLAGS_nthread_per_process, mp_cfg)` 为每卡启动线程，训练期使用 `DistributedDataLoader(dataset, batch_size, rank, world_size)` 按样本步进切分互不重叠数据分片；评估期通过跨 Rank 步进全覆盖索引与 `GetBatch` 覆盖全部 `10,000 / 10,000` 测试样本（零尾批丢弃），并直调 `raw_model` 与 FP64 `AllReduce` 汇总。训练步内通过设备端 `AccumulateGrad` 累计 epoch loss（仅在 `log_interval` 与 epoch 末尾同步，消除每步阻塞 D2H 与 4 字节 `AllReduce`）。框架层 `DistributedDataParallel` 提供 `SyncBuffers`（同步浮点均值与 `int64` `num_batches_tracked`）及可选 `broadcast_buffers` 配置；在单卡主机上通过 `--verify_shards` 提供可审计的逻辑 2-shard 切分校验与 2-shard 平均梯度等价性验证。
4. **框架级 `infini_train::GradScaler` 动态损失缩放与跨卡 DDP `found_inf` 同步**：  
   为解决 IEEE FP16 仅 5 位指数位（正规数下限 $\approx 6.1 \times 10^{-5}$）导致的反向小梯度下溢问题，新增框架级组件 `infini_train::GradScaler`（`include/grad_scaler.h`、`src/grad_scaler.cc`）及双后端 `GradUnscaleAndCheckFinite` 算子：
   - `scaler.Scale(loss)->Backward()` 在反向传播前放大标量 Loss（默认 `init_scale = 65536`；对 `FP16`/`BF16` 标量 loss 通过 `GradScaleLossFunction` 自动提升至 `FP32` 计算避免放大溢出），在 DDP 下利用归约线性性直接对放大梯度完成跨卡均值同步；
   - `scaler.Step(*optimizer, ddp_pg)` 在单次设备侧融合核内原地完成全参数梯度乘以 $1/\text{scale}$ 反缩放并检测 `Inf`/`NaN`（按 `grad.get()` 指针去重以保护共享/绑定参数不被二次反缩放，并复用缓存 `found_inf_flag_` 设备张量），**并在传入非空 `ProcessGroup *pg` 时自动执行跨 Rank `AllReduce(kMax)` 同步 `found_inf`**：若任意一张卡检测到非有限梯度，所有 Rank 同步跳过本步 `optimizer.Step()` 并统一退避 `scale`，彻底杜绝双卡 `FP16 + GradScaler` 训练中因单卡溢出导致的参数分叉风险。连续 `growth_interval = 2000` 步无溢出则按 `growth_factor = 2.0` 自动倍增，且 `StateDict()`/`LoadStateDict()` 随 Checkpoint 目录一并持久化。
5. **单源模型配置（`model_config.json`）与 `.safetensors` / `CKPT` / `ITVT` 三格式二进制权重互导**：  
   `example/cifar10/model_config.json` 作为唯一结构真值源，同时被 C++ `models.cc` 与 Python `export_and_align.py` 读取，构建 CIFAR 定制版 `ResNet-18` 与 `MobileNetV2`。权重互导同时支持：
   - **业界标准 HuggingFace `.safetensors` 二进制格式**（8 字节小端 JSON 头长度 + 8 字节对齐 UTF-8 元数据头 + 零拷贝连续张量载荷，无第三方 C++/Python 依赖即可直接读写交互）；
   - **InfiniTrain 框架原生 `Checkpoint::SaveStateDictFile` 二进制格式**（`.ckpt`，Magic `"CKPT" = 0x54504B43`）；
   - **轻量 `ITVT` 二进制张量字典格式**（`.bin`）。

---

### 1.5 开发过程发现并修复的关键框架级缺陷

1. **修复 `Sequential::Forward` 原地篡改调用方 `input_tensors` 的 BUG (`container.cc:23`)**：  
   原实现通过 `const_cast<std::vector<std::shared_ptr<Tensor>>&>(input_tensors)` 就地覆盖输入向量元素。对于具有残差跳连的模块（如 `MobileNetV2` 的 `InvertedResidual` 先 `out = conv->Forward(input_tensors)` 再返回 `input_tensors[0] + out[0]`），调用 `Sequential::Forward` 时竟将调用方的 `input_tensors[0]` 原地覆盖为 `out[0]`，导致残差连接错算成 `2 * out[0]`。现改为局部副本 `auto x = input_tensors;` 彻底消除。
2. **规避 `nn::init::Normal` 多线程 OpenMP 数据竞争 (`models.cc`)**：  
   框架原 `nn::init::Normal` 在 `#pragma omp parallel` 循环内无锁并发修改外部捕获的 `std::mt19937`，并将栈局部 `vector` 数据传给异步 `MemcpyAsync`。在视觉模型初始化中改用确定性串行正态填充辅助函数 `FillNormalDeterministic`，保证跨步可复现与零数据竞争。
3. **修复 `evaluate()` 缺失 `NoGradGuard` 导致的 `AccumulateGrad` 依赖计数错乱 (`main.cc`)**：  
   InfiniTrain 的 `Function::Apply` 在每次开启梯度的前向传播时均会对叶子参数的 `grad_accumulator()` 递增期望依赖计数。Epoch 1 结束后执行全量测试集评估若未关闭梯度记录，会把叶子节点依赖数多加约 79 次；进入 Epoch 2 反向传播后 `AccumulateGrad::Backward` 因依赖未归零而永不触发，导致从 Epoch 2 起所有参数梯度为 `nullptr`。在 `evaluate()` 入口添加 `autograd::NoGradGuard no_grad;` 后彻底解决，模型精度顺利从卡在 ~30% 恢复至正常收敛（>90%）。
4. **兼容 PyTorch 0-D 标量 `num_batches_tracked` 权重导入 (`models.cc`)**：  
   PyTorch 导出的 `num_batches_tracked` 为 0-D 标量，而 InfiniTrain 所有张量按 `{1}` 存放，同时需先将数据拷贝后再 `.To(device)` 避免对栈 `Tensor` 调用 `.View()` 引发 `std::bad_weak_ptr`。
5. **修复原生 16-bit AMP、`AccumulateGrad`、确定性 CPU 归约与 DDP `GradScaler` 的隐藏缺陷**：
   - **`cuda/elementwise.cu` 缺失 `DataType::kFLOAT16` 分发**：当 `BatchNorm2d` 保留原生 `FP16` 输出后，`ResNet`/`MobileNetV2` 残差 `Add` 首次以 `FP16` 触发 `BinaryForward`/`BinaryBackward`，暴露原 switch 缺少 `half` 分支的问题。现已补齐 CUDA 4 个 switch 及 `cpu/elementwise.cc` 全量低精度支持。
   - **`cpu/accumulate_grad.cc` 低精度读取越界 (`munmap_chunk`)**：原内核直接将输入按 `float*` 读取，在 `BF16` 残差多扇出 `y = y + y` 反向累加时越界读取引发崩溃。已重写为基于 `INFINI_ALL_FLOATING_TYPES` 的类型安全模板累加。
   - **`cpu/conv2d.cc` OpenMP `Conv2dBackward` 非确定性竞态**：原 `#pragma omp critical` 汇总线程局部 `dW` 依赖完成顺序，改为 `oc` 分块（`1x1`）与固定 chunk 顺序归约后实现 **100% 确定性**。
   - **栈上临时 `Tensor::To(DataType)` 触发 `bad_weak_ptr` (`models.cc` / `main.cc`)**：因 `Tensor::To` 内部涉及 `shared_from_this()`，已统一收敛为 `std::make_shared<Tensor>` 生命周期管理。
   - **DDP 多卡 `GradScaler` 溢出决策同步与 Worker 线程 `DeviceGuard` 绑定 (`grad_scaler.{h,cc}` / `accumulate_grad.cu` / `main.cc`)**：新增可选 `ProcessGroup *pg` 参数，通过 `AllReduce(kMax)` 跨卡同步 `found_inf` 标志位；同时在 `GradScaler::Unscale`、`kernels::cuda::GradUnscaleAndCheckFinite`/`AccumulateGrad`/`SGDAccumulateGrad` 与 `TrainWorker` 生命周期中显式绑定 `core::DeviceGuard` 并补充 `CUDA_CHECK(cudaGetLastError())`，修复多线程 DDP 下 `Rank 1` 线程可能残留默认 `cuda:0` 上下文导致反缩放内核错位发射的隐患。

---

## 第二部分：对齐性与行为分析报告

### 2.1 对齐协议

- **计算精度**：CPU 与 CUDA 均在严格 FP32 下测试；PyTorch 显式设置 `torch.backends.cuda.matmul.allow_tf32 = False` 与 `torch.backends.cudnn.allow_tf32 = False`，消除 Ampere/Blackwell TensorFloat-32 自动降精度引入的系统偏差。
- **单源一致与权重同步**：PyTorch 与 InfiniTrain 共同解析 `example/cifar10/model_config.json`，并同时验证 **`.safetensors`**、**InfiniTrain 原生 `CKPT` (`0x54504B43`)** 与 `ITVT` 三种二进制格式精确传输全部 `state_dict` 参数、BN buffers 与输入样本，确保比特级输入一致。
- **验证覆盖**：由 `example/cifar10/scripts/export_and_align.py --align --devices cuda cpu` 一键自动执行 **177 项对齐记录**（Phase 2 在原 164 项基础上新增 `Winograd 64->64` FP32 全尺度及 **CUDA 多分块 `128×32×32` `Winograd F(2x2,3x3)` `FP16`/`BF16` AMP `dX+dW` 专门对齐**：`16->32` 与 `64->64` 下 `FP16` `y`/`dx`/`dw` `rel_l2 = 5.34e-4 ~ 5.99e-4`，`BF16` `4.18e-3 ~ 4.76e-3`；`ResNet-18 safetensors FP16` 全局梯度 `rel_l2` 达 **`1.82e-4`**），CPU 与 CUDA 全部 177 项断言均以 exit code `0` 通过。

---

### 2.2 算子级对齐实测矩阵（CPU & CUDA）

下表摘自 `scratch/alignment_results.json` 中实测的 `max_abs`、`mean_abs`、`p50`/`p95`/`p99` 分位数与相对 $L_2$ 误差（`rel_l2`）：

| 算子 / 用例 | 后端 | 张量 | `max_abs` | `mean_abs` | `p50` | `p95` | `p99` | `rel_l2` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Conv2d 3x3 s=1 p=1 (bs=1,32)` | CPU | `y` / `dx` / `dw` | 3.58e-7 / 4.77e-7 / 5.34e-5 | 4.39e-8 / 5.56e-8 / 8.61e-6 | 2.98e-8 / 5.22e-8 / 7.63e-6 | 1.19e-7 / 1.49e-7 / 2.29e-5 | 1.84e-7 / 2.38e-7 / 3.12e-5 | 1.15e-7 / 1.03e-7 / 3.46e-7 |
| `Conv2d 3x3 s=1 p=1 (bs=128,32)` | CPU | `y` / `dx` / `dw` | 1.43e-6 / 2.38e-6 / 4.97e-3 | 7.85e-8 / 1.30e-7 / 6.44e-4 | 5.96e-8 / 1.04e-7 / 5.49e-4 | 2.38e-7 / 3.58e-7 / 1.65e-3 | 3.58e-7 / 5.96e-7 / 2.27e-3 | 1.95e-7 / 2.31e-7 / 2.34e-6 |
| `Conv2d 3x3 s=1 p=1 (bs=128,64)` | CUDA | `y` / `dx` / `dw` | 1.11e-5 / 7.15e-7 / 2.56e-3 | 3.00e-7 / 3.78e-8 / 3.81e-4 | 1.79e-7 / 2.61e-8 / 3.05e-4 | 9.83e-7 / 1.19e-7 / 1.04e-3 | 1.92e-6 / 2.38e-7 / 1.56e-3 | 8.62e-7 / 7.69e-8 / 7.28e-7 |
| `Conv2d 1x1 pointwise (bs=128,64)` | CUDA | `y` / `dx` / `dw` | 0.00 / 0.00 / 3.72e-3 | 0.00 / 0.00 / 7.41e-4 | 0.00 / 0.00 / 6.10e-4 | 0.00 / 0.00 / 1.84e-3 | 0.00 / 0.00 / 2.63e-3 | 0.00 / 0.00 / 1.26e-6 |
| `Conv2d groups=2 (bs=128,64)` | CUDA | `y` / `dx` / `dw` | 1.53e-5 / 1.67e-6 / 2.32e-3 | 2.73e-7 / 9.59e-8 / 4.05e-4 | 1.79e-7 / 5.96e-8 / 3.26e-4 | 8.94e-7 / 2.38e-7 / 1.10e-3 | 1.79e-6 / 4.77e-7 / 1.53e-3 | 7.89e-7 / 1.68e-7 / 7.42e-7 |
| `Conv2d 3x3 Winograd (16->32, bs=128,64)` | CUDA | `y` / `dx` / `dw` | 1.91e-6 / 1.67e-6 / 1.07e-2 | 1.14e-7 / 1.25e-7 / 1.54e-3 | 8.94e-8 / 8.94e-8 / 1.28e-3 | 3.58e-7 / 3.58e-7 / 3.81e-3 | 5.96e-7 / 5.96e-7 / 5.36e-3 | 2.65e-7 / 2.82e-7 / 3.65e-6 |
| `Conv2d depthwise (bs=128,64)` | CUDA | `y` / `dx` / `dw` | 0.00 / 0.00 / 1.95e-3 | 0.00 / 0.00 / 5.08e-4 | 0.00 / 0.00 / 4.58e-4 | 0.00 / 0.00 / 1.21e-3 | 0.00 / 0.00 / 1.71e-3 | 0.00 / 0.00 / 8.53e-7 |
| `Conv2d depthwise mult=2 (8->16, bs=128,64)` | CUDA | `y` / `dx` / `dw` | **0.00 / 0.00** / 1.95e-3 | 0.00 / 0.00 / 4.66e-4 | 0.00 / 0.00 / 3.97e-4 | 0.00 / 0.00 / 1.16e-3 | 0.00 / 0.00 / 1.59e-3 | **0.00 / 0.00 / 8.45e-7** |
| `Conv2d dilated d=2 (8->16, bs=128,64)` | CUDA | `y` / `dx` / `dw` | **0.00** / 4.77e-7 / 2.93e-3 | 0.00 / 3.86e-8 / 4.52e-4 | 0.00 / 2.98e-8 / 3.66e-4 | 0.00 / 1.19e-7 / 1.22e-3 | 0.00 / 2.38e-7 / 1.77e-3 | **0.00 / 7.74e-8 / 1.09e-6** |
| `BatchNorm2d train (bs=128,32)` | CPU | `y` / `dx` / `mean` / `var` | 9.54e-7 / 1.43e-6 / 1.49e-8 / 1.19e-7 | 4.34e-8 / 3.67e-8 / 4.66e-9 / 4.10e-8 | 7.45e-9 / 0.00 / 0.00 / 0.00 | 2.38e-7 / 1.19e-7 / 1.49e-8 / 1.19e-7 | 2.38e-7 / 2.38e-7 / 1.49e-8 / 1.19e-7 | 7.35e-8 / 6.66e-8 / 4.52e-8 / 5.14e-8 |
| `BatchNorm2d train (bs=128,32)` | CUDA | `y` / `dx` / `mean` / `var` | 9.54e-7 / 9.54e-7 / 1.49e-8 / 1.19e-7 | 3.98e-8 / 4.36e-8 / 2.56e-9 / 4.84e-8 | 0.00 / 3.73e-9 / 0.00 / 2.98e-8 | 1.79e-7 / 2.38e-7 / 1.49e-8 / 1.19e-7 | 2.38e-7 / 2.38e-7 / 1.49e-8 / 1.19e-7 | 6.65e-8 / 7.26e-8 / 3.94e-8 / 5.71e-8 |
| `BatchNorm2d eval (bs=128,32)` | CUDA | `y` / `dx` / `buf` | 9.54e-7 / 4.77e-7 / 0.00 | 2.25e-8 / 2.40e-8 / 0.00 | 0.00 / 0.00 / 0.00 | 1.19e-7 / 1.19e-7 / 0.00 | 2.38e-7 / 2.38e-7 / 0.00 | 4.86e-8 / 5.10e-8 / 0.00 |
| `ReLU` / `ReLU6` | CPU & CUDA | `y` / `dx` | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| `MaxPool2d` | CUDA | `y` / `dx` | 0.00 / 4.77e-7 | 0.00 / 1.73e-10 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 1.19e-8 |
| `AdaptiveAvgPool2d (1x1 / 2x2)` | CUDA | `y` / `dx` | 2.98e-8 (1.19e-7) / 0.00 | 6.68e-9 (1.23e-8) / 0.00 | 6.05e-9 (7.45e-9) / 0.00 | 1.58e-8 (2.98e-8) / 0.00 | 2.98e-8 (5.96e-8) / 0.00 | 8.15e-8 (8.04e-8) / 0.00 |
| `Flatten` / `Add` | CPU & CUDA | `y` / `dx` | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| `Fused BN + ReLU (train, FP32)` | CPU / CUDA | `y` / `dx` | 2.38e-7 / 1.19e-7 | 7.09e-9 (3.05e-9) / 6.31e-9 (6.57e-9) | 0.00 / 0.00 | 1.19e-7 (0.00) / 2.98e-8 | 1.19e-7 / 2.98e-8 (5.96e-8) | 1.95e-8 (1.27e-8) / 6.15e-8 (6.79e-8) |
| `Fused BN + ReLU6 (train, FP32)` | CPU / CUDA | `y` / `dx` | 2.38e-7 / 1.19e-7 | 7.45e-9 (5.17e-9) / 6.65e-9 (8.01e-9) | 0.00 / 0.00 (9.31e-10) | 1.19e-7 (0.00) / 2.98e-8 | 1.19e-7 / 5.96e-8 | 1.99e-8 (1.65e-8) / 6.38e-8 (7.22e-8) |
| `Fused BN + ReLU/6 (FP16 AMP)` | CUDA | `y` / `dx` | **0.00** / 2.44e-4 | 0.00 / 1.13e-8 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | **0.00 / 7.55e-6** |
| `Fused BN + ReLU/6 (BF16 AMP)` | CUDA | `y` / `dx` | **0.00** / 3.91e-3 | 0.00 / 1.23e-5 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 4.88e-4 | **0.00 / 4.98e-4** |

**结论**：所有基础及融合算子（含 `affine=false` 无仿射及 `eval` 模式）在 CPU 与 CUDA 后端上的 FP32 相对 $L_2$ 误差均维持在 $0 \sim 2.34 \times 10^{-6}$ 量级；`BF16`/`FP16` 原生融合 `BN + ReLU(6)` 前向更是达到 `max_abs = 0.0` 比特级一致。

---

### 2.3 整网模型与训练状态对齐（ResNet-18 & MobileNetV2）

| 模型与配置 | 后端 | Logits `max_abs` / `rel_l2` | Loss `abs_diff` | BN Buffer `max_abs` | Global Grad `rel_l2` / `max_grad_rel` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ResNet-18 train bs=1 r=32` | CPU | 1.01e-6 / 9.71e-7 | 4.77e-7 | 2.98e-7 | 4.74e-3 / 1.28e-2 |
| `ResNet-18 train bs=8 r=32` | CPU | 1.79e-6 / 1.44e-6 | 0.00 | 1.19e-7 | 4.71e-3 / 1.27e-2 |
| `ResNet-18 train bs=128 r=32` | CPU | 2.26e-6 / 1.46e-6 | 1.19e-6 | 5.96e-8 | 2.15e-3 / 3.15e-3 |
| `ResNet-18 train bs=8 r=64` | CPU | 1.25e-6 / 9.09e-7 | 0.00 | 5.96e-8 | 3.48e-3 / 5.16e-3 |
| `ResNet-18 eval bs=8 r=32` (无零点跨越) | CPU | 4.77e-6 / 4.05e-7 | 9.54e-7 | 0.00 | **3.55e-7 / 8.23e-7** |
| `ResNet-18 train bs=1 r=32` | CUDA | 2.67e-6 / 3.21e-6 | 7.15e-7 | 8.94e-7 | 2.22e-5 / 3.49e-5 |
| `ResNet-18 train bs=8 r=32` | CUDA | 7.90e-6 / 5.93e-6 | 7.15e-7 | 2.98e-7 | 2.50e-3 / 4.74e-3 |
| `ResNet-18 train bs=128 r=32` | CUDA | 8.52e-6 / 4.97e-6 | 0.00 | 1.19e-7 | 3.29e-3 / 5.04e-3 |
| `ResNet-18 train bs=128 r=64` | CUDA | 3.38e-6 / 2.21e-6 | 0.00 | 5.96e-8 | 3.52e-3 / 8.20e-3 |
| `ResNet-18 eval bs=8 r=32` (无零点跨越) | CUDA | 9.54e-7 / 1.26e-7 | 4.77e-7 | 0.00 | **1.31e-7 / 7.96e-7** |
| `MobileNetV2 train bs=1 r=32` | CUDA | 4.29e-6 / 1.45e-5 | 1.43e-6 | 5.60e-6 | 2.00e-2 / 1.33e+0 (`bn.bias`) |
| `MobileNetV2 train bs=128 r=32` | CUDA | 5.87e-6 / 1.01e-5 | 2.38e-7 | 2.38e-7 | 9.23e-3 / 1.63e+0 (`bn.bias`) |
| `MobileNetV2 train bs=128 r=64` | CUDA | 3.55e-6 / 6.31e-6 | 2.38e-7 | 2.38e-7 | 8.07e-3 / 1.56e+0 (`bn.bias`) |
| `MobileNetV2 eval bs=8 r=32` (无零点跨越) | CPU | 9.54e-7 / 6.50e-7 | 4.77e-7 | 0.00 | **4.16e-7 / 1.63e-6** |
| `MobileNetV2 eval bs=8 r=32` (无零点跨越) | CUDA | 1.19e-7 / 1.28e-7 | 0.00 | 0.00 | **2.62e-7 / 8.62e-7** |
| **`ResNet-18 train_ckpt_step` (`train=True` + `.ckpt`)** | **CPU / CUDA** | **6.20e-6 / 1.87e-7** | **0.00 / 4.77e-7** | **2.38e-7 / 8.34e-7** | **Global `1.45e-7` (CPU) / `1.47e-7` (CUDA)** |
| **`MobileNetV2 train_ckpt_step` (`train=True` + `.ckpt`)** | **CPU / CUDA** | **1.67e-6 / 2.80e-7** | **4.77e-7 / 2.38e-7** | **1.19e-7 / 1.19e-7** | **Global `2.24e-7` (CPU) / `3.74e-7` (CUDA)** |
| **`ResNet-18 safetensors FP32` (`train=True` + `.safetensors`)** | **CPU / CUDA** | **2.38e-6 / 1.66e-7** | **4.77e-7 / 4.77e-7** | **< 1e-6** | **Global `1.51e-7` (CPU) / `1.78e-7` (CUDA)** |
| **`MobileNetV2 safetensors FP32` (`train=True` + `.safetensors`)** | **CPU / CUDA** | **7.15e-7 / 3.28e-7** | **0.00 / 0.00** | **< 1e-6** | **Global `2.87e-7` (CPU) / `4.77e-7` (CUDA)** |
| **`ResNet-18 safetensors FP16 + GradScaler(1024)`** | **CUDA (`Winograd` + 原生 AMP BN)** | **3.91e-3 / 2.93e-4** | **3.97e-4** | **< 1e-5** | **Global `1.82e-4`（SGD 更新 `max_abs = 1.63e-4`）** |
| **`MobileNetV2 safetensors FP16 + GradScaler(1024)`** | **CUDA (Split-K + 原生 AMP 融合 BN)** | **9.77e-4 / 6.49e-4** | **1.43e-5** | **< 1e-5** | **Global `7.01e-4`（SGD 更新 `max_abs = 3.97e-5`）** |
| **`ResNet-18 / MobileNetV2 ImageNet Stem (64x64)`** | **CPU / CUDA** | **2.62e-6 / 3.20e-7** (CUDA) | **< 1e-6** | **< 1e-6** | **Global `4.33e-7`~`1.01e-6`（更新 `max_abs <= 6.63e-7`）** |
| **`ResNet-18 / MobileNetV2 safetensors BF16`** | **CUDA (`Winograd` + 原生 AMP 融合 BN)** | **rel `1.82e-3` / `2.70e-3`** | **6.06e-3 / ~3e-3** | **< 1e-4** | **Global `1.91e-3`（更新 `max_abs = 1.50e-3`）** |

- **单步 SGD 更新参数严格对齐（`lr=0.1, momentum=0.9, wd=5e-4`）**：
  - **`train_ckpt_sgd_step`（`train=True` 实时批统计量归一化 + 无偏 EMA 更新 + 原生 `CKPT` 权重导入）**：`ResNet-18` 更新后全网参数 `max_abs = 2.38e-7`（CPU）/ `1.79e-7`（CUDA，`Winograd` 开启）；`MobileNetV2` 为 `1.19e-7`（CPU）/ `1.19e-7`（CUDA），远优于 `1e-5` 验收阈值。
  - **`eval_sgd_step`（`eval` 模式）**：`ResNet-18` CPU `max_abs = 1.49e-7`、CUDA `1.19e-7`；`MobileNetV2` CPU `1.19e-7`、CUDA `1.19e-7`。

---

### 2.4 误差来源深度剖析：ReLU/ReLU6 零点次梯度跳变

在上方整网对照表中可见一个清晰现象：**前向 logits 与 loss 对齐精度达 $10^{-7}\sim 10^{-5}$，而 `train` 模式下部分浅层 `bn.bias` 的单张量相对梯度可达 $3 \times 10^{-3} \sim 1.6 \times 10^{-2}$（`MobileNetV2` 深层个别近零 `bn.bias` 张量局部 `rel_l2` 可达 ~1–3）**。根本原因如下：

1. **零点次梯度不连续性与百万级近零神经元**：  
   在默认初始化（`bn.bias = 0`）且处于 `train()` 模式时，每个 `BatchNorm2d` 输出呈零均值分布，全网约 **150 万个 ReLU/ReLU6 前激活值落在 $0$ 附近**。当不同内核实现（Eigen vs cuBLAS、cuBLAS 与 cuDNN FMA 累加顺序）存在 $\sim 10^{-6}$ 的 FP32 舍入差时，若仅 **1–2 个像素激活从 $+10^{-7}$ 翻转为 $-10^{-7}$**，其 ReLU/ReLU6 局部梯度便会在 $0$ 与 $1$ 之间发生突变跳变。对梯度的相对量级只有约 $10^{-4}\sim 10^{-3}$ 的小型 BN 参数张量来说，单一神经元门控翻转即造成该层或浅层相对误差抬升。
2. **与 PyTorch 自身后端差异同量级实证**：  
   实测 PyTorch 自身在同组权重与输入下跨后端的反向梯度差异：
   - **PyTorch CPU vs CUDA**：`ResNet-18` 全局梯度 `rel_l2 = 2.27e-3`，`MobileNetV2` 为 `1.09e-2 ~ 1.35e-2`；
   - **PyTorch CPU `MKLDNN=True` vs `MKLDNN=False`**：同样达到 `1.92e-3`。  
   可见 InfiniTrain 与 PyTorch 的差异完全落在深度学习框架自身不同算子调度顺序导致的物理扰动区间内。
3. **远离零点界面的 `train=True` / `eval` 精确对齐与 `1x1 Conv + BN_train` 平移不变性解析零梯度现象**：  
   在消除 ReLU 零点跨界的 **`train_ckpt_sgd_step`（完整 `train=True` 模式）** 与 `eval` 对齐场景下，**全局梯度 `rel_l2` 立降至 `1.45e-7 ~ 3.74e-7`**（其中对于紧接无 padding `1x1 Conv + BatchNorm2d(train=True)` 之前的 `bn.bias`，由于下一层 `BN_train` 减批均值对通道常数偏置具有严格数学平移不变性，其解析梯度恒为 $0$，PyTorch 与 InfiniTrain 实测梯度范数均为 $\sim 10^{-10}$ 浮点舍入噪声，`max_abs` 仅 $1.23 \times 10^{-10}$），直接证明 `train=True` 与 `eval` 全部前反向及 `Winograd F(2x2, 3x3)` 数学实现严格无误。

---

### 2.5 多步轨迹稳定性、Checkpoint 续训等价性与 DDP 分片校验

1. **10-Step 真实 CIFAR-10 训练轨迹对齐（`bs=128`）**：  
   在未训练的随机权重上若使用激进初始学习率 `lr=0.1`，微小的激活门控跳变会经过 CrossEntropy 饱和区呈现混沌放大（即便 **PyTorch 自身 CPU vs CUDA 在 `lr=0.1` 10 步后 Loss 差异也达到 `26.7%` (ResNet-18) / `10.7%` (MobileNetV2)**）。在稳定步长 `lr=0.0005` 的真实 CIFAR-10 数据 10-step 轨迹上：
   - `ResNet-18` 10 步最大 Loss 相对偏差：**CPU `4.77e-5`**（末步 `2.301625` vs `2.301518`）、**CUDA `2.75e-4`**（末步 `2.302157` vs `2.302150`）；
   - `MobileNetV2` 10 步最大 Loss 相对偏差：**CPU `5.39e-3`**（末步 `2.302370` vs `2.313991`）、**CUDA `5.02e-3`**（末步 `2.318541` vs `2.317299`）。
2. **Checkpoint 保存与断点续训等价性**：  
   - **短程单元测试与对齐脚本**：2 步无中断训练 vs 第 1 步存盘再加载续训第 2 步，CPU/CUDA 下 `step2_loss_diff = 0.0`、`max_state_diff = 0.0`。
   - **20-Epoch 真实长训断点验证**：从 ResNet-18 20-epoch CUDA 训练第 10 轮存档点（`epoch_10`, `global_step=3900`, `lr=0.05`）恢复训练 Epoch 11–12，实测恢复首步 `step 3901` train_loss (`0.3716`) 及 Epoch 11 (`train_loss=0.5048, test_loss=0.6242, test_acc=78.28%, lr=0.04218`)、Epoch 12 (`train_loss=0.4514, test_loss=0.5220, test_acc=81.88%, lr=0.03455`) 与不中断完整 20-epoch 训练完全重合至小数点后 4 位。
3. **2-Shard DDP 校验（`--verify_shards`）**：  
   - `ResNet-18`：逻辑样本索引 `Overlap = 0, Union = 50000, DatasetSize = 50000 -> PASS`；双分片梯度的平均归约 vs 等价双倍全局 batch 单卡梯度 `max_abs_diff = 9.536743e-07`（$\le 10^{-5}$）。
   - `MobileNetV2`：`Overlap = 0, Union = 50000, DatasetSize = 50000 -> PASS`；梯度等价误差 `max_abs_diff = 8.940697e-08`（`classifier.weight`，$\le 10^{-5}$）。

---

### 2.6 与 PyTorch 接口语义与行为对照表（已对齐项 vs 约束/差异项）

| 模块 / 算子 | 已对齐的 PyTorch 语义 | 当前范围约束 / 实现差异说明 |
| :--- | :--- | :--- |
| **`nn::Conv2d`** | `in_channels`、`out_channels`、`kernel_size`、`stride`、`padding`、**通用 `dilation = (dH, dW)`**、**通用 `groups`（含 `1`、一般分组及任意通道倍增 `C_out = K * C_in` 的 depthwise `groups == in_channels`）**、`bias` 前反向完全对齐 | 默认要求输入经 `EnsureContiguous()` 转为连续 NCHW 内存（非连续视图自动转换） |
| **`nn::BatchNorm2d`** | `Train(true)` 使用批均值/方差并用无偏方差 $m/(m-1)$ EMA 更新 `running_mean`/`running_var`（2D Split-K 确定性双精度归约）且递增 `num_batches_tracked`；`Eval()` 使用 running stats 且允许推理开启梯度；**支持 `affine`、`track_running_stats` 与融合 `ReLU`/`ReLU6`（量化精确门控）** | 0-D 标量 `num_batches_tracked` 在框架张量系统中按 1 维 `{1}`（`kINT64`）存储，已在 `.safetensors` / `CKPT` / `ITVT` 做形状自动兼容 |
| **`nn::ReLU` / `ReLU6`** | 前向截断与反向梯度掩码（`y > 0` / `0 < y < 6`）与 PyTorch 完全一致；独立调用时**反向复用前向输出 `y` 消除独立激活缓存**，紧邻 BN 后则自动融合为单内核 | 与 PyTorch 同理，在 `train` 模式近零初始化区域若出现 $\sim 10^{-6}$ FP32 舍入差可能跨越 0 阈值，属于次梯度非连续物理特性（见 2.4 节） |
| **`nn::MaxPool2d`** | 滑动窗口最大值与索引记录，相等最大值取最小线性位置；`stride == -1` 时自动设为等于 `kernel_size` | 目前前向不额外向调用方返回 `indices` 句柄（仅在 Autograd context 内部缓存用于反向路由） |
| **`nn::AdaptiveAvgPool2d`** | 采用 `floor(i * in / out)` 与 `ceil((i+1) * in / out)` 自适应边界，支持 `output_size = (1, 1)` 全局平均池化及通用目标分辨率 | 当前主要作为视觉特征降维池化层验证至 `1x1` 与 `2x2` 目标尺寸（CPU/CUDA 全对齐） |
| **`nn::Flatten`** | 默认 `start_dim = 1, end_dim = -1`，通过自动微分 `View` 保留梯度链路 | 依赖框架统一 `View` 约束，输入由前序算子或 `EnsureContiguous()` 保证连续 |
| **`nn::Module` 与连续性** | 递归 `Train(bool)`/`Eval()` 与 `is_training()` 状态传播；`Parameters()` 与 `Buffers()` 严格分离；`StateDict`/`LoadStateDict` 包含缓冲 | `Module::To(DataType)` 仅转换浮点张量，自动保护 `kINT64` buffer；`parallel::function::Replicate` 额外显式同步 `is_training()`；布局检查统一收敛到 `Tensor::EnsureContiguous()` |
| **`optimizers::SGD`** | 完全对齐 PyTorch `weight_decay`（$g \leftarrow g + \lambda \theta$）、`momentum`、`dampening` 与 `nesterov` 更新公式 | 为兼容原有无动量单元测试断言，仅在 `momentum != 0` 时把 `sgd.buf.<name>` 与 `sgd.t` 写入 `StateDict()` |
| **`lr_schedulers::CosineAnnealingLR`** | 按 $\eta_{\min} + \frac{1}{2}(\eta_0 - \eta_{\min})(1 + \cos(\pi \cdot t / T_{\max}))$ 闭合退火，接入 `LRScheduler::StateDict()` 持久化 | 复用 InfiniTrain 基类 `last_step` / `recover_lr` / `base_lr` 状态字典字段 |
| **`Autocast` + `GradScaler` 混合精度** | 与 PyTorch AMP 语义完全一致：`Conv2d`/`Linear` 为 `kLowerPrecision`（`BF16` 或 `FP16` Tensor Core），**`BatchNorm2d` 原生支持 `BF16`/`FP16` 激活 I/O + `FP32` 归约与统计量**，`CrossEntropy` 为 `kFP32`；提供 **`infini_train::GradScaler`** 动态损失缩放、溢出退避与 **DDP `AllReduce(kMax)` 跨卡同步** | 原生 AMP `BatchNorm2d` + 融合激活上线后，`ResNet-18 FP16+GradScaler` 稳态显存 **`686 MB`**（**`90.79%`**），`MobileNetV2 BF16` 达 **`91.77%` (`903 MB`)**、`FP16+GradScaler` 达 **`91.30%` (`903 MB`)**，显存较 PyTorch `FP16` 再降 **`35.9%`** |

---

## 第三部分：测试与性能报告

### 3.1 单元测试、基线回归与代码规范检查结果

全部回归编译与 CTest 均在最终代码格式化后重新执行验证（`gpt2`、`llama3`、`mixtral`、`qwen3`、`mnist`、`cifar10` 全量构建通过）：

| 构建模式 / 官方 CI 检查项 | 运行结果 | 说明 |
| :--- | :--- | :--- |
| **`build/cpu` 全量 CTest** (`-j 8`) | **326 / 326 通过 (`100%`)**（实跑 **307** 通过，19 个 CUDA 专用测试自动跳过，0 失败） | 包含 `CPU/VisionOpsTest.*` **15 / 15 通过**（CUDA Winograd 对拍按设计跳过）；纯 CPU 环境零阻塞 |
| **`build/cuda` 视觉、Checkpoint 与全量 CTest** (`5060` + `2×5090` Phase 2) | **5090 `ctest_cuda` `352 / 352` 通过**；`test_vision_cuda` **16 / 16**、`test_checkpoint_cuda` **36 / 36** 通过 (`RC = 0`) | 5090 全量 CUDA CTest `0` 失败（含 19 项 CPU-only 占位跳过）；`test_vision_cuda` 含新增 `FunctionalVisionOps`、`LowPrecisionSgdMomentumNesterov` 与多块 `Winograd` 对拍（`1.19 s`），`test_checkpoint_cuda` `0.71 s` 全过 |
| **GitHub Actions `Format Check`** | **0 错误通过 (`RC = 0`)** | `scripts/clang_format_diff.py --all --check --clang-format clang-format-16` 与 `python3 -m black --check scripts infini_train example` 全量通过 |
| **GitHub Actions `clang-tidy`** | **0 诊断通过 (`RC = 0`)** | 基于 `clang-18` / `clang-tidy-18` 加载官方插件 `InfiniTrainTidy.so`，全仓 **216 编译单元** `0` 诊断 |
| **GitHub Actions `IWYU`** | **0 违规通过 (`RC = 0`)** | 基于 `clang-17` + `include-what-you-use 0.21` 运行 `scripts/iwyu.py --all`，全仓 **192 编译单元** `0` 违规 |

---

### 3.2 CIFAR-10 端到端训练、PyTorch Apple-to-Apple 对照与精度结果

配置：全局有效 `batch_size=128`（单卡 `bs=128`；双卡 DDP 每卡 `bs=64, dp=2`）、`epochs=20`、`SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)`、`CosineAnnealingLR(T_max=20)`、基线数据增广（`RandomCrop(32, pad=4)` + `RandomHorizontalFlip(0.5)` + `Normalize`）。下表汇总 **Phase 2 全栈优化后在 `2 × RTX 5090`** 与 **Phase 1 `1 × RTX 5060`** 上的实测收敛结果及同机 PyTorch 基线：

| 框架与硬件平台 | 模型 | 精度模式 | 最终 Train Loss | 最终 Test Loss | **最终 Test Acc** | 验收门槛 / 对 PyTorch 差值 | 均值训练吞吐 / 总耗时 | 每卡峰值显存 (`used` / `reserved`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **InfiniTrain 2 × RTX 5090** *(Phase 2 DDP)* | **ResNet-18** | FP32 | 0.1421 | 0.2878 | **90.68%** | `>= 80%` (+10.68%) | **9,647.8 imgs/s** (106.62 s) | **522 MB** / 576 MB |
| **InfiniTrain 2 × RTX 5090** *(Phase 2 DDP)* | **ResNet-18** | **FP16 + GradScaler** | **0.1175** | **0.2732** | **90.97%** | `>= 80%` (**`55.05 s`, 比 PT FP16 快 `1.73x`!**) | **18,838.8 imgs/s** (**55.05 s**) | **368 MB** / 416 MB |
| **InfiniTrain 2 × RTX 5090** *(Phase 2 DDP)* | **MobileNetV2** | FP32 | 0.1519 | **0.2464** | **91.96%** | **`>= 70%`（超同机 PyTorch `+0.81%`）** | **6,103.9 imgs/s** (166.51 s) | **905 MB** / 928 MB |
| **InfiniTrain 2 × RTX 5090** *(Phase 2 DDP)* | **MobileNetV2** | **FP16 + GradScaler** | **0.1530** | **0.2578** | **91.36%** | **`>= 70%`（超同机 PyTorch FP16 `+1.42%`!）** | **10,988.1 imgs/s** (**94.55 s**) | **470 MB** / 480 MB |
| **InfiniTrain 1 × RTX 5090** *(Phase 2)* | **ResNet-18** | FP32 | 0.1340 | 0.2916 | **90.51%** | `>= 80%` (+10.51%) | **6,317.4 imgs/s** (163.84 s) | **788 MB** / 960 MB |
| **InfiniTrain 1 × RTX 5090** *(Phase 2)* | **ResNet-18** | **BF16** | **0.1055** | **0.2718** | **91.48%** | `>= 80%` (+11.48%, **比 PT FP16 快 `30%`!**) | **15,731.0 imgs/s** (**66.83 s**) | **478 MB** / 576 MB |
| **InfiniTrain 1 × RTX 5090** *(Phase 2)* | **ResNet-18** | **FP16 + GradScaler** | **0.1135** | 0.2836 | **91.05%** | `>= 80%` (**`61.27 s`, 比 PT FP16 快 `1.56x`!**) | **17,205.5 imgs/s** (**61.27 s**) | **478 MB** / 576 MB |
| **InfiniTrain 1 × RTX 5090** *(Phase 2)* | **MobileNetV2** | FP32 | 0.1404 | **0.2510** | **91.70%** | **`>= 70%`（超同机 PyTorch FP32 `+0.55%`）** | 4,615.5 imgs/s (221.64 s) | **1,775 MB** / 1,824 MB |
| **InfiniTrain 1 × RTX 5090** *(Phase 2)* | **MobileNetV2** | **BF16** | **0.1372** | **0.2616** | **91.25%** | **`>= 70%`（超 PT FP16 `+1.31%` 且耗时 `-28%`!）** | **9,723.6 imgs/s** (**106.29 s**) | **903 MB** / 928 MB（**-27.5%**） |
| **InfiniTrain 1 × RTX 5090** *(Phase 2)* | **MobileNetV2** | **FP16 + GradScaler** | **0.1441** | **0.2616** | **91.03%** | **`>= 70%`（超 PT FP16 `+1.09%` 且耗时 `-25%`!）** | **9,292.2 imgs/s** (**111.06 s**) | **903 MB** / 928 MB（**-27.5%**） |
| **PyTorch 1 × RTX 5090** *(nv25.01, Apple-to-Apple)* | ResNet-18 | FP32 / FP16 | 0.0901 / 0.0952 | 0.2498 / 0.2581 | 91.91% / 91.55% | — | 8,841.0 / 10,843.1 imgs/s (120.26 / 95.45 s) | 932.1 / 450.1 MB |
| **PyTorch 1 × RTX 5090** *(nv25.01, Apple-to-Apple)* | MobileNetV2 | FP32 / FP16 | 0.1551 / 0.2120 | 0.2685 / 0.3007 | 91.15% / 89.94% | — | 8,183.3 / 7,038.9 imgs/s (128.74 / 147.93 s) | 2,397.9 / 1,245.1 MB |
| **InfiniTrain 1 × RTX 5060** *(Phase 1)* | **ResNet-18** | **FP16 + GradScaler** | 0.1217 | 0.2895 | **90.79%** | `>= 80%` (+10.79%) | **1,686.2 imgs/s** (617.05 s) | **686 MB 稳态 / 693 MB** |
| **InfiniTrain 1 × RTX 5060** *(Phase 1)* | **MobileNetV2** | **BF16 / FP16** | 0.1337 / 0.1391 | 0.2535 / 0.2651 | **91.77% / 91.30%** | **均超 PyTorch 5060 FP16 (`91.10%`)** | 1,051.8 / 1,009.4 imgs/s | **903 MB** / 928 MB（**-35.9%**） |
| **PyTorch 1 × RTX 5060** *(2.11+cu128)* | ResNet-18 | FP32 / FP16 | 0.0920 / 0.0821 | 0.2542 / 0.2472 | 91.82% / 92.04% | — | 1,507.6 / 3,471.0 imgs/s | 748.6 / 440.2 MB |
| **PyTorch 1 × RTX 5060** *(2.11+cu128)* | MobileNetV2 | FP32 / FP16 | 0.1692 / 0.1625 | 0.2741 / 0.2695 | 90.87% / 91.10% | — | 1,710.5 / 3,400.5 imgs/s | 2,387.0 / 1,408.9 MB |

> 注：在 **RTX 5090 (Phase 2)** 上，**全部 4 条单卡混合精度 20-Epoch 全周期训练耗时均全面反超同机 PyTorch FP16**（`ResNet-18 FP16` **`61.27 s`** vs PyTorch `95.45 s`、`BF16` **`66.83 s`**；`MobileNetV2 BF16` **`106.29 s`** / `FP16` **`111.06 s`** vs PyTorch `147.93 s`，且 `MV2` 在 `FP32/BF16/FP16` 精度 **91.70%/91.25%/91.03%** 全面反超同机 PyTorch FP16 `89.94%`，显存低 **`27.5%`**）。

**RTX 5090 Phase 2 单卡/双卡 20-Epoch 断点续训一致性和 RTX 5060 关键轨迹节点验证**：
- **RTX 5090 单卡 `MobileNetV2 FP16 + GradScaler` Epoch 10 -> 12 续训**：从 Epoch 10 完整存档（`473 tensor shards` + `grad_scaler.ckpt`）恢复训练 Epoch 11–12，Epoch 11（`train_loss=0.4726, test_loss=0.5538, test_acc=81.37%, lr=0.04218`）与 Epoch 12（`train_loss=0.4334, test_loss=0.4480, test_acc=84.70%, lr=0.03455`）与连续 20-epoch 训练日志 **逐位完全重合**。
- **RTX 5090 双卡 DDP `ResNet-18 FP16 + GradScaler` Epoch 10 -> 12 续训**：从 Epoch 10 分布式存档恢复训练 Epoch 11–12，Epoch 11（`train_loss=0.4723, test_loss=0.5842, test_acc=80.13%, lr=0.04218`）与 Epoch 12（`train_loss=0.4179, test_loss=0.4540, test_acc=84.34%, lr=0.03455`）与连续双卡 20-epoch 训练 **逐位完全重合**。
- **RTX 5060 Phase 1 关键轨迹节点**：`ResNet-18 FP16`（Ep1 `38.57%` -> Ep5 `62.12%` -> Ep10 `79.42%` -> Ep15 `86.61%` -> Ep20 **`90.79%`**），`MobileNetV2 BF16`（Ep1 `49.08%` -> Ep10 `80.09%` -> Ep15 `87.64%` -> Ep20 **`91.77%`**），`MobileNetV2 FP16`（Ep10 `80.82%` -> 续训 Ep11 **`83.71%`** (`0.4610/0.4644`) -> Ep20 **`91.30%`**）。

**CPU 端到端与 OpenMP 确定性基准验证**：
- **5090 宿主机 CPU (`OMP_NUM_THREADS=16`)**：在 384 逻辑核 / cgroup 50 核配额容器中通过限制线程避免屏障竞争后，`ResNet-18 (float32, bs=32)` 纯计算步在 Phase 2 进一步提升至 **`844.117 ms/step` (`37.9 imgs/s`)**（较无限制 `11,717.740 ms` 加速 **`13.9x`**）。
- **本地开发机 CPU (OpenMP)**：`ResNet-18 (float32, bs=32)` 纯计算基准 **`1,214.003 ms/step` (`26.4 imgs/s`)**，10-step 对齐最大相对误差 `1.09e-4`；`MobileNetV2 (float32, bs=16, max_steps=5)` `test_loss=2.3069`、`18.8 imgs/s`、`3.08e-3`。

---

### 3.3 同配置 PyTorch 单卡吞吐与显存峰值对比（`allow_tf32=False`）

#### (A) 赛题目标平台：NVIDIA GeForce RTX 5090 (32 GB, Phase 2 全栈优化实测, `allow_tf32=False`)

##### (A-1) CIFAR-10 (`32×32`) 单卡全精度 × 全 Batch Size 对比（`30` 步稳定计时，`--prefetch=true`）

| 模型与精度 | BS | InfiniTrain `compute` / `e2e` (imgs/s) | PyTorch (`allow_tf32=False`, imgs/s) | **吞吐比例 (IT/PT)** | **InfiniTrain `used` (`compute`/`e2e`)** | PyTorch `max_allocated` | **显存比例 (IT/PT)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (FP32)** | 32 | 6,242.8 / **6,294.3** | 5,980.8 | **1.05x (反超!)** | **306 / 307 MB** | 313.1 MB | **0.98x (`-2%`)** |
| **ResNet-18 (FP32)** | 64 | 6,797.6 / **6,814.0** | 10,484.0 | **65.0%** | **496 / 496 MB** | 591.7 MB | **0.84x (`-16%`)** |
| **ResNet-18 (FP32)** | 128 | 7,323.3 / **7,420.0** *(较 Ph1 `+14.6%`)* | 10,065.4 | **73.7%** | **786 / 788 MB** | 934.7 MB | **0.84x (`-16%`)** |
| **ResNet-18 (FP32)** | 256 | **7,253.0** / 7,178.4 | 9,898.2 | **73.3%** | 1,457 / 1,460 MB | 1,338.7 MB | 1.09x |
| **ResNet-18 (BF16)** | 32 / 64 | **12,801.2** / **15,760.4** | 5,007.7 / 6,246.7 | **2.56x / 2.52x (大幅反超!)** | **227 / 330 MB** | 236.7 / 304.0 MB | **0.96x** / 1.09x |
| **ResNet-18 (BF16)** | 128 / 256 | **18,170.8** *(较 Ph1 **+73.1%**)* / **18,883.8** | 16,639.3 / 21,409.6 | **1.09x (反超!)** / **88.2%** | **476 / 832 MB** | 453.6 / 737.8 MB | 1.05x / 1.13x |
| **ResNet-18 (FP16)** | 32 / 64 | **12,449.8** / **16,674.1** | 5,976.7 / 7,679.2 | **2.08x / 2.17x (大幅反超!)** | **227 / 330 MB** | 234.9 / 306.7 MB | **0.97x** / 1.08x |
| **ResNet-18 (FP16)** | 128 / 256 | **20,106.1 (`e2e 19,443.6`)** / **21,730.3** | 12,088.8 / 15,799.2 | **1.66x / 1.38x (全线反超!)** | **476 / 832 MB** | 449.9 / 743.0 MB | 1.06x / 1.12x |
| **MobileNetV2 (FP32)** | 32 / 64 | **5,821.3** / **6,726.2** | 3,004.5 / 5,811.2 | **1.94x / 1.16x (反超!)** | **456 / 895 MB** | 658.1 / 1,239.6 MB | **0.69x / 0.72x (`-31%~-28%`)** |
| **MobileNetV2 (FP32)** | 128 / 256 | **7,898.2** *(较 Ph1 **+55.8%**)* / **8,361.6** | 9,240.2 / 9,534.9 | **85.5% / 87.7%** | **1,774 / 3,531 MB** | 2,397.7 / 4,735.6 MB | **0.74x / 0.75x (`-26%~-25%`)** |
| **MobileNetV2 (BF16)** | 32 / 64 | **8,063.1** / **12,291.2** | 3,357.4 / 6,670.4 | **2.40x / 1.84x (大幅反超!)** | **241 / 461 MB** | 365.8 / 659.6 MB | **0.66x / 0.70x (`-34%~-30%`)** |
| **MobileNetV2 (BF16)** | 128 / 256 | **14,785.6** *(较 Ph1 **+112.2%**)* / **15,860.5** | 12,772.6 / 13,152.0 | **1.16x / 1.21x (全尺寸反超!)** | **901 / 1,781 MB** | 1,241.6 / 2,406.0 MB | **0.73x / 0.74x (`-27%~-26%`)** |
| **MobileNetV2 (FP16)** | 32 / 64 | **6,916.1** / **11,262.1** | 3,123.2 / 6,178.0 | **2.21x / 1.82x (反超!)** | **241 / 461 MB** | 366.8 / 659.6 MB | **0.66x / 0.70x (`-34%~-30%`)** |
| **MobileNetV2 (FP16)** | 128 / 256 | **14,121.7** *(较 Ph1 **+106.7%**)* / **15,461.4** | 11,075.6 / 16,044.6 | **1.28x (反超!)** / **96.4%** | **901 / 1,781 MB** | 1,241.6 / 2,406.5 MB | **0.73x / 0.74x (`-27%~-26%`)** |

##### (A-2) RTX 5090 ImageNet Standard Stem (`224×224`, `--image_size=224 --cifar_stem_override=0`, `20` 步)

| 模型与精度 | BS | InfiniTrain 5090 (imgs/s, step ms) | PyTorch 5090 (`allow_tf32=False`, imgs/s) | **吞吐比例 (IT/PT)** | **InfiniTrain `used`** | PyTorch `max_allocated` | **显存优势 (IT vs PT)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (FP32)** | 32 / 64 | **1,820.4** (17.58 ms) / **1,856.8** (34.47 ms) | 3,314.5 / 3,194.2 | **54.9% / 58.1%** | 1,013 / 1,908 MB | 904.3 / 1,566.8 MB | 1.12x / 1.22x |
| **ResNet-18 (BF16)** | 32 / 64 | **3,888.7** (8.23 ms) / **4,113.4** (15.56 ms) | 4,545.2 / 4,930.3 | **85.6% / 83.4%** | 615 / 1,106 MB | 542.8 / 926.5 MB | 1.13x / 1.19x |
| **ResNet-18 (FP16)** | 32 / 64 | **4,743.6** (6.75 ms) / **4,968.6** (12.88 ms) | 3,894.3 / 5,280.6 | **1.22x (反超!) / 94.1%** | 615 / 1,106 MB | 545.6 / 926.3 MB | 1.13x / 1.19x |
| **MobileNetV2 (FP32)** | 32 / 64 | **670.6** (47.72 ms) / **651.9** (98.17 ms) | 766.9 / 716.2 | **87.4% / 91.0%** *(较 Ph1 `+51%`)* | **5,411 / 10,806 MB** | 7,270.6 / 14,478.8 MB | **0.74x (`-25.6%` / `-3,673 MB`)** |
| **MobileNetV2 (BF16)** | 32 / 64 | **1,327.6** (24.10 ms) / **1,316.1** (48.63 ms) | 1,176.7 / 1,092.8 | **1.13x / 1.20x (全线反超!)** | **2,737 / 5,452 MB** | 3,672.8 / 7,303.9 MB | **0.75x (`-25.4%` / `-1,852 MB`)** |
| **MobileNetV2 (FP16)** | 32 / 64 | **1,332.2** (24.02 ms) / **1,333.0** (48.01 ms) | 1,411.4 / 1,408.8 | **94.4% / 94.6%** *(较 Ph1 **`2.05x`**)* | **2,737 / 5,452 MB** | 3,673.9 / 7,303.9 MB | **0.74x (`-25.4%` / `-1,852 MB`)** |

#### (B) Phase 2 增量优化后单卡全精度矩阵对比：NVIDIA GeForce RTX 5060 Laptop (8 GB, `allow_tf32=False`)

> 说明：本节 **(B)** 为 Phase 2（完成分块双向 Winograd `dW+dX`、大空间 `1×1` 零转置 GEMM、`BatchNorm2d` 内循环降 FP32 + 展平 `Pack128` 与低精度直出 FP32 `grad_weight` 优化后）在本地 **RTX 5060 Laptop GPU (8 GB, Driver 617.14)** 上的**最新实测结果**；上述 **(A)** 节为 `2 × RTX 5090` 上 **Phase 2** 全栈优化后的归档实测（`5090_results_phase2.tar.gz`），两平台严格区分标注。

##### (B-1) CIFAR-10 (`32×32`) 全精度 × Batch Size (`64 / 128 / 256`) 对比（`30` 步稳定计时，`--prefetch=true`）

| 模型与精度 | BS | InfiniTrain `compute` / `e2e` (imgs/s) | PyTorch (`allow_tf32=False`, imgs/s) | **吞吐比例 (IT/PT)** | **InfiniTrain `used` (`reserved`)** | PyTorch `max_allocated` | **显存比例 (IT/PT)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (FP32)** | 64 | **1,540.4 / 1,459.6** | 1,810.3 | **85.1%** | 496 MB (576 MB) | 458.5 MB | 1.08x |
| **ResNet-18 (FP32)** | 128 | 1,445.5 / **1,532.8** | 1,792.6 | **85.5%** | 786 MB (864 MB) | 749.4 MB | 1.05x |
| **ResNet-18 (FP32)** | 256 | **1,915.8** / 1,428.4 | 1,830.9 | **1.05x (反超!)** | **1,457 MB** (1,536 MB) | 1,627.4 MB | **0.90x (`-10.5%`)** |
| **ResNet-18 (BF16)** | 64 | 2,732.6 / **2,732.8** | 3,911.9 | **69.9%** | 330 MB (416 MB) | 295.2 MB | 1.12x |
| **ResNet-18 (BF16)** | 128 / 256 | 2,881.4 (`e2e` **3,047.0**) / **2,897.2** | 4,011.9 / 4,115.9 | **75.9% / 70.4%** | 476 MB / 832 MB | 433.5 / 731.3 MB | 1.10x / 1.14x |
| **ResNet-18 (FP16)** | 64 | 3,094.2 / **3,242.5** | 3,708.8 | **87.4%** | 330 MB (384 MB) | 292.7 MB | 1.13x |
| **ResNet-18 (FP16)** | 128 / 256 | **3,481.7 (`e2e 3,430.8`)** / **3,365.3** | 4,355.4 / 4,131.3 | **79.9% / 81.5%** | 476 MB / 832 MB | 436.3 / 734.3 MB | 1.09x / 1.13x |
| **MobileNetV2 (FP32)** | 64 | 1,412.6 / **1,446.7** | 1,896.2 | **76.3%** | **895 MB** (992 MB) | 1,216.7 MB | **0.74x (`-26.4%`)** |
| **MobileNetV2 (FP32)** | 128 | **1,498.7** / 1,463.6 | 1,872.4 | **80.0%** | **1,774 MB** (1,824 MB) | 2,388.0 MB | **0.74x (`-25.7%`)** |
| **MobileNetV2 (FP32)** | 256 | 1,476.6 / **1,828.4** | 1,697.0 | **1.08x (反超!)** | **3,531 MB** (3,744 MB) | 4,734.5 MB | **0.75x (`-25.4%`)** |
| **MobileNetV2 (BF16)** | 64 | 1,799.9 / **1,960.9** | 2,352.4 | **83.4%** | **461 MB** (480 MB) | 724.0 MB | **0.64x (`-36.3%`)** |
| **MobileNetV2 (BF16)** | 128 / 256 | **2,049.9** (`e2e 1,989.6`) / **1,743.9** | 2,631.1 / 2,440.5 | **77.9% / 71.5%** | **901 MB / 1,781 MB** | 1,408.8 / 2,766.3 MB | **0.64x (`-36.0% / -35.6%`)** |
| **MobileNetV2 (FP16)** | 64 / 128 | **1,253.4** / **1,370.5** | 3,264.6 / 3,729.5 | 38.4% / 36.7% *(Waterfall 见下表)* | **461 MB / 901 MB** | 726.9 / 1,411.3 MB | **0.63x / 0.64x (`-36.6%`)** |
| **MobileNetV2 (FP16)** | 256 | 1,398.4 / **1,770.5** | 3,526.7 | **50.2%** | **1,781 MB** (1,856 MB) | 2,767.8 MB | **0.64x (`-35.7%`)** |

##### (B-2) ImageNet Standard Stem (`224×224`, `--image_size=224 --cifar_stem_override=0`, `bs=32`, `20` 步)

| 模型与精度 | BS | InfiniTrain Phase 2 (imgs/s, step ms) | PyTorch (`allow_tf32=False`, imgs/s) | **吞吐对比 (IT vs PT)** | **InfiniTrain `used` (`reserved`)** | PyTorch `max_allocated` | **显存优势 (IT vs PT)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (FP32)** | 32 | **332.6** (96.22 ms) | 540.7 (59.18 ms) | **61.5%** | 1,013 MB (1,152 MB) | 852.9 MB | 1.19x |
| **ResNet-18 (BF16)** | 32 | **640.6** (49.96 ms, 较 Ph1 `+42.6%`) | 949.8 (33.69 ms) | **67.4%** | 615 MB (800 MB) | 529.7 MB | 1.16x |
| **ResNet-18 (FP16)** | 32 | **799.3** (40.03 ms, 较 Ph1 **`+65.1%`**) | 961.0 (33.30 ms) | **83.2%** | 615 MB (800 MB) | 530.7 MB | 1.16x |
| **MobileNetV2 (FP32)** | 32 | **126.1** (253.84 ms, 较 Ph1 `+65.3%`) | 21.9 (1,460.37 ms) | **5.76x (反超 PyTorch!)** | **5,411 MB** (5,888 MB) | 7,271.0 MB | **0.74x (`-25.6%` / `-1,860 MB`)** |
| **MobileNetV2 (BF16)** | 32 | **265.8** (120.37 ms, 较 Ph1 **`+184.9%`**) | 169.0 (189.33 ms) | **1.57x (反超 PyTorch!)** | **2,737 MB** (2,912 MB) | 3,683.2 MB | **0.74x (`-25.7%` / `-946 MB`)** |
| **MobileNetV2 (FP16)** | 32 | **189.3** (169.00 ms, 较 Ph1 **`+101.4%`**) | 334.2 (95.75 ms) | **56.6%** | **2,737 MB** (2,880 MB) | 3,685.0 MB | **0.74x (`-25.7%` / `-948 MB`)** |

> 关键发现（Phase 2 跃升）：
> 1. **ResNet-18 `32×32` `bs=128` `FP16` 吞吐由 Phase 1 的 `1,809~1,914 imgs/s` 跃升至 `3,481.7 imgs/s`（`+81.9%`），`bs=256 FP32` 以 `1,915.8 imgs/s` 直接反超 PyTorch (`1,830.9`)**，同时显存反比降至 `0.90x`；`ResNet-18 FP16 (bs=128)` 稳态显存由 `685 MB` 进一步降至 **`476 MB`**（分块 Winograd 显存封顶收益）；
> 2. **MobileNetV2 `224×224` 大特征图下**，由于零转置 `1×1` GEMM 与向量化 BN 优化，**`FP32 (126.1 vs 21.9)` 达到同机 PyTorch 的 `5.76x`，`BF16 (265.8 vs 169.0)` 达到同机 PyTorch 的 `1.57x`**，且显存持续稳定少占 **`25.6%~25.7%`**！

---

### 3.4 加分项与深度系统消融实测数据

1. **8 级全栈 Waterfall 系统优化消融对比（`bs=128`, `INFINITRAIN_CONV2D_ALGO` × `INFINITRAIN_FUSE_BN_ACT` × `--prefetch` × AMP）**：

   ##### (a) 赛题目标平台 `1 × RTX 5090` Phase 2 实测（含双向分块 Winograd `dX+dW` 与零转置 `1×1`）

| 优化阶段 | 核心配置 | ResNet-18 `compute` / `e2e` (imgs/s) | ResNet-18 加速比 / 显存 | MobileNetV2 `compute` / `e2e` (imgs/s) | MobileNetV2 加速比 / 显存 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`1_naive`** | 直接 6 重循环核 + 无融合/无预取 FP32 | 197.5 / 197.1 (648.0 ms) | `1.0x` / 682 MB | 856.0 / 855.6 (149.5 ms) | `1.0x` / 1,640 MB |
| **`2_strided_gemm`** | 逐样本 `batch_count=N` im2col FP32 | 3,749.3 / 3,745.2 | `19.0x` / 1,385 MB | 8,605.3 / 8,596.9 | `10.1x` / 1,768 MB |
| **`3_gemm`** | 合并 `CNHW` + 无 Bank Conflict 转置 | 5,771.9 / 5,775.7 | `29.3x` / 1,002 MB | 7,006.8 / 6,949.8 | `8.2x` / 1,784 MB |
| **`4_winograd_unfused`** | 双向分块 `Winograd (dX+dW)` + 零转置 `1×1` + 未融合 | **7,197.8** / 7,183.2 | `36.4x` / **786 MB** | 7,405.2 / 7,310.9 | `8.7x` / 1,784 MB |
| **`5_winograd_fused`** | 开启 `INFINITRAIN_FUSE_BN_ACT=1`（无预取） | **7,286.1** / 7,248.8 | `36.9x` / 786 MB | **7,871.1** / 7,852.1 | `9.2x` / 1,774 MB |
| **`6_winograd_fused_pref`** | **+ Pinned 双缓冲 `AsyncBatchPrefetcher`** | 7,288.4 / **7,397.6** | **`37.5x` / 788 MB** | 7,868.3 / **7,864.0** | **`9.2x` / 1,775 MB** |
| **`7_amp_bf16`** | **+ 原生 `BF16` Tensor Core & AMP 融合 BN** | **18,128.5 / 18,139.1** | **`92.0x` / 476 MB** | **14,725.7 / 14,735.1** | **`17.2x` / 901 MB** |
| **`8_amp_fp16_scaler`** | **+ 原生 `FP16` Tensor Core + `GradScaler`** | **20,049.6 / 19,269.6** (6.38 ms) | **`101.5x` / 476 MB** | **14,077.1** / 10,397.2 | **`16.4x` / 901 MB** |

   ##### (b) 本地开发平台 `1 × RTX 5060 Laptop` Phase 2 实测（含双向分块 Winograd `dX+dW` 与零转置 `1×1`）

| 优化阶段 | 核心配置 | ResNet-18 `compute` / `e2e` (imgs/s) | ResNet-18 加速比 / 显存 | MobileNetV2 `compute` / `e2e` (imgs/s) | MobileNetV2 加速比 / 显存 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`1_naive`** | 直接 6 重循环核 + 无融合/无预取 FP32 | 25.5 / 24.6 (5,026.1 ms) | `1.0x` / 682 MB | 115.8 / 116.2 (1,105.5 ms) | `1.0x` / 1,640 MB |
| **`2_strided_gemm`** | 逐样本 `batch_count=N` im2col FP32 | 525.3 / 614.2 (243.7 ms) | `20.6x` / 1,385 MB | 1,300.6 / 1,249.4 (98.4 ms) | `11.2x` / 1,768 MB |
| **`3_gemm`** | 合并 `CNHW` + 无 Bank Conflict `32x33` 转置 FP32 | 898.9 / 874.5 (142.4 ms) | `35.3x` / 1,002 MB | **2,189.4** / 1,321.7 (58.5 ms) | `18.9x` / 1,784 MB |
| **`4_winograd_unfused`** | 双向分块 `Winograd (dX+dW)` + 零转置 `1×1` + 未融合 | **1,443.5 / 1,417.7** (88.7 ms) | **`56.6x` / 786 MB** | 1,374.5 / 1,360.3 (93.1 ms) | `11.9x` / 1,784 MB |
| **`5_winograd_fused`** | 开启 `INFINITRAIN_FUSE_BN_ACT=1`（无预取） | **1,526.7 / 1,498.3** (83.8 ms) | `59.9x` / 786 MB | **1,518.9 / 1,518.6** (84.3 ms) | `13.1x` / 1,774 MB |
| **`6_winograd_fused_pref`** | **+ Pinned 双缓冲 `AsyncBatchPrefetcher`** | 1,467.3 / **1,478.7** (87.2 ms) | **`57.5x` / 786 MB** | 1,506.3 / **1,532.2** (85.0 ms) | **`13.2x` / 1,774 MB** |
| **`7_amp_bf16`** | **+ 原生 `BF16` Tensor Core `Winograd` & AMP 融合 BN** | **2,899.9 / 2,831.1** (44.1 ms) | **`113.7x` / 476 MB** | **2,066.2 / 2,124.3** (62.0 ms) | **`18.3x` / 901 MB** |
| **`8_amp_fp16_scaler`** | **+ 原生 `FP16` Tensor Core + `GradScaler`** | **3,417.7 / 3,313.3** (37.5 ms) | **`134.0x` / 476 MB** | **2,002.8 / 2,104.6** (63.9 ms) | **`18.1x` / 901 MB** |

   > 相较 Phase 1（`1,809.3 imgs/s` / `1,145.8 imgs/s`），Phase 2 `Stage 8` 在 `RTX 5060` 上将 `ResNet-18 FP16` 吞吐拉升 **`+88.9%` (`3,417.7 imgs/s`, 较 `naive` 加速 `134.0x`)** 并把显存从 `685 MB` 再压至 **`476 MB`**；`MobileNetV2 BF16/FP16` `e2e` 分别达到 **`2,124.3` / `2,104.6 imgs/s`**（较 Phase 1 **`+88.8%` / `+85.9%`**）。
2. **PyTorch / InfiniTrain `.safetensors`、原生 `CKPT` 与 `ITVT` 三格式权重互导评测（`--export_weights` / `--save` -> `--eval_only`）**：  
   支持将 PyTorch `state_dict` 直接导出为标准 HuggingFace **`.safetensors`**、InfiniTrain `Checkpoint::SaveStateDictFile` 原生 **`.ckpt`**（Magic `0x54504B43`）与 `.bin` (`ITVT`) 格式，亦支持训练结束后直接导出 `.safetensors` 权重：
   - PyTorch -> InfiniTrain `.safetensors`：导出 `ResNet-18` 全部 122 个参数与 BN 缓冲张量至 `.safetensors`，经 `./build/cuda/cifar10 --eval_only --load=...safetensors` 零依赖原生加载推理通过，并在 `safetensors_float32/bfloat16/float16` 中通过严格训练态梯度与参数更新对齐；
   - InfiniTrain 20-Epoch 训练 Checkpoint 导出与评估精确复现，其中 `MobileNetV2 FP16 + GradScaler` Epoch 10 完整存档（`473 tensor shards` + `grad_scaler.ckpt`）加载恢复训练 Epoch 11 实现与不中断长训小数点后 4 位 **100% 重合**（`train_loss=0.4610, test_loss=0.4644, test_acc=83.71%`）。
3. **纯训练稳态 `PROFILE_MODE=ON` 算子耗时占比与融合收益实测（`50` 个纯训练步，`bs=128`，跳过预热且零 Eval 污染）**：

   ##### (a) 赛题目标平台 `1 × RTX 5090` Phase 2 实测（基于 `results_5090/prof_*.report.rank0`）

| 模型与配置 (`bs=128`, 5090 Phase 2) | 峰值 `reserved` | 总设备耗时 (`50` 步) | 算子耗时构成 TOP 5（基于 `prof_*.report.rank0`） | 关键剖析结论（对比 Phase 1 5090） |
| :--- | :---: | :---: | :--- | :--- |
| **`ResNet-18 FP32`** | **800 MB** (`-352 MB`) | **1,068.0 ms (`-8.7%`)** | `Conv2dBwd` **59.94%**、`Conv2dFwd` **17.74%**、`BnFwd` **5.94%**、`AddFwd` **3.61%**、`BnBwd` **3.39%** | 分块 Winograd 将显存压低 **30.6%**；`BnBwd` 耗时降至 **`36.2 ms` (`3.39%`)** |
| **`ResNet-18 FP16 + GradScaler`** | **512 MB** (`-256 MB`) | **429.8 ms (`-42.0%`)** | `Conv2dBwd` **43.54%**、`Conv2dFwd` **22.59%**、`BnBwd` **8.04%**、`BnFwd` **5.73%**、`AddFwd` **3.49%**（`Unscale` 2.20%） | Winograd `dW` + 16-bit Tensor Core 较 Ph1 (`741.4 ms`) 再压 **`-42.0%`**，显存仅 `512 MB` |
| **`MobileNetV2 FP32 (未融合)`** | 1,824 MB | **1,414.3 ms (`-28.4%`)** | `Conv2dBwd` **41.35%**、`Conv2dFwd` **13.25%**、`BnBwd` **11.25%**、`BnFwd` **10.75%**、`ReLU6Fwd/Bwd` **18.38%** | `ReLU6Fwd+Bwd`（3,500 次核调用，260.0 ms）仍空耗 **18.38%** 设备时间 |
| **`MobileNetV2 FP32 (BN+ReLU6 融合)`** | 1,792 MB | **1,173.3 ms (`-35.2%`)** | `Conv2dBwd` **47.45%**、`Conv2dFwd` **20.27%**、`BnFwd` **15.36%**、`BnBwd` **10.50%**、**`ReLU6Fwd/Bwd = 0%`** | **消除全部 3,500 次独立 `ReLU6` 调用**，BN+Act 设备耗时较未融合再降 **46.9%**（303.5 ms） |
| **`MobileNetV2 FP16 + 融合 BN+ReLU6`** | **928 MB** | **673.7 ms (`-45.1%`)** | `Conv2dBwd` **38.86%**、`Conv2dFwd` **19.19%**、`BnFwd` **18.16%**、`BnBwd` **8.72%**、`SGD` **3.98%** | 较 Phase 1 `1,227.2 ms` 再降 **`45.1%`**（较未融合 FP32 总降 `-52.4%`），显存 **`928 MB`**！ |

   ##### (b) 本地开发平台 `1 × RTX 5060 Laptop` Phase 2 实测（基于最新 `prof_*.report.rank0`）

| 模型与配置 (`bs=128`, 5060 Phase 2) | 峰值 `reserved` | 总设备耗时 (`50` 步) | 算子耗时构成 TOP 5（基于 `prof_*.report.rank0`） | 关键剖析结论（对比 Phase 1 5060） |
| :--- | :---: | :---: | :--- | :--- |
| **`ResNet-18 FP32`** | **800 MB** (`-352 MB`) | **5,129.5 ms (`-26.0%`)** | `Conv2dBwd` **45.13%**、`Conv2dFwd` **22.49%**、`BnFwd` **9.26%**、`AddFwd` **6.70%**、`AddBwd` **4.79%** | `BnBwd` 由 9.47% 骤降至 **`3.87%` (198.4 ms)**；分块 Winograd 显存降 **30.6%** |
| **`ResNet-18 FP16 + GradScaler`** | **512 MB** (`-256 MB`) | **2,391.4 ms (`-42.0%`)** | `Conv2dBwd` **38.71%**、`Conv2dFwd` **25.57%**、`BnBwd` **8.10%**、`AddFwd` **6.32%**、`BnFwd` **5.35%**（`GradUnscale` 2.51%） | Winograd `dW` 使 `Conv2dBwd` 从 ~1,907 ms 腰斩至 **`925.8 ms` (`-51.5%`)** |
| **`MobileNetV2 FP32 (未融合)`** | 1,824 MB | **9,232.0 ms (`-22.7%`)** | `Conv2dBwd` **27.87%**、`ReLU6Fwd` **16.21%**、`BnFwd` **14.34%**、`Conv2dFwd` **12.80%**、`ReLU6Bwd` **12.74%** | 展平 `Pack128` + 内循环降 FP32 使整体计算先降 **22.7%**；`ReLU6` 仍空耗 28.95% |
| **`MobileNetV2 FP32 (BN+ReLU6 融合)`** | 1,792 MB | **7,057.0 ms (`-23.6%`)** | `Conv2dBwd` **33.44%**、`Conv2dFwd` **26.82%**、`BnFwd` **23.78%**、`BnBwd` **10.39%**、**`ReLU6Fwd/Bwd = 0%`** | **消除 3,500 次 `ReLU6` 调用**，BN+Act 设备耗时从 `5,135.6 ms` 降至 **`2,411.1 ms` (`-53.1%`)** |
| **`MobileNetV2 FP16 + 融合 BN+ReLU6`** | **928 MB** | **4,396.3 ms (`-46.0%`)** | `Conv2dBwd` **36.19%**、`BnFwd` **24.06%**、`Conv2dFwd` **21.89%**、`BnBwd` **5.66%**（`SGD` 3.02%，`Unscale` 2.70%） | `BnBwd` 降至 **`248.8 ms` (`5.66%`)**；较 Phase 1 `8,139.8 ms` 提速 **`1.85x`** |

---

### 3.5 双卡 2 × RTX 5090 NCCL DDP 加速比、收敛与一键全量复现脚本

> 注：下表全部数据均为 **Phase 2 全栈优化后在 2 × NVIDIA GeForce RTX 5090 (32 GB × 2)** 上执行 **`bash example/cifar10/scripts/run_5090_full_suite.sh`** 最新实测采集（已于 `5090_results_phase2.tar.gz` 完整归档）。在跨 CPU Socket（`Bus 21` / `Bus 81`）+ NVIDIA 610.43 驱动环境下，容器内置的旧版 `libnccl 2.25.1` 缺少 Blackwell `sm_120` 核且存在 P2P 兼容异常；加载 `nvidia-nccl-cu12` (`2.30`) 共享库后，双卡 `FP32`、`BF16` 与 `FP16 + GradScaler` 全链路均零报错跑通。

#### (1) 1-GPU vs 2-GPU NCCL DDP 吞吐扩展性（Phase 2 全栈优化, `--bench_steps=30`）

| 模型与精度 | 扩展模式 | 1 × RTX 5090 吞吐 | **2 × RTX 5090 DDP 吞吐 (`compute` / `e2e`)** | **双卡加速比 / 对比单卡 PT** | 并行扩展效率 | 每卡 `peak_used` (`compute`/`e2e`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (FP32)** | Strong (`1×128` vs `2×64`) | 7,323.3 / 7,420.0 | **12,328.0 / 12,362.9 imgs/s** (10.35 ms) | **`1.68x`**（**超单卡 PT `1.18x`**） | **84.2%** | 521 / 522 MB |
| **ResNet-18 (FP32)** | Weak (`1×128` vs `2×128`) | 7,323.3 / 7,420.0 | **14,282.6** / 14,268.4 imgs/s (17.92 ms) | **`1.95x`**（**超单卡 PT `1.42x`**） | **97.5%** | 818 / 819 MB |
| **ResNet-18 (FP32)** | Weak (`1×256` vs `2×256`) | 7,253.0 / 7,178.4 | **14,117.2** / 13,955.9 imgs/s (36.27 ms) | **`1.95x`**（**超单卡 PT `1.43x`**） | **97.3%** | 1,499 / 1,502 MB |
| **ResNet-18 (BF16)** | Strong (`1×128` vs `2×64`) | 18,162.7 / 18,170.8 | **22,618.9 / 22,509.6 imgs/s** (5.66 ms) | **`1.25x`**（**超单卡 `1×64` PT `3.62x`!**） | **62.3%** | 367 / 368 MB |
| **ResNet-18 (BF16)** | Weak (`1×128` vs `2×128`) | 18,162.7 / 18,170.8 | **30,204.2 / 30,094.8 imgs/s** (8.48 ms) | **`1.66x`**（**超单卡 PT `1.82x`!**） | **83.1%** | 516 / 517 MB |
| **ResNet-18 (BF16)** | Weak (`1×256` vs `2×256`) | 18,883.8 / 18,841.2 | **34,958.0 / 34,949.2 imgs/s** (14.65 ms) | **`1.85x`**（**超单卡 PT `1.63x`**） | **92.6%** | 874 / 877 MB |
| **ResNet-18 (FP16)** | Strong (`1×128` vs `2×64`) | 20,106.1 / 19,443.6 | **22,855.8** / 17,316.1 imgs/s (5.60 ms) | `1.14x`（**超单卡 `1×64` PT `2.98x`!**） | 56.8% | 367 / 368 MB |
| **ResNet-18 (FP16)** | Weak (`1×128` vs `2×128`) | 20,106.1 / 19,443.6 | **32,540.0** / 24,576.2 imgs/s (7.87 ms) | **`1.62x`**（**超单卡 PT `2.69x`!**） | **80.9%** | 516 / 517 MB |
| **ResNet-18 (FP16)** | Weak (`1×256` vs `2×256`) | 21,730.3 / 19,307.9 | **39,455.5** / 30,450.8 imgs/s (12.98 ms) | **`1.82x`**（**超单卡 PT `2.50x`!**） | **90.8%** | 874 / 877 MB |
| **MobileNetV2 (FP32)** | Strong (`1×128` vs `2×64`) | 7,880.8 / 7,898.2 | **12,542.1 / 12,603.0 imgs/s** (10.16 ms) | **`1.60x`**（**超 `1×64` PT `2.17x`**, 显存 `-27%`） | **79.8%** | **904 / 905 MB** |
| **MobileNetV2 (FP32)** | Weak (`1×128` vs `2×128`) | 7,880.8 / 7,898.2 | **15,033.3 / 14,938.9 imgs/s** (17.03 ms) | **`1.91x`**（**超单卡 PT `1.63x`**） | **95.4%** | 1,782 / 1,784 MB |
| **MobileNetV2 (FP32)** | Weak (`1×256` vs `2×256`) | 8,353.5 / 8,361.6 | **15,975.8 / 16,063.7 imgs/s** (31.87 ms) | **`1.92x`**（**超单卡 PT `1.68x`**） | **96.1%** | 3,539 / 3,542 MB |
| **MobileNetV2 (BF16)** | Strong (`1×128` vs `2×64`) | 14,775.4 / 14,785.6 | **20,352.5 / 18,139.0 imgs/s** (6.29 ms) | **`1.38x`**（**超 `1×64` PT `3.05x`!**） | **68.9%** | **470 / 470 MB** |
| **MobileNetV2 (BF16)** | Weak (`1×128` vs `2×128`) | 14,775.4 / 14,785.6 | **26,993.8 / 26,437.5 imgs/s** (9.48 ms) | **`1.83x`**（**超单卡 PT `2.11x`!**） | **91.3%** | **910 / 911 MB** |
| **MobileNetV2 (BF16)** | Weak (`1×256` vs `2×256`) | 15,857.9 / 15,860.5 | **30,139.6 / 30,127.5 imgs/s** (16.99 ms) | **`1.90x`**（**超单卡 PT `2.29x`!**） | **95.0%** | **1,790 / 1,793 MB** |
| **MobileNetV2 (FP16)** | Strong (`1×128` vs `2×64`) | 14,121.7 / 9,708.1 | **17,873.5** / 10,631.8 imgs/s (7.16 ms) | **`1.27x`**（**超 `1×64` PT `2.89x`!**） | 63.3% | **470 / 470 MB** |
| **MobileNetV2 (FP16)** | Weak (`1×256` vs `2×256`) | 15,461.4 / 9,599.8 | **29,497.3** / 13,640.5 imgs/s (17.36 ms) | **`1.91x`**（**超单卡 PT `1.84x`!**） | **95.4%** | **1,790 / 1,793 MB** |

#### (2) 2-GPU DDP 分片校验、20-Epoch 收敛与分布式 Checkpoint 续训验证
- **双分片与梯度同步校验（`--verify_shards`）**：`Overlap = 0, Union = 50000, DatasetSize = 50000 -> PASS`；双分片平均梯度与合并单批梯度 `max_abs_diff` 分别为 **`9.536743e-07`（ResNet-18, `fc.weight`）** 与 **`8.940697e-08`（MobileNetV2, `classifier.weight`）**，远低于 `1e-5` 阈值。
- **Phase 2 2-GPU DDP 20-Epoch 收敛结果（`--nthread_per_process=2 --batch_size=64`, `global_bs=128`）**：
  - **ResNet-18 (`FP32` / `FP16 + GradScaler`)**：`FP32` 总耗时 **106.62 s**（**`90.68%`**, `9,647.8 imgs/s`, **`522 MB/GPU`**）；**`FP16 + GradScaler` 总耗时仅 `55.05 s`**（均值 **`18,838.8 imgs/s`**，最终 **`90.97%`**，`train_loss=0.1175, test_loss=0.2732`, 显存仅 **`368 MB / GPU`**）！
  - **MobileNetV2 (`FP32` / `FP16 + GradScaler`，加分项)**：`FP32` 总耗时 **166.51 s**（**`91.96%`**, `6,103.9 imgs/s`, **`905 MB/GPU`**）；**`FP16 + GradScaler` 总耗时 `94.55 s`**（均值 **`10,988.1 imgs/s`**，最终 **`91.36%`**，超同机 PyTorch FP16 `89.94%` **`+1.42%`** 且显存仅 **`470 MB / GPU`**）！
- **2-GPU 分布式 `FP16 + GradScaler` Checkpoint 续训全链路实证**：双卡 `ResNet-18 FP16` 保存 `185 tensor shards` + `grad_scaler.ckpt` + 双卡 RNG 状态 `cifar10_extra_state_rank{0,1}.txt` 并恢复训练 Epoch 11–12，实测恢复后 Epoch 11（`train_loss=0.4723, test_loss=0.5842, test_acc=80.13%`）与 Epoch 12（`train_loss=0.4179, test_loss=0.4540, test_acc=84.34%`）与连续双卡 20-epoch 训练 **逐位完全重合**，彻底验证跨卡 `DeviceGuard`、`GradScaler AllReduce(kMax)` 与 DDP `SyncDdpBatchNormBuffers` 修复闭环有效。

```bash
# ResNet-18 双卡 NCCL DDP 训练（global_bs = 64 * 2 = 128）与断点保存
./build/cuda/cifar10 --model=resnet18 --device=cuda --nthread_per_process=2 \
  --data_dir=data/cifar10 --config_path=example/cifar10/model_config.json \
  --batch_size=64 --epochs=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 \
  --augment=true --save=checkpoints/ddp_resnet18 --save_epoch=10

# MobileNetV2 双卡 NCCL DDP 训练（加分项）
./build/cuda/cifar10 --model=mobilenet_v2 --device=cuda --nthread_per_process=2 \
  --data_dir=data/cifar10 --config_path=example/cifar10/model_config.json \
  --batch_size=64 --epochs=20 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --augment=true
```

---

### 3.6 全维度兼容性矩阵总表

| 验证维度 | 覆盖对象 | 设备与精度 | Batch Size / 分辨率覆盖 | 验证结论 |
| :--- | :--- | :--- | :--- | :--- |
| **基础视觉算子对齐矩阵** | `Conv2d`(3x3 s=1/s=2, Winograd 16->32 & 64->64, Winograd AMP, 1x1, groups=2, depthwise, depthwise mult=2, dilated d=2)、`BatchNorm2d`(train/eval/affine=false)、**`Fused BN + ReLU/ReLU6` (FP32/BF16/FP16)**、`ReLU`、`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d`(1x1/2x2)、`Flatten`、`Add` | CPU FP32 / CUDA FP32, BF16, FP16 | `bs ∈ {1, 8, 128}`；`res ∈ {32, 64}` | 全部与 PyTorch（禁 TF32）前反向对齐，FP32 相对 $L_2 \le 3.65 \times 10^{-6}$；AMP `Winograd` `dX+dW` (`128×32×32`) `FP16 <= 5.99e-4`、`BF16 <= 4.76e-3`；融合 `BN+Act` 前向 `max_abs = 0.0` |
| **整网数值对齐矩阵** | `ResNet-18`、`MobileNetV2`（`.safetensors` + `.ckpt` + `.bin`、`train=True` / `eval`、**`64×64` ImageNet 主干**、**`BF16` & `FP16+GradScaler`**、10-step、续训） | CPU FP32 / CUDA FP32, BF16, FP16 | `bs ∈ {1, 8, 16, 64, 128}`；`res ∈ {32, 64}` | **Phase 2 全部 177 项断言 100% 通过**：FP32 `train` 全局梯度 `rel_l2 <= 4.77e-7`；`RN18 FP16+GradScaler` `rel_l2 = 1.82e-4` |
| **单卡全精度性能、224×224 与 8 级消融** | `ResNet-18`、`MobileNetV2`（8 级 Waterfall 消融、`32×32` 全精度 × 全 BS、`224×224` ImageNet 主干、纯训练 Steady-State Profiling） | **RTX 5090 *(Ph2)* & RTX 5060 *(Ph2)*** / CPU OpenMP | `bs ∈ {16, 32, 64, 128, 256}`；`res ∈ {32, 224}` | **5090 `RN18 FP16` 达 `21,730.3 imgs/s`（`1.38x~2.17x PT`, 较 naive `101.5x`）；`MV2 BF16` 全 BS 反超 PT (`1.16x~2.40x`) 且显存 `-26%~-34%`；5060 `RN18 FP16` 达 `3,481.7 imgs/s` (`134.0x`)** |
| **端到端三精度训练与 PyTorch 20-Epoch 对照** | `ResNet-18` (20-ep FP32/BF16/FP16+GradScaler)、`MobileNetV2` (20-ep FP32/BF16/FP16+GradScaler + 续训)、PyTorch FP32/FP16 同超参基准 | **RTX 5090 *(Ph2)* & RTX 5060** / CUDA FP32, BF16, FP16 | `res = 32`, `bs = 128` | **5090 4 条单卡 AMP 20-ep 耗时全面反超 PT FP16（`RN18 FP16` `61.27s` vs `95.45s`）；`MV2 FP32/BF16/FP16` 均超 PT FP16 (`89.94%`)；5060 `MV2 BF16` 达 `91.77%`** |
| **双卡 2×RTX 5090 DDP 与一键复现脚本** | `ResNet-18`、`MobileNetV2`（`dp=2` Phase 2 全套实测 + `FP16 + GradScaler` 续训 + `run_5090_full_suite.sh`） | **2 × RTX 5090 *(Ph2)*** | 每卡 `bs ∈ {64, 128, 256}`（全局 `128, 256, 512`） | **双卡 `RN18 FP16` 达 `39,455.5 imgs/s`（`20-ep` 仅 `55.05 s`, `90.97%`, `368 MB`）；`MV2 BF16` 达 `30,139.6 imgs/s`；双卡 `MV2 FP32/FP16` 达 `91.96%` / `91.36%`** |
