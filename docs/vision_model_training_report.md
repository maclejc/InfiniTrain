# InfiniTrain 小型视觉模型训练支持技术报告

> 对应赛题：2026 秋季启元人工智能大赛 · 训练系统赛道 · 赛题 2-2《InfiniTrain 小型视觉模型训练支持》  
> 开发分支：`2026-fall-maclejc-T2-2-2`  
> 目标验收双卡平台：Ubuntu 24.04 + GCC 13.3.0 + CUDA 12.8（`V12.8.93`，`sm_120`）+ 2 × NVIDIA GeForce RTX 5090（32 GB × 2）+ Driver 610.43.02 + NCCL 2.30 + PyTorch 2.6.0+nv25.01（Phase 2 双卡实测）  
> 本地开发与验证平台：WSL2（Linux）+ GCC 13.4.0 + CMake 4.5.1 + CUDA 12.8.2（`sm_120`，NVIDIA GeForce RTX 5060 Laptop GPU 8 GB）+ NCCL 2.30.7 + PyTorch 2.11.0+cu128（Phase 2 重测）

---

## 第一部分：设计文档

### 1.1 总体架构与文件组织

本扩展在保留 InfiniTrain 既有 LLM（`gpt2`、`llama3`、`mixtral`、`qwen3`）与 `mnist` 公开接口及回归用例的前提下，补齐了二维卷积网络前反向算子、`nn::function` 接口以及训练/推理模式与参数/缓冲分离。在此基础上，同时实现了动量 SGD、余弦退火调度、CIFAR-10 训练/续训/双卡 DDP 以及共享单源配置的 PyTorch 对齐脚本。

```mermaid
flowchart TB
    A["example/cifar10 (main.cc, models.cc, dataset.cc, AsyncBatchPrefetcher)"] --> B["nn::Module / Functional (Train/Eval, Buffers, nn::function::*)"]
    B --> C["Autograd + AMP (Conv2d, BatchNorm2d+Act, MaxPool2d, AdaptiveAvgPool2d, GradScaler)"]
    C --> D["Dispatcher (DeviceGuard, EnsureContiguous)"]
    D --> E1["CPU Kernels (OpenMP, BF16/FP16/FP32)"]
    D --> E2["CUDA Kernels (Chunked Winograd F(2x2,3x3) Fwd/dX/dW, Zero-Transpose 1x1, Pack128 BN+Act)"]
    A --> F["DDP + Checkpoint (AllReduce Grads & BN Buffers Sync, raw_model StateDict, safetensors/CKPT)"]
```

| 模块层级 | 主要文件 | 职责说明 |
| :--- | :--- | :--- |
| 框架核心与生命周期 | `infini_train/include/nn/modules/module.h`、`infini_train/src/nn/modules/module.cc`、`container.cc`、`parallel_functional.cc`、`include/dataset.h`、`src/dataloader.cc` | 递归 `Train(bool)`/`Eval()` 模式切换；`NamedBuffers()`/`buffer()` 与参数分离；`Module::To(DataType)` 跳过整型缓冲；`Sequential` 输入副本传递；`Replicate` 模式同步；`Dataset::GetBatchRange` 批量取样 |
| 连续性与混合精度 | `infini_train/include/{tensor,autocast,grad_scaler,datatype}.h`、`src/{tensor,grad_scaler,datatype}.cc`、`kernels/{cpu,cuda}/{accumulate_grad,elementwise}.*` | 集中式 `Tensor::EnsureContiguous()`；原生 AMP `BatchNorm2d`（BF16/FP16 激活 I/O，FP32 统计量与参数）；`Conv2d`/`Linear`（`kLowerPrecision`）接入 `Autocast`；框架级 `GradScaler`（梯度去重、FP32 loss 升精度、`ProcessGroup` `AllReduce(kMax)`）；补齐 CUDA FP16 与 CPU BF16/FP16 `elementwise`/`AccumulateGrad` |
| 设备内存与异步预取 | `core/runtime/{device_guard,cuda/cuda_guard_impl,cpu/cpu_guard_impl}.{h,cc}`、`example/cifar10/dataset.*`、`example/cifar10/main.cc` | 新增跨后端 `MallocHost`/`FreeHost` 页锁定主机内存接口；双缓冲 `AsyncBatchPrefetcher` + 独立 H2D Stream + Event 同步，重叠 CPU 增广、H2D 传输与 GPU 计算 |
| 优化器、调度器与续训 | `infini_train/include/optimizer.h`、`src/optimizer.cc`、`lr_scheduler.{h,cc}`、`src/checkpoint/{checkpoint,save_planner}.cc`、`kernels/{cpu,cuda}/accumulate_grad.*` | `optimizers::SGD` 支持 `momentum`、`dampening`、`weight_decay`、`nesterov` 及 `sgd.*` 状态持久化；`lr_schedulers::CosineAnnealingLR` 与 `GradScaler` 状态随 Checkpoint 保存 |
| 视觉 Autograd、Module 与 Functional | `include/autograd/{conv,pooling,normalization,activations}.h`、`src/autograd/*.cc`、`include/nn/modules/{conv,pooling,flatten,normalization,activations}.h`、`src/nn/modules/*.cc`、`include/nn/functional.h`、`src/nn/functional.cc` | `Conv2d`（通用 `dilation` 与倍增深度卷积）、可融合 `BatchNorm2d`（`BnActivation::{kNone,kRelu,kRelu6}`、`affine`、`track_running_stats`，`INFINITRAIN_FUSE_BN_ACT=1` 默认开启）、`MaxPool2d`、`AdaptiveAvgPool2d`、`Flatten`、`ReLU`、`ReLU6`；新增 `nn::function::{Conv2d, BatchNorm2d, MaxPool2d, AdaptiveAvgPool2d, Flatten}` |
| CPU / CUDA 内核 | `src/kernels/cpu/{conv2d,batchnorm2d,pooling,relu,elementwise,accumulate_grad}.cc`、`src/kernels/cuda/{conv2d,batchnorm2d,pooling,relu,linear,elementwise,accumulate_grad}.cu` | CUDA：FP32/BF16/FP16 分块 Winograd F(2×2, 3×3)（前向 Y、反向 dX 与 dW）、大空间 1×1 零转置 Strided Batched GEMM、FP16/BF16 dW/dBias 直出 FP32、32×33 转置、`BatchNorm2d` Chan 并行 Welford 与 `Pack128<T>` 向量化、depthwise 3×3 循环展开与 Split-K。CPU：补齐 BF16/FP16 混合精度 `SGDAccumulateGrad` 分发，外提 `DispatchCpuFunc` |
| 单元测试 | `tests/vision/CMakeLists.txt`、`tests/vision/test_vision_ops.cc` | 20 组 CPU/CUDA 参数化单测（覆盖 `FunctionalVisionOps`、`LowPrecisionSgdMomentumNesterov`、`MultiChunkWinogradVsNaiveConv2d`，以及 `BatchNorm2dHighOffsetWelfordStability`、`NaNPropagationInActivationsPoolingAndBatchNorm`、`WinogradFp16HighScaleGradNoOverflow`、`GradScalerDedupFp16ScaleAndModuleToDevice`） |
| CIFAR-10 应用与对齐工具 | `example/cifar10/{model_config.json,dataset.{h,cc},models.{h,cc},main.cc,README.md}`、`example/cifar10/scripts/{export_and_align.py,run_5090_full_suite.sh,summarize_5090_results.py}` | 单源 JSON 构建、DDP `SyncBuffers` 同步与未包装 `raw_model` 导盘、10,000 样本无截断评估、177 项 PyTorch 对齐、稳态 Profiling 与一键回归脚本 |
| 构建、规范与合规 | `CMakeLists.txt`、`tests/CMakeLists.txt`、`.gitignore`、`HONOR_CODE.md`、`REFERENCE.md` | CUDA ≥ 12.8 默认补充 `sm_120`，可选 `USE_CUDNN`，通过 `clang-format-16`、`black`、`clang-tidy-18`（`InfiniTrainTidy.so`，216 TUs）、`iwyu`（192 TUs） |

---

### 1.2 `nn::Module` 模式管理、Parameter/Buffer 分离与连续性契约

`nn::Module` 新增了 `virtual void Train(bool mode = true)`、`void Eval()` 和 `bool is_training() const`（默认 `training_ = true`）。`Train(mode)` 会递归同步所有子模块；`parallel::function::Replicate` 在复制参数时同步传递 `is_training()`，保证多卡副本与主模型处于相同的训练或推理状态。

参数与缓冲严格分离：`Module` 新增 `Buffers()`、`NamedBuffers()`、`has_buffer()`、`buffer()` 和 `mutable_buffer()`。优化器只接收 `Parameters()` / `NamedParameters()`，因此 `BatchNorm2d` 的 `running_mean`、`running_var`、`num_batches_tracked` 不会进入 `Optimizer::Step()`。`Module::To(Device)` 同时迁移参数和缓冲，而 `Module::To(DataType)` 只转换浮点张量，保护 `kINT64` 类型的 `num_batches_tracked`。`StateDict()`、`BuildShardedStateDict()` 和 `LoadStateDict()` 同时包含参数和缓冲，使 Checkpoint 完整保存和恢复 BN 统计量。

连续性校验收敛到 `Tensor::EnsureContiguous()`（`infini_train/include/tensor.h`、`src/tensor.cc`），由上层视觉算子在入口统一调用；内核层默认输入内存连续。开发过程中同时修正了 `Tensor::Flatten` 的上界越界问题。

---

### 1.3 视觉算子前反向设计（CPU & CUDA）

#### (1) `Conv2d`

`Conv2d` 支持通用 `kernel_size`、`stride`、`padding`、任意空洞率 `dilation = (dH, dW)`（$d_H, d_W \ge 1$）、通用 `groups`（含常规分组以及任意通道倍增 $K = C_{\text{out}} / C_{\text{in}} \ge 1$ 的深度卷积）与可选 `bias`。CUDA 侧通过环境变量 `INFINITRAIN_CONV2D_ALGO=winograd|gemm|strided_gemm|naive|cudnn` 切换 5 级实现（默认 `auto` 走自研 `winograd` 路径）：

1. **分块双向 Winograd F(2×2, 3×3) 与大空间 1×1 零转置 GEMM（`winograd` / 默认 `auto`）**：
   针对计算占比最高的 `3x3, stride=1, padding=1, dilation=1, groups=1` 卷积，`auto` 模式在 $C_{\text{in}}, C_{\text{out}} \ge 16$ 的残差主干层自动启用 F(2×2, 3×3)。选 F(2×2, 3×3) 而非 F(4×4, 3×3) 是在频域变换开销、寄存器压力与 FP16/BF16 数值稳定性之间的折中；首层 `conv1`（$C_{\text{in}}=3$）仍走 `K=27` 的合并 CNHW 单次 GEMM，避免约 134 MB 的频域扩张读写流量。
   - `ChooseWinogradChunkN` 按 `kTargetTiles = 4096` 切片批维，限制频域工作空间显存峰值。
   - `WinogradFilterTransformKernel<T>` 和 `WinogradInputTransformKernel<T>` 在寄存器内以 FP32 计算 $G g G^T$ 与 $B^T d B$，再按目标精度 `T`（FP32/BF16/FP16）写出 $U \in \mathbb{R}^{16 \times C_{\text{dst}} \times C_{\text{src}}}$ 与 $V \in \mathbb{R}^{16 \times C_{\text{src}} \times P}$；反向 `dX` 通过权重空间 $180^\circ$ 翻转与输入/输出通道转置复用同一管线。
   - 反向 `dW` 通过 `WinogradGradOutputTransformKernel`、`WinogradWeightInverseTransformKernel` 和 `RunWinograd3x3S1P1WeightGrad` 在频域执行 $G^T [\sum_p (A \delta_p A^T) \odot (B^T d_p B)] G$，经单次 16-batch `cublasGemmStridedBatchedEx` 直接累加出 FP32 `grad_weight`，省去 `Im2ColCNHWKernel` 和独立大矩阵 `dW` GEMM。
   - 对大空间 1×1 逐点卷积（`out_HW >= 256, N > 1`），前向与 `dX` 直接走零转置 Strided Batched GEMM。FP16/BF16 卷积的 `dW`/`dBias` 直接以 FP32 累加写出，由 `autograd::Conv2d` 还原为 `orig_weight_dtype_`。FP16 Winograd 输入/梯度变换核引入精确 $2^{-2}=0.25$ 预缩放（由 `cuBLAS` `CUBLAS_COMPUTE_32F` 的 `alpha = 4.0 / 16.0` 无损补偿），避免高 `GradScaler` 缩放下的反向频域上溢。
   - 通用保护：所有视觉核补充 `DeviceGuard` 与 `CUDA_CHECK(cudaGetLastError())`，并在 CPU/CUDA 入口加入 `N == 0` / 零输出元素早退保护（反向时清零 `grad_weight`/`grad_bias`）。
2. **合并 CNHW 单次 GEMM（`gemm`）**：
   `TransposeNCHWToCNHW` 和 `TransposeCNHWToNCHWBias` 采用 32×33 共享内存 tile（减少 bank conflict）与 128-bit 向量化访存。`Im2ColCNHWKernel`（支持通用 `dilation`）将批维与空间维合并为 $M_{\text{sp}} = N \cdot H_{\text{out}} \cdot W_{\text{out}}$，使前向 `Y`、反向 `dW`（$dY_{\text{cnhw}} \cdot \text{Col}_{\text{cnhw}}^T$，无需额外归约缓冲）和反向 `dX` 各用一次 `batch_count = 1` 的大矩阵 GEMM 完成，并通过每设备 `thread_local` 的 `DeviceWorkspace` 复用工作区，避免步内重分配。
3. **Depthwise 专用核与确定性 Split-K**：
   当 `groups == C_in` 时调度循环展开的 `3x3` `DepthwiseConv2dForwardKernel`/`InputGradKernel`。反向权重梯度在 $N \cdot H_{\text{out}} \cdot W_{\text{out}} \ge 4096$ 时走两阶段确定性 Split-K（`dim3(C_out * kH * kW, splits)` 双精度分块加单 Warp `__shfl_down_sync` 汇总），将浅层（例如 C=32，288 blocks）的并行度放大最多 32×（9,216 blocks），且不使用原子加。
4. **基线与可选 `cuDNN` 参考层**：
   保留 `naive` 与 `strided_gemm` 用于逐级消融；`-DUSE_CUDNN=ON` 默认关闭，仅在显式指定 `INFINITRAIN_CONV2D_ALGO=cudnn` 时启用。在 RTX 5090 上，自研 FP32 Winograd 达到 cuDNN ResNet-18 吞吐的 92.9%（32×32 下对比见 3.3 节）。

`Autocast` 方面，`Conv2d` 与 `Linear` 标为 `CastPolicy::kLowerPrecision`（`kernels/cuda/linear.cu` 补齐 `DataType::kFLOAT16`，`cuda/elementwise.cu` 补齐 4 个 FP16 switch 分支）。`autograd::Conv2d`、`BatchNorm2d`、`MaxPool2d`、`AdaptiveAvgPool2d` 在上下文中显式保存 `orig_input_dtype_` / `orig_weight_dtype_`，退栈后将反向梯度写回原精度张量。

#### (2) 原生 AMP `BatchNorm2d`、融合 `BN + ReLU(6)`、Welford 数值稳定与异步预取

- **原生 16-bit AMP `BatchNorm2d`**：在 `autocast.h` 移除了 `BatchNorm2d` 的强制 FP32 回退约束。激活张量保持 BF16/FP16 I/O，统计量与 `running_mean`/`running_var` 仍以 FP32 维护（`EnsureFloat32Param` 防御校验）。与之前强制 FP32 BN 的 AMP 版本相比，训练峰值显存降低了 39.5%（ResNet-18：1,134 MB → 686 MB 稳态 / 693 MB 首轮）与 49.4%（MobileNetV2：1,784 MB → 903 MB）。
- **`BatchNorm2d + ReLU / ReLU6` 融合与量化门控**：`nn::BatchNorm2d` 与 `autograd::BatchNorm2d` 支持 `BnActivation::{kNone, kRelu, kRelu6}`、`affine` 与 `track_running_stats`，默认开启 `INFINITRAIN_FUSE_BN_ACT=1`。在 BF16/FP16 下，前向写出截断后的低精度值 `T`，反向使用量化后值门控 `static_cast<float>(static_cast<T>(y_raw))`，保持与未融合路径一致的门控行为。该融合消除了 MobileNetV2 50 步内全部 3,500 次 `ReLU6Forward`/`ReLU6Backward` 启动（在 RTX 5090 Phase 2 剖析中占未融合设备耗时 18.38%，即 260.0 ms / 1,414.3 ms，详见 3.4 节）。
- **Chan 并行 Welford、中心化仿射与 `Pack128<T>`**：在浅层通道（C = 16, 24, 32）使用 `dim3(C, splits)` 两阶段确定性 Split-K，并把向量化访存抽象为 `Pack128<T>`（单线程单指令处理 4 个 FP32 或 8 个 BF16/FP16），覆盖 `BatchNorm2d` 与 `ReLU(6)` 前反向全部 3 种精度。统计核改为 Chan 并行 Welford 算法：`Pack128` 微包内做 FP32 中心化累加，`cub::BlockReduce` 和 Split-K 跨块合并使用 `double`，并用 `m2 < 0.0 ? 0.0 : m2` 替代 `fmax` 以免吞掉 `NaN`。前向仿射与反向融合掩码改用中心化形式 `(x - mean) * scale + beta`，消除高均值低方差下的 FP32 尾数抵消。反向梯度按 PyTorch 等价公式计算：
  $$
  \frac{\partial \mathcal{L}}{\partial x_i} = \frac{\gamma \cdot \text{inv\_std}}{M} \left( M \cdot dy_i - \sum_j dy_j - \hat{x}_i \sum_j dy_j \hat{x}_j \right), \quad M = N \cdot H \cdot W
  $$
- **页锁定双缓冲预取与确定性 CPU 归约**：`DeviceGuardImpl` 新增 `MallocHost`/`FreeHost`，`AsyncBatchPrefetcher` 在后台线程用 OpenMP 组装批次并写入双缓冲 Pinned 内存（配合 `CIFAR10Dataset::ReadBatchInto` 减少拷贝），再经独立 `h2d_stream_` 与 `cudaEvent_t` 同 GPU 计算重叠。CPU 侧重构了 `cpu/conv2d.cc` 的 1×1（按 `oc` 分块）与 `Im2Col`（固定批次片区顺序累加 `dW`），去掉 `#pragma omp critical` 调度竞态，并补齐 `cpu/{accumulate_grad,elementwise,conv2d,batchnorm2d,pooling,relu}.cc` 的 BF16/FP16 分发。

#### (3) `ReLU`/`ReLU6` 输出复用及池化、展平、残差算子

- **`ReLU` / `ReLU6` 输出复用**：利用 $y = \max(0, x) > 0 \iff x > 0$ 与 $0 < \min(\max(0, x), 6) < 6 \iff 0 < x < 6$，在 `autograd/activations.cc` 的 `SetupContext` 改为保存前向输出 `output_tensors[0]` 而非输入 `input_tensors[0]`。由于紧随其后的 `Conv2d`/`BatchNorm2d` 也保存同一张量作为反向输入，二者共享底层存储，省去了独立激活缓存。实测 MobileNetV2（bs=128）峰值显存由 2,507 MB 降至 1,784 MB（省 723 MB / -28.8%，低于同配置 PyTorch `nn.ReLU6(inplace=False)` 的 2,386.5 MB 达 25.2%），ResNet-18（bs=128）由 1,355 MB 降至 1,098 MB（-19.0%）。前反向核同时按 PyTorch ATen 语义保留 `NaN` 传播。
- **`MaxPool2d`**：支持对称与非对称 `kernel_size`、`stride`（`-1` 时默认等于 `kernel_size`）与 `padding`；前向记录最大值索引 `indices`（相等时取最小线性下标，窗口内出现 `NaN` 时传播 `NaN` 并记录首个 `NaN` 下标），反向经 `atomicAdd`（CUDA）或串行索引累加（CPU）路由梯度。
- **`AdaptiveAvgPool2d`**：按 `start_index = floor(i * in_dim / out_dim)` 与 `end_index = ceil((i + 1) * in_dim / out_dim)` 划分自适应窗口，涵盖 `(1, 1)` 全局平均池化与任意目标分辨率；反向将 `grad_output / window_area` 均匀分摊回源窗口。
- **`Flatten` 与残差 `Add`**：`Flatten(start_dim, end_dim)` 复用带自动微分的 `View`；残差连接复用框架原生 `Add`（`elementwise`）。

---

### 1.4 优化器、调度器、Checkpoint、DDP 与单源配置

1. **动量 `SGD` 与 `CosineAnnealingLR`**：`optimizers::SGD` 按 PyTorch 语义实现 `weight_decay`（$g \leftarrow g + \lambda \theta$）、`momentum`（$b_t = \mu b_{t-1} + (1 - \tau) g$）和 `nesterov`（$g \leftarrow g + \mu b_t$），由 `SGDAccumulateGrad` 统一执行（索引已升级为 64-bit `size_t` 并加空张量保护）。仅当 `momentum != 0` 时写入 `sgd.buf.<name>` 与 `sgd.t` 到 `StateDict()`，兼容旧版无动量单测。调度器新增 `lr_schedulers::CosineAnnealingLR(optimizer, T_max, eta_min)` 并接入 `Checkpoint`。
2. **断点续训**：存档目录除模型权重、BN 缓冲、`sgd.buf.*`、`sgd.t` 与调度器状态外，另写 `cifar10_extra_state.txt` 记录 `epoch`、`global_step`、`order_` 排列、精确 `consumed_train_samples` 与 `std::mt19937` RNG 状态，保证恢复后的学习率、数据顺序和增广随机数与连续训练一致。
3. **双卡 NCCL DDP**：`example/cifar10/main.cc` 通过 `global::InitAllEnv(FLAGS_nthread_per_process, mp_cfg)` 启动多进程线程，训练使用 `DistributedDataLoader` 切分互不重叠分片；评估改用跨 Rank 交错全覆盖索引和 `GetBatch`，完整评估 10,000 / 10,000 个测试样本并由 FP64 `AllReduce` 汇总。训练步内通过设备端 `AccumulateGrad` 异步累加 epoch loss，仅在 `log_interval` 与 epoch 末尾同步，省去每步阻塞 D2H 与 4 字节 `AllReduce`。框架层 `DistributedDataParallel` 提供 `SyncBuffers`（同步浮点均值与 `int64` `num_batches_tracked`）以及默认关闭的 `broadcast_buffers` 选项；单卡主机可通过 `--verify_shards` 校验逻辑 2-shard 切分与梯度等价性。
4. **框架级 `GradScaler`**：默认 `init_scale = 65536`、`growth_interval = 2000`、`growth_factor = 2.0`。`Scale()` 在 FP16/BF16 标量 loss 上经 `GradScaleLossFunction` 先升精度至 FP32 再缩放，避免直接溢出。`Unscale()`/`Step()` 按 `grad.get()` 指针去重以保护共享参数梯度不被二次反缩放，复用缓存 `found_inf_flag_`，并在传入 `ProcessGroup *pg` 时执行 `AllReduce(kMax)` 跨卡同步 `found_inf`：任意一卡溢出时所有卡同步跳过更新并退避 `scale`。
5. **单源模型配置与三格式权重互导**：`example/cifar10/model_config.json` 同时驱动 C++ `models.cc` 与 Python `export_and_align.py`，支持无第三方依赖读写 HuggingFace `.safetensors`、InfiniTrain 原生 `.ckpt`（Magic `0x54504B43`）与轻量 `ITVT` `.bin`。

---

### 1.5 开发过程发现并修复的关键框架缺陷

1. **`Sequential::Forward` 原地篡改输入（`container.cc:23`）**：原实现 `const_cast` 就地覆盖 `input_tensors`，使 `MobileNetV2` 的 `InvertedResidual` 在执行 `input_tensors[0] + out[0]` 时错算成 `2 * out[0]`。改为局部变量副本 `auto x = input_tensors;` 后消除。
2. **`nn::init::Normal` 多线程数据竞争（`models.cc`）**：原实现在 `#pragma omp parallel` 循环内无锁修改外部 `std::mt19937`，且将栈局部 `vector` 交给异步 `MemcpyAsync`。视觉模型改用确定性串行填充函数 `FillNormalDeterministic`。
3. **`evaluate()` 缺失 `NoGradGuard`（`main.cc`）**：`Function::Apply` 开启梯度时会递增叶子参数 `grad_accumulator()` 的期望依赖计数。Epoch 1 评估漏加 `NoGradGuard` 使依赖计数多出约 79 次，导致 Epoch 2 起 `AccumulateGrad::Backward` 永不触发，准确率停滞在约 30%。补上 `autograd::NoGradGuard` 后恢复至 90% 以上。
4. **0-D 标量 `num_batches_tracked` 生命周期（`models.cc`）**：PyTorch 导出的 0-D 标量在 InfiniTrain 中按 `{1}` 存放，需先拷贝再 `.To(device)` 避免对栈对象调用 `.View()` 引发 `std::bad_weak_ptr`。同理，`Tensor::To(DataType)` 内部调用 `shared_from_this()`，已统一改为 `std::make_shared<Tensor>` 管理。
5. **低精度 AMP 分发、跨卡上下文与 `Module::To` 缺陷**：
   - `cuda/elementwise.cu`：补齐 4 个缺失的 FP16 分发分支，修复残差 `Add` 在原生 FP16 下崩溃的问题。
   - `cpu/accumulate_grad.cc`：重写为 `INFINI_ALL_FLOATING_TYPES` 模板累加，修复 BF16 残差多扇出越界写（`munmap_chunk`）。
   - `cpu/conv2d.cc`：消除 `#pragma omp critical` 调度竞态。
   - `GradScaler`、`accumulate_grad.cu` 与 `TrainWorker`：补充 `core::DeviceGuard` 与 `CUDA_CHECK(cudaGetLastError())`，防止多线程 DDP 下 Rank 1 残留默认 `cuda:0` 上下文。
   - `Module::To(Device)`：移除顶层 `device == device_` 过早短路，确保后挂载或跨设备的子模块始终递归迁移。

---

## 第二部分：对齐性与行为分析报告

### 2.1 对齐协议

- **精度与开关**：CPU 和 CUDA 均在严格 FP32 下运行；PyTorch 显式关闭 `torch.backends.cuda.matmul.allow_tf32` 与 `torch.backends.cudnn.allow_tf32`，消除 TF32 自动降精度带来的系统偏差。
- **单源一致与权重传输**：PyTorch 与 InfiniTrain 共享 `example/cifar10/model_config.json`，并通过 `.safetensors`、原生 `CKPT`（`0x54504B43`）与 `ITVT` 三种二进制格式传输同一份参数、BN 缓冲和输入数据。
- **覆盖范围**：运行 `example/cifar10/scripts/export_and_align.py --align --devices cuda cpu` 自动执行 177 项对齐用例（含 `Winograd 64->64` FP32 及多分块 `128×32×32` Winograd FP16/BF16 AMP `dX+dW`，具体误差见 2.2 与 2.3 节）。CPU 与 CUDA 全部 177 项断言通过。

---

### 2.2 算子级对齐实测矩阵（CPU & CUDA）

下表摘自 `scratch/alignment_results.json` 中的 `max_abs`、`mean_abs`、`p50`/`p95`/`p99` 分位数与相对 $L_2$ 误差（`rel_l2`）：

| 算子 / 用例 | 后端 | 张量 | `max_abs` | `mean_abs` | `p50` | `p95` | `p99` | `rel_l2` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Conv2d 3x3 s=1 p=1 (bs=1,32)` | CPU | `y` / `dx` / `dw` | 3.58e-7 / 4.77e-7 / 5.34e-5 | 4.39e-8 / 5.56e-8 / 8.61e-6 | 2.98e-8 / 5.22e-8 / 7.63e-6 | 1.19e-7 / 1.49e-7 / 2.29e-5 | 1.84e-7 / 2.38e-7 / 3.12e-5 | 1.15e-7 / 1.03e-7 / 3.46e-7 |
| `Conv2d 3x3 s=1 p=1 (bs=128,32)` | CPU | `y` / `dx` / `dw` | 1.43e-6 / 2.38e-6 / 4.97e-3 | 7.85e-8 / 1.30e-7 / 6.44e-4 | 5.96e-8 / 1.04e-7 / 5.49e-4 | 2.38e-7 / 3.58e-7 / 1.65e-3 | 3.58e-7 / 5.96e-7 / 2.27e-3 | 1.95e-7 / 2.31e-7 / 2.34e-6 |
| `Conv2d 3x3 s=1 p=1 (bs=128,64)` | CUDA | `y` / `dx` / `dw` | 1.11e-5 / 7.15e-7 / 2.56e-3 | 3.00e-7 / 3.78e-8 / 3.81e-4 | 1.79e-7 / 2.61e-8 / 3.05e-4 | 9.83e-7 / 1.19e-7 / 1.04e-3 | 1.92e-6 / 2.38e-7 / 1.56e-3 | 8.62e-7 / 7.69e-8 / 7.28e-7 |
| `Conv2d 1x1 pointwise (bs=128,64)` | CUDA | `y` / `dx` / `dw` | 0.00 / 0.00 / 3.72e-3 | 0.00 / 0.00 / 7.41e-4 | 0.00 / 0.00 / 6.10e-4 | 0.00 / 0.00 / 1.84e-3 | 0.00 / 0.00 / 2.63e-3 | 0.00 / 0.00 / 1.26e-6 |
| `Conv2d groups=2 (bs=128,64)` | CUDA | `y` / `dx` / `dw` | 1.53e-5 / 1.67e-6 / 2.32e-3 | 2.73e-7 / 9.59e-8 / 4.05e-4 | 1.79e-7 / 5.96e-8 / 3.26e-4 | 8.94e-7 / 2.38e-7 / 1.10e-3 | 1.79e-6 / 4.77e-7 / 1.53e-3 | 7.89e-7 / 1.68e-7 / 7.42e-7 |
| `Conv2d 3x3 Winograd (16->32, bs=128,64)` | CUDA | `y` / `dx` / `dw` | 1.91e-6 / 1.67e-6 / 1.07e-2 | 1.14e-7 / 1.25e-7 / 1.54e-3 | 8.94e-8 / 8.94e-8 / 1.28e-3 | 3.58e-7 / 3.58e-7 / 3.81e-3 | 5.96e-7 / 5.96e-7 / 5.36e-3 | 2.65e-7 / 2.82e-7 / 3.65e-6 |
| `Conv2d depthwise (bs=128,64)` | CUDA | `y` / `dx` / `dw` | 0.00 / 0.00 / 1.95e-3 | 0.00 / 0.00 / 5.08e-4 | 0.00 / 0.00 / 4.58e-4 | 0.00 / 0.00 / 1.21e-3 | 0.00 / 0.00 / 1.71e-3 | 0.00 / 0.00 / 8.53e-7 |
| `Conv2d depthwise mult=2 (8->16, bs=128,64)` | CUDA | `y` / `dx` / `dw` | 0.00 / 0.00 / 1.95e-3 | 0.00 / 0.00 / 4.66e-4 | 0.00 / 0.00 / 3.97e-4 | 0.00 / 0.00 / 1.16e-3 | 0.00 / 0.00 / 1.59e-3 | 0.00 / 0.00 / 8.45e-7 |
| `Conv2d dilated d=2 (8->16, bs=128,64)` | CUDA | `y` / `dx` / `dw` | 0.00 / 4.77e-7 / 2.93e-3 | 0.00 / 3.86e-8 / 4.52e-4 | 0.00 / 2.98e-8 / 3.66e-4 | 0.00 / 1.19e-7 / 1.22e-3 | 0.00 / 2.38e-7 / 1.77e-3 | 0.00 / 7.74e-8 / 1.09e-6 |
| `BatchNorm2d train (bs=128,32)` | CPU | `y` / `dx` / `mean` / `var` | 9.54e-7 / 1.43e-6 / 1.49e-8 / 1.19e-7 | 4.34e-8 / 3.67e-8 / 4.66e-9 / 4.10e-8 | 7.45e-9 / 0.00 / 0.00 / 0.00 | 2.38e-7 / 1.19e-7 / 1.49e-8 / 1.19e-7 | 2.38e-7 / 2.38e-7 / 1.49e-8 / 1.19e-7 | 7.35e-8 / 6.66e-8 / 4.52e-8 / 5.14e-8 |
| `BatchNorm2d train (bs=128,32)` | CUDA | `y` / `dx` / `mean` / `var` | 9.54e-7 / 9.54e-7 / 1.49e-8 / 1.19e-7 | 3.98e-8 / 4.36e-8 / 2.56e-9 / 4.84e-8 | 0.00 / 3.73e-9 / 0.00 / 2.98e-8 | 1.79e-7 / 2.38e-7 / 1.49e-8 / 1.19e-7 | 2.38e-7 / 2.38e-7 / 1.49e-8 / 1.19e-7 | 6.65e-8 / 7.26e-8 / 3.94e-8 / 5.71e-8 |
| `BatchNorm2d eval (bs=128,32)` | CUDA | `y` / `dx` / `buf` | 9.54e-7 / 4.77e-7 / 0.00 | 2.25e-8 / 2.40e-8 / 0.00 | 0.00 / 0.00 / 0.00 | 1.19e-7 / 1.19e-7 / 0.00 | 2.38e-7 / 2.38e-7 / 0.00 | 4.86e-8 / 5.10e-8 / 0.00 |
| `ReLU` / `ReLU6` | CPU & CUDA | `y` / `dx` | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| `MaxPool2d` | CUDA | `y` / `dx` | 0.00 / 4.77e-7 | 0.00 / 1.73e-10 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 1.19e-8 |
| `AdaptiveAvgPool2d (1x1 / 2x2)` | CUDA | `y` / `dx` | 2.98e-8 (1.19e-7) / 0.00 | 6.68e-9 (1.23e-8) / 0.00 | 6.05e-9 (7.45e-9) / 0.00 | 1.58e-8 (2.98e-8) / 0.00 | 2.98e-8 (5.96e-8) / 0.00 | 8.15e-8 (8.04e-8) / 0.00 |
| `Flatten` / `Add` | CPU & CUDA | `y` / `dx` | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| `Fused BN + ReLU (train, FP32)` | CPU / CUDA | `y` / `dx` | 2.38e-7 / 1.19e-7 | 7.09e-9 (3.05e-9) / 6.31e-9 (6.57e-9) | 0.00 / 0.00 | 1.19e-7 (0.00) / 2.98e-8 | 1.19e-7 / 2.98e-8 (5.96e-8) | 1.95e-8 (1.27e-8) / 6.15e-8 (6.79e-8) |
| `Fused BN + ReLU6 (train, FP32)` | CPU / CUDA | `y` / `dx` | 2.38e-7 / 1.19e-7 | 7.45e-9 (5.17e-9) / 6.65e-9 (8.01e-9) | 0.00 / 0.00 (9.31e-10) | 1.19e-7 (0.00) / 2.98e-8 | 1.19e-7 / 5.96e-8 | 1.99e-8 (1.65e-8) / 6.38e-8 (7.22e-8) |
| `Fused BN + ReLU/6 (FP16 AMP)` | CUDA | `y` / `dx` | 0.00 / 2.44e-4 | 0.00 / 1.13e-8 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 7.55e-6 |
| `Fused BN + ReLU/6 (BF16 AMP)` | CUDA | `y` / `dx` | 0.00 / 3.91e-3 | 0.00 / 1.23e-5 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 4.88e-4 | 0.00 / 4.98e-4 |

所有基础及融合算子（含 `affine=false` 与 `eval` 模式）在 CPU、CUDA 上的 FP32 相对 $L_2$ 误差均处于 $0 \sim 3.65 \times 10^{-6}$；在已测用例中，BF16/FP16 融合 `BN + ReLU(6)` 前向与 PyTorch 逐位一致（`max_abs = 0.0`）。

---

### 2.3 整网模型与训练状态对齐（ResNet-18 & MobileNetV2）

| 模型与配置 | 后端 | Logits `max_abs` / `rel_l2` | Loss `abs_diff` | BN Buffer `max_abs` | Global Grad `rel_l2` / `max_grad_rel` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ResNet-18 train bs=1 r=32` | CPU | 1.01e-6 / 9.71e-7 | 4.77e-7 | 2.98e-7 | 4.74e-3 / 1.28e-2 |
| `ResNet-18 train bs=8 r=32` | CPU | 1.79e-6 / 1.44e-6 | 0.00 | 1.19e-7 | 4.71e-3 / 1.27e-2 |
| `ResNet-18 train bs=128 r=32` | CPU | 2.26e-6 / 1.46e-6 | 1.19e-6 | 5.96e-8 | 2.15e-3 / 3.15e-3 |
| `ResNet-18 train bs=8 r=64` | CPU | 1.25e-6 / 9.09e-7 | 0.00 | 5.96e-8 | 3.48e-3 / 5.16e-3 |
| `ResNet-18 eval bs=8 r=32` (无零点跨越) | CPU | 4.77e-6 / 4.05e-7 | 9.54e-7 | 0.00 | 3.55e-7 / 8.23e-7 |
| `ResNet-18 train bs=1 r=32` | CUDA | 2.67e-6 / 3.21e-6 | 7.15e-7 | 8.94e-7 | 2.22e-5 / 3.49e-5 |
| `ResNet-18 train bs=8 r=32` | CUDA | 7.90e-6 / 5.93e-6 | 7.15e-7 | 2.98e-7 | 2.50e-3 / 4.74e-3 |
| `ResNet-18 train bs=128 r=32` | CUDA | 8.52e-6 / 4.97e-6 | 0.00 | 1.19e-7 | 3.29e-3 / 5.04e-3 |
| `ResNet-18 train bs=128 r=64` | CUDA | 3.38e-6 / 2.21e-6 | 0.00 | 5.96e-8 | 3.52e-3 / 8.20e-3 |
| `ResNet-18 eval bs=8 r=32` (无零点跨越) | CUDA | 9.54e-7 / 1.26e-7 | 4.77e-7 | 0.00 | 1.31e-7 / 7.96e-7 |
| `MobileNetV2 train bs=1 r=32` | CUDA | 4.29e-6 / 1.45e-5 | 1.43e-6 | 5.60e-6 | 2.00e-2 / 1.33e+0 (`bn.bias`) |
| `MobileNetV2 train bs=128 r=32` | CUDA | 5.87e-6 / 1.01e-5 | 2.38e-7 | 2.38e-7 | 9.23e-3 / 1.63e+0 (`bn.bias`) |
| `MobileNetV2 train bs=128 r=64` | CUDA | 3.55e-6 / 6.31e-6 | 2.38e-7 | 2.38e-7 | 8.07e-3 / 1.56e+0 (`bn.bias`) |
| `MobileNetV2 eval bs=8 r=32` (无零点跨越) | CPU | 9.54e-7 / 6.50e-7 | 4.77e-7 | 0.00 | 4.16e-7 / 1.63e-6 |
| `MobileNetV2 eval bs=8 r=32` (无零点跨越) | CUDA | 1.19e-7 / 1.28e-7 | 0.00 | 0.00 | 2.62e-7 / 8.62e-7 |
| `ResNet-18 train_ckpt_step` (`train=True` + `.ckpt`) | CPU / CUDA | 6.20e-6 / 1.87e-7 | 0.00 / 4.77e-7 | 2.38e-7 / 8.34e-7 | Global 1.45e-7 (CPU) / 1.47e-7 (CUDA) |
| `MobileNetV2 train_ckpt_step` (`train=True` + `.ckpt`) | CPU / CUDA | 1.67e-6 / 2.80e-7 | 4.77e-7 / 2.38e-7 | 1.19e-7 / 1.19e-7 | Global 2.24e-7 (CPU) / 3.74e-7 (CUDA) |
| `ResNet-18 safetensors FP32` (`train=True` + `.safetensors`) | CPU / CUDA | 2.38e-6 / 1.66e-7 | 4.77e-7 / 4.77e-7 | < 1e-6 | Global 1.51e-7 (CPU) / 1.78e-7 (CUDA) |
| `MobileNetV2 safetensors FP32` (`train=True` + `.safetensors`) | CPU / CUDA | 7.15e-7 / 3.28e-7 | 0.00 / 0.00 | < 1e-6 | Global 2.87e-7 (CPU) / 4.77e-7 (CUDA) |
| `ResNet-18 safetensors FP16 + GradScaler(1024)` | CUDA (Winograd + AMP BN) | 3.91e-3 / 2.93e-4 | 3.97e-4 | < 1e-5 | Global 1.82e-4 (SGD 更新 `max_abs = 1.63e-4`) |
| `MobileNetV2 safetensors FP16 + GradScaler(1024)` | CUDA (Split-K + AMP 融合 BN) | 9.77e-4 / 6.49e-4 | 1.43e-5 | < 1e-5 | Global 7.01e-4 (SGD 更新 `max_abs = 3.97e-5`) |
| `ResNet-18 / MobileNetV2 ImageNet Stem (64x64)` | CPU / CUDA | 2.62e-6 / 3.20e-7 (CUDA) | < 1e-6 | < 1e-6 | Global 4.33e-7~1.01e-6 (更新 `max_abs <= 6.63e-7`) |
| `ResNet-18 / MobileNetV2 safetensors BF16` | CUDA (Winograd + AMP 融合 BN) | rel 1.82e-3 / 2.70e-3 | 6.06e-3 / ~3e-3 | < 1e-4 | Global 1.91e-3 (更新 `max_abs = 1.50e-3`) |

单步 SGD 参数更新对齐（`lr=0.1, momentum=0.9, wd=5e-4`）：
- `train_ckpt_sgd_step`（`train=True` 实时批统计量 + EMA + 原生 `.ckpt` 权重）：ResNet-18 更新后全网参数 `max_abs` 为 2.38e-7（CPU）/ 1.79e-7（CUDA Winograd）；MobileNetV2 为 1.19e-7（CPU）/ 1.19e-7（CUDA），均低于 1e-5 阈值。
- `eval_sgd_step`（`eval` 模式）：ResNet-18 CPU `max_abs = 1.49e-7`、CUDA `1.19e-7`；MobileNetV2 CPU `1.19e-7`、CUDA `1.19e-7`。

---

### 2.4 误差分析：ReLU/ReLU6 零点次梯度跳变

上表中前向 logits 与 loss 误差落在 $10^{-7}\sim 10^{-5}$，但 `train` 模式下浅层 `bn.bias` 的相对梯度偶有达到 $3 \times 10^{-3} \sim 1.6 \times 10^{-2}$（MobileNetV2 深层个别近零 `bn.bias` 张量局部 `rel_l2` 可达 1~3）。这来自激活函数在 0 点的次梯度不连续：

默认初始化（`bn.bias = 0`）下 `BatchNorm2d` 输出呈零均值分布，全网约 150 万个 ReLU/ReLU6 前激活值落在 0 附近。不同后端（Eigen、cuBLAS、cuDNN）的累加顺序差异会带来约 $10^{-6}$ 的 FP32 舍入差；只要有 1~2 个像素符号从 $+10^{-7}$ 反转为 $-10^{-7}$，局部导数就在 0 和 1 之间跳变，对梯度范数本身只有 $10^{-4}\sim 10^{-3}$ 的小参数张量来说相对误差会被放大。

我们用同一组权重和输入测了 PyTorch 自身跨后端的梯度差异作为参照：PyTorch CPU vs CUDA 的全局梯度 `rel_l2` 在 ResNet-18 上是 2.27e-3，在 MobileNetV2 上是 1.09e-2 ~ 1.35e-2；PyTorch CPU 开启/关闭 `MKLDNN` 也有 1.92e-3。InfiniTrain 的差异与 PyTorch 自身处在同一量级。

在避开零点跨界的 `train_ckpt_sgd_step`（完整 `train=True`）和 `eval` 用例中，全局梯度 `rel_l2` 回落至 1.45e-7 ~ 3.74e-7。其中紧接无 padding `1x1 Conv + BatchNorm2d(train=True)` 之前的 `bn.bias`，由于下一层 BN 减批均值对通道常数偏置具有平移不变性，解析梯度为 0；PyTorch 和 InfiniTrain 实测梯度范数都是约 $10^{-10}$ 的舍入噪声（`max_abs = 1.23e-10`）。

---

### 2.5 多步轨迹稳定性、续训等价性与 DDP 分片校验

在随机初始化权重上以 `lr=0.1` 训练 10 步时，微小门控翻转会经 CrossEntropy 放大——PyTorch 自身 CPU vs CUDA 在 10 步后 Loss 差异也达到 26.7%（ResNet-18）和 10.7%（MobileNetV2）。改用稳定步长 `lr=0.0005`（bs=128，真实 CIFAR-10 数据）执行 10 步验证：
- ResNet-18 最大 Loss 相对偏差：CPU 4.77e-5（末步 2.301625 vs 2.301518）、CUDA 2.75e-4（末步 2.302157 vs 2.302150）。
- MobileNetV2 最大 Loss 相对偏差：CPU 5.39e-3（末步 2.302370 vs 2.313991）、CUDA 5.02e-3（末步 2.318541 vs 2.317299）。

Checkpoint 续训校验分为两层：短程 2 步无中断 vs 第 1 步存盘续训第 2 步，CPU/CUDA 下 `step2_loss_diff = 0.0`、`max_state_diff = 0.0`。长程 20-Epoch（RTX 5060 Phase 1，FP32）中从 ResNet-18 CUDA Epoch 10（`global_step=3900`, `lr=0.05`）恢复训练 Epoch 11–12：首步 `step 3901` train_loss 为 0.3716，Epoch 11（`train_loss=0.5048, test_loss=0.6242, test_acc=78.28%, lr=0.04218`）与 Epoch 12（`train_loss=0.4514, test_loss=0.5220, test_acc=81.88%, lr=0.03455`）与连续训练在 4 位小数内一致。

`--verify_shards` 双分片校验：ResNet-18 与 MobileNetV2 均满足 `Overlap = 0, Union = 50000, DatasetSize = 50000`，双分片平均梯度与合并单批梯度的 `max_abs_diff` 分别为 `9.536743e-07`（ResNet-18）和 `8.940697e-08`（MobileNetV2，`classifier.weight`），均低于 `1e-5` 阈值。

---

### 2.6 与 PyTorch 接口语义对照表

| 模块 / 算子 | 已对齐语义 | 范围约束 / 实现差异 |
| :--- | :--- | :--- |
| `nn::Conv2d` | `in_channels`、`out_channels`、`kernel_size`、`stride`、`padding`、通用 `dilation`、通用 `groups`（含倍增 depthwise）、`bias` 前反向一致 | 入口经 `EnsureContiguous()` 转为连续 NCHW |
| `nn::BatchNorm2d` | `Train(true)` 使用批均值/方差并以无偏方差 $m/(m-1)$ 更新 EMA 与 `num_batches_tracked`；`Eval()` 使用 running stats 并允许求导；支持 `affine`、`track_running_stats` 与融合 `ReLU`/`ReLU6` | 0-D 标量 `num_batches_tracked` 内部按 `{1}`（`kINT64`）存放，导出/导入三格式时自动兼容 |
| `nn::ReLU` / `ReLU6` | 前向截断、反向掩码与 `NaN` 传播同 PyTorch；独立调用反向复用输出 `y`，紧邻 BN 时融合 | `train` 模式近零区域的 FP32 舍入差可能跨越 0 阈值，属次梯度不连续特性（见 2.4 节） |
| `nn::MaxPool2d` | 窗口最大值及索引，相等取最小下标，`stride == -1` 默认取 `kernel_size`，传播 `NaN` | 前向不向调用方返回 `indices`，仅在 Autograd context 内部缓存 |
| `nn::AdaptiveAvgPool2d` | `floor(i * in / out)` 与 `ceil((i+1) * in / out)` 窗口边界，支持 `(1, 1)` 及通用尺寸 | 当前主要对齐至 1×1 与 2×2（CPU/CUDA） |
| `nn::Flatten` | 默认 `start_dim = 1, end_dim = -1`，复用自动微分 `View` | 由前序算子或 `EnsureContiguous()` 保证连续 |
| `nn::Module` 与连续性 | 递归 `Train(bool)`/`Eval()`；`Parameters()` 与 `Buffers()` 分离；`StateDict`/`LoadStateDict` 包含缓冲 | `Module::To(DataType)` 仅转换浮点张量；`Replicate` 同步 `is_training()` |
| `optimizers::SGD` | 对齐 `weight_decay`（$g \leftarrow g + \lambda \theta$）、`momentum`、`dampening`、`nesterov` | 仅在 `momentum != 0` 时写入 `sgd.buf.<name>` 与 `sgd.t`，兼容旧版无动量单测 |
| `lr_schedulers::CosineAnnealingLR` | $\eta_{\min} + \frac{1}{2}(\eta_0 - \eta_{\min})(1 + \cos(\pi \cdot t / T_{\max}))$ 闭合退火，接入 `StateDict()` | 复用基类 `last_step` / `recover_lr` / `base_lr` 字段 |
| `Autocast` + `GradScaler` | `Conv2d`/`Linear` 为 `kLowerPrecision`，`BatchNorm2d` 原生支持 BF16/FP16 I/O + FP32 统计量，`CrossEntropy` 为 `kFP32`；`GradScaler` 含梯度去重、FP32 loss 升精度与 `AllReduce(kMax)` | 具体收敛与显存对比见 3.2 节 |

---

## 第三部分：测试与性能报告

### 3.1 单元测试、基线回归与静态检查

在完成最终代码格式化后，全仓目标（`gpt2`、`llama3`、`mixtral`、`qwen3`、`mnist`、`cifar10`）均构建通过，回归和 CI 门禁结果如下：

| 构建模式 / CI 检查项 | 运行结果 | 说明 |
| :--- | :--- | :--- |
| `build/cpu` 全量 CTest（`-j 8`） | 330 / 330 通过（实跑 310 通过，20 个 CUDA 专用测试自动跳过，0 失败） | 包含 `CPU/VisionOpsTest.*` 18 / 18 实跑通过（2 个 CUDA 专用测试跳过） |
| `build/cuda` 视觉、Checkpoint 与全量 CTest | CUDA CTest 356 / 356 通过；`test_vision_cuda` 20 / 20、`test_checkpoint_cuda` 36 / 36 通过（`RC = 0`） | 含 19 项 CPU-only 占位跳过；`test_vision_cuda` 覆盖函数式 API、低精度 SGD、多块 Winograd 及 Welford/`NaN`/FP16 Winograd/`GradScaler`/`Module::To`/空批次回归；`test_checkpoint_cuda` 耗时 0.71 s |
| GitHub Actions `Format Check` | 0 错误通过（`RC = 0`） | `clang_format_diff.py --all --check`（`clang-format-16`）与 `black --check scripts infini_train example` |
| GitHub Actions `clang-tidy` | 0 诊断通过（`RC = 0`） | `clang-tidy-18` 加载 `InfiniTrainTidy.so`，全仓 216 个编译单元 |
| GitHub Actions `IWYU` | 0 违规通过（`RC = 0`） | `clang-17` + `include-what-you-use 0.21`，全仓 192 个编译单元 |

---

### 3.2 CIFAR-10 端到端训练与同机 PyTorch 对照

统一配置：全局有效 `batch_size=128`（单卡 `bs=128`；双卡 DDP 每卡 `bs=64, dp=2`）、`epochs=20`、`SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)`、`CosineAnnealingLR(T_max=20)`、基线增广（`RandomCrop(32, pad=4)` + `RandomHorizontalFlip(0.5)` + `Normalize`）。下表汇总 Phase 2 2 × RTX 5090 与 Phase 1 1 × RTX 5060 的收敛结果及同机 PyTorch 基线：

| 框架与硬件平台 | 模型 | 精度模式 | 最终 Train Loss | 最终 Test Loss | 最终 Test Acc | 验收门槛 / 相对 PyTorch 差值 | 均值吞吐 / 总耗时 | 每卡峰值显存（`used` / `reserved`） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| InfiniTrain 2 × RTX 5090 (Phase 2 DDP) | ResNet-18 | FP32 | 0.1421 | 0.2878 | 90.68% | >= 80% (+10.68%) | 9,647.8 imgs/s (106.62 s) | 522 MB / 576 MB |
| InfiniTrain 2 × RTX 5090 (Phase 2 DDP) | ResNet-18 | FP16 + GradScaler | 0.1175 | 0.2732 | 90.97% | >= 80%（耗时为 PT FP16 的 57.7%） | 18,838.8 imgs/s (55.05 s) | 368 MB / 416 MB |
| InfiniTrain 2 × RTX 5090 (Phase 2 DDP) | MobileNetV2 | FP32 | 0.1519 | 0.2464 | 91.96% | >= 70%（高于同机 PT FP32 +0.81%） | 6,103.9 imgs/s (166.51 s) | 905 MB / 928 MB |
| InfiniTrain 2 × RTX 5090 (Phase 2 DDP) | MobileNetV2 | FP16 + GradScaler | 0.1530 | 0.2578 | 91.36% | >= 70%（高于同机 PT FP16 +1.42%） | 10,988.1 imgs/s (94.55 s) | 470 MB / 480 MB |
| InfiniTrain 1 × RTX 5090 (Phase 2) | ResNet-18 | FP32 | 0.1340 | 0.2916 | 90.51% | >= 80% (+10.51%) | 6,317.4 imgs/s (163.84 s) | 788 MB / 960 MB |
| InfiniTrain 1 × RTX 5090 (Phase 2) | ResNet-18 | BF16 | 0.1055 | 0.2718 | 91.48% | >= 80%（耗时较 PT FP16 少 30%） | 15,731.0 imgs/s (66.83 s) | 478 MB / 576 MB |
| InfiniTrain 1 × RTX 5090 (Phase 2) | ResNet-18 | FP16 + GradScaler | 0.1135 | 0.2836 | 91.05% | >= 80%（比 PT FP16 快 1.56×） | 17,205.5 imgs/s (61.27 s) | 478 MB / 576 MB |
| InfiniTrain 1 × RTX 5090 (Phase 2) | MobileNetV2 | FP32 | 0.1404 | 0.2510 | 91.70% | >= 70%（高于同机 PT FP32 +0.55%） | 4,615.5 imgs/s (221.64 s) | 1,775 MB / 1,824 MB |
| InfiniTrain 1 × RTX 5090 (Phase 2) | MobileNetV2 | BF16 | 0.1372 | 0.2616 | 91.25% | >= 70%（+1.31% vs PT FP16，耗时 -28%） | 9,723.6 imgs/s (106.29 s) | 903 MB / 928 MB (-27.5%) |
| InfiniTrain 1 × RTX 5090 (Phase 2) | MobileNetV2 | FP16 + GradScaler | 0.1441 | 0.2616 | 91.03% | >= 70%（+1.09% vs PT FP16，耗时 -25%） | 9,292.2 imgs/s (111.06 s) | 903 MB / 928 MB (-27.5%) |
| PyTorch 1 × RTX 5090 (nv25.01) | ResNet-18 | FP32 / FP16 | 0.0901 / 0.0952 | 0.2498 / 0.2581 | 91.91% / 91.55% | — | 8,841.0 / 10,843.1 imgs/s (120.26 / 95.45 s) | 932.1 / 450.1 MB |
| PyTorch 1 × RTX 5090 (nv25.01) | MobileNetV2 | FP32 / FP16 | 0.1551 / 0.2120 | 0.2685 / 0.3007 | 91.15% / 89.94% | — | 8,183.3 / 7,038.9 imgs/s (128.74 / 147.93 s) | 2,397.9 / 1,245.1 MB |
| InfiniTrain 1 × RTX 5060 (Phase 1) | ResNet-18 | FP16 + GradScaler | 0.1217 | 0.2895 | 90.79% | >= 80% (+10.79%) | 1,686.2 imgs/s (617.05 s) | 686 MB 稳态 / 693 MB |
| InfiniTrain 1 × RTX 5060 (Phase 1) | MobileNetV2 | BF16 / FP16 | 0.1337 / 0.1391 | 0.2535 / 0.2651 | 91.77% / 91.30% | 高于 PT 5060 FP16 (91.10%) | 1,051.8 / 1,009.4 imgs/s | 903 MB / 928 MB (-35.9%) |
| PyTorch 1 × RTX 5060 (2.11+cu128) | ResNet-18 | FP32 / FP16 | 0.0920 / 0.0821 | 0.2542 / 0.2472 | 91.82% / 92.04% | — | 1,507.6 / 3,471.0 imgs/s | 748.6 / 440.2 MB |
| PyTorch 1 × RTX 5060 (2.11+cu128) | MobileNetV2 | FP32 / FP16 | 0.1692 / 0.1625 | 0.2741 / 0.2695 | 90.87% / 91.10% | — | 1,710.5 / 3,400.5 imgs/s | 2,387.0 / 1,408.9 MB |

在 RTX 5090（Phase 2）上，4 组单卡混合精度 20-Epoch 总耗时都短于同机 PyTorch FP16：ResNet-18 FP16 为 61.27 s、BF16 为 66.83 s（PyTorch FP16 为 95.45 s）；MobileNetV2 BF16 为 106.29 s、FP16 为 111.06 s（PyTorch FP16 为 147.93 s），且 MobileNetV2 三种精度（91.70%、91.25%、91.03%）均高于同机 PyTorch FP16（89.94%）；其中 BF16/FP16 显存较 PyTorch FP16 少 27.5%（903 MB vs 1,245.1 MB）。

断点续训与关键节点：
- RTX 5090 单卡 `MobileNetV2 FP16 + GradScaler` Epoch 10 → 12 续训（473 tensor shards + `grad_scaler.ckpt`）：Epoch 11（`train_loss=0.4726, test_loss=0.5538, test_acc=81.37%, lr=0.04218`）与 Epoch 12（`train_loss=0.4334, test_loss=0.4480, test_acc=84.70%, lr=0.03455`）与连续训练在 4 位小数内一致。
- RTX 5090 双卡 DDP `ResNet-18 FP16 + GradScaler` Epoch 10 → 12 续训：Epoch 11（`train_loss=0.4723, test_loss=0.5842, test_acc=80.13%, lr=0.04218`）与 Epoch 12（`train_loss=0.4179, test_loss=0.4540, test_acc=84.34%, lr=0.03455`）与连续训练一致。
- RTX 5060 Phase 1 关键节点：ResNet-18 FP16（Ep1 38.57% → Ep5 62.12% → Ep10 79.42% → Ep15 86.61% → Ep20 90.79%）；MobileNetV2 BF16（Ep1 49.08% → Ep10 80.09% → Ep15 87.64% → Ep20 91.77%）；MobileNetV2 FP16（Ep10 80.82% → 续训 Ep11 83.71%，`0.4610/0.4644` → Ep20 91.30%）。

CPU 基准（OpenMP）：在 5090 宿主机（384 逻辑核 / cgroup 50 核配额容器）上限制 `OMP_NUM_THREADS=16` 以减少屏障竞争后，ResNet-18（FP32，bs=32）纯计算步耗时从无限制的 11,717.740 ms 降至 844.117 ms/step（37.9 imgs/s，快 13.9×）。本地开发机上为 1,214.003 ms/step（26.4 imgs/s），10-step 对齐最大相对误差 1.09e-4；MobileNetV2（FP32，bs=16，5 步）为 `test_loss=2.3069`、18.8 imgs/s、最大相对误差 3.08e-3。

---

### 3.3 同配置 PyTorch 单卡吞吐与显存峰值对比（`allow_tf32=False`）

#### (A) 赛题目标平台：NVIDIA GeForce RTX 5090（32 GB，Phase 2 实测）

##### (A-1) CIFAR-10（32×32）单卡全精度 × 全 Batch Size 对比（30 步计时，`--prefetch=true`）

| 模型与精度 | BS | InfiniTrain `compute` / `e2e`（imgs/s） | PyTorch（imgs/s） | 吞吐比（IT/PT） | InfiniTrain `used`（`compute`/`e2e`） | PyTorch `max_allocated` | 显存比（IT/PT） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 (FP32) | 32 | 6,242.8 / 6,294.3 | 5,980.8 | 1.05× | 306 / 307 MB | 313.1 MB | 0.98× (-2%) |
| ResNet-18 (FP32) | 64 | 6,797.6 / 6,814.0 | 10,484.0 | 65.0% | 496 / 496 MB | 591.7 MB | 0.84× (-16%) |
| ResNet-18 (FP32) | 128 | 7,323.3 / 7,420.0（较 Ph1 +14.6%） | 10,065.4 | 73.7% | 786 / 788 MB | 934.7 MB | 0.84× (-16%) |
| ResNet-18 (FP32) | 256 | 7,253.0 / 7,178.4 | 9,898.2 | 73.3% | 1,457 / 1,460 MB | 1,338.7 MB | 1.09× |
| ResNet-18 (BF16) | 32 / 64 | 12,801.2 / 15,760.4 | 5,007.7 / 6,246.7 | 2.56× / 2.52× | 227 / 330 MB | 236.7 / 304.0 MB | 0.96× / 1.09× |
| ResNet-18 (BF16) | 128 / 256 | 18,170.8（较 Ph1 +73.1%）/ 18,883.8 | 16,639.3 / 21,409.6 | 1.09× / 88.2% | 476 / 832 MB | 453.6 / 737.8 MB | 1.05× / 1.13× |
| ResNet-18 (FP16) | 32 / 64 | 12,449.8 / 16,674.1 | 5,976.7 / 7,679.2 | 2.08× / 2.17× | 227 / 330 MB | 234.9 / 306.7 MB | 0.97× / 1.08× |
| ResNet-18 (FP16) | 128 / 256 | 20,106.1（`e2e` 19,443.6）/ 21,730.3 | 12,088.8 / 15,799.2 | 1.66× / 1.38× | 476 / 832 MB | 449.9 / 743.0 MB | 1.06× / 1.12× |
| MobileNetV2 (FP32) | 32 / 64 | 5,821.3 / 6,726.2 | 3,004.5 / 5,811.2 | 1.94× / 1.16× | 456 / 895 MB | 658.1 / 1,239.6 MB | 0.69× / 0.72× (-31%~-28%) |
| MobileNetV2 (FP32) | 128 / 256 | 7,898.2（较 Ph1 +55.8%）/ 8,361.6 | 9,240.2 / 9,534.9 | 85.5% / 87.7% | 1,774 / 3,531 MB | 2,397.7 / 4,735.6 MB | 0.74× / 0.75× (-26%~-25%) |
| MobileNetV2 (BF16) | 32 / 64 | 8,063.1 / 12,291.2 | 3,357.4 / 6,670.4 | 2.40× / 1.84× | 241 / 461 MB | 365.8 / 659.6 MB | 0.66× / 0.70× (-34%~-30%) |
| MobileNetV2 (BF16) | 128 / 256 | 14,785.6（较 Ph1 +112.2%）/ 15,860.5 | 12,772.6 / 13,152.0 | 1.16× / 1.21× | 901 / 1,781 MB | 1,241.6 / 2,406.0 MB | 0.73× / 0.74× (-27%~-26%) |
| MobileNetV2 (FP16) | 32 / 64 | 6,916.1 / 11,262.1 | 3,123.2 / 6,178.0 | 2.21× / 1.82× | 241 / 461 MB | 366.8 / 659.6 MB | 0.66× / 0.70× (-34%~-30%) |
| MobileNetV2 (FP16) | 128 / 256 | 14,121.7（较 Ph1 +106.7%）/ 15,461.4 | 11,075.6 / 16,044.6 | 1.28× / 96.4% | 901 / 1,781 MB | 1,241.6 / 2,406.5 MB | 0.73× / 0.74× (-27%~-26%) |

##### (A-2) RTX 5090 ImageNet Standard Stem（224×224，`--image_size=224 --cifar_stem_override=0`，20 步）

| 模型与精度 | BS | InfiniTrain 5090（imgs/s, step ms） | PyTorch 5090（imgs/s） | 吞吐比（IT/PT） | InfiniTrain `used` | PyTorch `max_allocated` | 显存比（IT/PT） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 (FP32) | 32 / 64 | 1,820.4 (17.58 ms) / 1,856.8 (34.47 ms) | 3,314.5 / 3,194.2 | 54.9% / 58.1% | 1,013 / 1,908 MB | 904.3 / 1,566.8 MB | 1.12× / 1.22× |
| ResNet-18 (BF16) | 32 / 64 | 3,888.7 (8.23 ms) / 4,113.4 (15.56 ms) | 4,545.2 / 4,930.3 | 85.6% / 83.4% | 615 / 1,106 MB | 542.8 / 926.5 MB | 1.13× / 1.19× |
| ResNet-18 (FP16) | 32 / 64 | 4,743.6 (6.75 ms) / 4,968.6 (12.88 ms) | 3,894.3 / 5,280.6 | 1.22× / 94.1% | 615 / 1,106 MB | 545.6 / 926.3 MB | 1.13× / 1.19× |
| MobileNetV2 (FP32) | 32 / 64 | 670.6 (47.72 ms) / 651.9 (98.17 ms) | 766.9 / 716.2 | 87.4% / 91.0%（较 Ph1 +51%） | 5,411 / 10,806 MB | 7,270.6 / 14,478.8 MB | 0.74× (-25.6% / -3,673 MB) |
| MobileNetV2 (BF16) | 32 / 64 | 1,327.6 (24.10 ms) / 1,316.1 (48.63 ms) | 1,176.7 / 1,092.8 | 1.13× / 1.20× | 2,737 / 5,452 MB | 3,672.8 / 7,303.9 MB | 0.75× (-25.4% / -1,852 MB) |
| MobileNetV2 (FP16) | 32 / 64 | 1,332.2 (24.02 ms) / 1,333.0 (48.01 ms) | 1,411.4 / 1,408.8 | 94.4% / 94.6%（较 Ph1 2.05×） | 2,737 / 5,452 MB | 3,673.9 / 7,303.9 MB | 0.74× (-25.4% / -1,852 MB) |

#### (B) 本地开发平台：NVIDIA GeForce RTX 5060 Laptop（8 GB，Phase 2 实测）

> 说明：本节 (B) 为本地 RTX 5060 Laptop（Driver 617.14）上 Phase 2 的实测结果；上一节 (A) 为 2 × RTX 5090 上的 Phase 2 归档实测（`5090_results_phase2.tar.gz`）。

##### (B-1) CIFAR-10（32×32）单卡对比（30 步计时，`--prefetch=true`）

| 模型与精度 | BS | InfiniTrain `compute` / `e2e`（imgs/s） | PyTorch（imgs/s） | 吞吐比（IT/PT） | InfiniTrain `used`（`reserved`） | PyTorch `max_allocated` | 显存比（IT/PT） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 (FP32) | 64 | 1,540.4 / 1,459.6 | 1,810.3 | 85.1% | 496 MB (576 MB) | 458.5 MB | 1.08× |
| ResNet-18 (FP32) | 128 | 1,445.5 / 1,532.8 | 1,792.6 | 85.5% | 786 MB (864 MB) | 749.4 MB | 1.05× |
| ResNet-18 (FP32) | 256 | 1,915.8 / 1,428.4 | 1,830.9 | 1.05× | 1,457 MB (1,536 MB) | 1,627.4 MB | 0.90× (-10.5%) |
| ResNet-18 (BF16) | 64 | 2,732.6 / 2,732.8 | 3,911.9 | 69.9% | 330 MB (416 MB) | 295.2 MB | 1.12× |
| ResNet-18 (BF16) | 128 / 256 | 2,881.4（`e2e` 3,047.0）/ 2,897.2 | 4,011.9 / 4,115.9 | 75.9% / 70.4% | 476 / 832 MB | 433.5 / 731.3 MB | 1.10× / 1.14× |
| ResNet-18 (FP16) | 64 | 3,094.2 / 3,242.5 | 3,708.8 | 87.4% | 330 MB (384 MB) | 292.7 MB | 1.13× |
| ResNet-18 (FP16) | 128 / 256 | 3,481.7（`e2e` 3,430.8）/ 3,365.3 | 4,355.4 / 4,131.3 | 79.9% / 81.5% | 476 / 832 MB | 436.3 / 734.3 MB | 1.09× / 1.13× |
| MobileNetV2 (FP32) | 64 | 1,412.6 / 1,446.7 | 1,896.2 | 76.3% | 895 MB (992 MB) | 1,216.7 MB | 0.74× (-26.4%) |
| MobileNetV2 (FP32) | 128 | 1,498.7 / 1,463.6 | 1,872.4 | 80.0% | 1,774 MB (1,824 MB) | 2,388.0 MB | 0.74× (-25.7%) |
| MobileNetV2 (FP32) | 256 | 1,476.6 / 1,828.4 | 1,697.0 | 1.08× | 3,531 MB (3,744 MB) | 4,734.5 MB | 0.75× (-25.4%) |
| MobileNetV2 (BF16) | 64 | 1,799.9 / 1,960.9 | 2,352.4 | 83.4% | 461 MB (480 MB) | 724.0 MB | 0.64× (-36.3%) |
| MobileNetV2 (BF16) | 128 / 256 | 2,049.9（`e2e` 1,989.6）/ 1,743.9 | 2,631.1 / 2,440.5 | 77.9% / 71.5% | 901 / 1,781 MB | 1,408.8 / 2,766.3 MB | 0.64× (-36.0% / -35.6%) |
| MobileNetV2 (FP16) | 64 / 128 | 1,253.4 / 1,370.5 | 3,264.6 / 3,729.5 | 38.4% / 36.7% | 461 / 901 MB | 726.9 / 1,411.3 MB | 0.63× / 0.64× (-36.6%) |
| MobileNetV2 (FP16) | 256 | 1,398.4 / 1,770.5 | 3,526.7 | 50.2% | 1,781 MB (1,856 MB) | 2,767.8 MB | 0.64× (-35.7%) |

##### (B-2) ImageNet Standard Stem（224×224，bs=32，20 步）

| 模型与精度 | BS | InfiniTrain Phase 2（imgs/s, step ms） | PyTorch（imgs/s） | 吞吐比（IT/PT） | InfiniTrain `used`（`reserved`） | PyTorch `max_allocated` | 显存比（IT/PT） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 (FP32) | 32 | 332.6 (96.22 ms) | 540.7 (59.18 ms) | 61.5% | 1,013 MB (1,152 MB) | 852.9 MB | 1.19× |
| ResNet-18 (BF16) | 32 | 640.6 (49.96 ms, 较 Ph1 +42.6%) | 949.8 (33.69 ms) | 67.4% | 615 MB (800 MB) | 529.7 MB | 1.16× |
| ResNet-18 (FP16) | 32 | 799.3 (40.03 ms, 较 Ph1 +65.1%) | 961.0 (33.30 ms) | 83.2% | 615 MB (800 MB) | 530.7 MB | 1.16× |
| MobileNetV2 (FP32) | 32 | 126.1 (253.84 ms, 较 Ph1 +65.3%) | 21.9 (1,460.37 ms) | 5.76× | 5,411 MB (5,888 MB) | 7,271.0 MB | 0.74× (-25.6% / -1,860 MB) |
| MobileNetV2 (BF16) | 32 | 265.8 (120.37 ms, 较 Ph1 +184.9%) | 169.0 (189.33 ms) | 1.57× | 2,737 MB (2,912 MB) | 3,683.2 MB | 0.74× (-25.7% / -946 MB) |
| MobileNetV2 (FP16) | 32 | 189.3 (169.00 ms, 较 Ph1 +101.4%) | 334.2 (95.75 ms) | 56.6% | 2,737 MB (2,880 MB) | 3,685.0 MB | 0.74× (-25.7% / -948 MB) |

相比 Phase 1，RTX 5060 上 ResNet-18 32×32（bs=128）FP16 从 1,809~1,914 imgs/s 提升到 3,481.7 imgs/s（+81.9%），稳态显存从 685 MB 降至 476 MB，bs=256 FP32 达 1,915.8 imgs/s（高于 PyTorch 的 1,830.9，显存比 0.90×）。224×224 下 MobileNetV2 FP32（126.1 vs 21.9）和 BF16（265.8 vs 169.0）分别为 PyTorch 的 5.76× 和 1.57×，显存少占 25.6%~25.7%。

---

### 3.4 消融实验、权重互导与稳态算子剖析

#### 1. 8 级 Waterfall 优化消融（bs=128）

**(a) 1 × RTX 5090 Phase 2 实测**

| 优化阶段 | 核心配置 | ResNet-18 `compute` / `e2e`（imgs/s） | ResNet-18 加速比 / 显存 | MobileNetV2 `compute` / `e2e`（imgs/s） | MobileNetV2 加速比 / 显存 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `1_naive` | 6 重循环核、无融合、无预取 FP32 | 197.5 / 197.1 (648.0 ms) | 1.0× / 682 MB | 856.0 / 855.6 (149.5 ms) | 1.0× / 1,640 MB |
| `2_strided_gemm` | 逐样本 `batch_count=N` im2col FP32 | 3,749.3 / 3,745.2 | 19.0× / 1,385 MB | 8,605.3 / 8,596.9 | 10.1× / 1,768 MB |
| `3_gemm` | 合并 CNHW + 32×33 转置 FP32 | 5,771.9 / 5,775.7 | 29.3× / 1,002 MB | 7,006.8 / 6,949.8 | 8.2× / 1,784 MB |
| `4_winograd_unfused` | 分块 Winograd (dX+dW) + 零转置 1×1（未融合） | 7,197.8 / 7,183.2 | 36.4× / 786 MB | 7,405.2 / 7,310.9 | 8.7× / 1,784 MB |
| `5_winograd_fused` | 开启 `INFINITRAIN_FUSE_BN_ACT=1`（无预取） | 7,286.1 / 7,248.8 | 36.9× / 786 MB | 7,871.1 / 7,852.1 | 9.2× / 1,774 MB |
| `6_winograd_fused_pref` | 加 Pinned 双缓冲 `AsyncBatchPrefetcher` | 7,288.4 / 7,397.6 | 37.5× / 788 MB | 7,868.3 / 7,864.0 | 9.2× / 1,775 MB |
| `7_amp_bf16` | 原生 BF16 Tensor Core & AMP 融合 BN | 18,128.5 / 18,139.1 | 92.0× / 476 MB | 14,725.7 / 14,735.1 | 17.2× / 901 MB |
| `8_amp_fp16_scaler` | 原生 FP16 Tensor Core + `GradScaler` | 20,049.6 / 19,269.6 (6.38 ms) | 101.5× / 476 MB | 14,077.1 / 10,397.2 | 16.4× / 901 MB |

**(b) 1 × RTX 5060 Laptop Phase 2 实测**

| 优化阶段 | 核心配置 | ResNet-18 `compute` / `e2e`（imgs/s） | ResNet-18 加速比 / 显存 | MobileNetV2 `compute` / `e2e`（imgs/s） | MobileNetV2 加速比 / 显存 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `1_naive` | 6 重循环核、无融合、无预取 FP32 | 25.5 / 24.6 (5,026.1 ms) | 1.0× / 682 MB | 115.8 / 116.2 (1,105.5 ms) | 1.0× / 1,640 MB |
| `2_strided_gemm` | 逐样本 `batch_count=N` im2col FP32 | 525.3 / 614.2 (243.7 ms) | 20.6× / 1,385 MB | 1,300.6 / 1,249.4 (98.4 ms) | 11.2× / 1,768 MB |
| `3_gemm` | 合并 CNHW + 32×33 转置 FP32 | 898.9 / 874.5 (142.4 ms) | 35.3× / 1,002 MB | 2,189.4 / 1,321.7 (58.5 ms) | 18.9× / 1,784 MB |
| `4_winograd_unfused` | 分块 Winograd (dX+dW) + 零转置 1×1（未融合） | 1,443.5 / 1,417.7 (88.7 ms) | 56.6× / 786 MB | 1,374.5 / 1,360.3 (93.1 ms) | 11.9× / 1,784 MB |
| `5_winograd_fused` | 开启 `INFINITRAIN_FUSE_BN_ACT=1`（无预取） | 1,526.7 / 1,498.3 (83.8 ms) | 59.9× / 786 MB | 1,518.9 / 1,518.6 (84.3 ms) | 13.1× / 1,774 MB |
| `6_winograd_fused_pref` | 加 Pinned 双缓冲 `AsyncBatchPrefetcher` | 1,467.3 / 1,478.7 (87.2 ms) | 57.5× / 786 MB | 1,506.3 / 1,532.2 (85.0 ms) | 13.2× / 1,774 MB |
| `7_amp_bf16` | 原生 BF16 Tensor Core & AMP 融合 BN | 2,899.9 / 2,831.1 (44.1 ms) | 113.7× / 476 MB | 2,066.2 / 2,124.3 (62.0 ms) | 18.3× / 901 MB |
| `8_amp_fp16_scaler` | 原生 FP16 Tensor Core + `GradScaler` | 3,417.7 / 3,313.3 (37.5 ms) | 134.0× / 476 MB | 2,002.8 / 2,104.6 (63.9 ms) | 18.1× / 901 MB |

相比 Phase 1（1,809.3 / 1,145.8 imgs/s），RTX 5060 上 `Stage 8` ResNet-18 FP16 升至 3,417.7 imgs/s（+88.9%，较 `naive` 快 134.0×），显存从 685 MB 降至 476 MB；MobileNetV2 BF16/FP16 `e2e` 分别达到 2,124.3 / 2,104.6 imgs/s（+88.8% / +85.9%）。

#### 2. 三格式权重互导

支持 PyTorch `state_dict` 与 InfiniTrain 在 `.safetensors`、原生 `.ckpt`（Magic `0x54504B43`）与 `.bin`（`ITVT`）间互导：ResNet-18 全部 122 个参数与 BN 缓冲导出至 `.safetensors` 后，可通过 `./build/cuda/cifar10 --eval_only --load=...safetensors` 直接加载推理，并在三种精度下通过训练态梯度与更新对齐；RTX 5060 Phase 1 上 MobileNetV2 FP16 + GradScaler Epoch 10 存档（473 tensor shards + `grad_scaler.ckpt`）恢复训练 Epoch 11 后与长训日志在 4 位小数内一致（`train_loss=0.4610, test_loss=0.4644, test_acc=83.71%`）。

#### 3. 稳态 `PROFILE_MODE=ON` 50 步算子剖析（bs=128，跳过预热）

**(a) 1 × RTX 5090 Phase 2（基于 `results_5090/prof_*.report.rank0`）**

| 模型与配置 | 峰值 `reserved` | 50 步设备耗时 | 算子耗时 TOP 5 | 对比 Phase 1 变化 |
| :--- | :---: | :---: | :--- | :--- |
| ResNet-18 FP32 | 800 MB (-352 MB) | 1,068.0 ms (-8.7%) | `Conv2dBwd` 59.94%、`Conv2dFwd` 17.74%、`BnFwd` 5.94%、`AddFwd` 3.61%、`BnBwd` 3.39% | 分块 Winograd 将显存降 30.6%；`BnBwd` 为 36.2 ms |
| ResNet-18 FP16 + GradScaler | 512 MB (-256 MB) | 429.8 ms (-42.0%) | `Conv2dBwd` 43.54%、`Conv2dFwd` 22.59%、`BnBwd` 8.04%、`BnFwd` 5.73%、`AddFwd` 3.49%（`Unscale` 2.20%） | 较 Phase 1（741.4 ms）再降 42.0% |
| MobileNetV2 FP32（未融合） | 1,824 MB | 1,414.3 ms (-28.4%) | `Conv2dBwd` 41.35%、`Conv2dFwd` 13.25%、`BnBwd` 11.25%、`BnFwd` 10.75%、`ReLU6Fwd/Bwd` 18.38% | 3,500 次 `ReLU6` 启动耗去 260.0 ms（18.38%） |
| MobileNetV2 FP32（BN+ReLU6 融合） | 1,792 MB | 1,173.3 ms (-35.2%) | `Conv2dBwd` 47.45%、`Conv2dFwd` 20.27%、`BnFwd` 15.36%、`BnBwd` 10.50%、`ReLU6Fwd/Bwd` 0% | 消除 3,500 次独立 `ReLU6` 调用，BN+Act 耗时降 46.9%（303.5 ms） |
| MobileNetV2 FP16 + 融合 BN+ReLU6 | 928 MB | 673.7 ms (-45.1%) | `Conv2dBwd` 38.86%、`Conv2dFwd` 19.19%、`BnFwd` 18.16%、`BnBwd` 8.72%、`SGD` 3.98% | 较 Phase 1（1,227.2 ms）降 45.1% |

**(b) 1 × RTX 5060 Laptop Phase 2**

| 模型与配置 | 峰值 `reserved` | 50 步设备耗时 | 算子耗时 TOP 5 | 对比 Phase 1 变化 |
| :--- | :---: | :---: | :--- | :--- |
| ResNet-18 FP32 | 800 MB (-352 MB) | 5,129.5 ms (-26.0%) | `Conv2dBwd` 45.13%、`Conv2dFwd` 22.49%、`BnFwd` 9.26%、`AddFwd` 6.70%、`AddBwd` 4.79% | `BnBwd` 从 9.47% 降至 3.87%（198.4 ms） |
| ResNet-18 FP16 + GradScaler | 512 MB (-256 MB) | 2,391.4 ms (-42.0%) | `Conv2dBwd` 38.71%、`Conv2dFwd` 25.57%、`BnBwd` 8.10%、`AddFwd` 6.32%、`BnFwd` 5.35%（`GradUnscale` 2.51%） | Winograd `dW` 使 `Conv2dBwd` 从约 1,907 ms 降至 925.8 ms |
| MobileNetV2 FP32（未融合） | 1,824 MB | 9,232.0 ms (-22.7%) | `Conv2dBwd` 27.87%、`ReLU6Fwd` 16.21%、`BnFwd` 14.34%、`Conv2dFwd` 12.80%、`ReLU6Bwd` 12.74% | `Pack128` 向量化后整体降 22.7%；`ReLU6` 占 28.95% |
| MobileNetV2 FP32（BN+ReLU6 融合） | 1,792 MB | 7,057.0 ms (-23.6%) | `Conv2dBwd` 33.44%、`Conv2dFwd` 26.82%、`BnFwd` 23.78%、`BnBwd` 10.39%、`ReLU6Fwd/Bwd` 0% | BN+Act 耗时从 5,135.6 ms 降至 2,411.1 ms（-53.1%） |
| MobileNetV2 FP16 + 融合 BN+ReLU6 | 928 MB | 4,396.3 ms (-46.0%) | `Conv2dBwd` 36.19%、`BnFwd` 24.06%、`Conv2dFwd` 21.89%、`BnBwd` 5.66%（`SGD` 3.02%，`Unscale` 2.70%） | `BnBwd` 降至 248.8 ms，较 Phase 1（8,139.8 ms）快 1.85× |

---

### 3.5 双卡 2 × RTX 5090 NCCL DDP 扩展性与复现命令

本节数据均在 2 × RTX 5090 上通过 `bash example/cifar10/scripts/run_5090_full_suite.sh` 采集（归档于 `5090_results_phase2.tar.gz`）。在跨 CPU Socket（`Bus 21` / `Bus 81`）与 NVIDIA 610.43 驱动环境下，容器内置的旧版 `libnccl 2.25.1` 缺少 Blackwell `sm_120` 核且存在 P2P 兼容问题；改用 `nvidia-nccl-cu12`（2.30）后，FP32、BF16 与 FP16 + GradScaler 均可正常运行。

#### (1) 1-GPU vs 2-GPU NCCL DDP 吞吐扩展性（Phase 2，`--bench_steps=30`）

| 模型与精度 | 扩展模式 | 1 × RTX 5090 吞吐 | 2 × RTX 5090 DDP（`compute` / `e2e`） | 双卡加速比 / 对比单卡 PT | 并行效率 | 每卡 `peak_used`（`compute`/`e2e`） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 (FP32) | Strong (1×128 vs 2×64) | 7,323.3 / 7,420.0 | 12,328.0 / 12,362.9 imgs/s (10.35 ms) | 1.68×（1.18× vs 单卡 PT） | 84.2% | 521 / 522 MB |
| ResNet-18 (FP32) | Weak (1×128 vs 2×128) | 7,323.3 / 7,420.0 | 14,282.6 / 14,268.4 imgs/s (17.92 ms) | 1.95×（1.42× vs 单卡 PT） | 97.5% | 818 / 819 MB |
| ResNet-18 (FP32) | Weak (1×256 vs 2×256) | 7,253.0 / 7,178.4 | 14,117.2 / 13,955.9 imgs/s (36.27 ms) | 1.95×（1.43× vs 单卡 PT） | 97.3% | 1,499 / 1,502 MB |
| ResNet-18 (BF16) | Strong (1×128 vs 2×64) | 18,162.7 / 18,170.8 | 22,618.9 / 22,509.6 imgs/s (5.66 ms) | 1.25×（3.62× vs 1×64 PT） | 62.3% | 367 / 368 MB |
| ResNet-18 (BF16) | Weak (1×128 vs 2×128) | 18,162.7 / 18,170.8 | 30,204.2 / 30,094.8 imgs/s (8.48 ms) | 1.66×（1.82× vs 单卡 PT） | 83.1% | 516 / 517 MB |
| ResNet-18 (BF16) | Weak (1×256 vs 2×256) | 18,883.8 / 18,841.2 | 34,958.0 / 34,949.2 imgs/s (14.65 ms) | 1.85×（1.63× vs 单卡 PT） | 92.6% | 874 / 877 MB |
| ResNet-18 (FP16) | Strong (1×128 vs 2×64) | 20,106.1 / 19,443.6 | 22,855.8 / 17,316.1 imgs/s (5.60 ms) | 1.14×（2.98× vs 1×64 PT） | 56.8% | 367 / 368 MB |
| ResNet-18 (FP16) | Weak (1×128 vs 2×128) | 20,106.1 / 19,443.6 | 32,540.0 / 24,576.2 imgs/s (7.87 ms) | 1.62×（2.69× vs 单卡 PT） | 80.9% | 516 / 517 MB |
| ResNet-18 (FP16) | Weak (1×256 vs 2×256) | 21,730.3 / 19,307.9 | 39,455.5 / 30,450.8 imgs/s (12.98 ms) | 1.82×（2.50× vs 单卡 PT） | 90.8% | 874 / 877 MB |
| MobileNetV2 (FP32) | Strong (1×128 vs 2×64) | 7,880.8 / 7,898.2 | 12,542.1 / 12,603.0 imgs/s (10.16 ms) | 1.60×（2.17× vs 1×64 PT，显存 -27%） | 79.8% | 904 / 905 MB |
| MobileNetV2 (FP32) | Weak (1×128 vs 2×128) | 7,880.8 / 7,898.2 | 15,033.3 / 14,938.9 imgs/s (17.03 ms) | 1.91×（1.63× vs 单卡 PT） | 95.4% | 1,782 / 1,784 MB |
| MobileNetV2 (FP32) | Weak (1×256 vs 2×256) | 8,353.5 / 8,361.6 | 15,975.8 / 16,063.7 imgs/s (31.87 ms) | 1.92×（1.68× vs 单卡 PT） | 96.1% | 3,539 / 3,542 MB |
| MobileNetV2 (BF16) | Strong (1×128 vs 2×64) | 14,775.4 / 14,785.6 | 20,352.5 / 18,139.0 imgs/s (6.29 ms) | 1.38×（3.05× vs 1×64 PT） | 68.9% | 470 / 470 MB |
| MobileNetV2 (BF16) | Weak (1×128 vs 2×128) | 14,775.4 / 14,785.6 | 26,993.8 / 26,437.5 imgs/s (9.48 ms) | 1.83×（2.11× vs 单卡 PT） | 91.3% | 910 / 911 MB |
| MobileNetV2 (BF16) | Weak (1×256 vs 2×256) | 15,857.9 / 15,860.5 | 30,139.6 / 30,127.5 imgs/s (16.99 ms) | 1.90×（2.29× vs 单卡 PT） | 95.0% | 1,790 / 1,793 MB |
| MobileNetV2 (FP16) | Strong (1×128 vs 2×64) | 14,121.7 / 9,708.1 | 17,873.5 / 10,631.8 imgs/s (7.16 ms) | 1.27×（2.89× vs 1×64 PT） | 63.3% | 470 / 470 MB |
| MobileNetV2 (FP16) | Weak (1×256 vs 2×256) | 15,461.4 / 9,599.8 | 29,497.3 / 13,640.5 imgs/s (17.36 ms) | 1.91×（1.84× vs 单卡 PT） | 95.4% | 1,790 / 1,793 MB |

#### (2) 分片校验、20-Epoch 收敛与分布式续训

- `--verify_shards`：结果见 2.5 节（均满足 `Overlap = 0, Union = 50000`，ResNet-18 `9.536743e-07`、MobileNetV2 `8.940697e-08`）。
- 2-GPU DDP 20-Epoch（`--nthread_per_process=2 --batch_size=64`, `global_bs=128`）：ResNet-18 FP32/FP16 与 MobileNetV2 FP32/FP16 的完整指标见 3.2 节表。
- 分布式续训：双卡 ResNet-18 FP16 在 Epoch 10 保存 185 tensor shards、`grad_scaler.ckpt` 及双卡 RNG 文件 `cifar10_extra_state_rank{0,1}.txt`，恢复后 Epoch 11–12 与连续训练一致（具体数值见 3.2 节）。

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

### 3.6 全维度兼容性汇总

| 验证维度 | 覆盖对象 | 设备与精度 | Batch Size / 分辨率 | 结论 |
| :--- | :--- | :--- | :--- | :--- |
| 基础视觉算子对齐 | `Conv2d`（3×3 s=1/s=2、Winograd 16→32 & 64→64 & AMP、1×1、`groups=2`、depthwise、倍增、`dilated d=2`）、`BatchNorm2d`（train/eval/`affine=false`）、融合 BN+ReLU/ReLU6、`ReLU`、`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d`（1×1/2×2）、`Flatten`、`Add` | CPU FP32 / CUDA FP32, BF16, FP16 | bs ∈ {1, 8, 128}；res ∈ {32, 64} | FP32 相对 $L_2 \le 3.65 \times 10^{-6}$；AMP Winograd `dX+dW`（128×32×32）FP16 ≤ 5.99e-4、BF16 ≤ 4.76e-3；融合 BN+Act 前向 `max_abs = 0.0` |
| 整网数值对齐 | ResNet-18、MobileNetV2（`.safetensors`、`.ckpt`、`.bin`、`train=True`/`eval`、64×64 ImageNet Stem、BF16 & FP16+GradScaler、10-step、续训） | CPU FP32 / CUDA FP32, BF16, FP16 | bs ∈ {1, 8, 16, 64, 128}；res ∈ {32, 64} | 177 项断言通过；FP32 `train` 全局梯度 `rel_l2 <= 4.77e-7`；ResNet-18 FP16+GradScaler 为 1.82e-4 |
| 单卡性能与 8 级消融 | ResNet-18、MobileNetV2（Waterfall 消融、32×32、224×224、稳态 Profiling） | RTX 5090 (Ph2) & RTX 5060 (Ph2) / CPU OpenMP | bs ∈ {16, 32, 64, 128, 256}；res ∈ {32, 224} | 5090 RN18 FP16 达 21,730.3 imgs/s（1.38×~2.17× PT，较 naive 101.5×）；MV2 BF16 为 1.16×~2.40× PT 且显存 -26%~-34%；5060 RN18 FP16 达 3,481.7 imgs/s（134.0×） |
| 端到端 20-Epoch 收敛 | ResNet-18、MobileNetV2（FP32/BF16/FP16+GradScaler、续训、同超参 PyTorch 基线） | RTX 5090 (Ph2) & RTX 5060 / CUDA FP32, BF16, FP16 | res = 32，bs = 128 | 5090 4 组单卡 AMP 耗时均短于 PT FP16；MV2 三精度均高于 PT FP16（89.94%）；5060 MV2 BF16 为 91.77% |
| 双卡 DDP 与复现脚本 | ResNet-18、MobileNetV2（`dp=2`、FP16+GradScaler 续训、`run_5090_full_suite.sh`） | 2 × RTX 5090 (Ph2) | 每卡 bs ∈ {64, 128, 256}（全局 128, 256, 512） | RN18 FP16 达 39,455.5 imgs/s（20 轮 55.05 s，90.97%，368 MB/卡）；MV2 BF16 达 30,139.6 imgs/s；MV2 FP32/FP16 为 91.96% / 91.36% |
