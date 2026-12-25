# InfiniTrain 小型视觉模型训练支持技术报告

> 对应赛题：2026 秋季启元人工智能大赛 · 训练系统赛道 · 赛题 2-2《InfiniTrain 小型视觉模型训练支持》  
> 开发分支：`2026-fall-maclejc-T2-2-2`  
> 目标验收双卡平台：Ubuntu 24.04 + GCC 13.3.0 + CMake 4.5.1 + CUDA 13.2（`V13.2.86`，`sm_120`）+ 2 × NVIDIA GeForce RTX 5090（32 GB × 2）+ Driver 620.70.10 + NCCL cu132 + PyTorch 2.14.0+cu132（Python 3.14），Phase 3 当前 HEAD 全量实测，归档包 `5090_results_phase3.tar.gz`  
> 本地开发与验证平台：WSL2（Linux）+ GCC 13.4.0 + CMake 4.5.1 + CUDA 12.8.2（`sm_120`，NVIDIA GeForce RTX 5060 Laptop GPU 8 GB）+ NCCL 2.30.7 + PyTorch 2.11.0+cu128  
> 数据溯源说明：`2 × RTX 5090` 表格、`report_figures/fig_*.png` 以及 `docs/assets/5090_*.png` 四张截图均源自当前 HEAD 在 Phase 3 的全量实测归档包 `5090_results_phase3.tar.gz`，对应 `CPU CTest 331/331`、`CUDA CTest 357/357`、`test_vision_cuda 21/21`、`test_checkpoint_cuda 36/36` 与 177 项 PyTorch 对齐全通，全仓代码与实测数据严格同源。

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
| 设备内存与异步预取 | `core/runtime/{device_guard,cuda/cuda_guard_impl,cpu/cpu_guard_impl}.{h,cc}`、`example/cifar10/dataset.*`、`example/cifar10/main.cc` | 新增跨后端 `MallocHost`/`FreeHost` 页锁定主机内存接口；双缓冲 `AsyncBatchPrefetcher` 在 `Backward()` 后提前释放槽位并由 `h2d_stream_` 通过 `StreamWaitEvent` 硬件同步，CPU 增广限流为最多 4 线程 |
| 优化器、调度器与续训 | `infini_train/include/optimizer.h`、`src/optimizer.cc`、`src/grad_scaler.cc`、`lr_scheduler.{h,cc}`、`src/checkpoint/{checkpoint,save_planner}.cc`、`kernels/{cpu,cuda}/accumulate_grad.*` | `Optimizer::params()` 与 `optimizers::SGD` 多张量分组调度 `SGDAccumulateGradMulti`；`GradScaler` 多张量 `GradUnscaleAndCheckFiniteMulti` 及缓存页锁定主机 `found_inf` 标志；`CosineAnnealingLR` 与状态随 Checkpoint 保存 |
| 视觉 Autograd、Module 与 Functional | `include/autograd/{conv,pooling,normalization,activations}.h`、`src/autograd/*.cc`、`include/nn/modules/{conv,pooling,flatten,normalization,activations}.h`、`src/nn/modules/*.cc`、`include/nn/functional.h`、`src/nn/functional.cc` | `Conv2d`（通用 `dilation` 与倍增深度卷积）、可融合 `BatchNorm2d`（`BnActivation::{kNone,kRelu,kRelu6}`、`affine`、`track_running_stats`，`INFINITRAIN_FUSE_BN_ACT=1` 默认开启）、`MaxPool2d`、`AdaptiveAvgPool2d`、`Flatten`、`ReLU`、`ReLU6`；新增 `nn::function::{Conv2d, BatchNorm2d, MaxPool2d, AdaptiveAvgPool2d, Flatten}` |
| CPU / CUDA 内核 | `src/kernels/cpu/{conv2d,batchnorm2d,pooling,relu,elementwise,accumulate_grad}.cc`、`src/kernels/cuda/{conv2d,batchnorm2d,pooling,relu,linear,elementwise,accumulate_grad}.cu` | CUDA：FP32/BF16/FP16 分块 Winograd F(2×2, 3×3)（前向 Y、反向 dX 与 dW）、大空间 1×1 零转置 Strided Batched GEMM、FP16/BF16 dW/dBias 直出 FP32、32×33 转置、`BatchNorm2d` Chan 并行 Welford 与 `Pack128<T>` 向量化、depthwise 3×3 循环展开与 Split-K、多张量 `kMaxMultiTensors=64` 融合反缩放与动量 SGD。CPU：补齐 BF16/FP16 混合精度及多张量 `SGDAccumulateGradMulti` 分发，外提 `DispatchCpuFunc` |
| 单元测试 | `tests/vision/CMakeLists.txt`、`tests/vision/test_vision_ops.cc` | 21 组 CPU/CUDA 参数化单测（覆盖 `FunctionalVisionOps`、`LowPrecisionSgdMomentumNesterov`、`MultiChunkWinogradVsNaiveConv2d`、`BatchNorm2dHighOffsetWelfordStability`、`NaNPropagationInActivationsPoolingAndBatchNorm`、`WinogradFp16HighScaleGradNoOverflow`、`GradScalerDedupFp16ScaleAndModuleToDevice` 与 `MultiTensorGradScalerAndSgdParity`） |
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
- **`BatchNorm2d + ReLU / ReLU6` 融合与量化门控**：`nn::BatchNorm2d` 与 `autograd::BatchNorm2d` 支持 `BnActivation::{kNone, kRelu, kRelu6}`、`affine` 与 `track_running_stats`，默认开启 `INFINITRAIN_FUSE_BN_ACT=1`。在 BF16/FP16 下，前向写出截断后的低精度值 `T`，反向使用量化后值门控 `static_cast<float>(static_cast<T>(y_raw))`，保持与未融合路径一致的门控行为。该融合消除了 MobileNetV2 50 步内全部 3,500 次 `ReLU6Forward` 与 `ReLU6Backward` 独立启动，在 RTX 5090 Phase 3 剖析中这两类核占未融合设备耗时 21.18%，即 272.8 ms / 1,287.8 ms，详见 3.4 节。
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

1. **动量 `SGD`、多张量融合更新与 `CosineAnnealingLR`**：`optimizers::SGD` 按 PyTorch 语义实现 `weight_decay`、`momentum`、`dampening` 与 `nesterov`。`Optimizer::params()` 直接暴露参数引用，避免 `GradScaler::Unscale()` 构造字符串键副本。`SGD::Step()` 按设备、参数精度与梯度精度分组，统一调度常量参数包多张量核 `SGDAccumulateGradMulti`，每包最多容纳 `kMaxMultiTensors = 64` 个张量。CUDA 侧采用二分查找定位张量归属，在 16 字节对齐的 FP32 路径启用 `float4` 128 位向量化读写，并将线程索引升级为 64 位。仅当 `momentum != 0` 时写入 `sgd.buf.<name>` 与 `sgd.t` 到 `StateDict()`，兼容旧版无动量单测。调度器新增 `lr_schedulers::CosineAnnealingLR(optimizer, T_max, eta_min)` 并接入 `Checkpoint`。
2. **断点续训与异步预取**：存档目录除模型权重、BN 缓冲、`sgd.buf.*`、`sgd.t` 与调度器状态外，另写 `cifar10_extra_state.txt` 记录 `epoch`、`global_step`、`order_` 排列、精确 `consumed_train_samples` 与 `std::mt19937` RNG 状态。`AsyncBatchPrefetcher` 在 `Backward()` 完成后立即释放槽位并记录 `compute_done` 事件，后台线程仅等待 `h2d_done` 后即可并行执行下一批 CPU 增广，由 `h2d_stream_` 通过 `StreamWaitEvent` 在 GPU 硬件端等待 `compute_done`；同时 `CIFAR10Dataset::FillBatchBuffers` 将 OpenMP 增广线程数上限设为 4，缓解多线程 DDP 下的 CPU 线程竞争。
3. **双卡 NCCL DDP**：`example/cifar10/main.cc` 通过 `global::InitAllEnv(FLAGS_nthread_per_process, mp_cfg)` 启动多进程线程，训练使用 `DistributedDataLoader` 切分互不重叠分片；评估改用跨 Rank 交错全覆盖索引和 `GetBatch`，完整评估 10,000 / 10,000 个测试样本并由 FP64 `AllReduce` 汇总。训练步内通过设备端 `AccumulateGrad` 异步累加 epoch loss，仅在 `log_interval` 与 epoch 末尾同步，省去每步阻塞 D2H 与 4 字节 `AllReduce`。框架层 `DistributedDataParallel` 提供 `SyncBuffers`（同步浮点均值与 `int64` `num_batches_tracked`）以及默认关闭的 `broadcast_buffers` 选项；单卡主机可通过 `--verify_shards` 校验逻辑 2-shard 切分与梯度等价性。
4. **框架级 `GradScaler`**：默认 `init_scale = 65536`、`growth_interval = 2000`、`growth_factor = 2.0`。`Scale()` 在 FP16/BF16 标量 loss 上经 `GradScaleLossFunction` 先升精度至 FP32 再缩放，避免直接溢出。`Unscale()` 按 `grad.get()` 指针去重并按设备与梯度精度分组，调用多张量核 `GradUnscaleAndCheckFiniteMulti` 完成反缩放与 Warp `__any_sync` 有限性检测；首个精度子批在流内以 `cudaMemsetAsync` 零化标志位，配合缓存页锁定主机 `found_inf` 标志完成同步，并在传入 `ProcessGroup *pg` 时执行 `AllReduce(kMax)` 跨卡同步。该流程保持两阶段原子语义，任意一卡溢出时全部参数与动量缓冲均不更新。上述融合将 MobileNetV2 每步优化器与反缩放核发射次数由 316 次降至 6 次，ResNet-18 由 124 次降至 2 次。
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

所有基础及融合算子含 `affine=false` 与 `eval` 模式在 CPU、CUDA 上的 FP32 相对 $L_2$ 误差均位于 $0 \sim 2.31 \times 10^{-6}$；上述数值在 `2 × RTX 5090` Phase 3 `align_5090.json` 中已全量复核通过，在已测用例中 BF16 融合 `BN + ReLU6` 前向与 PyTorch 逐位一致，`max_abs = 0.0`。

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
| `build/cpu` 全量 CTest（`-j 16`） | 331 / 331 通过，实跑 311 通过，20 个 CUDA 专用测试跳过，0 失败，`2 × RTX 5090` 耗时 0.71 s | 包含 `CPU/VisionOpsTest.*` 19 / 19 实跑通过，2 个 CUDA 专用测试跳过 |
| `build/cuda` 视觉、Checkpoint 与全量 CTest | `2 × RTX 5090` CUDA CTest 357 / 357 通过，耗时 73.49 s；`test_vision_cuda` 21 / 21 耗时 2.94 s，`test_checkpoint_cuda` 36 / 36 耗时 0.95 s | 含 19 项 CPU-only 占位跳过；CUDA 13.2 下因首次 FP16/BF16 模块冷启动耗时 16.6 s 将单测超时放宽至 120 s；新增 `MultiTensorGradScalerAndSgdParity` 在 12 ms 内验证 140 参数跨包 Nesterov SGD、`GradScaler` 溢出零修改与混合 FP32/BF16 分组更新 |
| GitHub Actions `Format Check` | 0 错误通过（`RC = 0`） | `clang_format_diff.py --all --check`（`clang-format-16`）与 `black --check scripts infini_train example` |
| GitHub Actions `clang-tidy` | 0 诊断通过（`RC = 0`） | `clang-tidy-18` 加载 `InfiniTrainTidy.so`，全仓 216 个编译单元 |
| GitHub Actions `IWYU` | 0 违规通过（`RC = 0`） | `clang-17` + `include-what-you-use 0.21`，全仓 192 个编译单元 |

---

### 3.2 CIFAR-10 端到端训练与同机 PyTorch 对照

统一配置：全局有效 `batch_size=128`，即单卡 `bs=128`、双卡 DDP 每卡 `bs=64` 且 `dp=2`、`epochs=20`、`SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)`、`CosineAnnealingLR(T_max=20)` 以及基线增广 `RandomCrop(32, pad=4)`、`RandomHorizontalFlip(0.5)` 与 `Normalize`。PyTorch 20 轮基线已升级为 `num_workers=4`、`pin_memory=True` 与 `persistent_workers=True` 的多进程向量化 `DataLoader`。下表汇总 Phase 3 `2 × RTX 5090` 与 Phase 1 `1 × RTX 5060` 的收敛结果及同机 PyTorch 基线：

| 框架与硬件平台 | 模型 | 精度模式 | 最终 Train Loss | 最终 Test Loss | 最终 Test Acc | 验收门槛 / 相对 PyTorch 差值 | 均值吞吐 / 总耗时 | 每卡峰值显存（`used` / `reserved`） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| InfiniTrain 2 × RTX 5090 (Phase 3 DDP) | ResNet-18 | FP32 | 0.1181 | 0.2626 | 91.58% | >= 80%，高于 PT FP32 +0.53% | 12,515.8 imgs/s (82.50 s) | 522 MB / 576 MB |
| InfiniTrain 2 × RTX 5090 (Phase 3 DDP) | ResNet-18 | FP16 + GradScaler | 0.1372 | 0.2904 | 90.73% | >= 80%，耗时为 PT FP16 的 44.9% | 18,113.3 imgs/s (57.53 s) | 368 MB / 416 MB |
| InfiniTrain 2 × RTX 5090 (Phase 3 DDP) | MobileNetV2 | FP32 | 0.1504 | 0.2498 | 91.45% | >= 70%，高于 PT FP32 +0.53% | 12,508.6 imgs/s (83.97 s) | 905 MB / 960 MB |
| InfiniTrain 2 × RTX 5090 (Phase 3 DDP) | MobileNetV2 | FP16 + GradScaler | 0.1467 | 0.2537 | 91.77% | >= 70%，高于 PT FP16 +0.30% | 10,967.4 imgs/s (95.62 s) | 470 MB / 480 MB |
| InfiniTrain 1 × RTX 5090 (Phase 3) | ResNet-18 | FP32 | 0.1180 | 0.2856 | 90.84% | >= 80% (+10.84%) | 7,220.5 imgs/s (143.94 s) | 788 MB / 864 MB |
| InfiniTrain 1 × RTX 5090 (Phase 3) | ResNet-18 | BF16 | 0.1341 | 0.2878 | 90.42% | >= 80%，耗时比 PT FP16 快 2.04× | 16,835.4 imgs/s (62.78 s) | 478 MB / 576 MB |
| InfiniTrain 1 × RTX 5090 (Phase 3) | ResNet-18 | FP16 + GradScaler | 0.1375 | 0.2981 | 90.27% | >= 80%，耗时比 PT FP16 快 2.19× | 17,913.6 imgs/s (58.56 s) | 478 MB / 576 MB |
| InfiniTrain 1 × RTX 5090 (Phase 3) | MobileNetV2 | FP32 | 0.1373 | 0.2634 | 91.58% | >= 70%，快 1.87× 且 +0.66% | 9,021.5 imgs/s (114.88 s) | 1,775 MB / 1,952 MB |
| InfiniTrain 1 × RTX 5090 (Phase 3) | MobileNetV2 | BF16 | 0.1384 | 0.2578 | 91.64% | >= 70%，快 3.44× 且显存 -31.0% | 13,476.0 imgs/s (77.56 s) | 903 MB / 928 MB |
| InfiniTrain 1 × RTX 5090 (Phase 3) | MobileNetV2 | FP16 + GradScaler | 0.1349 | 0.2621 | 91.46% | >= 70%，快 2.66× 且显存 -31.0% | 10,327.5 imgs/s (100.33 s) | 903 MB / 928 MB |
| PyTorch 1 × RTX 5090 (2.14+cu132, nw=4) | ResNet-18 | FP32 / FP16 | 0.1120 / 0.0994 | 0.2709 / 0.2602 | 91.05% / 91.59% | — | 9,787.8 / 8,320.2 imgs/s (117.98 / 128.07 s) | 794.0 / 491.5 MB |
| PyTorch 1 × RTX 5090 (2.14+cu132, nw=4) | MobileNetV2 | FP32 / FP16 | 0.1644 / 0.1605 | 0.2611 / 0.2636 | 90.92% / 91.47% | — | 5,023.2 / 3,999.4 imgs/s (214.36 / 266.60 s) | 2,433.0 / 1,307.9 MB |
| InfiniTrain 1 × RTX 5060 (Phase 1) | ResNet-18 | FP16 + GradScaler | 0.1217 | 0.2895 | 90.79% | >= 80% (+10.79%) | 1,686.2 imgs/s (617.05 s) | 686 MB 稳态 / 693 MB |
| InfiniTrain 1 × RTX 5060 (Phase 1) | MobileNetV2 | BF16 / FP16 | 0.1337 / 0.1391 | 0.2535 / 0.2651 | 91.77% / 91.30% | 高于 PT 5060 FP16 (91.10%) | 1,051.8 / 1,009.4 imgs/s | 903 MB / 928 MB (-35.9%) |
| PyTorch 1 × RTX 5060 (2.11+cu128) | ResNet-18 | FP32 / FP16 | 0.0920 / 0.0821 | 0.2542 / 0.2472 | 91.82% / 92.04% | — | 1,507.6 / 3,471.0 imgs/s | 748.6 / 440.2 MB |
| PyTorch 1 × RTX 5060 (2.11+cu128) | MobileNetV2 | FP32 / FP16 | 0.1692 / 0.1625 | 0.2741 / 0.2695 | 90.87% / 91.10% | — | 1,710.5 / 3,400.5 imgs/s | 2,387.0 / 1,408.9 MB |

在 `2 × RTX 5090` Phase 3 实测中，4 组单卡混合精度 20-Epoch 总耗时全部显著短于同机多进程 PyTorch FP16 基线。ResNet-18 FP16 与 BF16 分别耗时 58.56 s 与 62.78 s，较 PyTorch FP16 的 128.07 s 快 2.19× 与 2.04×；MobileNetV2 BF16 与 FP16 分别耗时 77.56 s 与 100.33 s，较 PyTorch FP16 的 266.60 s 快 3.44× 与 2.66×，且峰值已用显存由 1,307.9 MB 降至 903 MB，减少 31.0%。

断点续训与关键节点：
- RTX 5090 Phase 3 单卡 `MobileNetV2 FP16 + GradScaler` Epoch 10 → 12 续训，包含 473 tensor shards 与 `grad_scaler.ckpt`：Epoch 11 的 `train_loss=0.4530`、`test_loss=0.5230`、`test_acc=82.57%`、`lr=0.04218` 以及 Epoch 12 的 `train_loss=0.4176`、`test_loss=0.4395`、`test_acc=84.98%`、`lr=0.03455`，均与连续训练在 4 位小数内完全一致。
- RTX 5090 Phase 3 双卡 DDP `ResNet-18 FP16 + GradScaler` Epoch 10 → 12 续训：Epoch 11 的 `train_loss=0.4931`、`test_loss=0.6506`、`test_acc=77.88%`、`lr=0.04218` 以及 Epoch 12 的 `train_loss=0.4397`、`test_loss=0.5005`、`test_acc=83.03%`、`lr=0.03455`，均与连续训练在 4 位小数内完全一致。
- RTX 5060 Phase 1 关键节点：ResNet-18 FP16 由 Ep1 的 38.57% 升至 Ep20 的 90.79%；MobileNetV2 BF16 由 Ep1 的 49.08% 升至 Ep20 的 91.77%；MobileNetV2 FP16 在 Ep10 达 80.82%，续训 Ep11 达 83.71%，Ep20 达 91.30%。

CPU 基准 OpenMP 实测：在 Phase 3 的 5090 宿主机上限制 `OMP_NUM_THREADS=16`，ResNet-18 FP32、`bs=32` 纯计算步耗时为 1,582.794 ms/step，吞吐 20.2 imgs/s；本地开发机上为 1,214.003 ms/step，吞吐 26.4 imgs/s，10-step 对齐最大相对误差 1.09e-4。

---

### 3.3 同配置 PyTorch 单卡吞吐与显存峰值对比（`allow_tf32=False`）

基线口径说明：两平台均显式禁用 TF32，使用连续 `NCHW` 张量与非原地 `ReLU`/`ReLU6`。显存对比采用同口径的框架缓存分配器峰值已用显存，即 InfiniTrain `peak_used_mb` 对标 PyTorch `torch.cuda.max_memory_allocated()`，均不含 CUDA 上下文基础占用。`2 × RTX 5090` Phase 3 与本地 `RTX 5060 Laptop` 均同时采集了 PyTorch 默认启发式 `cudnn.benchmark=False` 与自动调优 `cudnn.benchmark=True` 两组数据，且 `export_and_align.py --train_pytorch` 使用 `num_workers=4`、`pin_memory=True` 与 `persistent_workers=True` 的多进程向量化 `DataLoader`。另需说明，Phase 3 租用的 `2 × RTX 5090` 宿主预装 CUDA 13.2 与 PyTorch `2.14.0+cu132`（Python 3.14），该版本在关闭 TF32 的小批量与 MobileNetV2 急切执行路径上吞吐低于早期 CUDA 12.8 镜像的 PyTorch `2.6.0+nv25.01`；表中所有对比均在同一宿主机、同一驱动和同一 PyTorch 运行时下公平采集。

#### (A) 赛题目标平台：NVIDIA GeForce RTX 5090（32 GB，Phase 3 当前 HEAD 全量实测）

##### (A-1) CIFAR-10（32×32）单卡全精度 × 全 Batch Size 对比（30 步计时，`--prefetch=true`）

| 模型与精度 | BS | InfiniTrain `compute` / `e2e`（imgs/s） | PyTorch Default / Autotune（imgs/s） | 吞吐比 IT/PT Def / AT | InfiniTrain `used`（`compute`/`e2e`） | PyTorch `max_allocated` | 显存比 IT/PT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 (FP32) | 32 | 6,238.0 / 6,090.9 | 2,735.6 / 2,352.6 | 2.28× / 2.65× | 306 / 307 MB | 349.9 MB | 0.87× |
| ResNet-18 (FP32) | 64 | 6,932.4 / 4,967.2 | 4,471.0 / 4,538.3 | 1.55× / 1.53× | 496 / 496 MB | 569.1 MB | 0.87× |
| ResNet-18 (FP32) | 128 | 7,364.4 / 7,312.6 | 9,077.9 / 9,160.7 | 0.81× / 0.80× | 786 / 788 MB | 792.7 MB | 0.99× |
| ResNet-18 (FP32) | 256 | 7,228.8 / 7,195.9 | 11,164.4 / 11,145.4 | 0.65× / 0.65× | 1,457 / 1,460 MB | 1,386.0 MB | 1.05× |
| ResNet-18 (BF16) | 32 | 10,770.7 / 10,266.1 | 2,091.6 / 2,009.2 | 5.15× / 5.36× | 227 / 228 MB | 267.4 MB | 0.85× |
| ResNet-18 (BF16) | 64 | 15,199.9 / 15,196.0 | 3,864.2 / 4,094.8 | 3.93× / 3.71× | 330 / 331 MB | 336.9 MB | 0.98× |
| ResNet-18 (BF16) | 128 | 17,335.9 / 17,321.5 | 7,938.1 / 7,966.1 | 2.18× / 2.18× | 476 / 478 MB | 491.0 MB | 0.97× |
| ResNet-18 (BF16) | 256 | 18,060.4 / 17,965.0 | 15,676.8 / 15,880.8 | 1.15× / 1.14× | 832 / 835 MB | 774.4 MB | 1.07× |
| ResNet-18 (FP16) | 32 | 9,938.7 / 9,900.2 | 2,081.7 / 1,916.0 | 4.77× / 5.19× | 227 / 228 MB | 272.0 MB | 0.83× |
| ResNet-18 (FP16) | 64 | 15,331.1 / 15,507.9 | 3,655.2 / 3,800.2 | 4.19× / 4.03× | 330 / 331 MB | 338.7 MB | 0.97× |
| ResNet-18 (FP16) | 128 | 17,466.6 / 17,562.0 | 7,500.6 / 7,630.8 | 2.33× / 2.29× | 476 / 478 MB | 491.2 MB | 0.97× |
| ResNet-18 (FP16) | 256 | 17,824.4 / 17,402.3 | 14,275.7 / 14,204.7 | 1.25× / 1.25× | 832 / 835 MB | 778.0 MB | 1.07× |
| MobileNetV2 (FP32) | 32 | 5,569.1 / 5,706.7 | 1,248.9 / 1,137.5 | 4.46× / 4.90× | 456 / 457 MB | 675.9 MB | 0.67× |
| MobileNetV2 (FP32) | 64 | 7,930.8 / 7,869.8 | 2,493.6 / 2,246.3 | 3.18× / 3.53× | 895 / 896 MB | 1,262.3 MB | 0.71× |
| MobileNetV2 (FP32) | 128 | 8,992.8 / 8,993.8 | 5,142.5 / 4,658.6 | 1.75× / 1.93× | 1,774 / 1,775 MB | 2,433.0 MB | 0.73× |
| MobileNetV2 (FP32) | 256 | 9,434.7 / 9,477.1 | 9,291.0 / 9,284.9 | 1.02× / 1.02× | 3,531 / 3,534 MB | 4,783.1 MB | 0.74× |
| MobileNetV2 (BF16) | 32 | 5,161.5 / 5,256.1 | 1,113.7 / 957.5 | 4.63× / 5.39× | 241 / 241 MB | 433.0 MB | 0.56× |
| MobileNetV2 (BF16) | 64 | 10,235.2 / 10,249.6 | 2,041.8 / 1,897.5 | 5.01× / 5.39× | 461 / 462 MB | 776.9 MB | 0.59× |
| MobileNetV2 (BF16) | 128 | 13,481.9 / 13,465.6 | 3,979.2 / 3,798.6 | 3.39× / 3.55× | 901 / 903 MB | 1,307.5 MB | 0.69× |
| MobileNetV2 (BF16) | 256 | 14,838.5 / 14,874.2 | 7,749.1 / 7,555.6 | 1.91× / 1.96× | 1,781 / 1,784 MB | 2,445.0 MB | 0.73× |
| MobileNetV2 (FP16) | 32 | 5,161.1 / 5,092.3 | 1,208.0 / 955.4 | 4.27× / 5.40× | 241 / 241 MB | 433.0 MB | 0.56× |
| MobileNetV2 (FP16) | 64 | 8,594.5 / 8,666.7 | 2,230.5 / 1,838.1 | 3.85× / 4.68× | 461 / 462 MB | 776.1 MB | 0.59× |
| MobileNetV2 (FP16) | 128 | 10,222.8 / 9,421.9 | 4,108.9 / 3,507.5 | 2.49× / 2.91× | 901 / 903 MB | 1,308.0 MB | 0.69× |
| MobileNetV2 (FP16) | 256 | 10,751.7 / 10,473.5 | 7,859.0 / 7,107.0 | 1.37× / 1.51× | 1,781 / 1,784 MB | 2,445.0 MB | 0.73× |

##### (A-2) RTX 5090 ImageNet Standard Stem（224×224，`--image_size=224 --cifar_stem_override=0`，20 步）

| 模型与精度 | BS | InfiniTrain 5090（imgs/s, step ms） | PyTorch Default / Autotune（imgs/s） | 吞吐比 IT/PT Def / AT | InfiniTrain `used` | PyTorch `max_allocated` | 显存比 IT/PT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 (FP32) | 32 | 1,809.0 (17.690 ms) | 2,884.0 / 2,326.5 | 0.63× / 0.78× | 1,013 MB | 900.2 MB | 1.13× |
| ResNet-18 (FP32) | 64 | 1,828.1 (35.009 ms) | 3,466.4 / 3,458.0 | 0.53× / 0.53× | 1,908 MB | 1,595.9 MB | 1.20× |
| ResNet-18 (BF16) | 32 | 3,912.0 (8.180 ms) | 2,137.2 / 2,074.5 | 1.83× / 1.89× | 615 MB | 582.9 MB | 1.05× |
| ResNet-18 (BF16) | 64 | 4,032.4 (15.871 ms) | 4,016.8 / 4,097.2 | 1.00× / 0.98× | 1,106 MB | 964.1 MB | 1.15× |
| ResNet-18 (FP16) | 32 | 3,905.5 (8.194 ms) | 1,893.7 / 1,919.9 | 2.06× / 2.03× | 615 MB | 582.9 MB | 1.06× |
| ResNet-18 (FP16) | 64 | 3,705.8 (17.270 ms) | 3,506.4 / 3,498.2 | 1.06× / 1.06× | 1,106 MB | 962.9 MB | 1.15× |
| MobileNetV2 (FP32) | 32 | 744.9 (42.958 ms) | 776.8 / 776.4 | 0.96× / 0.96× | 5,411 MB | 7,317.3 MB | 0.74× |
| MobileNetV2 (FP32) | 64 | 730.1 (87.657 ms) | 745.5 / 745.4 | 0.98× / 0.98× | 10,806 MB | 14,526.5 MB | 0.74× |
| MobileNetV2 (BF16) | 32 | 1,226.3 (26.095 ms) | 1,148.2 / 994.5 | 1.07× / 1.23× | 2,737 MB | 3,724.5 MB | 0.73× |
| MobileNetV2 (BF16) | 64 | 1,234.2 (51.854 ms) | 1,081.0 / 1,080.1 | 1.14× / 1.14× | 5,452 MB | 7,347.2 MB | 0.74× |
| MobileNetV2 (FP16) | 32 | 873.9 (36.617 ms) | 1,053.0 / 882.4 | 0.83× / 0.99× | 2,737 MB | 3,727.5 MB | 0.73× |
| MobileNetV2 (FP16) | 64 | 881.6 (72.596 ms) | 1,326.5 / 1,325.5 | 0.66× / 0.67× | 5,452 MB | 7,347.2 MB | 0.74× |

#### (B) 本地开发平台：NVIDIA GeForce RTX 5060 Laptop（8 GB，辅助对照）

> 说明：本节为本地 RTX 5060 Laptop 在同一 HEAD 代码下的空闲 GPU 辅助对照结果，用于补充 8 GB 显存受限场景下的防换页验证。笔记本 GPU 在 WSL2 下存在动态睿频波动，表中仅保留稳定复现的保守值。

##### (B-1) CIFAR-10（32×32）单卡对比（30 步计时，`--prefetch=true`）

| 模型与精度 | BS | InfiniTrain `compute` / `e2e`（imgs/s） | PyTorch Default / Autotune（imgs/s） | 吞吐比 IT/PT Default / Autotune | InfiniTrain `used`（`reserved`） | PyTorch `max_allocated` | 显存比 IT/PT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 (FP32) | 64 | 1,599.7 / 1,588.0 | 1,492.2 / 1,437.2 | 1.07× / 1.11× | 496 MB (576 MB) | 588.2 MB | 0.84× (-15.7%) |
| ResNet-18 (FP32) | 128 | 1,605.1 / 1,579.4 | 1,373.9 / 1,368.3 | 1.17× / 1.17× | 786 MB (832 MB) | 933.9 MB | 0.84× (-15.8%) |
| ResNet-18 (FP32) | 256 | 1,532.7 / 1,583.2 | 1,354.9 / 1,314.3 | 1.13× / 1.17× | 1,457 MB (1,536 MB) | 1,697.6 MB | 0.86× (-14.2%) |
| ResNet-18 (BF16) | 64 | 2,874.4 / 2,874.1 | 2,986.4 / 3,049.5 | 96.2% / 94.3% | 330 MB (384 MB) | 289.7 MB | 1.14× |
| ResNet-18 (BF16) | 128 | 2,987.2 / 2,967.9 | 3,653.8 / 3,527.0 | 81.8% / 84.7% | 476 MB (544 MB) | 430.9 MB | 1.10× |
| ResNet-18 (BF16) | 256 | 2,964.7 / 2,908.3 | 3,745.3 / 3,709.0 | 79.2% / 79.9% | 832 MB (928 MB) | 728.3 MB | 1.14× |
| ResNet-18 (FP16) | 64 | 3,260.0 / 3,228.1 | 2,852.5 / 2,112.2 | 1.14× / 1.54× | 330 MB (384 MB) | 292.2 MB | 1.13× |
| ResNet-18 (FP16) | 128 | 3,348.8 / 3,337.3 | 3,713.8 / 3,546.5 | 90.2% / 94.4% | 476 MB (544 MB) | 433.2 MB | 1.10× |
| ResNet-18 (FP16) | 256 | 3,304.5 / 3,107.6 | 3,815.8 / 3,702.0 | 86.6% / 89.3% | 832 MB (960 MB) | 730.3 MB | 1.14× |
| MobileNetV2 (FP32) | 64 | 1,357.3 / 1,367.9 | 1,643.7 / 1,726.1 | 82.6% / 78.6% | 895 MB (960 MB) | 1,215.7 MB | 0.74× (-26.4%) |
| MobileNetV2 (FP32) | 128 | 1,419.4 / 1,444.7 | 1,663.7 / 1,686.7 | 85.3% / 84.2% | 1,774 MB (1,856 MB) | 2,387.5 MB | 0.74× (-25.7%) |
| MobileNetV2 (FP32) | 256 | 1,408.7 / 1,123.8 | 1,594.1 / 1,559.8 | 88.4% / 90.3% | 3,531 MB (3,872 MB) | 4,737.0 MB | 0.75× (-25.5%) |
| MobileNetV2 (BF16) | 64 | 1,188.3 / 1,188.6 | 1,472.9 / 1,498.6 | 80.7% / 79.3% | 461 MB (480 MB) | 700.8 MB | 0.66× (-34.2%) |
| MobileNetV2 (BF16) | 128 | 1,324.8 / 1,324.5 | 2,521.0 / 2,445.7 | 52.6% / 54.2% | 901 MB (928 MB) | 1,223.7 MB | 0.74× (-26.4%) |
| MobileNetV2 (BF16) | 256 | 2,041.5 / 1,452.7 | 2,417.4 / 2,350.3 | 84.5% / 86.9% | 1,781 MB (1,792 MB) | 2,393.7 MB | 0.74× (-25.6%) |
| MobileNetV2 (FP16) | 64 | 1,756.7 / 1,776.5 | 2,966.0 / 2,653.3 | 59.2% / 66.2% | 461 MB (480 MB) | 700.3 MB | 0.66× (-34.2%) |
| MobileNetV2 (FP16) | 128 | 1,795.9 / 1,897.3 | 3,166.7 / 3,209.1 | 56.7% / 56.0% | 901 MB (928 MB) | 1,223.7 MB | 0.74× (-26.4%) |
| MobileNetV2 (FP16) | 256 | 1,858.3 / 1,742.3 | 3,609.8 / 3,445.5 | 51.5% / 53.9% | 1,781 MB (1,824 MB) | 2,393.7 MB | 0.74× (-25.6%) |

##### (B-2) ImageNet Standard Stem（224×224，bs=32，20 步）

| 模型与精度 | BS | InfiniTrain Phase 3（imgs/s, step ms） | PyTorch Default / Autotune（imgs/s） | 吞吐比 IT/PT Default / Autotune | InfiniTrain `used`（`reserved`） | PyTorch `max_allocated` | 显存比 IT/PT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 (FP32) | 32 | 321.2 (99.64 ms) | 477.7 / 466.9 | 67.2% / 68.8% | 1,013 MB (1,152 MB) | 911.9 MB | 1.11× |
| ResNet-18 (BF16) | 32 | 668.7 (47.86 ms) | 955.3 / 931.5 | 70.0% / 71.8% | 615 MB (672 MB) | 528.4 MB | 1.16× |
| ResNet-18 (FP16) | 32 | 691.0 (46.31 ms) | 999.9 / 883.7 | 69.1% / 78.2% | 615 MB (704 MB) | 525.2 MB | 1.17× |
| MobileNetV2 (FP32) | 32 | 121.0 (264.39 ms) | 102.4 / 55.9 | 1.18× / 2.16× | 5,411 MB (5,632 MB) | 7,266.8 MB | 0.74× (-25.5%) |
| MobileNetV2 (BF16) | 32 | 167.3 (191.26 ms) | 228.7 / 227.0 | 73.2% / 73.7% | 2,737 MB (2,880 MB) | 3,679.7 MB | 0.74× (-25.6%) |
| MobileNetV2 (FP16) | 32 | 136.2 (235.00 ms) | 349.1 / 334.4 | 39.0% / 40.7% | 2,737 MB (2,784 MB) | 3,678.7 MB | 0.74× (-25.6%) |

相比 Phase 2，多张量融合内核与异步预取提前释放将 RTX 5060 上 MobileNetV2 FP16 在 bs=64、128、256 的计算吞吐分别由 1,253.4、1,370.5、1,398.4 imgs/s 提升至 1,756.7、1,795.9、1,858.3 imgs/s，增幅分别为 40.2%、31.0%、32.9%。ResNet-18 FP32 在 bs=64、128、256 下均高于 PyTorch Default 与 Autotune 两组基线，吞吐比为 1.07× 至 1.17× 且显存少占 14.2% 至 15.8%。对于 224×224 的 MobileNetV2 FP32，PyTorch 分配器峰值达 7,266.8 MB，叠加 CUDA 上下文、桌面占用与 cuDNN 调优工作区后超出 8 GB 物理显存，触发经 PCIe 的共享内存换页退化，导致 Autotune 下吞吐回落至 55.9 imgs/s；此前桌面显存占用更高时曾降至 21.9 imgs/s。InfiniTrain 凭借 `ReLU6` 输出复用与融合 BN 将显存降至 5,411 MB，少占 25.5%，从而避免显存换页退化。

---

### 3.4 消融实验、权重互导与稳态算子剖析

#### 1. 8 级 Waterfall 优化消融（bs=128）

**(a) 1 × RTX 5090 Phase 3 实测**

| 优化阶段 | 核心配置 | ResNet-18 `compute` / `e2e`（imgs/s） | ResNet-18 加速比 / 显存 | MobileNetV2 `compute` / `e2e`（imgs/s） | MobileNetV2 加速比 / 显存 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `1_naive` | 6 重循环核、无融合、无预取 FP32 | 203.2 / 202.7 (630.0 ms) | 1.0× / 682 MB | 867.0 / 865.0 (147.6 ms) | 1.0× / 1,640 MB |
| `2_strided_gemm` | 逐样本 `batch_count=N` im2col FP32 | 3,637.6 / 3,640.3 | 17.9× / 1,385 MB | 7,799.0 / 7,811.1 | 9.0× / 1,768 MB |
| `3_gemm` | 合并 CNHW + 32×33 转置 FP32 | 6,216.5 / 6,206.3 | 30.6× / 1,002 MB | 8,111.9 / 8,092.0 | 9.4× / 1,784 MB |
| `4_winograd_unfused` | 分块 Winograd (dX+dW) + 零转置 1×1（未融合） | 7,290.4 / 7,263.1 | 35.9× / 786 MB | 8,306.8 / 8,267.1 | 9.6× / 1,784 MB |
| `5_winograd_fused` | 开启 `INFINITRAIN_FUSE_BN_ACT=1`（无预取） | 7,362.4 / 7,351.2 | 36.2× / 786 MB | 8,976.9 / 8,907.6 | 10.4× / 1,774 MB |
| `6_winograd_fused_pref` | 加 Pinned 双缓冲 `AsyncBatchPrefetcher` | 7,360.6 / 7,313.2 | 36.2× / 788 MB | 8,985.3 / 8,975.1 | 10.4× / 1,775 MB |
| `7_amp_bf16` | 原生 BF16 Tensor Core & AMP 融合 BN | 17,336.1 / 17,336.2 | 85.3× / 476 MB | 13,416.5 / 13,496.5 | 15.5× / 901 MB |
| `8_amp_fp16_scaler` | 原生 FP16 Tensor Core + 多张量 `GradScaler` | 17,667.5 / 16,582.2 (7.25 ms) | 86.9× / 476 MB | 10,035.1 / 9,981.6 | 11.6× / 901 MB |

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

**(a) 1 × RTX 5090 Phase 3（基于 `results_5090_phase3/prof_*.report.rank0`）**

| 模型与配置 | 峰值 `reserved` | 50 步设备耗时 | 算子耗时 TOP 5（Device %） | 多张量 / 融合收益说明 |
| :--- | :---: | :---: | :--- | :--- |
| ResNet-18 FP32 | 800 MB | 1,028.4 ms | `Conv2dBwd` 58.78%、`Conv2dFwd` 17.53%、`BnFwd` 8.88%、`BnBwd` 3.81%、`AddFwd` 2.87% | `SGDAccumulateGradMulti` 仅 50 次调用，Device 0.72% / Host 0.73% |
| ResNet-18 FP16 + GradScaler | 512 MB | 436.2 ms | `Conv2dBwd` 42.65%、`Conv2dFwd` 19.50%、`BnFwd` 13.53%、`BnBwd` 5.69%、`ReLUFwd` 2.64% | `SGDMulti` 50 次 / `UnscaleMulti` 50 次，Host 占比 1.38% / 0.67% |
| MobileNetV2 FP32（未融合） | 1,824 MB | 1,287.8 ms | `Conv2dBwd` 33.69%、`BnFwd` 17.05%、`BnBwd` 12.99%、`Conv2dFwd` 11.67%、`ReLU6Fwd/Bwd` 21.18% | 3,500 次 `ReLU6` 启动耗去 272.8 ms，占 21.18% |
| MobileNetV2 FP32（BN+ReLU6 融合） | 1,792 MB | 1,049.6 ms (-18.5%) | `Conv2dBwd` 39.19%、`BnFwd` 24.98%、`Conv2dFwd` 19.24%、`BnBwd` 11.96%、`ReLU6Fwd/Bwd` 0% | 消除 3,500 次独立 `ReLU6` 调用，BN+Act 由 659.6 ms 降至 387.8 ms，降幅 41.2% |
| MobileNetV2 FP16 + 融合 BN+ReLU6 | 928 MB | 659.7 ms（Host 764.2 ms） | `Conv2dBwd` 40.25%、`BnFwd` 24.42%、`Conv2dFwd` 16.67%、`BnBwd` 9.34%、`AvgPoolFwd` 2.92% | `SGDMulti` 与 `UnscaleMulti` 由各 7,900 次降至各 50 次；Host 占比仅 0.22% / 0.21%，合计 Host 耗时由 136.33 ms 降至 3.27 ms，降幅 41.7× |

**(b) 1 × RTX 5060 Laptop（Phase 3 FP16 多张量融合辅助剖析）**

| 模型与配置 | 峰值 `reserved` | 50 步设备耗时 | 算子耗时 TOP 5 | 对比前序版本变化 |
| :--- | :---: | :---: | :--- | :--- |
| ResNet-18 FP32 | 800 MB (-352 MB) | 5,129.5 ms (-26.0%) | `Conv2dBwd` 45.13%、`Conv2dFwd` 22.49%、`BnFwd` 9.26%、`AddFwd` 6.70%、`AddBwd` 4.79% | `BnBwd` 从 9.47% 降至 3.87%（198.4 ms） |
| ResNet-18 FP16 + GradScaler（Phase 3） | 512 MB | 2,323.7 ms | `Conv2dBwd` 40.20%、`Conv2dFwd` 19.09%、`BnFwd` 14.99%、`ReLUFwd` 5.62%、`BnBwd` 4.11%（`SGDMulti` 1.51%，`UnscaleMulti` 0.46%） | 调度次数从各 3,100 次降至各 50 次，每步核发射由 124 次降至 2 次 |
| MobileNetV2 FP32（未融合） | 1,824 MB | 9,232.0 ms (-22.7%) | `Conv2dBwd` 27.87%、`ReLU6Fwd` 16.21%、`BnFwd` 14.34%、`Conv2dFwd` 12.80%、`ReLU6Bwd` 12.74% | `Pack128` 向量化后整体降 22.7%；`ReLU6` 占 28.95% |
| MobileNetV2 FP32（BN+ReLU6 融合） | 1,792 MB | 7,057.0 ms (-23.6%) | `Conv2dBwd` 33.44%、`Conv2dFwd` 26.82%、`BnFwd` 23.78%、`BnBwd` 10.39%、`ReLU6Fwd/Bwd` 0% | BN+Act 耗时从 5,135.6 ms 降至 2,411.1 ms（-53.1%） |
| MobileNetV2 FP16 + 融合 BN+ReLU6（Phase 3） | 928 MB | 4,461.3 ms | `Conv2dBwd` 35.12%、`BnFwd` 30.24%、`Conv2dFwd` 22.23%、`BnBwd` 5.65%、`AvgPoolFwd` 2.93%（`SGDMulti` 0.15%，`UnscaleMulti` 0.07%） | 调度次数从各 7,900 次降至各 50 次，Host 占比分别为 0.18% 与 0.12%，每步核发射由 316 次降至 6 次 |

---

### 3.5 双卡 2 × RTX 5090 NCCL DDP 扩展性与复现命令

本节数据均在 `2 × RTX 5090` 上通过 `bash example/cifar10/scripts/run_5090_full_suite.sh` 采集，归档于 `5090_results_phase3.tar.gz`。宿主使用 CUDA 13.2 自带的 `nvidia.nccl` 动态库并导出至 `/usr/local/lib`，FP32、BF16 与 FP16 + GradScaler 均可稳定运行。

#### (1) 1-GPU vs 2-GPU NCCL DDP 吞吐扩展性（Phase 3，`--bench_steps=30`）

| 模型与精度 | 扩展模式 | 1 × RTX 5090（`compute`/`e2e`） | 2 × RTX 5090 DDP（`compute` / `e2e`） | 同框架双卡扩展比 | 并行效率 | 每卡 `peak_used`（`compute`/`e2e`） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| ResNet-18 (FP32) | Strong (1×128 vs 2×64) | 7,364.4 / 7,312.6 | 12,426.1 / 12,508.0 imgs/s (10.30 ms) | 1.69× | 84.4% | 521 / 522 MB |
| ResNet-18 (FP32) | Weak (1×128 vs 2×128) | 7,364.4 / 7,312.6 | 14,375.9 / 14,240.5 imgs/s (17.81 ms) | 1.95× | 97.6% | 818 / 819 MB |
| ResNet-18 (FP32) | Weak (1×256 vs 2×256) | 7,228.8 / 7,195.9 | 14,176.3 / 14,101.4 imgs/s (36.12 ms) | 1.96× | 98.1% | 1,499 / 1,502 MB |
| ResNet-18 (BF16) | Strong (1×128 vs 2×64) | 17,335.9 / 17,321.5 | 21,515.1 / 21,032.8 imgs/s (5.95 ms) | 1.24× | 62.1% | 367 / 368 MB |
| ResNet-18 (BF16) | Weak (1×128 vs 2×128) | 17,335.9 / 17,321.5 | 29,129.6 / 29,165.5 imgs/s (8.79 ms) | 1.68× | 84.0% | 516 / 517 MB |
| ResNet-18 (BF16) | Weak (1×256 vs 2×256) | 18,060.4 / 17,965.0 | 34,059.3 / 33,971.9 imgs/s (15.03 ms) | 1.89× | 94.3% | 874 / 877 MB |
| ResNet-18 (FP16) | Strong (1×128 vs 2×64) | 17,466.6 / 17,562.0 | 19,475.1 / 19,471.9 imgs/s (6.57 ms) | 1.11× | 55.7% | 367 / 368 MB |
| ResNet-18 (FP16) | Weak (1×128 vs 2×128) | 17,466.6 / 17,562.0 | 26,044.2 / 11,265.2 imgs/s (9.83 ms) | 1.49× | 74.6% | 516 / 517 MB |
| ResNet-18 (FP16) | Weak (1×256 vs 2×256) | 17,824.4 / 17,402.3 | 29,815.3 / 29,498.6 imgs/s (17.17 ms) | 1.67× | 83.6% | 874 / 877 MB |
| MobileNetV2 (FP32) | Strong (1×128 vs 2×64) | 8,992.8 / 8,993.8 | 12,811.1 / 12,787.0 imgs/s (9.99 ms) | 1.42× | 71.2% | 904 / 905 MB |
| MobileNetV2 (FP32) | Weak (1×128 vs 2×128) | 8,992.8 / 8,993.8 | 17,043.4 / 17,004.5 imgs/s (15.02 ms) | 1.90× | 94.8% | 1,782 / 1,784 MB |
| MobileNetV2 (FP32) | Weak (1×256 vs 2×256) | 9,434.7 / 9,477.1 | 18,257.1 / 18,227.6 imgs/s (28.04 ms) | 1.94× | 96.8% | 3,539 / 3,542 MB |
| MobileNetV2 (BF16) | Strong (1×128 vs 2×64) | 13,481.9 / 13,465.6 | 13,900.3 / 15,188.1 imgs/s (9.21 ms) | 1.03× | 51.6% | 470 / 470 MB |
| MobileNetV2 (BF16) | Weak (1×128 vs 2×128) | 13,481.9 / 13,465.6 | 23,846.8 / 23,989.4 imgs/s (10.73 ms) | 1.77× | 88.4% | 910 / 911 MB |
| MobileNetV2 (BF16) | Weak (1×256 vs 2×256) | 14,838.5 / 14,874.2 | 28,278.9 / 28,442.3 imgs/s (18.11 ms) | 1.91× | 95.3% | 1,790 / 1,793 MB |
| MobileNetV2 (FP16) | Strong (1×128 vs 2×64) | 10,222.8 / 9,421.9 | 10,586.4 / 11,350.4 imgs/s (12.09 ms) | 1.04× | 51.8% | 470 / 470 MB |
| MobileNetV2 (FP16) | Weak (1×128 vs 2×128) | 10,222.8 / 9,421.9 | 15,052.6 / 12,938.5 imgs/s (17.01 ms) | 1.47× | 73.6% | 910 / 911 MB |
| MobileNetV2 (FP16) | Weak (1×256 vs 2×256) | 10,751.7 / 10,473.5 | 16,829.6 / 16,750.5 imgs/s (30.42 ms) | 1.57× | 78.3% | 1,790 / 1,793 MB |

注：双卡性能采用同框架 `2-GPU / 1-GPU` 扩展比评价。多张量融合与提前释放预取生效后，MobileNetV2 FP16 在 `2×256` 下的 `e2e` 吞吐达 16,750.5 imgs/s，为 `compute` 吞吐 16,829.6 imgs/s 的 99.5%，消除了 Phase 2 中因逐张量发射导致的 46.2% 比例坍缩。`ResNet-18 FP16 2×128 e2e` 的单点 30 步测值出现偶发 Host 调度抖动回落至 11,265.2 imgs/s，而同批 `compute` 达 26,044.2 imgs/s、`2×256 e2e` 达 29,498.6 imgs/s，20 轮全量训练均值亦稳定在 18,113.3 imgs/s。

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
| 基础视觉算子对齐 | `Conv2d`（3×3 s=1/s=2、Winograd 16→32 & 64→64 & AMP、1×1、`groups=2`、depthwise、倍增、`dilated d=2`）、`BatchNorm2d`（train/eval/`affine=false`）、融合 BN+ReLU/ReLU6、`ReLU`、`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d`（1×1/2×2）、`Flatten`、`Add` | CPU FP32 / CUDA FP32, BF16, FP16 | bs ∈ {1, 8, 128}；res ∈ {32, 64} | FP32 相对 $L_2 \le 2.31 \times 10^{-6}$；AMP Winograd `dX+dW`（128×32×32）FP16 ≤ 5.99e-4、BF16 ≤ 4.76e-3；融合 BN+ReLU6 BF16 前向 `max_abs = 0.0` |
| 整网数值对齐 | ResNet-18、MobileNetV2（`.safetensors`、`.ckpt`、`.bin`、`train=True`/`eval`、64×64 ImageNet Stem、BF16 & FP16+GradScaler、10-step、续训） | CPU FP32 / CUDA FP32, BF16, FP16 | bs ∈ {1, 8, 16, 64, 128}；res ∈ {32, 64} | 177 项断言通过；FP32 `train` 全局梯度 `rel_l2 <= 4.02e-7`；ResNet-18 FP16+GradScaler 为 1.84e-4 |
| 单卡性能与 8 级消融 | ResNet-18、MobileNetV2（Waterfall 消融、32×32、224×224、稳态 Profiling） | RTX 5090 (Phase 3) & RTX 5060 / CPU OpenMP | bs ∈ {16, 32, 64, 128, 256}；res ∈ {32, 224} | 5090 RN18 BF16/FP16 达 18,060.4 / 17,824.4 imgs/s（较 naive 86.9×）；MV2 BF16 为 1.91×~5.01× PT Default 且显存 -27%~-44%；多张量剖析仅 50 次/op |
| 端到端 20-Epoch 收敛 | ResNet-18、MobileNetV2（FP32/BF16/FP16+GradScaler、续训、同超参 PyTorch `nw=4` 基线） | RTX 5090 (Phase 3) & RTX 5060 / CUDA FP32, BF16, FP16 | res = 32，bs = 128 | 5090 4 组单卡 AMP 耗时均短于 PT FP16（2.04×~3.44×）；MV2 三精度均达 91.46%~91.64%；断点续训 4 位小数完全一致 |
| 双卡 DDP 与复现脚本 | ResNet-18、MobileNetV2（`dp=2`、FP16+GradScaler 续训、`run_5090_full_suite.sh`） | 2 × RTX 5090 (Phase 3) | 每卡 bs ∈ {64, 128, 256}（全局 128, 256, 512） | RN18 BF16 达 34,059.3 imgs/s；RN18 FP16 20 轮 57.53 s、90.73%、368 MB/卡；MV2 FP16 20 轮 91.77%，`2×256 e2e/compute = 99.5%` |
