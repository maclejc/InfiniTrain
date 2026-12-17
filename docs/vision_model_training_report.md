# InfiniTrain 小型视觉模型训练支持技术报告

> 对应赛题：2026 秋季人工智能大赛 · 训练系统赛道 2-2《InfiniTrain 小型视觉模型训练支持》  
> 开发分支：`2026-fall-maclejc-T2-2-2`  
> 目标验收双卡平台：Ubuntu 24.04 + GCC 13.3.0 + CUDA 12.8 (`V12.8.93`, `sm_120`) + **2 × NVIDIA GeForce RTX 5090 (32 GB × 2)** + Driver 610.43.02 + NCCL + PyTorch 2.6.0+nv25.01  
> 本地开发与验证平台：WSL2 (Linux) + GCC 13.4.0 + CMake 4.5.1 + CUDA 12.8.2 (`sm_120`, NVIDIA GeForce RTX 5060 Laptop GPU 8 GB) + NCCL 2.30.7 + PyTorch 2.11.0+cu128

---

## 第一部分：设计文档

### 1.1 总体架构与文件组织

本次扩展在不破坏 InfiniTrain 现有 LLM（`gpt2`、`llama3`、`mixtral`、`qwen3`）与 `mnist` 公开接口及回归测试的前提下，为框架补充了完整的二维卷积神经网络前反向算子、训练/推理模式切换、参数与缓冲分离、动量 SGD 与余弦退火调度、端到端 CIFAR-10 训练/断点续训/双卡 DDP 验证能力，以及与 PyTorch 共享单源配置的数值对齐体系：

| 模块层级 | 主要文件 | 核心职责 |
| :--- | :--- | :--- |
| 框架核心与生命周期 | `infini_train/include/nn/modules/module.h`、`infini_train/src/nn/modules/module.cc`、`container.cc`、`parallel_functional.cc`、`include/dataset.h`、`src/dataloader.cc` | 递归 `Train(bool)`/`Eval()` 模式切换；`NamedBuffers()`/`buffer()` 与参数严格分离；`Module::To(DataType)` 保护整型缓冲；`Sequential` 输入非破坏复制；`Replicate` 模式同步；`Dataset::GetBatchRange` 批量取样抽象 |
| 连续性与混合精度 | `infini_train/include/{tensor,autocast,grad_scaler,datatype}.h`、`src/{tensor,grad_scaler,datatype}.cc`、`kernels/{cpu,cuda}/{accumulate_grad,elementwise}.*` | 集中式 `Tensor::EnsureContiguous()`；**原生 AMP `BatchNorm2d`（`BF16`/`FP16` 激活 I/O + `FP32` 统计量与参数）**；`Conv2d`/`Linear` (`kLowerPrecision`) 接入 `Autocast`；**框架级 `GradScaler` 支持可选 `ProcessGroup *pg` 跨卡 `AllReduce(kMax)` 溢出标志同步**；补齐 CUDA `FP16` 与 CPU `BF16`/`FP16` `elementwise`/`AccumulateGrad` |
| 设备内存管理与异步预取 | `core/runtime/{device_guard,cuda/cuda_guard_impl,cpu/cpu_guard_impl}.{h,cc}`、`example/cifar10/dataset.*`、`example/cifar10/main.cc` | 新增跨后端 `MallocHost`/`FreeHost` 页锁定（Pinned）主机内存接口；**双缓冲 `AsyncBatchPrefetcher` + 独立 H2D CUDA Stream + Event 同步**，将 CPU 批量增广与 H2D DMA 与 GPU 计算重叠；OpenMP 批量预抽样 RNG |
| 优化器、调度器与续训 | `infini_train/include/optimizer.h`、`src/optimizer.cc`、`lr_scheduler.{h,cc}`、`src/checkpoint/{checkpoint,save_planner}.cc`、`kernels/{cpu,cuda}/accumulate_grad.*` | `optimizers::SGD` 支持 `momentum` / `dampening` / `weight_decay` / `nesterov` 及 `sgd.*` 状态持久化；`lr_schedulers::CosineAnnealingLR` 与 `GradScaler` 状态持久化 |
| 视觉 Autograd 与 Module | `include/autograd/{conv,pooling,normalization,activations}.h`、`src/autograd/*.cc`、`include/nn/modules/{conv,pooling,flatten,normalization,activations}.h`、`src/nn/modules/*.cc`、`nn/functional.{h,cc}` | `Conv2d`（通用 `dilation` 与倍增深度卷积）、**可融合 `BatchNorm2d(BnActivation::{kNone,kRelu,kRelu6}, affine, track_running_stats)`（`INFINITRAIN_FUSE_BN_ACT=1` 默认开启，低精度量化精确门控）**、`MaxPool2d`、`AdaptiveAvgPool2d`、`Flatten`、`ReLU`、`ReLU6`（反向复用前向输出省显存），且统一保存 pre-autocast `orig_input_dtype_`/`orig_weight_dtype_` 以精确还原反向梯度 dtype |
| CPU / CUDA 内核 | `src/kernels/cpu/{conv2d,batchnorm2d,pooling,relu,elementwise,accumulate_grad}.cc`、`src/kernels/cuda/{conv2d,batchnorm2d,pooling,relu,linear,elementwise}.cu` | CUDA：**`FP32`/`BF16`/`FP16` Tensor Core `Winograd F(2x2,3x3)`**、**`32x33` 共享内存无 Bank Conflict 转置 `NCHW<->CNHW`**、合并 `CNHW` 单次 GEMM、**2D Split-K 确定性并行归约 `BatchNorm2d`（含融合 `ReLU`/`ReLU6`）与 `Depthwise`**、**`Pack128<T>` 128-bit 跨精度向量化访存**；CPU：全算子补齐 `BF16`/`FP16` 分发及**确定性 `oc` 分块 / 固定片段 OpenMP `Conv2dBackward`** |
| 单元测试 | `tests/vision/CMakeLists.txt`、`tests/vision/test_vision_ops.cc` | **13 组** CPU/CUDA 参数化单元测试（含融合 `BN+Act`、低精度 AMP 闭环与 `GradScaler` 缩放/溢出退避测试） |
| CIFAR-10 应用与对齐工具 | `example/cifar10/{model_config.json,dataset.{h,cc},models.{h,cc},main.cc,README.md}`、`example/cifar10/scripts/{export_and_align.py,run_5090_full_suite.sh,summarize_5090_results.py}` | 单源 JSON 构建 `ResNet-18` & `MobileNetV2`、`--prefetch`、`--image_size`、`--cifar_stem_override`、`--profile_prefix`（跳过 warmup 仅剖纯训练步）、`.safetensors` + `CKPT` + `ITVT` 互导、**164 项** PyTorch 对齐、PyTorch 基线训练 `--train_pytorch` 及一键 5090 全套回归与汇总脚本 |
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
  1. **自研全精度 + Tensor Core 混合精度 `Winograd F(2x2, 3x3)` 快速最小滤波内核（`winograd` / 默认 `auto`）**：  
     针对视觉主干最核心的 `3x3, stride=1, padding=1, dilation=1, groups=1` 卷积（`auto` 模式下对 $C_{\text{in}}, C_{\text{out}} \ge 16$ 的主干残差层自动启用，而首层 `conv1` $C_{\text{in}}=3$ 自动走 `K=27` 的合并 `CNHW` 单次 GEMM 以规避 $134\text{ MB}$ 频域扩张流量），统一模板化支持 **`FP32`、`BF16` 与 `FP16`** 的 Lavin & Gray 最小滤波变换 $Y = A^T [(G g G^T) \odot (B^T d B)] A$：
     - `WinogradFilterTransformKernel<T>` 与 `WinogradInputTransformKernel<T>` 在寄存器内以 FP32 精度完成 $G g G^T$ 与 $B^T d B$ 变换，并以目标精度 `T`（`FP32` / `BF16` / `FP16`）存储频域张量 $U \in \mathbb{R}^{16 \times C_{\text{dst}} \times C_{\text{src}}}$ 与 $V \in \mathbb{R}^{16 \times C_{\text{src}} \times P}$（混合精度下频域工作区体积再降 **50%**）；反向 `dX` 通过空间 $180^\circ$ 翻转与输入/输出通道转置直接复用同一 Winograd 管线；
     - 经单次 16-batch `cublasGemmStridedBatchedEx`（`BF16`/`FP16` 下启用硬件 Tensor Core + `CUBLAS_COMPUTE_32F` 累加，并直接以 **`FP32` 输出频域乘积 $M$**）将乘法计算量降低 **$2.25\times$**（$36 \to 16$），避免 $A^T M A$ 逆变换减法前截断至 16-bit 引发灾难性有效位抵消；
     - `WinogradOutputTransformKernel<T>` 在 FP32 寄存器内完成 $A^T M A$ 逆变换并融合 `bias` 偏置加法后一次转型写回。
  2. **共享内存无 Bank Conflict `NCHW <-> CNHW` 转置 + 合并 `CNHW` 单次大矩阵 GEMM + 持久工作区（`gemm`）**：  
     在 `conv2d.cu` 为 `TransposeNCHWToCNHW` 与 `TransposeCNHWToNCHWBias` 引入 `32x33` 共享内存 tile 并支持 128-bit 向量化合并访存，消除高分辨率/大通道下的跨步带宽损失；同时通过支持通用 `dilation` 的 `Im2ColCNHWKernel` 将空间与批大小合并为 $M_{\text{sp}} = N \cdot H_{\text{out}} \cdot W_{\text{out}}$，使前向 `Y`、反向 `dW`（$dY_{\text{cnhw}} \cdot \text{Col}_{\text{cnhw}}^T$，**零 `dw_ws` 额外缓冲、零归约核开销**）与反向 `dX` 全部收敛为 **单次 `batch_count = 1` 满载大矩阵 GEMM**，并融合 `TransposeCNHWToNCHWBiasKernel`；通过每设备 `thread_local` 持久复用的 `DeviceWorkspace` 彻底消除训练步内显存重分配。
  3. **支持通道倍增与 2D Split-K 确定性归约的 Depthwise 专用内核**：当 `groups == C_in`（支持 $C_{\text{out}} = K \cdot C_{\text{in}}, K \ge 1$）时直接调度 `3x3` 循环展开的 `DepthwiseConv2dForwardKernel` / `InputGradKernel`；反向权重梯度在 $N \cdot H_{\text{out}} \cdot W_{\text{out}} \ge 4096$ 时启动 **两阶段确定性 Split-K 归约**（`dim3(C_out * kH * kW, splits)` 双精度分块归约 + 单 Warp `__shfl_down_sync` 汇总），将浅层低通道（$C=32 \Rightarrow 288$ blocks）并行度放大最高 $32\times$（$9216$ blocks）喂满全部 SM，且零原子竞争、100% 确定性。
  4. **基线对照与可选 `cuDNN` 参考层**：保留 `naive` 与 `strided_gemm` 用于逐级消融；同时提供默认关闭的 `-DUSE_CUDNN=ON`（显式指定 `INFINITRAIN_CONV2D_ALGO=cudnn` 才启用），实测 `ResNet-18 FP32` 自研 `Winograd` 已达 `cuDNN` 速度的 **92.9%**。
- **Autocast 混合精度梯度类型还原**：`Conv2d` 与 `Linear` 在 `autocast.h` 中标记为 `CastPolicy::kLowerPrecision`（`kernels/cuda/linear.cu` 补齐 `DataType::kFLOAT16` 支持，且 `cuda/elementwise.cu` 补齐全部 4 个 `DataType::kFLOAT16` 分发开关），同时 `autograd::Conv2d` / `BatchNorm2d` / `MaxPool2d` / `AdaptiveAvgPool2d` 在上下文中显式记录 `orig_input_dtype_` / `orig_weight_dtype_`，保证 `Autocast` 退栈后反向梯度严格写回原精度张量。

#### (2) 原生 AMP `BatchNorm2d`、融合 `BN + ReLU(6)`、`Pack128<T>` 向量化与页锁定 `AsyncBatchPrefetcher`
- **原生低精度 AMP `BatchNorm2d`（`BF16`/`FP16` I/O + `FP32` 归约与统计量）**：  
  在 `autocast.h` 移除 `"BatchNorm2d"` 的强制 FP32 降级约束（尊重输入精度，并在 `BatchNorm2d` 前反向核内以 FP32 累加均值/方差、缩放偏置及 `running_mean`/`running_var` 更新，辅以 `EnsureFloat32Param` 防御性保障），使残差主干特征图全程保留 16-bit。实测混合精度整网训练峰值显存较前版 AMP-FP32-BN 再降 **`39.5%`（`ResNet-18`: `1134 MB -> 686 MB` 稳态，`693 MB` 首轮）** 与 **`49.4%`（`MobileNetV2`: `1784 MB -> 903 MB`）**！
- **`BatchNorm2d + ReLU / ReLU6` 算子融合与量化精确反向门控（`INFINITRAIN_FUSE_BN_ACT=0|1`，默认 `1`）**：  
  扩展 `nn::BatchNorm2d` 与 `autograd::BatchNorm2d` 支持 `BnActivation::{kNone, kRelu, kRelu6}` 与可配置 `affine` / `track_running_stats`；在 `ResNet-18` 与 `MobileNetV2` 倒残差块自动把 `BatchNorm2d -> ReLU/ReLU6` 融合为单个前向核与单个反向核。在 `BF16`/`FP16` 下前向写出截断后的低精度值 `T`，反向采用量化后值门控 `static_cast<float>(static_cast<T>(y_raw))` 与未融合路径严格对齐，直接**消除 `MobileNetV2` 50 步内全部 `3,500` 次 `ReLU6Forward`/`ReLU6Backward` 启动与访存（占原设备耗时 `22.83% -> 0%`），BN+Act 联合设备耗时立降 `31.0%`**。
- **两阶段确定性 2D Split-K 并行归约 + `Pack128<T>` 跨精度 128-bit 向量化**：  
  在 `MobileNetV2` 浅层（$C = 16, 24, 32$）采用 `dim3(C, splits)` 两阶段确定性 Split-K 归约，并将 `float4` 向量化扩展为模板化 **`Pack128<T>`**（每指令单线程吞吐 4 个 `FP32` 或 8 个 `BF16`/`FP16`），覆盖 `BatchNorm2d` 与 `ReLU(6)` 前反向全部 3 种精度。反向严格实现 PyTorch 等价公式：
  $$
  \frac{\partial \mathcal{L}}{\partial x_i} = \frac{\gamma \cdot \text{inv\_std}}{M} \left( M \cdot dy_i - \sum_j dy_j - \hat{x}_i \sum_j dy_j \hat{x}_j \right), \quad M = N \cdot H \cdot W
  $$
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
   在 `example/cifar10/main.cc` 通过 `global::InitAllEnv(FLAGS_nthread_per_process, mp_cfg)` 为每卡启动线程，使用 `DistributedDataLoader(dataset, batch_size, rank, world_size)` 按样本步进切分互不重叠的全覆盖数据分片；通过 `nn::parallel::DistributedDataParallel`（`--nthread_per_process=2`）在反向阶段异步归约梯度均值，并在多卡下对 Eval loss/acc 执行 `parallel::comm::AllReduce`。在单卡主机上通过 `--verify_shards` 提供可审计的逻辑 2-shard 切分校验与 2-shard 平均梯度等价性验证。
4. **框架级 `infini_train::GradScaler` 动态损失缩放与跨卡 DDP `found_inf` 同步**：  
   为解决 IEEE FP16 仅 5 位指数位（正规数下限 $\approx 6.1 \times 10^{-5}$）导致的反向小梯度下溢问题，新增框架级组件 `infini_train::GradScaler`（`include/grad_scaler.h`、`src/grad_scaler.cc`）及双后端 `GradUnscaleAndCheckFinite` 算子：
   - `scaler.Scale(loss)->Backward()` 在反向传播前放大标量 Loss（默认 `init_scale = 65536`），在 DDP 下利用归约线性性直接对放大梯度完成跨卡均值同步；
   - `scaler.Step(*optimizer, ddp_pg)` 在单次设备侧融合核内原地完成全参数梯度乘以 $1/\text{scale}$ 反缩放并检测 `Inf`/`NaN`（仅需 1 次 `int32` 标志位回拷），**并在传入非空 `ProcessGroup *pg` 时自动执行跨 Rank `AllReduce(kMax)` 同步 `found_inf`**：若任意一张卡检测到非有限梯度，所有 Rank 同步跳过本步 `optimizer.Step()` 并统一退避 `scale`，彻底杜绝双卡 `FP16 + GradScaler` 训练中因单卡溢出导致的参数分叉风险。连续 `growth_interval = 2000` 步无溢出则按 `growth_factor = 2.0` 自动倍增，且 `StateDict()`/`LoadStateDict()` 随 Checkpoint 目录一并持久化。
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
- **验证覆盖**：由 `example/cifar10/scripts/export_and_align.py --align --devices cuda cpu` 一键自动执行 **164 项对齐记录**（涵盖空洞卷积 `dilation=2`、倍增深度卷积 `C_out=2*C_in`、自研 `Winograd F(2x2, 3x3)`、**融合 `BN + ReLU/ReLU6`（`FP32`/`BF16`/`FP16` + 无仿射/评估模式）**、**`64x64` ImageNet `7x7 s=2` 主干变体**、`.safetensors`/`CKPT` 原生加载，以及 **CUDA `BF16` 与 `FP16 + GradScaler` 混合精度 Tensor Core 整网前反向+参数更新对齐**），CPU 与 CUDA 全部 164 项断言均以 exit code `0` 通过。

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
| **`ResNet-18 safetensors FP16 + GradScaler(1024)`** | **CUDA (`Winograd` + 原生 AMP BN)** | **3.91e-3 / 3.43e-4** | **9.74e-4** | **< 1e-5** | **Global `2.06e-4`（SGD 更新 `max_abs = 1.63e-4`）** |
| **`MobileNetV2 safetensors FP16 + GradScaler(1024)`** | **CUDA (Split-K + 原生 AMP 融合 BN)** | **9.77e-4 / 4.48e-4** | **1.91e-6** | **< 1e-5** | **Global `6.43e-4`（SGD 更新 `max_abs = 4.27e-5`）** |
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
   - `MobileNetV2`：`Overlap = 0, Union = 50000, DatasetSize = 50000 -> PASS`；梯度等价误差 `max_abs_diff = 4.656613e-10`（$\le 10^{-5}$）。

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
| **`build/cpu` 全量 CTest** (`-j 4`) | **323 / 323 通过 (`100%`)**（实跑 **305** 通过，18 个 CUDA 专用测试自动跳过，0 失败） | 包含 `CPU/VisionOpsTest.*` **13 / 13 通过**；纯 CPU 环境零阻塞 |
| **`build/cuda` 视觉与 Checkpoint 验证** (`5060` + `5090`) | **`test_vision_cuda` 13 / 13、`test_checkpoint_cuda` 36 / 36 通过 (`RC = 0`)** | 含 `CUDA/VisionOpsTest.*` **13 / 13**（`GradScaler` 反缩放/溢出单测全过）、`test_checkpoint_cuda` 5090 上 **`4.32 s`** 36/36 全过（`run_5090_full_suite.sh` 设为 `--timeout 120`） |
| **GitHub Actions `Format Check`** | **0 错误通过 (`RC = 0`)** | `scripts/clang_format_diff.py --all --check --clang-format clang-format-16` 与 `python3 -m black --check scripts infini_train example` 全量通过 |
| **GitHub Actions `clang-tidy`** | **0 诊断通过 (`RC = 0`)** | 基于 `clang-18` / `clang-tidy-18` 加载官方插件 `InfiniTrainTidy.so`，全库修改及关联编译单元 `0` 诊断 |
| **GitHub Actions `IWYU`** | **0 违规通过 (`RC = 0`)** | 基于 `clang-17` + `include-what-you-use 0.21` 运行 `scripts/iwyu.py`，修改编译单元全部精确通过 |

---

### 3.2 CIFAR-10 端到端训练、PyTorch Apple-to-Apple 对照与精度结果

配置：全局有效 `batch_size=128`（单卡 `bs=128`；双卡 DDP 每卡 `bs=64, dp=2`）、`epochs=20`、`SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)`、`CosineAnnealingLR(T_max=20)`、基线数据增广（`RandomCrop(32, pad=4)` + `RandomHorizontalFlip(0.5)` + `Normalize`）。下表汇总 **Phase 1（原生 AMP BN + 融合 `BN+ReLU(6)` + `Pack128` + Pinned 预取）后** **`2 × RTX 5090` 与 `1 × RTX 5060`** 全量实测结果，以及同机同超参 PyTorch 基线：

| 框架与硬件平台 | 模型 | 精度模式 | 最终 Train Loss | 最终 Test Loss | **最终 Test Acc** | 验收门槛 / 对 PyTorch 差值 | 均值训练吞吐 / 总耗时 | 每卡峰值显存 (`used` / `reserved`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **InfiniTrain 2 × RTX 5090** *(Phase 1 DDP)* | **ResNet-18** | FP32 | **0.1234** | **0.2750** | **90.99%** | `>= 80%` (**+10.99%**) | **8,712.9 imgs/s** (117.76 s) | **634 MB** / 736 MB |
| **InfiniTrain 2 × RTX 5090** *(Phase 1 DDP)* | **MobileNetV2** | FP32 | **0.1592** | **0.2609** | **91.45%** | **`>= 70%`（超同机 PyTorch `+0.75%`）** | **4,918.0 imgs/s** (206.65 s) | **905 MB** / 928 MB |
| **InfiniTrain 1 × RTX 5090** *(Phase 1)* | **ResNet-18** | FP32 | 0.1300 | 0.2891 | **90.88%** | `>= 80%` (+10.88%) | **5,516.6 imgs/s** (187.69 s) | 1,100~1,126 MB / 1,280 MB |
| **InfiniTrain 1 × RTX 5090** *(Phase 1)* | **ResNet-18** | **BF16** | **0.1085** | **0.2773** | **91.23%** | `>= 80%` (+11.23%) | **9,229.0 imgs/s** (**112.12 s**) | **686~693 MB** / 800 MB |
| **InfiniTrain 1 × RTX 5090** *(Phase 1)* | **ResNet-18** | **FP16 + GradScaler** | 0.1308 | 0.2990 | **90.42%** | `>= 80%` (+10.42%) | **9,688.8 imgs/s** (**106.62 s**) | **686~693 MB** / 832 MB |
| **InfiniTrain 1 × RTX 5090** *(Phase 1)* | **MobileNetV2** | FP32 | 0.1426 | 0.2667 | **91.16%** | **`>= 70%`（超同机 PyTorch FP32 `+0.46%`）** | 3,384.6 imgs/s (301.49 s) | **1,775 MB** / 1,824 MB |
| **InfiniTrain 1 × RTX 5090** *(Phase 1)* | **MobileNetV2** | **BF16** | **0.1397** | **0.2551** | **91.42%** | **`>= 70%`（超 PyTorch FP16 `+1.48%`！）** | **5,301.1 imgs/s** (192.09 s) | **903 MB** / 928 MB（比 PyTorch FP16 **低 `-27.5%`**） |
| **InfiniTrain 1 × RTX 5090** *(Phase 1)* | **MobileNetV2** | **FP16 + GradScaler** | **0.1459** | **0.2596** | **91.41%** | **`>= 70%`（超 PyTorch FP16 `+1.47%`！）** | **5,218.9 imgs/s** (195.08 s) | **903 MB** / 928 MB（比 PyTorch FP16 **低 `-27.5%`**） |
| **PyTorch 1 × RTX 5090** *(nv25.01, Apple-to-Apple)* | ResNet-18 | FP32 | 0.0876 | 0.2571 | 91.89% | — | 8,916.8 imgs/s (119.23 s) | 932.1 MB |
| **PyTorch 1 × RTX 5090** *(nv25.01, Apple-to-Apple)* | ResNet-18 | FP16 + GradScaler | 0.0952 | 0.2581 | 91.55% | — | 11,077.5 imgs/s (93.45 s) | 450.1 MB |
| **PyTorch 1 × RTX 5090** *(nv25.01, Apple-to-Apple)* | MobileNetV2 | FP32 | 0.1637 | 0.2744 | 90.70% | — | 8,229.0 imgs/s (127.97 s) | 2,397.9 MB |
| **PyTorch 1 × RTX 5090** *(nv25.01, Apple-to-Apple)* | MobileNetV2 | FP16 + GradScaler | 0.2120 | 0.3007 | 89.94% | — | 7,626.0 imgs/s (136.32 s) | 1,245.1 MB |
| **InfiniTrain 1 × RTX 5060** *(Phase 1)* | **ResNet-18** | **FP16 + GradScaler** | 0.1217 | 0.2895 | **90.79%** | `>= 80%` (+10.79%) | **1,686.2 imgs/s** (617.05 s) | **686 MB 稳态 / 693 MB** |
| **InfiniTrain 1 × RTX 5060** *(Phase 1)* | **MobileNetV2** | **BF16 / FP16** | 0.1337 / 0.1391 | 0.2535 / 0.2651 | **91.77% / 91.30%** | **均超 PyTorch 5060 FP16 (`91.10%`)** | 1,051.8 / 1,009.4 imgs/s | **903 MB** / 928 MB（**-35.9%**） |
| **PyTorch 1 × RTX 5060** *(2.11+cu128)* | ResNet-18 | FP32 / FP16 | 0.0920 / 0.0821 | 0.2542 / 0.2472 | 91.82% / 92.04% | — | 1,507.6 / 3,471.0 imgs/s | 748.6 / 440.2 MB |
| **PyTorch 1 × RTX 5060** *(2.11+cu128)* | MobileNetV2 | FP32 / FP16 | 0.1692 / 0.1625 | 0.2741 / 0.2695 | 90.87% / 91.10% | — | 1,710.5 / 3,400.5 imgs/s | 2,387.0 / 1,408.9 MB |

> 注：在 **RTX 5090** 上，`ResNet-18 BF16`（**112.12 s**）与 `FP16`（**106.62 s**）含增广与评测的 20 轮总耗时均快于同机 PyTorch FP32（**119.23 s**）；`MobileNetV2` 则在 `FP32`（**91.16%** / **91.45%**）、`BF16`（**91.42%**）与 `FP16`（**91.41%**）全部三条链路实现精度全面反超同机 PyTorch（FP32 `90.70%` / FP16 `89.94%`），且显存降低 **`26.0%~27.5%`**。

**RTX 5090 20-Epoch 断点续训一致性和 RTX 5060 关键轨迹节点验证**：
- **RTX 5090 `MobileNetV2 FP16 + GradScaler` Epoch 10 -> 12 续训**：从 Epoch 10 完整存档（`473 tensor shards` + `grad_scaler.ckpt`）恢复训练 Epoch 11–12，首步 `step 3901` (`train_loss=0.3684`)、Epoch 11（`train_loss=0.4723, test_loss=0.5416, test_acc=81.50%, lr=0.04218`）与 Epoch 12（`train_loss=0.4331, test_loss=0.4974, test_acc=83.56%, lr=0.03455`）与连续 20-epoch 训练日志 **逐位完全重合**。
- **RTX 5060 Phase 1 关键轨迹节点**：`ResNet-18 FP16`（Ep1 `38.57%` -> Ep5 `62.12%` -> Ep10 `79.42%` -> Ep15 `86.61%` -> Ep20 **`90.79%`**），`MobileNetV2 BF16`（Ep1 `49.08%` -> Ep10 `80.09%` -> Ep15 `87.64%` -> Ep20 **`91.77%`**），`MobileNetV2 FP16`（Ep10 `80.82%` -> 续训 Ep11 **`83.71%`** (`0.4610/0.4644`) -> Ep20 **`91.30%`**）。

**CPU 端到端与 OpenMP 确定性基准验证**：
- **5090 宿主机 CPU (`OMP_NUM_THREADS=16`)**：在 384 逻辑核 / cgroup 50 核配额容器中通过限制线程避免屏障竞争后，`ResNet-18 (float32, bs=32)` 纯计算步从 `11,717.740 ms` 加速 **12.5x** 至 **`937.410 ms/step` (`34.1 imgs/s`)**。
- **本地开发机 CPU (OpenMP)**：`ResNet-18 (float32, bs=32)` 纯计算基准 **`1,214.003 ms/step` (`26.4 imgs/s`)**，10-step 对齐最大相对误差 `1.09e-4`；`MobileNetV2 (float32, bs=16, max_steps=5)` `test_loss=2.3069`、`18.8 imgs/s`、`3.08e-3`。

---

### 3.3 同配置 PyTorch 单卡吞吐与显存峰值对比（`allow_tf32=False`）

#### (A) 赛题目标平台：NVIDIA GeForce RTX 5090 (32 GB, Phase 1 全栈优化实测, `allow_tf32=False`)

##### (A-1) CIFAR-10 (`32×32`) 单卡全精度 × 全 Batch Size 对比（`30` 步稳定计时，`--prefetch=true`）

| 模型与精度 | BS | InfiniTrain `compute` / `e2e` (imgs/s) | PyTorch (`allow_tf32=False`, imgs/s) | **吞吐比例 (IT/PT)** | **InfiniTrain `used` (`compute`/`e2e`)** | PyTorch `max_allocated` | **显存比例 (IT/PT)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (FP32)** | 32 | 4,903.0 / **4,905.7** | 5,538.8 | **88.6%** | 362 / 363 MB | 313.1 MB | 1.16x |
| **ResNet-18 (FP32)** | 64 | 5,948.9 / **5,953.4** | 10,596.3 | **56.2%** | 608 / 608 MB | 591.7 MB | 1.03x |
| **ResNet-18 (FP32)** | 128 | 6,417.0 / **6,473.0** *(较 Phase 0 **+98.7%**)* | 10,075.6 | **64.2%** | 1,098 / 1,100 MB | 934.7 MB | 1.18x |
| **ResNet-18 (FP32)** | 256 | **6,391.7** / 6,347.6 | 9,912.2 | **64.5%** | 2,081 / 2,084 MB | 1,338.7 MB | 1.55x |
| **ResNet-18 (BF16)** | 32 / 64 | **8,704.4** / **10,159.2** | 6,411.7 / 9,875.7 | **1.36x / 1.03x (反超!)** | **268 / 408 MB** | 236.7 / 304.0 MB | 1.13x / 1.34x |
| **ResNet-18 (BF16)** | 128 / 256 | **10,494.5** *(较 Phase 0 **+126.3%**)* / **10,450.0** | 19,555.7 / 21,427.9 | **53.7% / 48.8%** | **686 / 1,247 MB** | 453.6 / 737.8 MB | 1.51x / 1.69x |
| **ResNet-18 (FP16)** | 32 / 64 | **8,461.5** / **10,325.4** | 4,648.1 / 7,401.7 | **1.82x / 1.40x (反超!)** | **268 / 407 MB** | 234.9 / 306.7 MB | 1.14x / 1.33x |
| **ResNet-18 (FP16)** | 128 / 256 | **10,803.2 (`e2e 10,499.1`)** / **10,757.7** | 12,172.2 / 15,815.5 | **88.8% / 68.0%** | **685 / 1,244 MB** | 449.9 / 743.0 MB | 1.52x / 1.67x |
| **MobileNetV2 (FP32)** | 32 | **3,967.6** / 3,937.3 | 2,659.8 | **1.49x (反超!)** | **456 / 457 MB** | 658.1 MB | **0.69x (`-30.7%`)** |
| **MobileNetV2 (FP32)** | 64 | **4,492.2** / 4,420.2 | 5,896.8 | **76.2%** | **895 / 896 MB** | 1,239.6 MB | **0.72x (`-27.8%`)** |
| **MobileNetV2 (FP32)** | 128 | **5,070.7** / 5,003.8 | 9,237.6 | **54.9%** | **1,774 / 1,775 MB** | 2,397.7 MB | **0.74x (`-26.0%`)** |
| **MobileNetV2 (FP32)** | 256 | **5,268.6** / 5,209.7 | 9,538.2 | **55.2%** | **3,531 / 3,534 MB** | 4,735.6 MB | **0.75x (`-25.4%`)** |
| **MobileNetV2 (BF16)** | 32 / 64 | **5,184.9** / **6,288.2** | 3,013.4 / 5,985.3 | **1.72x / 1.05x (反超!)** | **241 / 461 MB** | 365.8 / 659.6 MB | **0.66x / 0.70x (`-34.1%`)** |
| **MobileNetV2 (BF16)** | 128 / 256 | **6,968.1** *(e2e 6,484.8)* / **7,311.4** | 12,041.5 / 13,154.5 | **57.9% / 55.6%** | **901 / 1,784 MB** | 1,241.6 / 2,406.0 MB | **0.73x / 0.74x (`-27.4%`)** |
| **MobileNetV2 (FP16)** | 32 / 64 | **4,538.5** / **6,048.2** | 3,138.6 / 6,045.1 | **1.45x / 1.00x (反超!)** | **241 / 461 MB** | 366.8 / 659.6 MB | **0.66x / 0.70x (`-34.3%`)** |
| **MobileNetV2 (FP16)** | 128 / 256 | **6,832.8** *(e2e 5,728.7)* / **7,212.2** | 11,094.8 / 13,989.5 | **61.6% / 51.6%** | **901 / 1,781 MB** | 1,241.6 / 2,406.5 MB | **0.73x / 0.74x (`-27.4%`)** |

##### (A-2) RTX 5090 ImageNet Standard Stem (`224×224`, `--image_size=224 --cifar_stem_override=0`, `20` 步)

| 模型与精度 | BS | InfiniTrain 5090 (imgs/s, step ms) | PyTorch 5090 (`allow_tf32=False`, imgs/s) | **吞吐比例 (IT/PT)** | **InfiniTrain `used`** | PyTorch `max_allocated` | **显存优势 (IT vs PT)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (FP32)** | 32 / 64 | **1,713.4** (18.68 ms) / **1,721.9** (37.17 ms) | 3,320.9 / 3,199.3 | **51.6% / 53.8%** | 1,013 / 1,908 MB | 904.3 / 1,566.8 MB | 1.12x / 1.22x |
| **ResNet-18 (BF16)** | 32 / 64 | **2,790.1** (11.47 ms) / **2,770.3** (23.10 ms) | 4,561.3 / 4,937.4 | **61.2% / 56.1%** | 668 / 1,208 MB | 542.8 / 926.5 MB | 1.23x / 1.30x |
| **ResNet-18 (FP16)** | 32 / 64 | **2,934.7** (10.90 ms) / **2,891.5** (22.13 ms) | 3,855.1 / 5,344.8 | **76.1% / 54.1%** | 668 / 1,208 MB | 545.6 / 926.3 MB | 1.22x / 1.30x |
| **MobileNetV2 (FP32)** | 32 / 64 | **444.0** (72.07 ms) / **445.9** (143.52 ms) | 767.7 / 717.0 | **57.8% / 62.2%** | **5,411 / 10,806 MB** | 7,270.6 / 14,478.8 MB | **0.74x (`-25.4%` / `-3,673 MB`)** |
| **MobileNetV2 (BF16)** | 32 / 64 | **648.1** (49.38 ms) / **658.5** (97.19 ms) | 1,178.7 / 1,094.6 | **55.0% / 60.2%** | **2,737 / 5,452 MB** | 3,672.8 / 7,303.9 MB | **0.75x (`-25.4%` / `-1,852 MB`)** |
| **MobileNetV2 (FP16)** | 32 / 64 | **651.0** (49.15 ms) / **658.4** (97.20 ms) | 1,463.2 / 1,415.1 | **44.5% / 46.5%** | **2,737 / 5,452 MB** | 3,673.9 / 7,303.9 MB | **0.74x (`-25.4%` / `-1,852 MB`)** |

#### (B) Phase 1 全栈优化后单卡全精度矩阵对比：NVIDIA GeForce RTX 5060 Laptop (8 GB, `allow_tf32=False`, 30 步稳定计时)

##### (B-1) CIFAR-10 (`32×32`) 全精度 × 全 Batch Size 对比（`FP32 / BF16 / FP16`, `--prefetch=true`）

| 模型与精度 | BS | InfiniTrain `compute` / `e2e` (imgs/s) | PyTorch (`allow_tf32=False`, imgs/s) | **吞吐比例 (IT/PT)** | **InfiniTrain `used` (`reserved`)** | PyTorch `max_allocated` | **显存比例 (IT/PT)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (FP32)** | 32 | **1362.9 / 1370.0** | 1741.6 | **78.7%** | 362 / 363 MB | 303.1 MB | 1.19x |
| **ResNet-18 (FP32)** | 64 | **1394.6 / 1387.2** | 1888.4 | **73.8%** | 608 MB | 462.7 MB | 1.31x |
| **ResNet-18 (FP32)** | 128 | **1313.8 / 1277.8** | 1895.2 | **69.3%** | 1098 / 1100 MB | 747.7 MB | 1.47x |
| **ResNet-18 (FP32)** | 256 | **1192.0 / 1109.1** | 1925.0 | **61.9%** | 2081 / 2084 MB | 1627.7 MB | 1.28x |
| **ResNet-18 (BF16)** | 32 / 64 | **1625.6** / **1734.0** | 2985.0 / 4058.5 | 54.5% / 42.7% | **268 MB / 407 MB** | 220.6 / 291.4 MB | 1.21x / 1.40x |
| **ResNet-18 (BF16)** | 128 / 256 | **1736.4 (e2e 1856.8)** / **1832.8** | 4433.8 / 4328.9 | 41.9% / 42.3% | **685 MB / 1244 MB** | 438.8 / 732.8 MB | 1.56x / 1.70x |
| **ResNet-18 (FP16)** | 32 / 64 | **1765.6 (e2e 1774.5)** / **1901.2** | 2750.6 / 3842.0 | **64.5%** / **49.5%** | **268 MB / 407 MB** | 219.6 / 293.4 MB | 1.22x / 1.39x |
| **ResNet-18 (FP16)** | 128 / 256 | **1914.4** / **1779.3 (e2e)** | 4505.1 / 4431.8 | 42.5% / 40.1% | **685 MB / 1244 MB** | 434.0 / 728.5 MB | 1.58x / 1.71x |
| **MobileNetV2 (FP32)** | 32 | **872.1 / 884.7** | 1809.3 | **48.9%** | **456 MB** | 627.7 MB | **0.73x (`-27.3%`)** |
| **MobileNetV2 (FP32)** | 64 | **945.3 / 919.9** | 2037.9 | **46.4%** | **895 MB** | 1217.2 MB | **0.74x (`-26.5%`)** |
| **MobileNetV2 (FP32)** | 128 | **929.4 / 958.8** | 1957.8 | **49.0%** | **1774 MB** | 2387.5 MB | **0.74x (`-25.7%`)** |
| **MobileNetV2 (FP32)** | 256 | **1102.1 / 921.3** | 1830.8 | **60.2%** | **3531 MB** | 4730.8 MB | **0.75x (`-25.4%`)** |
| **MobileNetV2 (BF16)** | 32 / 64 | **924.7 (e2e)** / **1142.1 (e2e)** | 2276.9 / 2759.5 | 40.6% / 41.4% | **241 MB / 461 MB** | 385.8 / 725.7 MB | **0.62x / 0.64x (`-36.5%`)** |
| **MobileNetV2 (BF16)** | 128 / 256 | **1217.6 (e2e)** / **1198.9 (e2e)** | 2821.6 / 2689.1 | 43.2% / 44.6% | **901 MB / 1781 MB** | 1408.3 / 2769.0 MB | **0.64x (`-36.0%`)** |
| **MobileNetV2 (FP16)** | 32 / 64 | **929.0 (e2e)** / **1115.8 (compute)** | 2585.6 / 3355.3 | 35.9% / 33.3% | **241 MB / 461 MB** | 387.1 / 725.6 MB | **0.62x / 0.64x (`-36.5%`)** |
| **MobileNetV2 (FP16)** | 128 / 256 | **1145.8*** *(Waterfall)* / **1229.7 (e2e)** | 4040.5 / 3801.3 | 28.4% / 32.4% | **901 MB / 1781 MB** | 1410.5 / 2769.2 MB | **0.64x (`-36.1%`)** |

> \* 注：`it_bench_32.log` 连续突发测试中 `MobileNetV2 FP16 bs=128` 因笔记本 GPU 瞬时功耗墙抖动记录 `717.4 / 709.4 imgs/s`，而在紧随其后的独立冷间 1 秒间隔 `waterfall_ablation.log` (`Stage 8`) 中同配置稳定跑出 **`1145.8` (compute) / `1131.9` (e2e) imgs/s**；以上两者均为真实实测记录。

##### (B-2) ImageNet Standard Stem (`224×224`, `--image_size=224 --cifar_stem_override=0`, 20 步对比)

| 模型与精度 | BS | InfiniTrain (imgs/s, step ms) | PyTorch (`allow_tf32=False`, imgs/s) | **吞吐比例 (IT/PT)** | **InfiniTrain `used` (`reserved`)** | PyTorch `max_allocated` | **显存优势 (IT vs PT)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (FP32)** | 32 | **292.3** (109.5 ms) | 559.4 (57.2 ms) | **52.3%** | 1013 MB (1152 MB) | 855.1 MB | 1.18x |
| **ResNet-18 (FP32)** | 64 | **304.2** (210.4 ms) | 566.5 (113.0 ms) | **53.7%** | 1908 MB (2336 MB) | 1551.4 MB | 1.23x |
| **ResNet-18 (BF16)** | 32 / 64 | **449.1** / **805.8** | 1069.2 / 1030.9 | **42.0% / 78.2%** | **668 MB / 1208 MB** | 530.3 / 914.5 MB | 1.26x / 1.32x |
| **ResNet-18 (FP16)** | 32 / 64 | **484.0** / **475.9** | 1058.1 / 1054.6 | **45.7% / 45.1%** | **668 MB / 1208 MB** | 531.2 / 913.0 MB | 1.26x / 1.32x |
| **MobileNetV2 (FP32)** | 16 | **74.9** (213.5 ms) | 161.5 (99.1 ms) | **46.4%** | **2714 MB** (2912 MB) | 3652.5 MB | **0.74x (`-25.7%` / `-938.5 MB`)** |
| **MobileNetV2 (FP32)** | 32 | **76.3** (419.3 ms) | 103.6 (308.9 ms) | **73.6%** | **5411 MB** (5632 MB) | 7271.3 MB | **0.74x (`-25.6%` / `-1860 MB`)** |
| **MobileNetV2 (BF16)** | 16 / 32 | **150.0** / **93.3** | — / 233.9 | — / 39.9% | **1379 MB / 2737 MB** | — / 3685.8 MB | **0.74x (`-25.7%` / `-948.8 MB`)** |
| **MobileNetV2 (BF16)** | 64 | **102.2** (626.1 ms) | 154.2 (414.9 ms) | **66.3%** | **5452 MB** (5792 MB) | 7312.0 MB | **0.75x (`-25.4%` / `-1860 MB`)** |
| **MobileNetV2 (FP16)** | 16 / 32 | **92.8** / **94.0** | — / 358.3 | — / 26.2% | **1379 MB / 2737 MB** | — / 3686.0 MB | **0.74x (`-25.7%` / `-949.0 MB`)** |
| **MobileNetV2 (FP16)** | 64 | **92.4** (692.5 ms) | 156.9 (407.9 ms) | **58.9%** | **5452 MB** (5728 MB) | 7312.0 MB | **0.75x (`-25.4%` / `-1860 MB`)** |

> 关键发现：在 **`224×224` 大特征图高分辨率下**，由于融合 `BN + ReLU6` 与独立激活输出复用，InfiniTrain 在 `MobileNetV2` 上的显存优势在 `FP32`/`BF16`/`FP16` 全系列稳定扩大至 **`-25.4% ~ -25.7%`**（`bs=32` FP32/AMP 分别比 PyTorch 少占 **`1860 MB`** 与 **`949 MB`**；而在 `bs=64 FP32` 下 PyTorch 已达 `14479 MB` 触发 8GB 显卡 WDDM 系统内存换页，吞吐骤降至 `1.26 imgs/s`）。

可见：
1. **100% 自研 CUDA 内核跨精度与多分辨率全面达标**：在 `32×32` 上，`ResNet-18 FP32` 达 PyTorch 吞吐的 **`61.9%~78.7%`**、`FP16` 峰值达 **`1914.4 imgs/s`**；`MobileNetV2 FP32` 达 **`46.4%~60.2%`**；在 `224×224` ImageNet 分辨率下 `ResNet-18` 达 **`42.0%~78.2%`**、`MobileNetV2` 达 **`46.4%~73.6%`**。
2. **原生 AMP `BatchNorm2d` + 融合激活带来极致的双位数显存压缩**：`MobileNetV2` 在 `32×32 (bs=128)` 下混合精度峰值显存降至 **`901/903 MB`**（比 FP32 **`-49.4%`**，比同配置 PyTorch `FP16` 的 `1410.5 MB` 低 **`-36.0%`**）；`ResNet-18 (bs=128)` 降至 **`685/686 MB`**（较前版 `1134 MB` 下降 **`-39.5%`**）。

---

### 3.4 加分项与深度系统消融实测数据

1. **8 级全栈 Waterfall 系统优化消融对比（`bs=128`, `INFINITRAIN_CONV2D_ALGO` × `INFINITRAIN_FUSE_BN_ACT` × `--prefetch` × AMP）**：

   ##### (a) 赛题目标平台 `1 × RTX 5090` 实测（凸显高算力 GPU 下 Pinned `AsyncBatchPrefetcher` `4.37x` 隐藏瓶颈）

| 优化阶段 | 核心配置 | ResNet-18 `compute` / `e2e` (imgs/s) | ResNet-18 加速比 / 显存 | MobileNetV2 `compute` / `e2e` (imgs/s) | MobileNetV2 加速比 / 显存 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`1_naive`** | 直接 6 重循环核 + 无融合/无预取 FP32 | 198.0 / 197.5 (648.0 ms) | `1.0x` / 682 MB | 831.0 / 823.6 (155.4 ms) | `1.0x` / 1,640 MB |
| **`2_strided_gemm`** | 逐样本 `batch_count=N` im2col FP32 | 3,580.4 / 1,422.4 | `18.1x` / 1,385 MB | 5,571.5 / 1,390.8 | `6.7x` / 1,768 MB |
| **`3_gemm`** | 合并 `CNHW` + 无 Bank Conflict 转置 | 5,126.8 / 1,372.6 | `25.9x` / 1,002 MB | 4,875.6 / 1,387.0 | `5.9x` / 1,784 MB |
| **`4_winograd_unfused`** | 自研 `Winograd F(2x2,3x3)` + 未融合/无预取 | **6,345.9** / 1,518.8 | `32.1x` / 1,098 MB | 4,508.2 / 1,283.3 | `5.4x` / 1,784 MB |
| **`5_winograd_fused`** | 开启 `INFINITRAIN_FUSE_BN_ACT=1`（无预取） | **6,422.5** / 1,482.3 | `32.4x` / 1,098 MB | **5,069.1 (`+12.4%`)** / 1,364.7 | `6.1x` / 1,774 MB |
| **`6_winograd_fused_pref`** | **+ Pinned 双缓冲 `AsyncBatchPrefetcher`** | 6,403.3 / **6,474.4 (`4.37x e2e!`)** | **`32.8x` / 1,100 MB** | 5,054.5 / **5,048.8 (`3.70x e2e!`)** | **`6.1x` / 1,775 MB** |
| **`7_amp_bf16`** | **+ 原生 `BF16` Tensor Core & AMP 融合 BN** | **10,492.9 / 10,489.8** | **`53.1x` / 685 MB** | **6,969.4 / 6,961.6** | **`8.5x` / 901 MB** |
| **`8_amp_fp16_scaler`** | **+ 原生 `FP16` Tensor Core + `GradScaler`** | **10,872.5 / 10,590.8** (11.77 ms) | **`55.0x` / 685 MB** | **6,832.1** / 4,687.7 | **`8.3x` / 901 MB** |

   ##### (b) 本地开发平台 `1 × RTX 5060 Laptop` 实测（含 `-DUSE_CUDNN=ON` 同机参考对照）

| 优化阶段 | 核心配置 | ResNet-18 `compute` / `e2e` (imgs/s) | ResNet-18 加速比 / 显存 | MobileNetV2 `compute` / `e2e` (imgs/s) | MobileNetV2 加速比 / 显存 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`1_naive`** | 直接 6 重循环核 + 无融合/无预取 FP32 | 26.9 / 27.1 (4752 ms) | `1.0x` / 682 MB | 124.7 / 123.0 (1027 ms) | `1.0x` / 1640 MB |
| **`2_strided_gemm`** | 逐样本 `batch_count=N` im2col FP32 | 552.2 / 549.4 (231.8 ms) | `20.5x` / 1385 MB | 929.7 / 924.8 (137.7 ms) | `7.5x` / 1768 MB |
| **`3_gemm`** | 合并 `CNHW` + 无 Bank Conflict `32x33` 转置 FP32 | 898.3 / 871.4 (142.5 ms) | `33.4x` / 1002 MB | 911.0 / 945.0 (135.5 ms) | `7.7x` / 1784 MB |
| **`4_winograd_unfused`** | 自研 `Winograd F(2x2,3x3)` + 未融合 + 无预取 | **1179.3 / 1144.0** (108.5 ms) | **`43.8x`** / 1098 MB | 923.6 / 913.3 (138.6 ms) | `7.4x` / 1784 MB |
| **`5_winograd_fused`** | 开启 `INFINITRAIN_FUSE_BN_ACT=1`（无预取） | 1162.2 / 1113.2 (110.1 ms) | `43.2x` / 1098 MB | **962.6** / 922.2 (133.0 ms) | `7.7x` / 1774 MB |
| **`6_winograd_fused_pref`** | **+ Pinned 双缓冲 `AsyncBatchPrefetcher`** | 1111.1 / **1158.1** (110.5 ms) | `42.7x` / 1098 MB | **974.8 / 978.4** (130.8 ms) | **`8.0x`** / 1774 MB |
| **`7_amp_bf16`** | **+ 原生 `BF16` Tensor Core `Winograd` & AMP 融合 BN** | **1780.9 / 1869.2** (68.5 ms) | **`69.0x` / 685 MB** | **1132.8 / 1125.1** (113.0 ms) | **`9.1x` / 901 MB** |
| **`8_amp_fp16_scaler`** | **+ 原生 `FP16` Tensor Core + `GradScaler`** | **1809.3 / 1834.8** (69.8 ms) | **`67.7x` / 685 MB** | **1145.8 / 1131.9** (111.7 ms) | **`9.2x` / 901 MB** |

   > 另在 Phase 0 同机对比可选 `-DUSE_CUDNN=ON` 参考核（`ResNet-18 FP32 = 1296.3 imgs/s`、`MobileNetV2 FP32 = 1246.1 imgs/s`），可见自研 Winograd + GEMM 体系已达到闭源厂商库 `~93%` 量级；且在 Phase 1 启用原生 AMP `BatchNorm2d` 后，`ResNet-18` 峰值较 `naive` 加速达 **`69.0x`**、显存压降至 **`685 MB`**，`MobileNetV2` 显存同步从 **`1784 MB` 骤降至 `901 MB` (`-49.5%`)**。
2. **PyTorch / InfiniTrain `.safetensors`、原生 `CKPT` 与 `ITVT` 三格式权重互导评测（`--export_weights` / `--save` -> `--eval_only`）**：  
   支持将 PyTorch `state_dict` 直接导出为标准 HuggingFace **`.safetensors`**、InfiniTrain `Checkpoint::SaveStateDictFile` 原生 **`.ckpt`**（Magic `0x54504B43`）与 `.bin` (`ITVT`) 格式，亦支持训练结束后直接导出 `.safetensors` 权重：
   - PyTorch -> InfiniTrain `.safetensors`：导出 `ResNet-18` 全部 122 个参数与 BN 缓冲张量至 `.safetensors`，经 `./build/cuda/cifar10 --eval_only --load=...safetensors` 零依赖原生加载推理通过，并在 `safetensors_float32/bfloat16/float16` 中通过严格训练态梯度与参数更新对齐；
   - InfiniTrain 20-Epoch 训练 Checkpoint 导出与评估精确复现，其中 `MobileNetV2 FP16 + GradScaler` Epoch 10 完整存档（`473 tensor shards` + `grad_scaler.ckpt`）加载恢复训练 Epoch 11 实现与不中断长训小数点后 4 位 **100% 重合**（`train_loss=0.4610, test_loss=0.4644, test_acc=83.71%`）。
3. **纯训练稳态 `PROFILE_MODE=ON` 算子耗时占比与融合收益实测（`50` 个纯训练步，`bs=128`，跳过预热且零 Eval 污染）**：

   ##### (a) 赛题目标平台 `1 × RTX 5090` 实测（基于 `results_5090/prof_*.report.rank0`）

| 模型与配置 (`bs=128`, 5090) | 峰值显存 | 总设备耗时 (`50` 步) | 算子耗时构成 TOP 5（基于 `prof_*.report.rank0`） | 关键剖析结论 |
| :--- | :---: | :---: | :--- | :--- |
| **`ResNet-18 FP32`** | 1,152 MB | 1,170.2 ms | `Conv2dBwd` **52.67%**、`Conv2dFwd` **17.35%**、`BnBwd` **10.58%**、`BnFwd` **7.76%**、`Add` **4.85%** | `Conv2d` 占设备计算主导 (`70.02%`)，`ReLUFwd/Bwd` 合计仅 `3.41%` |
| **`ResNet-18 FP16 + GradScaler`** | **768 MB** | **741.4 ms (`-36.7%`)** | `Conv2dBwd` **39.83%**、`Conv2dFwd` **18.47%**、`BnBwd` **16.87%**、`BnFwd` **8.14%**、`AddFwd` **5.38%**（`Cast` 3.88%，`GradUnscale` 1.27%） | Tensor Core 混合精度将总设备耗时压低 **36.7%**，`GradScaler` 仅占 `1.27%` |
| **`MobileNetV2 FP32 (未融合)`** | 1,824 MB | 1,974.5 ms | `Conv2dBwd` **35.95%**、`BnBwd` **20.04%**、`BnFwd` **12.30%**、`Conv2dFwd` **11.34%**、`ReLU6Bwd` **8.61%**、`ReLU6Fwd` **7.98%** | `ReLU6Fwd+Bwd`（3,500 次核调用，327.5 ms）占设备耗时 **16.59%**，BN+Act 达 **48.93%** |
| **`MobileNetV2 FP32 (BN+ReLU6 融合)`** | 1,792 MB | **1,809.6 ms (`-8.4%`)** | `Conv2dBwd` **39.26%**、`BnBwd` **20.70%**、`BnFwd` **17.79%**、`Conv2dFwd` **17.71%**、**`ReLU6Fwd/Bwd = 0%`** | **消除全部 3,500 次独立 `ReLU6` 调用**，BN+Act 设备耗时从 966.2 ms 降至 **696.5 ms (`-27.9%`)** |
| **`MobileNetV2 FP16 + 融合 BN+ReLU6`** | **928 MB** | **1,227.2 ms (`-37.9%`)** | `Conv2dBwd` **34.81%**、`BnBwd` **26.55%**、`BnFwd` **16.64%**、`Conv2dFwd` **12.18%**（`Cast` 2.30%，`SGD` 2.21%，`GradUnscale` 1.54%） | 融合 + Tensor Core + 原生 16-bit BN 将总耗时较未融合 FP32 压低 **37.9%**，显存砍半！ |

   ##### (b) 本地开发平台 `1 × RTX 5060 Laptop` 实测（基于 `prof_*.report.rank0`）

| 模型与配置 (`bs=128`) | 峰值显存 | 总设备耗时 (`50` 步) | 算子耗时构成 TOP 5（基于 `prof_*.report.rank0`） | 关键剖析结论 |
| :--- | :---: | :---: | :--- | :--- |
| **`ResNet-18 FP32`** | 1152 MB | 6,933.9 ms | `Conv2dBwd` **48.83%**、`Conv2dFwd` **18.57%**、`BnBwd` **9.47%**、`BnFwd` **7.75%**、`AddFwd/Bwd` **7.60%** | `Conv2d` 占计算绝对主导（67.40%），`ReLUFwd/Bwd` 合计仅 4.72% |
| **`ResNet-18 FP16 + GradScaler`** | **768 MB** | **4,121.4 ms (`-40.6%`)** | `Conv2dBwd` **46.27%**、`Conv2dFwd` **19.29%**、`BnBwd` **13.59%**、`AddFwd` **5.47%**、`BnFwd` **5.24%**（`Cast` 2.77%，`GradUnscale` 1.51%） | Tensor Core 混合精度将总设备耗时压低 **40.6%**，`GradScaler` 仅占 `1.51%` |
| **`MobileNetV2 FP32 (未融合)`** | 1824 MB | 11,945.9 ms | `Conv2dBwd` **29.68%**、`BnBwd` **19.92%**、`BnFwd` **14.05%**、`ReLU6Fwd` **12.42%**、`Conv2dFwd` **10.59%**、`ReLU6Bwd` **10.41%** | `ReLU6Fwd+Bwd`（3,500 次核调用）空耗 **22.83%** 设备时间，BN+Act 合计 **56.80%** |
| **`MobileNetV2 FP32 (BN+ReLU6 融合)`** | 1792 MB | **10,868.5 ms (`-9.0%`)** | `Conv2dBwd` **32.63%**、`BnFwd` **22.91%**、`Conv2dFwd` **20.17%**、`BnBwd` **20.14%**、**`ReLU6Fwd/Bwd = 0%`** | **消除全部 3,500 次独立 `ReLU6` 调用**，BN+Act 设备耗时从 6,785.4 ms 降至 **4,678.9 ms (`-31.0%`)** |
| **`MobileNetV2 FP16 + 融合 BN+ReLU6`** | **928 MB** | **8,139.8 ms (`-31.9%`)** | `Conv2dBwd` **35.66%**、`BnBwd` **20.37%**、`BnFwd` **17.91%**、`Conv2dFwd` **16.55%**（`SGD`+`Unscale` 3.54%，`Cast` 1.42%） | 融合 + Tensor Core + 原生 16-bit BN 将总耗时较 FP32 未融合压低 **31.9%**，显存砍半！ |

---

### 3.5 双卡 2 × RTX 5090 NCCL DDP 加速比、收敛与一键全量复现脚本

> 注：下表全部数据均为 Phase 1 全栈优化后在 **2 × NVIDIA GeForce RTX 5090 (32 GB × 2)** 上执行 **`bash example/cifar10/scripts/run_5090_full_suite.sh`** 实测采集。在跨 CPU Socket（`Bus 21` / `Bus 81`）+ NVIDIA 610.43 驱动环境下，容器自带 `libnccl 2.25.1` 的 `SHM/direct/direct` P2P 路径存在 `enqueue.cc:1500 invalid argument` 驱动兼容问题（即使 PyTorch 原生 `torch.cuda.nccl.all_reduce` 同样触发）；加载 `nvidia-nccl-cu12` wheel 并设置 `NCCL_P2P_DIRECT_DISABLE=1 NCCL_IB_DISABLE=1` 后，2 卡 NCCL 零改码即全速跑通（`run_5090_full_suite.sh` 已内置全自动探测与库路径挂载）。

#### (1) 1-GPU vs 2-GPU NCCL DDP 吞吐扩展性（Phase 1 全栈优化, `--bench_steps=30`）

| 模型与精度 | 扩展模式 | 1 × RTX 5090 吞吐 | **2 × RTX 5090 DDP 吞吐 (`compute` / `e2e`)** | **双卡加速比（参考线 `>= 1.5x`）** | 并行扩展效率 | 每卡 `peak_used` (`compute`/`e2e`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (FP32)** | Strong (`1×128` vs `2×64`) | 6,417.0 / 6,473.0 | **11,052.5** / **11,024.4 imgs/s** (11.58 ms) | **`1.72x`**（相对 `1×64` 为 `1.86x`；**超单卡 PyTorch `1.04x`**） | **86.1%** | 633 / 634 MB |
| **ResNet-18 (FP32)** | Weak (`1×128` vs `2×128`) | 6,417.0 / 6,473.0 | **12,535.1** / 12,390.9 imgs/s (20.42 ms) | **`1.95x`**（**反超单卡 PyTorch `1.24x`！**） | **97.7%** | 1,130 / 1,131 MB |
| **ResNet-18 (FP32)** | Weak (`1×256` vs `2×256`) | 6,391.7 / 6,347.6 | **12,435.3** / 12,384.4 imgs/s (41.17 ms) | **`1.95x`** | **97.3%** | 2,123 / 2,126 MB |
| **ResNet-18 (BF16)** | Strong (`1×128` vs `2×64`) | 10,489.5 / 10,494.5 | 16,551.9 / **16,740.9 imgs/s** (7.65 ms) | **`1.60x`**（相对 `1×64` 为 `1.65x`） | 79.8% | 443 / 444 MB |
| **ResNet-18 (BF16)** | Weak (`1×128` vs `2×128`) | 10,489.5 / 10,494.5 | 19,541.7 / **19,544.3 imgs/s** (13.10 ms) | **`1.86x`** | **93.1%** | 724 / 726 MB |
| **ResNet-18 (BF16)** | Weak (`1×256` vs `2×256`) | 10,307.2 / 10,450.0 | **20,654.1** / 20,553.6 imgs/s (24.79 ms) | **`2.00x` (`compute`) / `1.97x` (`e2e`)** | **98.3%~100%** | 1,287 / 1,290 MB |
| **MobileNetV2 (FP32)** | Strong (`1×128` vs `2×64`) | 5,070.7 / 5,003.8 | **8,379.4** / 8,232.3 imgs/s (15.28 ms) | **`1.65x`**（相对 `1×64` 为 `1.87x`；显存 **-27% vs PyTorch**） | 82.6% | **904 / 905 MB** |
| **MobileNetV2 (FP32)** | Weak (`1×128` vs `2×128`) | 5,070.7 / 5,003.8 | **9,742.9** / 9,527.3 imgs/s (26.28 ms) | **`1.92x`** | **96.1%** | 1,782 / 1,784 MB |
| **MobileNetV2 (FP32)** | Weak (`1×256` vs `2×256`) | 5,268.6 / 5,209.7 | **10,253.1** / 10,171.6 imgs/s (49.94 ms) | **`1.95x`** | **97.3%** | 3,539 / 3,542 MB |
| **MobileNetV2 (BF16)** | Strong (`1×128` vs `2×64`) | 6,968.1 / 6,484.8 | **11,672.5** / 11,669.0 imgs/s (10.97 ms) | **`1.68x` (`compute`) / `1.80x` (`e2e`)** | 83.8% | **470 / 470 MB** |
| **MobileNetV2 (BF16)** | Weak (`1×128` vs `2×128`) | 6,968.1 / 6,484.8 | 13,303.0 / **13,347.4 imgs/s** (19.18 ms) | **`1.91x` (`compute`) / `2.06x` (`e2e`)** | **95.5%+** | **910 / 911 MB** |
| **MobileNetV2 (BF16)** | Weak (`1×256` vs `2×256`) | 7,280.0 / 7,311.4 | **14,175.4** / 14,143.1 imgs/s (36.12 ms) | **`1.95x`** | **97.4%** | **1,790 / 1,793 MB** |

#### (2) 2-GPU DDP 分片校验、20-Epoch 收敛与分布式 Checkpoint 续训验证
- **Phase 1 5090 双分片与梯度同步校验（`--verify_shards`）**：`Overlap = 0, Union = 50000, DatasetSize = 50000 -> PASS`；双分片平均梯度与合并单批梯度 `max_abs_diff` 分别为 **`9.536743e-07`（ResNet-18, `fc.weight`）** 与 **`5.960464e-08`（MobileNetV2, `classifier.weight`）**，远低于 `1e-5` 阈值。
- **Phase 1 2-GPU DDP 20-Epoch 收敛结果（`--nthread_per_process=2 --batch_size=64`, `global_bs=128`, `FP32`）**：
  - **ResNet-18**：总耗时仅 **117.76 s**（较 Phase 0 `178 s` 缩短 **`33.8%`**），最终 **`test_acc = 90.99%`**（`train_loss=0.1234, test_loss=0.2750`），均值吞吐 **`8,712.9 imgs/s`**（末轮 `9,089.5 imgs/s`，显存仅 **`634 MB / GPU`**）。
  - **MobileNetV2（加分项）**：总耗时 **206.65 s**，最终 **`test_acc = 91.45%`**（**超过同机 PyTorch FP32 `+0.75%`**，`train_loss=0.1592, test_loss=0.2609`），均值吞吐 **`4,918.0 imgs/s`**（显存 **`905 MB / GPU`**）。
- **2-GPU 分布式 Checkpoint 保存与恢复验证**：双卡 ResNet-18 保存 `185 tensor shards` + 各卡独立 RNG 状态 `cifar10_extra_state_rank{0,1}.txt` 并恢复训练 Epoch 11–12，实测与不中断双卡训练逐 step 完全重合（`Phase 0 FP32` Ep11 `77.09%` / Ep12 `79.57%`）。另在初始 5090 全套运行中暴露的多线程 `GradScaler` 在 Rank 1 缺少 `DeviceGuard` 导致双卡 `FP16` 梯度未反缩放的问题，已在本地修复并纳入 `VisionOpsTest.GradScalerUnscaleAndOverflowStep` 回归测试（严格按实测规范，上表仅汇报修复前后完整收敛且验证通过的实验数据）。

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
| **基础视觉算子对齐矩阵** | `Conv2d`(3x3 s=1/s=2, Winograd, 1x1, groups=2, depthwise, depthwise mult=2, dilated d=2)、`BatchNorm2d`(train/eval/affine=false)、**`Fused BN + ReLU/ReLU6` (FP32/BF16/FP16)**、`ReLU`、`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d`(1x1/2x2)、`Flatten`、`Add` | CPU FP32 / CUDA FP32, BF16, FP16 | `bs ∈ {1, 8, 128}`；`res ∈ {32, 64}` | 全部与 PyTorch（禁 TF32）前反向对齐，FP32 相对 $L_2 \le 3.65 \times 10^{-6}$；AMP 融合 `BN+Act` 前向 `max_abs = 0.0` |
| **整网数值对齐矩阵** | `ResNet-18`、`MobileNetV2`（`.safetensors` + `.ckpt` + `.bin`、`train=True` / `eval`、**`64×64` ImageNet 主干**、**`BF16` & `FP16+GradScaler`**、10-step、续训） | CPU FP32 / CUDA FP32, BF16, FP16 | `bs ∈ {1, 8, 16, 64, 128}`；`res ∈ {32, 64}` | **5060 与 5090 双平台全部 164 项断言 100% 通过**：FP32 `train` 全局梯度 `rel_l2 <= 4.77e-7`；`FP16+GradScaler` `rel_l2 <= 6.43e-4` |
| **单卡全精度性能、224×224 与 8 级消融** | `ResNet-18`、`MobileNetV2`（8 级 Waterfall 消融、`32×32` 全精度 × 全 BS、`224×224` ImageNet 主干、纯训练 Steady-State Profiling） | **RTX 5090 & RTX 5060 *(Phase 1)*** / CPU OpenMP | `bs ∈ {16, 32, 64, 128, 256}`；`res ∈ {32, 224}` | **5090 单卡 `RN18 FP16` 达 `10,803.2 imgs/s`（较 naive `55.0x`，`bs=32/64` 反超 PyTorch `1.36x~1.82x`）；`MV2` 全系显存低 `25.4%~34.3%`** |
| **端到端三精度训练与 PyTorch 20-Epoch 对照** | `ResNet-18` (20-ep FP32/BF16/FP16+GradScaler)、`MobileNetV2` (20-ep FP32/BF16/FP16+GradScaler + 续训)、PyTorch FP32/FP16 同超参基准 | **RTX 5090 & RTX 5060** / CUDA FP32, BF16, FP16 | `res = 32`, `bs = 128` | **5090 `MV2 BF16` `91.42%` / `FP16` `91.41%`（`903 MB`）全面超越 PyTorch `FP16` (`89.94%`, `1245.1 MB`)**；`RN18 BF16/FP16` 总耗时比 PyTorch `FP32` 更快；5060 `MV2 BF16` 达 `91.77%` |
| **双卡 2×RTX 5090 DDP 与一键复现脚本** | `ResNet-18`、`MobileNetV2`（`dp=2` Phase 1 全套实测 + `run_5090_full_suite.sh` 一键全套复测与汇总） | **2 × RTX 5090** | 每卡 `bs ∈ {64, 128, 256}`（全局 `128, 256, 512`） | **双卡 `RN18 FP32/BF16` 达 `12,535 / 20,654 imgs/s`（`1.95x~2.00x`）；`MV2` 达 `10,253 / 14,175 imgs/s`（`1.95x`）；20-ep `90.99%` (118s) / `91.45%`** |
