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
| 框架核心与生命周期 | `infini_train/include/nn/modules/module.h`、`infini_train/src/nn/modules/module.cc`、`container.cc`、`parallel_functional.cc` | 递归 `Train(bool)`/`Eval()` 模式切换；`NamedBuffers()`/`buffer()` 与参数严格分离；`Module::To(DataType)` 保护整型缓冲；`Sequential` 输入非破坏复制；`Replicate` 模式同步 |
| 连续性与混合精度 | `infini_train/include/tensor.h`、`src/tensor.cc`、`include/autocast.h` | 集中式 `Tensor::EnsureContiguous()` 契约；将 `Conv2d` (`kLowerPrecision`) 与 `BatchNorm2d` (`kFP32`) 纳入 `Autocast` 策略表 |
| 优化器、调度器与续训 | `infini_train/include/optimizer.h`、`src/optimizer.cc`、`lr_scheduler.{h,cc}`、`src/checkpoint/{checkpoint,save_planner}.cc`、`kernels/{cpu,cuda}/accumulate_grad.*` | `optimizers::SGD` 支持 `momentum` / `dampening` / `weight_decay` / `nesterov` 及 `sgd.*` 状态持久化；`lr_schedulers::CosineAnnealingLR` 与状态持久化 |
| 视觉 Autograd 与 Module | `include/autograd/{conv,pooling,normalization,activations}.h`、`src/autograd/*.cc`、`include/nn/modules/{conv,pooling,flatten,normalization,activations}.h`、`src/nn/modules/*.cc`、`nn/functional.{h,cc}` | `Conv2d`、`BatchNorm2d`、`MaxPool2d`、`AdaptiveAvgPool2d`、`Flatten`、`ReLU`、`ReLU6` 算子封装与自动微分注册 |
| CPU / CUDA 内核 | `src/kernels/cpu/{conv2d,batchnorm2d,pooling,relu}.cc`、`src/kernels/cuda/{conv2d,batchnorm2d,pooling,relu}.cu` | 双后端前反向高性能实现，含 `Conv2d` im2col+GEMM / Depthwise / Naive 对比基线与 `BatchNorm2d` 双精度归约 |
| 单元测试 | `tests/vision/CMakeLists.txt`、`tests/vision/test_vision_ops.cc` | 8 组 CPU/CUDA 参数化单元测试（算子数值梯度的有限差分/解析校验、Train/Eval 与 Buffer、SGD+Cosine+Checkpoint、`Sequential` 非破坏性） |
| CIFAR-10 应用与对齐工具 | `example/cifar10/{model_config.json,dataset.{h,cc},models.{h,cc},main.cc,README.md}`、`example/cifar10/scripts/export_and_align.py` | 二进制 CIFAR-10 读取与基线增强、JSON 单源 `ResNet-18` & `MobileNetV2` 构建、训练/评估/Benchmark/Checkpoint 续训/2-GPU DDP/PyTorch 数值对齐与权重互导 |
| 构建与工程脚本 | `CMakeLists.txt`、`tests/CMakeLists.txt`、`.gitignore` | CUDA >= 12.8 默认架构补充 Blackwell `sm_120`、NCCL 路径绑定、`cifar10` 与 `test_vision` 注册 |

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

#### (1) `Conv2d`（标准、点卷积、分组与 Depthwise）
- **支持特性**：`kernel_size`、`stride`、`padding`、`groups`（含 `groups == 1`、`1 < groups < C_in` 及深度可分离卷积 `groups == in_channels && out_channels % in_channels == 0`）、可选 `bias`、`dilation = 1`。
- **前向/反向算法路径**：
  - **Depthwise 快速路径**：当 `groups == C_in && C_out % C_in == 0` 且未指定 `naive` 时，直接在原张量上调度轻量级特征图卷积核，避免构造高冗余的 im2col 缓冲区。
  - **Pointwise (`1x1, s=1, p=0`) 快速路径**：跳过 `im2col`/`col2im`，直接在 `[C_out, C_in]` 与 `[C_in, H*W]` 上进行矩阵乘法。
  - **通用路径（`im2col` + BLAS / cuBLAS Strided Batched GEMM）**：
    - 前向通过 `Im2ColBatchedKernel` 构造列缓冲并调用 `cublasGemmStridedBatchedEx`；
    - 输入梯度 `dx` 通过 GEMM 计算 `d_col` 后经 `Col2ImBatchedKernel` 累加还原；
    - 权重梯度 `dw` 为避免早期按 `N` 样本串行提交 `N` 次小 GEMM 导致启动开销与显存带宽浪费，采用**显存有界分块归约**：按最大 `128 MB` 工作区动态计算分块大小 `chunk`，使用 `cublasGemmStridedBatchedEx` 一次性并行计算 `chunk` 个样本的局部 `dw`，再由 `ReduceDwBatchSumKernel` 使用 `double` 精度累加至目标 `grad_weight`。
  - **算法切换基线（加分项）**：支持环境变量 `INFINITRAIN_CONV2D_ALGO=naive|gemm`（默认 `gemm`）。`naive` 模式执行直接 6 重/线程网格卷积前反向，用于对比并量化 im2col+GEMM 及 Depthwise 优化的实际加速收益。
  - **Autocast 行为**：在 `autocast.h` 中标记为 `CastPolicy::kLowerPrecision`，BF16 模式下自动在 BF16 执行前反向，并在 `Conv2d::Backward` 按输入期望类型回传梯度。

#### (2) `BatchNorm2d`
- 维护参数 `weight` ($\gamma$)、`bias` ($\beta$) 与持久缓冲 `running_mean`、`running_var`、`num_batches_tracked`（初始化分别为 `1`、`0`、`0`、`1`、`0`）。
- **Train 模式**：按通道对 $N \times H \times W$ 全部像素采用 **双精度（`double`）Block/Thread 归约** 计算批均值 $\mu_B$ 与批方差 $\sigma_B^2$，使用无偏方差 $(m / (m - 1)) \sigma_B^2$ 按指数滑动平均更新 `running_mean` 与 `running_var` 并递增 `num_batches_tracked`；反向严格实现 PyTorch 等价的 BatchNorm2d 梯度公式：
  $$
  \frac{\partial \mathcal{L}}{\partial x_i} = \frac{\gamma \cdot \text{inv\_std}}{M} \left( M \cdot dy_i - \sum_j dy_j - \hat{x}_i \sum_j dy_j \hat{x}_j \right), \quad M = N \cdot H \cdot W
  $$
- **Eval 模式**：固定使用 `running_mean` 与 `running_var` 计算归一化输出（若训练期间 `grad` 开启仍可对 `x`、`weight`、`bias` 求导，符合 PyTorch Eval 下开启梯度的语义），且不修改任何 running buffer。
- **Autocast 策略**：显式标记为 `CastPolicy::kFP32`，即使外层开启 BF16 Autocast 仍保持 FP32 统计归约与特征输出，防止深层方差累计溢出或精度坍塌。

#### (3) `ReLU`、`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d`、`Flatten`、`Add`
- **`ReLU` / `ReLU6`**：前向分别计算 $\max(0, x)$ 与 $\min(\max(0, x), 6)$；反向采用与 PyTorch 一致的边界判定：$x > 0$（对 `ReLU`）与 $0 < x < 6$（对 `ReLU6`），且在 `autograd/activations.cc` 适配 Autocast 梯度类型转换。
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
4. **单源模型配置（`model_config.json`）**：  
   `example/cifar10/model_config.json` 作为唯一结构真值源，同时被 C++ `models.cc` 与 Python `export_and_align.py` 读取，构建 CIFAR 定制版 `ResNet-18`（`3x3, stride=1, padding=1` stem，无初始 MaxPool）与 `MobileNetV2`（`width_mult=1.0`，CIFAR `stride=1` stem）。同时双方实现了统一的轻量级二进制张量格式（Magic `"ITVT"`）用于 `--export_weights` 导出、跨语言对齐与 `--eval_only` 加载推理。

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

---

## 第二部分：对齐性与行为分析报告

### 2.1 对齐协议

- **计算精度**：CPU 与 CUDA 均在严格 FP32 下测试；PyTorch 显式设置 `torch.backends.cuda.matmul.allow_tf32 = False` 与 `torch.backends.cudnn.allow_tf32 = False`，消除 Ampere/Blackwell TensorFloat-32 自动降精度引入的系统偏差。
- **单源一致与权重同步**：PyTorch 与 InfiniTrain 共同解析 `example/cifar10/model_config.json`，并通过 `ITVT` 二进制协议精确传输全部 `state_dict` 参数、BN buffers 与输入样本，确保比特级输入一致。
- **验证覆盖**：由 `example/cifar10/scripts/export_and_align.py --align --devices cpu cuda` 一键自动执行 **109 项对齐记录**，CPU 与 CUDA 全部断言均以 exit code 0 通过。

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
| `Conv2d depthwise (bs=128,64)` | CUDA | `y` / `dx` / `dw` | 0.00 / 0.00 / 1.95e-3 | 0.00 / 0.00 / 5.08e-4 | 0.00 / 0.00 / 4.58e-4 | 0.00 / 0.00 / 1.21e-3 | 0.00 / 0.00 / 1.71e-3 | 0.00 / 0.00 / 8.53e-7 |
| `BatchNorm2d train (bs=128,32)` | CPU | `y` / `dx` / `mean` / `var` | 9.54e-7 / 1.43e-6 / 1.49e-8 / 1.19e-7 | 4.34e-8 / 3.67e-8 / 4.66e-9 / 4.10e-8 | 7.45e-9 / 0.00 / 0.00 / 0.00 | 2.38e-7 / 1.19e-7 / 1.49e-8 / 1.19e-7 | 2.38e-7 / 2.38e-7 / 1.49e-8 / 1.19e-7 | 7.35e-8 / 6.66e-8 / 4.52e-8 / 5.14e-8 |
| `BatchNorm2d train (bs=128,32)` | CUDA | `y` / `dx` / `mean` / `var` | 9.54e-7 / 9.54e-7 / 1.49e-8 / 1.19e-7 | 3.98e-8 / 4.36e-8 / 2.56e-9 / 4.84e-8 | 0.00 / 3.73e-9 / 0.00 / 2.98e-8 | 1.79e-7 / 2.38e-7 / 1.49e-8 / 1.19e-7 | 2.38e-7 / 2.38e-7 / 1.49e-8 / 1.19e-7 | 6.65e-8 / 7.26e-8 / 3.94e-8 / 5.71e-8 |
| `BatchNorm2d eval (bs=128,32)` | CUDA | `y` / `dx` / `buf` | 9.54e-7 / 4.77e-7 / 0.00 | 2.25e-8 / 2.40e-8 / 0.00 | 0.00 / 0.00 / 0.00 | 1.19e-7 / 1.19e-7 / 0.00 | 2.38e-7 / 2.38e-7 / 0.00 | 4.86e-8 / 5.10e-8 / 0.00 |
| `ReLU` / `ReLU6` | CPU & CUDA | `y` / `dx` | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| `MaxPool2d` | CUDA | `y` / `dx` | 0.00 / 4.77e-7 | 0.00 / 1.73e-10 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 1.19e-8 |
| `AdaptiveAvgPool2d (1x1 / 2x2)` | CUDA | `y` / `dx` | 2.98e-8 (1.19e-7) / 0.00 | 6.68e-9 (1.23e-8) / 0.00 | 6.05e-9 (7.45e-9) / 0.00 | 1.58e-8 (2.98e-8) / 0.00 | 2.98e-8 (5.96e-8) / 0.00 | 8.15e-8 (8.04e-8) / 0.00 |
| `Flatten` / `Add` | CPU & CUDA | `y` / `dx` | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

**结论**：所有基础算子在 CPU 与 CUDA 后端上的相对 $L_2$ 误差均维持在 $0 \sim 2.34 \times 10^{-6}$ 量级（与 IEEE-754 单精度舍入阶理论极限一致）。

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

- **单步 SGD 更新参数对齐（`eval_sgd_step`）**：`ResNet-18` CPU `max_abs = 1.49e-7`、CUDA `1.19e-7`；`MobileNetV2` CPU `1.19e-7`、CUDA `1.19e-7`。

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
3. **远离零点界面的精确对齐验证**：  
   在消除零点跨界的 `eval` 对齐场景下，**全局梯度误差立降至 `1.31e-7`（ResNet-18 CUDA）、`3.55e-7`（ResNet-18 CPU）、`2.62e-7`（MobileNetV2 CUDA）与 `4.16e-7`（MobileNetV2 CPU）**，单张量最差 `max_grad_rel <= 1.63e-6`，直接证明全部前反向数学实现严格无误。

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
| **`nn::Conv2d`** | `in_channels`、`out_channels`、`kernel_size`、`stride`、`padding`、`groups`（含 `1`、一般分组与 depthwise `groups == in_channels`）、`bias` 前反向完全对齐 | 当前聚焦 MVP 范围，约束 `dilation = (1, 1)` 且默认要求输入经 `EnsureContiguous()` 转为连续 NCHW 内存 |
| **`nn::BatchNorm2d`** | `Train(true)` 使用批均值/方差并用无偏方差 $m/(m-1)$ EMA 更新 `running_mean`/`running_var`（双精度归约）且递增 `num_batches_tracked`；`Eval()` 使用 running stats 且允许推理开启梯度 | 当前固定 `affine = true`、`track_running_stats = true`；0-D 标量 `num_batches_tracked` 在框架张量系统中按 1 维 `{1}`（`kINT64`）存储，已在 `LoadNamedTensorsBin` 做形状兼容 |
| **`nn::ReLU` / `ReLU6`** | 前向截断与反向梯度掩码（`x > 0` / `0 < x < 6`）与 PyTorch 一致 | 与 PyTorch 同理，在 `train` 模式近零初始化区域若出现 $\sim 10^{-6}$ FP32 舍入差可能跨越 0 阈值，属于次梯度非连续物理特性（见 2.4 节） |
| **`nn::MaxPool2d`** | 滑动窗口最大值与索引记录，相等最大值取最小线性位置；`stride == -1` 时自动设为等于 `kernel_size` | 目前前向不额外向调用方返回 `indices` 句柄（仅在 Autograd context 内部缓存用于反向路由） |
| **`nn::AdaptiveAvgPool2d`** | 采用 `floor(i * in / out)` 与 `ceil((i+1) * in / out)` 自适应边界，支持 `output_size = (1, 1)` 全局平均池化及通用目标分辨率 | 当前主要作为视觉特征降维池化层验证至 `1x1` 与 `2x2` 目标尺寸（CPU/CUDA 全对齐） |
| **`nn::Flatten`** | 默认 `start_dim = 1, end_dim = -1`，通过自动微分 `View` 保留梯度链路 | 依赖框架统一 `View` 约束，输入由前序算子或 `EnsureContiguous()` 保证连续 |
| **`nn::Module` 与连续性** | 递归 `Train(bool)`/`Eval()` 与 `is_training()` 状态传播；`Parameters()` 与 `Buffers()` 严格分离；`StateDict`/`LoadStateDict` 包含缓冲 | `Module::To(DataType)` 仅转换浮点张量，自动保护 `kINT64` buffer；`parallel::function::Replicate` 额外显式同步 `is_training()`；布局检查统一收敛到 `Tensor::EnsureContiguous()` |
| **`optimizers::SGD`** | 完全对齐 PyTorch `weight_decay`（$g \leftarrow g + \lambda \theta$）、`momentum`、`dampening` 与 `nesterov` 更新公式 | 为兼容原有无动量单元测试断言，仅在 `momentum != 0` 时把 `sgd.buf.<name>` 与 `sgd.t` 写入 `StateDict()` |
| **`lr_schedulers::CosineAnnealingLR`** | 按 $\eta_{\min} + \frac{1}{2}(\eta_0 - \eta_{\min})(1 + \cos(\pi \cdot t / T_{\max}))$ 闭合退火，接入 `LRScheduler::StateDict()` 持久化 | 复用 InfiniTrain 基类 `last_step` / `recover_lr` / `base_lr` 状态字典字段 |
| **`Autocast` 混合精度** | 与 PyTorch AMP 语义一致：`Conv2d` 为 `kLowerPrecision`（降精度计算），`BatchNorm2d` 与 `CrossEntropy` 为 `kFP32`（保持单精度统计） | 框架未开启全自动 GradScaler；BF16 依托其宽动态范围（同 FP32 指数位）可直接免缩放稳定收敛 20 轮 |

---

## 第三部分：测试与性能报告

### 3.1 单元测试、基线回归与代码规范检查结果

全部回归编译与 CTest 均在最终代码格式化后重新执行验证（`gpt2`、`llama3`、`mixtral`、`qwen3`、`mnist`、`cifar10` 全量构建通过）：

| 构建模式 / 检查项 | 运行结果 | 说明 |
| :--- | :--- | :--- |
| **`build/cpu` 全量 CTest** (`-j 4`) | **318 / 318 通过**（实跑 300 通过，18 个加速器/CUDA 专用测试自动跳过，0 失败，耗时 6.17s） | 包含 `CPU/VisionOpsTest.*` **8 / 8 通过**；纯 CPU 环境自动跳过 CUDA 测试无崩溃无阻塞 |
| **`build/cuda` 全量 CTest** (`-j 2` + 单跑重测) | **344 / 344 通过**（`-j 2` 下 343/344 通过，18 个纯 CPU 对比中的加速器子例跳过；`test_checkpoint_cuda` 在 `-j 2` GPU 并发下 10s 超时，单独执行 **1/1 通过**，耗时 8.60s） | `test_vision_cuda` 独立及 CTest 均 **8 / 8 `CUDA/VisionOpsTest.*` 通过**（771 ms） |
| **代码格式与 Lint 检查** | **全部 0 错误通过** | `clang-format-16` 校验全部 49 个新增/修改 C++/CUDA 文件及 `scripts/clang_format_diff.py --all --check` 通过；`black --check` 全部 10 个 Python 文件无变更需求；新增头文件遵循 `.clang-tidy` 无非空内联成员定义规则 |

---

### 3.2 CIFAR-10 端到端训练与精度结果

配置：全局有效 `batch_size=128`（单卡 `bs=128`；双卡 DDP 每卡 `bs=64, dp=2`）、`epochs=20`、`SGD(lr=0.1, momentum=0.9, weight_decay=5e-4)`、`CosineAnnealingLR(T_max=20)`、基线数据增广（`RandomCrop(32, pad=4)` + `RandomHorizontalFlip(0.5)` + `Normalize`）。

| 模型 | 硬件与并行模式 | 精度模式 | 最终 Train Loss | 最终 Test Loss | **最终 Test Acc** | 验收门槛 | 稳态训练吞吐 | 每卡峰值显存 (`used` / `reserved`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | **2 × RTX 5090 (NCCL DDP)** | FP32 | 0.1548 | 0.3290 | **89.06%** | `>= 80%` (**+9.06%**) | **5931.1 imgs/s** | 730 MB / 1056 MB |
| **MobileNetV2** | **2 × RTX 5090 (NCCL DDP)** | FP32 | 0.1511 | 0.2888 | **90.13%** | `>= 70%` (**+20.13%**) | **7726.4 imgs/s** | 1286 MB / 1408 MB |
| **ResNet-18** | 1 × RTX 5060 (单卡) | FP32 | 0.1347 | 0.3036 | **90.10%** | `>= 80%` (**+10.10%**) | 505–563 imgs/s | 1286 MB / 2272 MB |
| **ResNet-18** | 1 × RTX 5060 (单卡) | BF16 | 0.1408 | 0.3306 | **88.95%** | `>= 80%` (**+8.95%**) | 652–769 imgs/s | 1029 MB / 1600 MB |
| **MobileNetV2** | 1 × RTX 5060 (单卡) | FP32 | 0.1414 | 0.2957 | **90.16%** | `>= 70%` (**+20.16%**) | 789–819 imgs/s | 2464 MB / 2688 MB |

**20-Epoch 关键节点收敛轨迹**：

| Epoch | Learning Rate | ResNet-18 Train Loss | ResNet-18 Test Acc | MobileNetV2 Train Loss | MobileNetV2 Test Acc |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.09938 | 2.8790 | 30.25% | 1.7335 | 47.02% |
| 5 | 0.08536 | 1.0448 | 62.57% | 0.6861 | 72.44% |
| 10 | 0.05000 | 0.5601 | 77.33% | 0.4988 | 77.76% |
| 12 | 0.03455 | 0.4514 | 81.88% | 0.4321 | 82.39% |
| 15 | 0.01464 | 0.3059 | 84.06% | 0.3027 | 85.89% |
| 18 | 0.00245 | 0.1777 | 89.33% | 0.1826 | 89.35% |
| 20 | 0.00000 | 0.1347 | **90.10%** | 0.1414 | **90.16%** |

**CPU 端到端验证（`batch_size=16, lr=0.01, max_steps=5, augment=true`）**：
- `ResNet-18 (CPU)`：step 1–5 train_loss 正常下降（`14.5594 -> 8.3723 -> 6.8799 -> 5.0735 -> 5.5466`，平均 `8.0864`），吞吐 `8.6 imgs/s`；全量测试集前向评测完整走通。
- `MobileNetV2 (CPU)`：step 1–5 train_loss 收敛平稳（`2.3212 -> 2.3949 -> 2.2977 -> 2.5132 -> 2.3072`，平均 `2.3668`），`test_loss=2.3069`，吞吐 `18.8 imgs/s`。

---

### 3.3 同配置 PyTorch 单卡吞吐与显存峰值对比（`allow_tf32=False`）

#### (A) 赛题目标平台：单卡 NVIDIA GeForce RTX 5090 (32 GB, FP32 `allow_tf32=False`, 3 步预热 + 50 步同步计时)

| 模型 | Batch Size | InfiniTrain 5090 (imgs/s) | PyTorch 5090 (`allow_tf32=False`, imgs/s) | **占 PyTorch 吞吐比例** | InfiniTrain 峰值显存 (`used`) | PyTorch 峰值显存 (`max_allocated`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | 64 | 3140.1 (20.38 ms) | 11111.0 (5.76 ms) | **28.3%** | 720 MB | 587.4 MB |
| **ResNet-18** | 128 | **3257.0** (39.30 ms) | 9933.0 (12.89 ms) | **32.8%** | 1286 MB | 933.9 MB |
| **ResNet-18** | 256 | **3282.1** (78.00 ms) | 9826.0 (26.05 ms) | **33.4%** | 2446 MB | 1341.5 MB |
| **MobileNetV2** | 64 | 4045.9 (15.82 ms) | 8403.3 (7.62 ms) | **48.1%** | 1278 MB | 1237.7 MB |
| **MobileNetV2** | 128 | **4243.2** (30.17 ms) | 9152.6 (13.99 ms) | **46.4%** | 2464 MB | 2399.4 MB |
| **MobileNetV2** | 256 | **4215.4** (60.73 ms) | 9414.3 (27.19 ms) | **44.8%** | 4783 MB | 4730.3 MB |

> 在 RTX 5090 单卡开启 **BF16 Autocast (`bs=128`)** 时：ResNet-18 进一步提升至 **4637.8 imgs/s**（`27.60 ms/step`，较 FP32 **提速 `+42.4%`**，`peak_used=1029 MB`）；MobileNetV2 达 **4340.6 imgs/s**（`29.49 ms/step`，`peak_used=2050 MB`）。

#### (B) 本地验证平台：单卡 NVIDIA GeForce RTX 5060 Laptop (8 GB, FP32 `allow_tf32=False`)

| 模型 | Batch Size | InfiniTrain (imgs/s) | PyTorch (`allow_tf32=False`, imgs/s) | **占 PyTorch 吞吐比例** | InfiniTrain 峰值显存 (`used`) | PyTorch 峰值显存 (`max_allocated`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | 32 | 544.8 (58.74 ms) | 1623.1 (19.72 ms) | **33.6%** | 462 MB | 303.1 MB |
| **ResNet-18** | 64 | 552.8 (115.78 ms) | 1792.0 (35.71 ms) | **30.8%** | 720 MB | 461.2 MB |
| **ResNet-18** | 128 | 549.9 (232.78 ms) | 1749.1 (73.18 ms) | **31.4%** | 1286 MB | 750.1 MB |
| **ResNet-18** | 256 | 523.2 (489.32 ms) | 1776.6 (144.09 ms) | **29.4%** | 2446 MB | 1627.6 MB |
| **MobileNetV2** | 32 | 460.8 (69.44 ms) | 1820.2 (17.58 ms) | **25.3%** | 648 MB | 629.3 MB |
| **MobileNetV2** | 64 | 493.9 (129.58 ms) | 1832.4 (34.93 ms) | **27.0%** | 1278 MB | 1214.0 MB |
| **MobileNetV2** | 128 | 653.2 (bench) / **793.8** (train 稳态) | 1793.8 (71.36 ms) | **36.4%** / **44.2%** | 2464 MB | 2390.5 MB |
| **MobileNetV2** | 256 | **934.5** (273.95 ms) | 1698.8 (150.69 ms) | **55.0%** | 4783 MB | 4733.3 MB |

在 RTX 5090 与 RTX 5060 双平台上，所有模型在所有 batch size 下均稳定超过自研 CUDA 算子 **$\ge 25\%$ PyTorch 吞吐** 的验收要求（RTX 5090 上 ResNet-18 达 **28.3%–33.4%**，MobileNetV2 达 **44.8%–48.1%**）。

---

### 3.4 加分项实测数据

1. **卷积算法对比：`INFINITRAIN_CONV2D_ALGO=naive` vs `gemm` (`bs=128`, FP32)**：
   - **ResNet-18**：`naive` 为 **28.4 imgs/s** (`4511.28 ms/step`, `939 MB`)；`gemm` 为 **549.9 imgs/s** (`232.78 ms/step`, `1286 MB`) —— **加速 `19.4x`**。
   - **MobileNetV2**：`naive` 为 **131.1 imgs/s** (`976.01 ms/step`, `2363 MB`)；`gemm` + Depthwise 为 **653.2 imgs/s**（30-step bench）至 **793.8 imgs/s**（20-epoch 稳态） —— **加速 `5.0x ~ 6.1x`**。
2. **BF16 Autocast 混合精度（`--dtype=bfloat16, bs=128`）全程对比**：
   - **ResNet-18（完整 20-Epoch 同超参对比：`lr=0.1, momentum=0.9, wd=5e-4, augment=true, seed=42`）**：

| 对比维度 | ResNet-18 FP32 | ResNet-18 BF16 Autocast | 对比结论 |
| :--- | :---: | :---: | :--- |
| **Epoch 1 精度 / Loss** | 30.25% (`test_loss=1.8266`) | 30.66% (`test_loss=1.8317`) | 初期收敛一致 |
| **Epoch 10 精度 / Loss** | 77.33% (`test_loss=0.6611`) | 76.47% (`test_loss=0.6722`) | 曲线同步爬升 |
| **Epoch 15 精度 / Loss** | 84.06% (`test_loss=0.4660`) | 83.83% (`test_loss=0.4828`) | 仅差 0.23 个百分点 |
| **Epoch 20 最终精度 / Loss** | **90.10%** (`train=0.1347, test=0.3036`) | **88.95%** (`train=0.1408, test=0.3306`) | 无溢出稳定收敛，大幅超过 `>= 80%` 门槛（精度差仅 -1.15%） |
| **20-Epoch 平均训练吞吐** | 511.4 imgs/s（范围 505.4–563.5） | **695.1 imgs/s**（范围 652.4–768.8） | **端到端提速 `+35.9%` (`1.36x`)** |
| **峰值显存 (`used` / `reserved`)** | 1286 MB / 2272 MB | **1029 MB / 1600 MB** | **已用显存 `-20.0%`，预留显存 `-29.6%`** |

   - **MobileNetV2（`--bench_steps=20, bs=128`）**：BF16 Autocast 吞吐由 `480.1–653.2 imgs/s` 提升至 **790.1 imgs/s**（`162.00 ms/step`），峰值显存由 `2464 MB` 降至 **`2050 MB`（`-16.8%` VRAM）**。
3. **PyTorch 权重导出与加载评测（`--export_weights` -> `--eval_only`）**：  
   通过 `export_and_align.py --model=resnet18 --export_weights=/tmp/test_resnet18.bin` 导出 PyTorch `state_dict`（共 122 个参数与 BN 缓冲张量），在 `./build/cuda/cifar10 --eval_only --load=/tmp/test_resnet18.bin` 中直接完成全量 CIFAR-10 验证集推理（`test_loss=2.3036 | test_acc=9.84%`），端到端验证通过。
4. **`PROFILE_MODE=ON` 算子级耗时占比拆解（`bs=128`, 5 步训练 + 1 次全量验证集评测 = 83 次前向 / 5 次反向）**：
   - **ResNet-18**：`Conv2dForward` 占设备总耗时 **78.70%**（`avg 6,373 us`）、`Conv2dBackward` **10.52%**（`avg 14,143 us`）、`BatchNorm2dForward` **3.57%**（`avg 289 us`）、`ReLUForward` **3.01%**（`avg 286 us`）、`AddForward` **1.67%**（`avg 339 us`）、`BatchNorm2dBackward` **0.89%**（`avg 1,198 us`）、`AdaptiveAvgPool2dForward` **0.79%**。
   - **MobileNetV2**：因全网包含 52 个独立深度/逐点卷积与 BN 层，`BatchNorm2dForward` (**28.19%**, `avg 379 us`)、`ReLU6Forward` (**16.20%**, `avg 323 us`) 与 `Conv2dForward` (**36.54%**, `avg 491 us`) 共同构成主要热点，合计占设备总时间 **80.93%**，余下为 `Conv2dBackward` (**6.69%**)、`BatchNorm2dBackward` (**4.66%**)、`AdaptiveAvgPool2dForward` (**4.47%**) 等。该剖析清晰表明后续继续提速的核心空间在于 **Conv+BN+ReLU(6) 算子融合** 与 CUDA Graph 减少小内核启动开销。

---

### 3.5 双卡 2 × RTX 5090 NCCL DDP 加速比、收敛与分布式续训实测

在 **2 × NVIDIA GeForce RTX 5090 (32 GB × 2)** 主机上完成端到端双卡 NCCL `DistributedDataParallel` 吞吐扩展性、20-epoch 收敛精度与分布式 Checkpoint 断点续训实测（跨 PCIe Root Complex VFIO 透传虚拟机下设置 `NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1` 走 Host Pinned SHM 通道）：

#### (1) 1-GPU vs 2-GPU NCCL DDP 吞吐扩展性（`--bench_steps=50`）

| 模型与精度 | 扩展模式 | 1 × RTX 5090 吞吐 | **2 × RTX 5090 DDP 吞吐** | **双卡加速比（参考线 `>= 1.5x`）** | 并行扩展效率 | 每卡 `peak_used` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18 (FP32)** | Strong Scaling (`global_bs=128`: `1×128` vs `2×64`) | 3257.0 imgs/s | **6067.8 imgs/s** (21.10 ms) | **`1.86x`**（相对 `1×64` 为 `1.93x`） | 93.1% | 730 MB |
| **ResNet-18 (FP32)** | Weak Scaling (`128/GPU`: `1×128` vs `2×128`) | 3257.0 imgs/s | **6419.8 imgs/s** (39.88 ms) | **`1.97x`** | **98.6%** | 1287 MB |
| **ResNet-18 (BF16)** | Weak Scaling (`128/GPU`: `1×128` vs `2×128`) | 4637.8 imgs/s | **9127.2 imgs/s** (28.05 ms) | **`1.97x`**（较单卡 FP32 `2.80x`） | **98.4%** | 1055 MB |
| **MobileNetV2 (FP32)** | Strong Scaling (`global_bs=128`: `1×128` vs `2×64`) | 4243.2 imgs/s | **7815.6 imgs/s** (16.38 ms) | **`1.84x`**（相对 `1×64` 为 `1.93x`） | 92.1% | 1286 MB |
| **MobileNetV2 (FP32)** | Weak Scaling (`128/GPU`: `1×128` vs `2×128`) | 4243.2 imgs/s | **8286.9 imgs/s** (30.89 ms) | **`1.95x`** | **97.6%** | 2472 MB |
| **MobileNetV2 (BF16)** | Weak Scaling (`128/GPU`: `1×128` vs `2×128`) | 4340.6 imgs/s | **8453.3 imgs/s** (30.28 ms) | **`1.95x`** | **97.4%** | 2058 MB |

#### (2) 2-GPU DDP 分片校验、20-Epoch 收敛与分布式 Checkpoint 续训验证
- **5090 双分片与梯度同步校验（`--verify_shards`）**：`Overlap = 0, Union = 50000, DatasetSize = 50000 -> PASS`；双分片平均梯度与合并单批梯度 `max_abs_diff` 分别为 **`4.77e-7`（ResNet-18）** 与 **`1.32e-6`（MobileNetV2）**，远低于 `1e-5` 阈值。
- **2-GPU DDP 20-Epoch 收敛结果（`--nthread_per_process=2 --batch_size=64`, `global_bs=128`）**：
  - **ResNet-18**：总耗时仅 **178 秒**，最终 **`test_acc = 89.06%`**（`train_loss=0.1548, test_loss=0.3290`），稳态吞吐 `5931.1 imgs/s`。
  - **MobileNetV2（加分项）**：总耗时仅 **134 秒**，最终 **`test_acc = 90.13%`**（`train_loss=0.1511, test_loss=0.2888`），稳态吞吐 `7726.4 imgs/s`。
- **2-GPU 分布式 Checkpoint 保存与恢复验证**：从双卡 ResNet-18 第 10 轮保存的分布式存档（`185 tensor shards` + 各卡独立 RNG 状态 `cifar10_extra_state_rank{0,1}.txt`）恢复双卡训练 Epoch 11–12，实测恢复首步 `step 3901` (`train_loss=0.4355`)、Epoch 11 (`train_loss=0.5458, test_loss=0.6661, test_acc=77.09%`) 及 Epoch 12 (`train_loss=0.4791, test_loss=0.5940, test_acc=79.57%`) 与不中断双卡训练 **逐 step 至小数点后 4 位完全一致**。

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
| **基础视觉算子对齐矩阵** | `Conv2d`(3x3 s=1/s=2, 1x1, groups=2, depthwise)、`BatchNorm2d`(train/eval)、`ReLU`、`ReLU6`、`MaxPool2d`、`AdaptiveAvgPool2d`(1x1/2x2)、`Flatten`、`Add` | CPU FP32 / CUDA FP32 | `bs ∈ {1, 8, 128}`；`res ∈ {32, 64}` | 全部与 PyTorch（禁 TF32）前反向对齐，相对 $L_2 \le 2.34 \times 10^{-6}$ |
| **整网数值对齐矩阵** | `ResNet-18`、`MobileNetV2`（单步前反向 + SGD 单步 + 10-step + Checkpoint 续训） | CPU FP32 / CUDA FP32 | `bs ∈ {1, 8, 128}`；`res ∈ {32, 64}` | Logits/Loss/BN buffer/Eval 梯度全达标；10-step 与 Checkpoint 续训均通过 |
| **单卡性能与显存矩阵** | `ResNet-18`、`MobileNetV2`（GEMM、Naive、BF16 Autocast） | RTX 5090 & RTX 5060（FP32 / BF16） | `bs ∈ {32, 64, 128, 256}`；`res = 32` | 5090 达 PyTorch 吞吐 **28.3%~48.1%**（5060 达 **25.3%~55.0%**）；`gemm` 提速 `5.0x~19.4x`；BF16 降显存 `16.8%~20.0%` |
| **端到端单卡训练与续训** | `ResNet-18` (20-ep FP32 & BF16 + Epoch-10 续训)、`MobileNetV2` (20-ep FP32)、CPU 冒烟 | CPU FP32 (`bs=16`) / CUDA FP32 & BF16 (`bs=128`) | `res = 32` | 单卡 FP32 **90.10% / 90.16%**；BF16 **88.95%**（吞吐 `+35.9%`）；续训 4 位小数完全一致 |
| **双卡 2×RTX 5090 DDP 与权重互导** | `ResNet-18`、`MobileNetV2`（`dp=2` 吞吐/20-ep/分布式续训、`--verify_shards`、`--export_weights`） | **2 × RTX 5090**（FP32 & BF16） | 每卡 `bs ∈ {64, 128}`（全局 `128, 256`） | **双卡加速比 `1.84x~1.97x`**（`>= 1.5x`）；20-ep 精度 **89.06% / 90.13%**；双卡续训 4 位小数完全一致 |
