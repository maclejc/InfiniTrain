# 参考文献与技术资料说明（REFERENCE）

本项目（2026 秋季启元人工智能大赛 · 训练系统赛道 · 赛题 2-2《InfiniTrain 小型视觉模型训练支持》）在算子数学定义、模型结构配置与高性能 CUDA 内核实现过程中参考了以下公开学术文献与官方文档：

## 1. 学术论文

1. **ResNet 残差网络架构**  
   Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun. *Deep Residual Learning for Image Recognition*. CVPR 2016 (arXiv:1512.03385).  
   链接：https://arxiv.org/abs/1512.03385
2. **MobileNetV2 倒残差与线性瓶颈结构**  
   Mark Sandler, Andrew Howard, Menglong Zhu, Andrey Zhmoginov, Liang-Chieh Chen. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR 2018 (arXiv:1801.04381).  
   链接：https://arxiv.org/abs/1801.04381
3. **Winograd 快速最小滤波卷积算法（`F(2x2, 3x3)`）**  
   Andrew Lavin, Scott Gray. *Fast Algorithms for Convolutional Neural Networks*. CVPR 2016 (arXiv:1509.09308).  
   链接：https://arxiv.org/abs/1509.09308
4. **Batch Normalization 训练与推理统计量计算**  
   Sergey Ioffe, Christian Szegedy. *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015 (arXiv:1502.03167).  
   链接：https://arxiv.org/abs/1502.03167
5. **SGDR 余弦退火学习率调度**  
   Ilya Loshchilov, Frank Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts*. ICLR 2017 (arXiv:1608.03983).  
   链接：https://arxiv.org/abs/1608.03983
6. **FP16 混合精度训练与动态损失缩放（Dynamic Loss Scaling / `GradScaler`）**  
   Paulius Micikevicius, Sharan Narang, Jonah Alben, Gregory Diamos, Erich Elsen, David Garcia, Boris Ginsburg, Michael Houston, Oleksii Kuchaiev, Ganesh Venkatesh, Hao Wu. *Mixed Precision Training*. ICLR 2018 (arXiv:1710.03740).  
   链接：https://arxiv.org/abs/1710.03740

## 2. 框架语义参考与官方文档

1. **InfiniTrain 训练框架主仓库**  
   InfiniTensor Organization. *InfiniTrain: C++ Deep Learning Training Framework*.  
   链接：https://github.com/InfiniTensor/InfiniTrain
2. **PyTorch `torch.nn` 算子语义规范（`Conv2d`, `BatchNorm2d`, `MaxPool2d`, `AdaptiveAvgPool2d`, `ReLU`, `ReLU6`, `Flatten`, `SGD`, `CosineAnnealingLR`）**  
   - https://docs.pytorch.org/docs/stable/nn.html
   - https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
   - https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/batchnorm.py
3. **torchvision 标准网络结构参考**  
   - ResNet: https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
   - MobileNetV2: https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv2.py
4. **NVIDIA CUDA / cuBLAS / NCCL / CUB 官方开发文档**  
   - CUDA C++ Programming Guide & Blackwell (`sm_120`) Compatibility Guide: https://docs.nvidia.com/cuda/
   - cuBLAS `cublasGemmEx` / `cublasGemmStridedBatchedEx` API Reference: https://docs.nvidia.com/cuda/cublas/
   - NCCL Collective Communication Documentation: https://docs.nvidia.com/deeplearning/nccl/
5. **CIFAR-10 数据集二进制格式说明**  
   Alex Krizhevsky. *Learning Multiple Layers of Features from Tiny Images*, 2009.  
   链接：https://www.cs.toronto.edu/~kriz/cifar.html
6. **Safetensors 二进制模型权重存储格式规范**  
   HuggingFace Inc. *Safetensors: Simple, Safe Way to Store and Distribute Tensors*.  
   链接：https://huggingface.co/docs/safetensors/index
