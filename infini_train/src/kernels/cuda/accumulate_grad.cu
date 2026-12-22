#include <cmath>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

template <typename GradT, typename DstT>
__global__ void AccumulateGradKernel(const GradT *grad_ptr, float rate,
                                     DstT *tensor_ptr, size_t num_elements) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    const float cur = common::cuda::Cast<float>(tensor_ptr[idx]);
    const float g = common::cuda::Cast<float>(grad_ptr[idx]);
    tensor_ptr[idx] = common::cuda::Cast<DstT>(cur + rate * g);
  }
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  size_t num_elements = gradient->NumElements();
  if (num_elements == 0) {
    return;
  }

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = tensor->GetDevice();
  core::DeviceGuard guard(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (gradient->Dtype() == tensor->Dtype()) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        tensor->Dtype(),
        [=]<typename DstT>() {
          AccumulateGradKernel<DstT, DstT>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const DstT *>(gradient->DataPtr()), rate,
                  static_cast<DstT *>(tensor->DataPtr()), num_elements);
        },
        "CUDA AccumulateGrad");
  } else {
    auto grad_f32 =
        gradient->Dtype() == DataType::kFLOAT32
            ? gradient
            : std::make_shared<Tensor>(gradient->To(DataType::kFLOAT32));
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        tensor->Dtype(),
        [=]<typename DstT>() {
          AccumulateGradKernel<float, DstT>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const float *>(grad_f32->DataPtr()), rate,
                  static_cast<DstT *>(tensor->DataPtr()), num_elements);
        },
        "CUDA AccumulateGradMixed");
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename T>
__global__ void AdamAccumulateGradKernel(const T *grad_data, T *param_data,
                                         size_t num_elements, T *m_data,
                                         T *v_data, float learning_rate,
                                         float beta1, float beta2, float eps,
                                         const float bias_correction_m,
                                         const float bias_correction_v) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    m_data[idx] =
        common::cuda::Fma(common::cuda::Cast<T>(beta1), m_data[idx],
                          common::cuda::Cast<T>(1 - beta1) * grad_data[idx]);
    v_data[idx] = common::cuda::Fma(
        common::cuda::Cast<T>(beta2), v_data[idx],
        common::cuda::Cast<T>(1 - beta2) * grad_data[idx] * grad_data[idx]);

    const float m_hat =
        common::cuda::Cast<float>(m_data[idx]) / bias_correction_m;
    const float v_hat =
        common::cuda::Cast<float>(v_data[idx]) / bias_correction_v;

    param_data[idx] = common::cuda::Sub(
        param_data[idx],
        common::cuda::Cast<T>(learning_rate * m_hat *
                              __frcp_rn(__fsqrt_rn(v_hat) + eps)));
  }
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }

  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);

  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = grad->GetDevice();
  core::DeviceGuard guard(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        AdamAccumulateGradKernel<<<num_blocks, threads_per_block, 0,
                                   cuda_stream>>>(
            static_cast<const T *>(grad->DataPtr()),
            static_cast<T *>(param->DataPtr()), num_elements,
            static_cast<T *>(m->DataPtr()), static_cast<T *>(v->DataPtr()),
            learning_rate, beta1, beta2, eps, bias_correction_m,
            bias_correction_v);
      },
      "CUDA AdamAccumulateGrad");
  CUDA_CHECK(cudaGetLastError());
}
template <typename GradT, typename ParamT>
__global__ void SGDAccumulateGradKernel(const GradT *__restrict__ grad_data,
                                        ParamT *__restrict__ param_data,
                                        ParamT *__restrict__ vel_data,
                                        size_t num_elements,
                                        float learning_rate, float momentum,
                                        float dampening, float weight_decay,
                                        bool nesterov, int64_t t) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    float g = common::cuda::Cast<float>(grad_data[idx]);
    float p = common::cuda::Cast<float>(param_data[idx]);
    if (weight_decay != 0.0f) {
      g += weight_decay * p;
    }
    if (momentum != 0.0f && vel_data != nullptr) {
      float b = (t == 1)
                    ? g
                    : (momentum * common::cuda::Cast<float>(vel_data[idx]) +
                       (1.0f - dampening) * g);
      vel_data[idx] = common::cuda::Cast<ParamT>(b);
      g = nesterov ? (g + momentum * b) : b;
    }
    param_data[idx] = common::cuda::Cast<ParamT>(p - learning_rate * g);
  }
}

void SGDAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &velocity,
                       float learning_rate, float momentum, float dampening,
                       float weight_decay, bool nesterov, int64_t t) {
  size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }
  int threads_per_block = 256;
  int num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;

  auto device = param->GetDevice();
  core::DeviceGuard guard(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (grad->Dtype() == param->Dtype() &&
      (!velocity || velocity->Dtype() == param->Dtype())) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        param->Dtype(),
        [=]<typename ParamT>() {
          SGDAccumulateGradKernel<ParamT, ParamT>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const ParamT *>(grad->DataPtr()),
                  static_cast<ParamT *>(param->DataPtr()),
                  velocity ? static_cast<ParamT *>(velocity->DataPtr())
                           : nullptr,
                  num_elements, learning_rate, momentum, dampening,
                  weight_decay, nesterov, t);
        },
        "CUDA SGDAccumulateGrad");
  } else {
    auto grad_f32 =
        grad->Dtype() == DataType::kFLOAT32
            ? grad
            : std::make_shared<Tensor>(grad->To(DataType::kFLOAT32));
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        param->Dtype(),
        [=]<typename ParamT>() {
          SGDAccumulateGradKernel<float, ParamT>
              <<<num_blocks, threads_per_block, 0, cuda_stream>>>(
                  static_cast<const float *>(grad_f32->DataPtr()),
                  static_cast<ParamT *>(param->DataPtr()),
                  velocity ? static_cast<ParamT *>(velocity->DataPtr())
                           : nullptr,
                  num_elements, learning_rate, momentum, dampening,
                  weight_decay, nesterov, t);
        },
        "CUDA SGDAccumulateGradMixed");
  }
  CUDA_CHECK(cudaGetLastError());
}

template <typename T>
__global__ void GradUnscaleAndCheckFiniteKernel(
    T *__restrict__ grad_data, size_t num_elements, float inv_scale,
    int32_t *__restrict__ found_inf_flag) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    const float raw = common::cuda::Cast<float>(grad_data[idx]);
    const float unscaled = raw * inv_scale;
    const T casted = common::cuda::Cast<T>(unscaled);
    grad_data[idx] = casted;
    if (!isfinite(unscaled) || !isfinite(common::cuda::Cast<float>(casted))) {
      *found_inf_flag = 1;
    }
  }
}

void GradUnscaleAndCheckFinite(const std::shared_ptr<Tensor> &grad,
                               float inv_scale,
                               const std::shared_ptr<Tensor> &found_inf_flag) {
  const size_t num_elements = grad->NumElements();
  if (num_elements == 0) {
    return;
  }
  constexpr int kThreadsPerBlock = 256;
  const int num_blocks = static_cast<int>(
      (num_elements + kThreadsPerBlock - 1) / kThreadsPerBlock);

  auto device = grad->GetDevice();
  core::DeviceGuard guard(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [=]<typename T>() {
        GradUnscaleAndCheckFiniteKernel<<<num_blocks, kThreadsPerBlock, 0,
                                          cuda_stream>>>(
            static_cast<T *>(grad->DataPtr()), num_elements, inv_scale,
            static_cast<int32_t *>(found_inf_flag->DataPtr()));
      },
      "CUDA GradUnscaleAndCheckFinite");
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(GradUnscaleAndCheckFinite)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
