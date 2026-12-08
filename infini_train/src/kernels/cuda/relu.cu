#include <cstddef>
#include <cstdint>
#include <memory>

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/common/cuda/kernel_helper.cuh"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {
namespace {

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 0xFu) == 0;
}

__global__ void ReLUForwardFloat4Kernel(const float *__restrict__ input,
                                        float *__restrict__ output,
                                        size_t numel) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_n = numel / 4;
  if (idx < vec_n) {
    const float4 v = reinterpret_cast<const float4 *>(input)[idx];
    float4 out;
    out.x = v.x > 0.0f ? v.x : 0.0f;
    out.y = v.y > 0.0f ? v.y : 0.0f;
    out.z = v.z > 0.0f ? v.z : 0.0f;
    out.w = v.w > 0.0f ? v.w : 0.0f;
    reinterpret_cast<float4 *>(output)[idx] = out;
  }
  const size_t tail = vec_n * 4 + idx;
  if (idx < 4 && tail < numel) {
    const float x = input[tail];
    output[tail] = x > 0.0f ? x : 0.0f;
  }
}

__global__ void ReLUBackwardFloat4Kernel(const float *__restrict__ saved,
                                         const float *__restrict__ grad_output,
                                         float *__restrict__ grad_input,
                                         size_t numel) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_n = numel / 4;
  if (idx < vec_n) {
    const float4 v = reinterpret_cast<const float4 *>(saved)[idx];
    const float4 dy = reinterpret_cast<const float4 *>(grad_output)[idx];
    float4 dx;
    dx.x = v.x > 0.0f ? dy.x : 0.0f;
    dx.y = v.y > 0.0f ? dy.y : 0.0f;
    dx.z = v.z > 0.0f ? dy.z : 0.0f;
    dx.w = v.w > 0.0f ? dy.w : 0.0f;
    reinterpret_cast<float4 *>(grad_input)[idx] = dx;
  }
  const size_t tail = vec_n * 4 + idx;
  if (idx < 4 && tail < numel) {
    grad_input[tail] = saved[tail] > 0.0f ? grad_output[tail] : 0.0f;
  }
}

__global__ void ReLU6ForwardFloat4Kernel(const float *__restrict__ input,
                                         float *__restrict__ output,
                                         size_t numel) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_n = numel / 4;
  if (idx < vec_n) {
    const float4 v = reinterpret_cast<const float4 *>(input)[idx];
    float4 out;
    out.x = v.x <= 0.0f ? 0.0f : (v.x >= 6.0f ? 6.0f : v.x);
    out.y = v.y <= 0.0f ? 0.0f : (v.y >= 6.0f ? 6.0f : v.y);
    out.z = v.z <= 0.0f ? 0.0f : (v.z >= 6.0f ? 6.0f : v.z);
    out.w = v.w <= 0.0f ? 0.0f : (v.w >= 6.0f ? 6.0f : v.w);
    reinterpret_cast<float4 *>(output)[idx] = out;
  }
  const size_t tail = vec_n * 4 + idx;
  if (idx < 4 && tail < numel) {
    const float x = input[tail];
    output[tail] = x <= 0.0f ? 0.0f : (x >= 6.0f ? 6.0f : x);
  }
}

__global__ void ReLU6BackwardFloat4Kernel(const float *__restrict__ saved,
                                          const float *__restrict__ grad_output,
                                          float *__restrict__ grad_input,
                                          size_t numel) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_n = numel / 4;
  if (idx < vec_n) {
    const float4 v = reinterpret_cast<const float4 *>(saved)[idx];
    const float4 dy = reinterpret_cast<const float4 *>(grad_output)[idx];
    float4 dx;
    dx.x = (v.x > 0.0f && v.x < 6.0f) ? dy.x : 0.0f;
    dx.y = (v.y > 0.0f && v.y < 6.0f) ? dy.y : 0.0f;
    dx.z = (v.z > 0.0f && v.z < 6.0f) ? dy.z : 0.0f;
    dx.w = (v.w > 0.0f && v.w < 6.0f) ? dy.w : 0.0f;
    reinterpret_cast<float4 *>(grad_input)[idx] = dx;
  }
  const size_t tail = vec_n * 4 + idx;
  if (idx < 4 && tail < numel) {
    const float x = saved[tail];
    grad_input[tail] = (x > 0.0f && x < 6.0f) ? grad_output[tail] : 0.0f;
  }
}

template <typename T>
__global__ void ReLUForwardKernel(const T *__restrict__ input,
                                  T *__restrict__ output, size_t numel) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    const float x = common::cuda::Cast<float>(input[idx]);
    output[idx] = common::cuda::Cast<T>(x > 0.0f ? x : 0.0f);
  }
}

template <typename T>
__global__ void ReLUBackwardKernel(const T *__restrict__ saved,
                                   const T *__restrict__ grad_output,
                                   T *__restrict__ grad_input, size_t numel) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    const float x = common::cuda::Cast<float>(saved[idx]);
    const float dy = common::cuda::Cast<float>(grad_output[idx]);
    grad_input[idx] = common::cuda::Cast<T>(x > 0.0f ? dy : 0.0f);
  }
}

template <typename T>
__global__ void ReLU6ForwardKernel(const T *__restrict__ input,
                                   T *__restrict__ output, size_t numel) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    const float x = common::cuda::Cast<float>(input[idx]);
    const float y = x <= 0.0f ? 0.0f : (x >= 6.0f ? 6.0f : x);
    output[idx] = common::cuda::Cast<T>(y);
  }
}

template <typename T>
__global__ void ReLU6BackwardKernel(const T *__restrict__ saved,
                                    const T *__restrict__ grad_output,
                                    T *__restrict__ grad_input, size_t numel) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    const float x = common::cuda::Cast<float>(saved[idx]);
    const float dy = common::cuda::Cast<float>(grad_output[idx]);
    grad_input[idx] = common::cuda::Cast<T>((x > 0.0f && x < 6.0f) ? dy : 0.0f);
  }
}

}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  const size_t numel = input->NumElements();
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  if (numel == 0) {
    return output;
  }

  const auto device = input->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;

  if (input->Dtype() == DataType::kFLOAT32 && numel >= 4 &&
      IsAligned16(input->DataPtr()) && IsAligned16(output->DataPtr())) {
    const size_t vec_n = (numel + 3) / 4;
    const int blocks = static_cast<int>((vec_n + kThreads - 1) / kThreads);
    ReLUForwardFloat4Kernel<<<blocks, kThreads, 0, cuda_stream>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<float *>(output->DataPtr()), numel);
    return output;
  }

  const int blocks = static_cast<int>((numel + kThreads - 1) / kThreads);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        ReLUForwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), numel);
      },
      "CUDA ReLUForward");
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &saved,
    const std::shared_ptr<Tensor> &grad_output) {
  const size_t numel = saved->NumElements();
  auto grad_input = std::make_shared<Tensor>(
      saved->Dims(), grad_output->Dtype(), saved->GetDevice());
  if (numel == 0) {
    return grad_input;
  }

  const auto device = saved->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;

  if (grad_output->Dtype() == DataType::kFLOAT32 && numel >= 4 &&
      IsAligned16(saved->DataPtr()) && IsAligned16(grad_output->DataPtr()) &&
      IsAligned16(grad_input->DataPtr())) {
    const size_t vec_n = (numel + 3) / 4;
    const int blocks = static_cast<int>((vec_n + kThreads - 1) / kThreads);
    ReLUBackwardFloat4Kernel<<<blocks, kThreads, 0, cuda_stream>>>(
        static_cast<const float *>(saved->DataPtr()),
        static_cast<const float *>(grad_output->DataPtr()),
        static_cast<float *>(grad_input->DataPtr()), numel);
    return grad_input;
  }

  const int blocks = static_cast<int>((numel + kThreads - 1) / kThreads);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        ReLUBackwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(saved->DataPtr()),
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), numel);
      },
      "CUDA ReLUBackward");
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  const size_t numel = input->NumElements();
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  if (numel == 0) {
    return output;
  }

  const auto device = input->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;

  if (input->Dtype() == DataType::kFLOAT32 && numel >= 4 &&
      IsAligned16(input->DataPtr()) && IsAligned16(output->DataPtr())) {
    const size_t vec_n = (numel + 3) / 4;
    const int blocks = static_cast<int>((vec_n + kThreads - 1) / kThreads);
    ReLU6ForwardFloat4Kernel<<<blocks, kThreads, 0, cuda_stream>>>(
        static_cast<const float *>(input->DataPtr()),
        static_cast<float *>(output->DataPtr()), numel);
    return output;
  }

  const int blocks = static_cast<int>((numel + kThreads - 1) / kThreads);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        ReLU6ForwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()), numel);
      },
      "CUDA ReLU6Forward");
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &saved,
    const std::shared_ptr<Tensor> &grad_output) {
  const size_t numel = saved->NumElements();
  auto grad_input = std::make_shared<Tensor>(
      saved->Dims(), grad_output->Dtype(), saved->GetDevice());
  if (numel == 0) {
    return grad_input;
  }

  const auto device = saved->GetDevice();
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;

  if (grad_output->Dtype() == DataType::kFLOAT32 && numel >= 4 &&
      IsAligned16(saved->DataPtr()) && IsAligned16(grad_output->DataPtr()) &&
      IsAligned16(grad_input->DataPtr())) {
    const size_t vec_n = (numel + 3) / 4;
    const int blocks = static_cast<int>((vec_n + kThreads - 1) / kThreads);
    ReLU6BackwardFloat4Kernel<<<blocks, kThreads, 0, cuda_stream>>>(
        static_cast<const float *>(saved->DataPtr()),
        static_cast<const float *>(grad_output->DataPtr()),
        static_cast<float *>(grad_input->DataPtr()), numel);
    return grad_input;
  }

  const int blocks = static_cast<int>((numel + kThreads - 1) / kThreads);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        ReLU6BackwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(saved->DataPtr()),
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), numel);
      },
      "CUDA ReLU6Backward");
  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_RELU_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_RELU_KERNEL(ReLUForward)
REGISTER_CUDA_RELU_KERNEL(ReLUBackward)
REGISTER_CUDA_RELU_KERNEL(ReLU6Forward)
REGISTER_CUDA_RELU_KERNEL(ReLU6Backward)

#undef REGISTER_CUDA_RELU_KERNEL
