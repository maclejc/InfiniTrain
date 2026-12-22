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

template <typename T>
struct Vec128Traits;

template <>
struct Vec128Traits<float> {
  static constexpr int kElems = 4;
  __device__ __forceinline__ static void Load(const float *ptr, size_t vec_idx,
                                              float (&out)[4]) {
    const float4 v = reinterpret_cast<const float4 *>(ptr)[vec_idx];
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }
  __device__ __forceinline__ static void Store(float *ptr, size_t vec_idx,
                                               const float (&in)[4]) {
    float4 v{in[0], in[1], in[2], in[3]};
    reinterpret_cast<float4 *>(ptr)[vec_idx] = v;
  }
};

template <>
struct Vec128Traits<__half> {
  static constexpr int kElems = 8;
  __device__ __forceinline__ static void Load(const __half *ptr, size_t vec_idx,
                                              float (&out)[8]) {
    const uint4 raw = reinterpret_cast<const uint4 *>(ptr)[vec_idx];
    const __half2 *h2 = reinterpret_cast<const __half2 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f2 = __half22float2(h2[i]);
      out[2 * i] = f2.x;
      out[2 * i + 1] = f2.y;
    }
  }
  __device__ __forceinline__ static void Store(__half *ptr, size_t vec_idx,
                                               const float (&in)[8]) {
    uint4 raw;
    __half2 *h2 = reinterpret_cast<__half2 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      h2[i] = __floats2half2_rn(in[2 * i], in[2 * i + 1]);
    }
    reinterpret_cast<uint4 *>(ptr)[vec_idx] = raw;
  }
};

template <>
struct Vec128Traits<__nv_bfloat16> {
  static constexpr int kElems = 8;
  __device__ __forceinline__ static void Load(const __nv_bfloat16 *ptr,
                                              size_t vec_idx, float (&out)[8]) {
    const uint4 raw = reinterpret_cast<const uint4 *>(ptr)[vec_idx];
    const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f2 = __bfloat1622float2(b2[i]);
      out[2 * i] = f2.x;
      out[2 * i + 1] = f2.y;
    }
  }
  __device__ __forceinline__ static void Store(__nv_bfloat16 *ptr,
                                               size_t vec_idx,
                                               const float (&in)[8]) {
    uint4 raw;
    __nv_bfloat162 *b2 = reinterpret_cast<__nv_bfloat162 *>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      b2[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
    }
    reinterpret_cast<uint4 *>(ptr)[vec_idx] = raw;
  }
};

template <typename T>
__global__ void ReLUForwardVec128Kernel(const T *__restrict__ input,
                                        T *__restrict__ output, size_t numel) {
  constexpr int kVec = Vec128Traits<T>::kElems;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_n = numel / kVec;
  if (idx < vec_n) {
    float v[kVec];
    Vec128Traits<T>::Load(input, idx, v);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      v[i] = !(v[i] <= 0.0f) ? v[i] : 0.0f;
    }
    Vec128Traits<T>::Store(output, idx, v);
  }
  const size_t tail = vec_n * kVec + idx;
  if (idx < static_cast<size_t>(kVec) && tail < numel) {
    const float x = common::cuda::Cast<float>(input[tail]);
    output[tail] = common::cuda::Cast<T>(!(x <= 0.0f) ? x : 0.0f);
  }
}

template <typename T>
__global__ void ReLUBackwardVec128Kernel(const T *__restrict__ saved,
                                         const T *__restrict__ grad_output,
                                         T *__restrict__ grad_input,
                                         size_t numel) {
  constexpr int kVec = Vec128Traits<T>::kElems;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_n = numel / kVec;
  if (idx < vec_n) {
    float v[kVec];
    float dy[kVec];
    Vec128Traits<T>::Load(saved, idx, v);
    Vec128Traits<T>::Load(grad_output, idx, dy);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      dy[i] = !(v[i] <= 0.0f) ? dy[i] : 0.0f;
    }
    Vec128Traits<T>::Store(grad_input, idx, dy);
  }
  const size_t tail = vec_n * kVec + idx;
  if (idx < static_cast<size_t>(kVec) && tail < numel) {
    const float x = common::cuda::Cast<float>(saved[tail]);
    const float dy = common::cuda::Cast<float>(grad_output[tail]);
    grad_input[tail] = common::cuda::Cast<T>(!(x <= 0.0f) ? dy : 0.0f);
  }
}

template <typename T>
__global__ void ReLU6ForwardVec128Kernel(const T *__restrict__ input,
                                         T *__restrict__ output, size_t numel) {
  constexpr int kVec = Vec128Traits<T>::kElems;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_n = numel / kVec;
  if (idx < vec_n) {
    float v[kVec];
    Vec128Traits<T>::Load(input, idx, v);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      v[i] = v[i] <= 0.0f ? 0.0f : (v[i] >= 6.0f ? 6.0f : v[i]);
    }
    Vec128Traits<T>::Store(output, idx, v);
  }
  const size_t tail = vec_n * kVec + idx;
  if (idx < static_cast<size_t>(kVec) && tail < numel) {
    const float x = common::cuda::Cast<float>(input[tail]);
    output[tail] =
        common::cuda::Cast<T>(x <= 0.0f ? 0.0f : (x >= 6.0f ? 6.0f : x));
  }
}

template <typename T>
__global__ void ReLU6BackwardVec128Kernel(const T *__restrict__ saved,
                                          const T *__restrict__ grad_output,
                                          T *__restrict__ grad_input,
                                          size_t numel) {
  constexpr int kVec = Vec128Traits<T>::kElems;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t vec_n = numel / kVec;
  if (idx < vec_n) {
    float v[kVec];
    float dy[kVec];
    Vec128Traits<T>::Load(saved, idx, v);
    Vec128Traits<T>::Load(grad_output, idx, dy);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      dy[i] = (v[i] <= 0.0f || v[i] >= 6.0f) ? 0.0f : dy[i];
    }
    Vec128Traits<T>::Store(grad_input, idx, dy);
  }
  const size_t tail = vec_n * kVec + idx;
  if (idx < static_cast<size_t>(kVec) && tail < numel) {
    const float x = common::cuda::Cast<float>(saved[tail]);
    const float dy = common::cuda::Cast<float>(grad_output[tail]);
    grad_input[tail] =
        common::cuda::Cast<T>((x <= 0.0f || x >= 6.0f) ? 0.0f : dy);
  }
}

template <typename T>
__global__ void ReLUForwardKernel(const T *__restrict__ input,
                                  T *__restrict__ output, size_t numel) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < numel) {
    const float x = common::cuda::Cast<float>(input[idx]);
    output[idx] = common::cuda::Cast<T>(!(x <= 0.0f) ? x : 0.0f);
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
    grad_input[idx] = common::cuda::Cast<T>(!(x <= 0.0f) ? dy : 0.0f);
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
    grad_input[idx] =
        common::cuda::Cast<T>((x <= 0.0f || x >= 6.0f) ? 0.0f : dy);
  }
}

}  // namespace

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  const size_t numel = input->NumElements();
  const auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  if (numel == 0) {
    return output;
  }

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;

  if (IsAligned16(input->DataPtr()) && IsAligned16(output->DataPtr()) &&
      numel >= 8) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
          if constexpr (std::is_same_v<T, float> || std::is_same_v<T, __half> ||
                        std::is_same_v<T, __nv_bfloat16>) {
            constexpr int kVec = Vec128Traits<T>::kElems;
            const size_t vec_n = (numel + kVec - 1) / kVec;
            const int blocks =
                static_cast<int>((vec_n + kThreads - 1) / kThreads);
            ReLUForwardVec128Kernel<T><<<blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<T *>(output->DataPtr()), numel);
          } else {
            const int blocks =
                static_cast<int>((numel + kThreads - 1) / kThreads);
            ReLUForwardKernel<T><<<blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<T *>(output->DataPtr()), numel);
          }
        },
        "CUDA ReLUForwardVec128");
    CUDA_CHECK(cudaGetLastError());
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
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &saved,
    const std::shared_ptr<Tensor> &grad_output) {
  const size_t numel = saved->NumElements();
  const auto device = saved->GetDevice();
  core::DeviceGuard guard(device);
  auto grad_input =
      std::make_shared<Tensor>(saved->Dims(), grad_output->Dtype(), device);
  if (numel == 0) {
    return grad_input;
  }

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;

  if (IsAligned16(saved->DataPtr()) && IsAligned16(grad_output->DataPtr()) &&
      IsAligned16(grad_input->DataPtr()) && numel >= 8) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        grad_output->Dtype(),
        [=]<typename T>() {
          if constexpr (std::is_same_v<T, float> || std::is_same_v<T, __half> ||
                        std::is_same_v<T, __nv_bfloat16>) {
            constexpr int kVec = Vec128Traits<T>::kElems;
            const size_t vec_n = (numel + kVec - 1) / kVec;
            const int blocks =
                static_cast<int>((vec_n + kThreads - 1) / kThreads);
            ReLUBackwardVec128Kernel<T><<<blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(saved->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), numel);
          } else {
            const int blocks =
                static_cast<int>((numel + kThreads - 1) / kThreads);
            ReLUBackwardKernel<T><<<blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(saved->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), numel);
          }
        },
        "CUDA ReLUBackwardVec128");
    CUDA_CHECK(cudaGetLastError());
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
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  const size_t numel = input->NumElements();
  const auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
  if (numel == 0) {
    return output;
  }

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;

  if (IsAligned16(input->DataPtr()) && IsAligned16(output->DataPtr()) &&
      numel >= 8) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
          if constexpr (std::is_same_v<T, float> || std::is_same_v<T, __half> ||
                        std::is_same_v<T, __nv_bfloat16>) {
            constexpr int kVec = Vec128Traits<T>::kElems;
            const size_t vec_n = (numel + kVec - 1) / kVec;
            const int blocks =
                static_cast<int>((vec_n + kThreads - 1) / kThreads);
            ReLU6ForwardVec128Kernel<T><<<blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<T *>(output->DataPtr()), numel);
          } else {
            const int blocks =
                static_cast<int>((numel + kThreads - 1) / kThreads);
            ReLU6ForwardKernel<T><<<blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<T *>(output->DataPtr()), numel);
          }
        },
        "CUDA ReLU6ForwardVec128");
    CUDA_CHECK(cudaGetLastError());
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
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &saved,
    const std::shared_ptr<Tensor> &grad_output) {
  const size_t numel = saved->NumElements();
  const auto device = saved->GetDevice();
  core::DeviceGuard guard(device);
  auto grad_input =
      std::make_shared<Tensor>(saved->Dims(), grad_output->Dtype(), device);
  if (numel == 0) {
    return grad_input;
  }

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;

  if (IsAligned16(saved->DataPtr()) && IsAligned16(grad_output->DataPtr()) &&
      IsAligned16(grad_input->DataPtr()) && numel >= 8) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        grad_output->Dtype(),
        [=]<typename T>() {
          if constexpr (std::is_same_v<T, float> || std::is_same_v<T, __half> ||
                        std::is_same_v<T, __nv_bfloat16>) {
            constexpr int kVec = Vec128Traits<T>::kElems;
            const size_t vec_n = (numel + kVec - 1) / kVec;
            const int blocks =
                static_cast<int>((vec_n + kThreads - 1) / kThreads);
            ReLU6BackwardVec128Kernel<T><<<blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(saved->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), numel);
          } else {
            const int blocks =
                static_cast<int>((numel + kThreads - 1) / kThreads);
            ReLU6BackwardKernel<T><<<blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(saved->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(grad_input->DataPtr()), numel);
          }
        },
        "CUDA ReLU6BackwardVec128");
    CUDA_CHECK(cudaGetLastError());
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
  CUDA_CHECK(cudaGetLastError());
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
