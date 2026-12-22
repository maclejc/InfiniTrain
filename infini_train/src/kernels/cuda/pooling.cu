#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <tuple>
#include <vector>

#include <cub/block/block_reduce.cuh>

#include "glog/logging.h"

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

__device__ __forceinline__ int64_t AdaptiveStartCuda(int64_t out_idx,
                                                     int64_t in_size,
                                                     int64_t out_size) {
  return (out_idx * in_size) / out_size;
}

__device__ __forceinline__ int64_t AdaptiveEndCuda(int64_t out_idx,
                                                   int64_t in_size,
                                                   int64_t out_size) {
  return ((out_idx + 1) * in_size + out_size - 1) / out_size;
}

template <typename T>
__global__ void MaxPool2dForwardKernel(const T *__restrict__ input,
                                       T *__restrict__ output,
                                       int64_t *__restrict__ indices,
                                       int64_t total_out, int64_t C, int64_t H,
                                       int64_t W, int64_t out_H, int64_t out_W,
                                       int64_t kH, int64_t kW, int64_t sH,
                                       int64_t sW, int64_t pH, int64_t pW) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_out) {
    return;
  }

  const int64_t ow = idx % out_W;
  const int64_t oh = (idx / out_W) % out_H;
  const int64_t nc = idx / (out_H * out_W);

  const int64_t h_start = oh * sH - pH;
  const int64_t w_start = ow * sW - pW;
  const int64_t h0 = h_start < 0 ? 0 : h_start;
  const int64_t w0 = w_start < 0 ? 0 : w_start;
  const int64_t h1 = (h_start + kH) > H ? H : (h_start + kH);
  const int64_t w1 = (w_start + kW) > W ? W : (w_start + kW);

  const T *in_nc = input + nc * H * W;
  float max_val = -INFINITY;
  int64_t max_idx = -1;
  for (int64_t ih = h0; ih < h1; ++ih) {
    for (int64_t iw = w0; iw < w1; ++iw) {
      const float v = common::cuda::Cast<float>(in_nc[ih * W + iw]);
      if (v > max_val || max_idx == -1 || (isnan(v) && !isnan(max_val))) {
        max_val = v;
        max_idx = ih * W + iw;
      }
    }
  }
  output[idx] = common::cuda::Cast<T>(max_val);
  indices[idx] = max_idx;
}

template <typename T>
__global__ void MaxPool2dBackwardKernel(const T *__restrict__ grad_output,
                                        const int64_t *__restrict__ indices,
                                        T *__restrict__ grad_input,
                                        int64_t total_out, int64_t total_in,
                                        int64_t HW, int64_t out_HW) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_out) {
    return;
  }
  const int64_t nc = idx / out_HW;
  const int64_t max_idx = indices[idx];
  if (max_idx >= 0) {
    common::cuda::fastAtomicAdd(grad_input, nc * HW + max_idx, total_in,
                                grad_output[idx], true);
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void AdaptiveAvgPool2d1x1ForwardKernel(const T *__restrict__ input,
                                                  T *__restrict__ output,
                                                  int64_t NC, int64_t HW) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  const int64_t nc = blockIdx.x;
  if (nc >= NC) {
    return;
  }
  const T *in_nc = input + nc * HW;
  double sum = 0.0;
  for (int64_t i = threadIdx.x; i < HW; i += BLOCK_SIZE) {
    sum += static_cast<double>(common::cuda::Cast<float>(in_nc[i]));
  }
  const double total = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    output[nc] = common::cuda::Cast<T>(
        static_cast<float>(total / static_cast<double>(HW)));
  }
}

template <typename T>
__global__ void AdaptiveAvgPool2d1x1BackwardKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input,
    int64_t total_in, int64_t HW) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_in) {
    return;
  }
  const int64_t nc = idx / HW;
  const float dy = common::cuda::Cast<float>(grad_output[nc]);
  grad_input[idx] = common::cuda::Cast<T>(dy / static_cast<float>(HW));
}

template <typename T>
__global__ void AdaptiveAvgPool2dGeneralForwardKernel(
    const T *__restrict__ input, T *__restrict__ output, int64_t total_out,
    int64_t H, int64_t W, int64_t out_H, int64_t out_W) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_out) {
    return;
  }
  const int64_t ow = idx % out_W;
  const int64_t oh = (idx / out_W) % out_H;
  const int64_t nc = idx / (out_H * out_W);

  const int64_t ih0 = AdaptiveStartCuda(oh, H, out_H);
  const int64_t ih1 = AdaptiveEndCuda(oh, H, out_H);
  const int64_t iw0 = AdaptiveStartCuda(ow, W, out_W);
  const int64_t iw1 = AdaptiveEndCuda(ow, W, out_W);

  const T *in_nc = input + nc * H * W;
  double sum = 0.0;
  for (int64_t ih = ih0; ih < ih1; ++ih) {
    for (int64_t iw = iw0; iw < iw1; ++iw) {
      sum += static_cast<double>(common::cuda::Cast<float>(in_nc[ih * W + iw]));
    }
  }
  const int64_t area = (ih1 - ih0) * (iw1 - iw0);
  output[idx] = common::cuda::Cast<T>(
      static_cast<float>(sum / static_cast<double>(area)));
}

template <typename T>
__global__ void AdaptiveAvgPool2dGeneralBackwardKernel(
    const T *__restrict__ grad_output, T *__restrict__ grad_input,
    int64_t total_out, int64_t total_in, int64_t H, int64_t W, int64_t out_H,
    int64_t out_W) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_out) {
    return;
  }
  const int64_t ow = idx % out_W;
  const int64_t oh = (idx / out_W) % out_H;
  const int64_t nc = idx / (out_H * out_W);

  const int64_t ih0 = AdaptiveStartCuda(oh, H, out_H);
  const int64_t ih1 = AdaptiveEndCuda(oh, H, out_H);
  const int64_t iw0 = AdaptiveStartCuda(ow, W, out_W);
  const int64_t iw1 = AdaptiveEndCuda(ow, W, out_W);
  const float area = static_cast<float>((ih1 - ih0) * (iw1 - iw0));
  const T val =
      common::cuda::Cast<T>(common::cuda::Cast<float>(grad_output[idx]) / area);
  const int64_t base = nc * H * W;
  for (int64_t ih = ih0; ih < ih1; ++ih) {
    for (int64_t iw = iw0; iw < iw1; ++iw) {
      common::cuda::fastAtomicAdd(grad_input, base + ih * W + iw, total_in, val,
                                  true);
    }
  }
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, std::array<int64_t, 2> kernel_size,
    std::array<int64_t, 2> stride, std::array<int64_t, 2> padding) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "MaxPool2d expects 4D NCHW tensor";

  const int64_t N = dims[0];
  CHECK_GE(N, 0);
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t kH = kernel_size[0];
  const int64_t kW = kernel_size[1];
  const int64_t sH = stride[0] > 0 ? stride[0] : kH;
  const int64_t sW = stride[1] > 0 ? stride[1] : kW;
  const int64_t pH = padding[0];
  const int64_t pW = padding[1];
  CHECK_GT(kH, 0);
  CHECK_GT(kW, 0);
  CHECK_GT(sH, 0);
  CHECK_GT(sW, 0);
  CHECK_GE(pH, 0);
  CHECK_GE(pW, 0);
  CHECK_LE(pH, kH / 2) << "pad should be at most half of kernel height";
  CHECK_LE(pW, kW / 2) << "pad should be at most half of kernel width";

  const int64_t out_H = (H + 2 * pH - kH) / sH + 1;
  const int64_t out_W = (W + 2 * pW - kW) / sW + 1;
  CHECK_GT(out_H, 0);
  CHECK_GT(out_W, 0);

  const auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, out_H, out_W}, input->Dtype(), device);
  auto indices = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, out_H, out_W}, DataType::kINT64, device);

  const int64_t total_out = N * C * out_H * out_W;
  if (total_out == 0) {
    return {output, indices};
  }
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((total_out + kThreads - 1) / kThreads);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      input->Dtype(),
      [=]<typename T>() {
        MaxPool2dForwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(output->DataPtr()),
            static_cast<int64_t *>(indices->DataPtr()), total_out, C, H, W,
            out_H, out_W, kH, kW, sH, sW, pH, pW);
      },
      "CUDA MaxPool2dForward");
  CUDA_CHECK(cudaGetLastError());
  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(input_dims.size(), 4);
  const auto device = grad_output->GetDevice();
  core::DeviceGuard guard(device);
  auto grad_input =
      std::make_shared<Tensor>(input_dims, grad_output->Dtype(), device);
  if (grad_input->NumElements() == 0 || grad_output->NumElements() == 0) {
    return grad_input;
  }
  grad_input->Fill(0.0f);

  const int64_t total_in = static_cast<int64_t>(grad_input->NumElements());
  const int64_t total_out = static_cast<int64_t>(grad_output->NumElements());
  if (total_in == 0 || total_out == 0) {
    return grad_input;
  }
  const int64_t HW = input_dims[2] * input_dims[3];
  const int64_t out_HW = grad_output->Dims()[2] * grad_output->Dims()[3];

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((total_out + kThreads - 1) / kThreads);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      grad_output->Dtype(),
      [=]<typename T>() {
        MaxPool2dBackwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<const int64_t *>(indices->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), total_out, total_in, HW,
            out_HW);
      },
      "CUDA MaxPool2dBackward");
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, std::array<int64_t, 2> output_size) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "AdaptiveAvgPool2d expects 4D NCHW tensor";
  const int64_t N = dims[0];
  CHECK_GE(N, 0);
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t out_H = output_size[0];
  const int64_t out_W = output_size[1];
  CHECK_GT(out_H, 0);
  CHECK_GT(out_W, 0);

  const auto device = input->GetDevice();
  core::DeviceGuard guard(device);
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, out_H, out_W}, input->Dtype(), device);
  if (output->NumElements() == 0) {
    return output;
  }
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (out_H == 1 && out_W == 1) {
    constexpr int kBlock = 256;
    const int num_blocks = static_cast<int>(N * C);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
          AdaptiveAvgPool2d1x1ForwardKernel<kBlock>
              <<<num_blocks, kBlock, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(output->DataPtr()), N * C, H * W);
        },
        "CUDA AdaptiveAvgPool2dForward");
  } else {
    const int64_t total_out = N * C * out_H * out_W;
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total_out + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
          AdaptiveAvgPool2dGeneralForwardKernel<<<blocks, kThreads, 0,
                                                  cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(output->DataPtr()), total_out, H, W, out_H,
              out_W);
        },
        "CUDA AdaptiveAvgPool2dForward");
  }
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0];
  const int64_t C = input_dims[1];
  const int64_t H = input_dims[2];
  const int64_t W = input_dims[3];
  const int64_t out_H = grad_output->Dims()[2];
  const int64_t out_W = grad_output->Dims()[3];

  const auto device = grad_output->GetDevice();
  core::DeviceGuard guard(device);
  auto grad_input =
      std::make_shared<Tensor>(input_dims, grad_output->Dtype(), device);
  if (grad_input->NumElements() == 0 || grad_output->NumElements() == 0) {
    return grad_input;
  }
  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (out_H == 1 && out_W == 1) {
    const int64_t total_in = N * C * H * W;
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total_in + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        grad_output->Dtype(),
        [=]<typename T>() {
          AdaptiveAvgPool2d1x1BackwardKernel<<<blocks, kThreads, 0,
                                               cuda_stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), total_in, H * W);
        },
        "CUDA AdaptiveAvgPool2dBackward");
  } else {
    grad_input->Fill(0.0f);
    const int64_t total_out = N * C * out_H * out_W;
    const int64_t total_in = N * C * H * W;
    constexpr int kThreads = 256;
    const int blocks = static_cast<int>((total_out + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        grad_output->Dtype(),
        [=]<typename T>() {
          AdaptiveAvgPool2dGeneralBackwardKernel<<<blocks, kThreads, 0,
                                                   cuda_stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), total_out, total_in, H,
              W, out_H, out_W);
        },
        "CUDA AdaptiveAvgPool2dBackward");
  }
  CUDA_CHECK(cudaGetLastError());
  return grad_input;
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_POOLING_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_POOLING_KERNEL(MaxPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(MaxPool2dBackward)
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CUDA_POOLING_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CUDA_POOLING_KERNEL
