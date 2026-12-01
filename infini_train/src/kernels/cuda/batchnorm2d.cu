#include <cmath>
#include <cstdint>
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

__global__ void IncrementInt64Kernel(int64_t *ptr) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    ptr[0] += 1;
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void BatchNorm2dTrainStatsKernel(const T *__restrict__ input,
                                            float *__restrict__ running_mean,
                                            float *__restrict__ running_var,
                                            float *__restrict__ save_mean,
                                            float *__restrict__ save_invstd,
                                            int64_t N, int64_t C, int64_t HW,
                                            float eps, float momentum) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ double shared_mean;

  const int64_t c = blockIdx.x;
  if (c >= C) {
    return;
  }
  const int64_t M = N * HW;

  double sum = 0.0;
  for (int64_t idx = threadIdx.x; idx < M; idx += BLOCK_SIZE) {
    const int64_t n = idx / HW;
    const int64_t hw = idx % HW;
    sum += static_cast<double>(
        common::cuda::Cast<float>(input[(n * C + c) * HW + hw]));
  }
  const double total_sum = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    shared_mean = total_sum / static_cast<double>(M);
  }
  __syncthreads();

  const double mean_val = shared_mean;
  double sq_sum = 0.0;
  for (int64_t idx = threadIdx.x; idx < M; idx += BLOCK_SIZE) {
    const int64_t n = idx / HW;
    const int64_t hw = idx % HW;
    const double d = static_cast<double>(common::cuda::Cast<float>(
                         input[(n * C + c) * HW + hw])) -
                     mean_val;
    sq_sum += d * d;
  }
  const double total_sq_sum = BlockReduce(temp_storage).Sum(sq_sum);

  if (threadIdx.x == 0) {
    const double var_val = total_sq_sum / static_cast<double>(M);
    const double invstd = rsqrt(var_val + static_cast<double>(eps));
    save_mean[c] = static_cast<float>(mean_val);
    save_invstd[c] = static_cast<float>(invstd);

    const double unbiased_var =
        M > 1 ? total_sq_sum / static_cast<double>(M - 1) : var_val;
    const double mom = static_cast<double>(momentum);
    running_mean[c] = static_cast<float>(
        (1.0 - mom) * static_cast<double>(running_mean[c]) + mom * mean_val);
    running_var[c] = static_cast<float>(
        (1.0 - mom) * static_cast<double>(running_var[c]) + mom * unbiased_var);
  }
}

__global__ void BatchNorm2dEvalStatsKernel(
    const float *__restrict__ running_mean,
    const float *__restrict__ running_var, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, int64_t C, float eps) {
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c < C) {
    save_mean[c] = running_mean[c];
    save_invstd[c] = rsqrtf(running_var[c] + eps);
  }
}

template <typename T>
__global__ void BatchNorm2dForwardApplyKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const T *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, T *__restrict__ output,
    int64_t total_numel, int64_t C, int64_t HW) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_numel) {
    return;
  }
  const int64_t c = (idx / HW) % C;
  const float x = common::cuda::Cast<float>(input[idx]);
  const float gamma = common::cuda::Cast<float>(weight[c]);
  const float beta = common::cuda::Cast<float>(bias[c]);
  const float x_hat = (x - save_mean[c]) * save_invstd[c];
  output[idx] = common::cuda::Cast<T>(gamma * x_hat + beta);
}

template <int BLOCK_SIZE, typename T>
__global__ void BatchNorm2dParamGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    T *__restrict__ grad_weight, T *__restrict__ grad_bias, int64_t N,
    int64_t C, int64_t HW) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_w;
  __shared__ typename BlockReduce::TempStorage temp_b;

  const int64_t c = blockIdx.x;
  if (c >= C) {
    return;
  }
  const int64_t M = N * HW;
  const double mean_c = static_cast<double>(save_mean[c]);
  const double invstd_c = static_cast<double>(save_invstd[c]);

  double d_gamma = 0.0;
  double d_beta = 0.0;
  for (int64_t idx = threadIdx.x; idx < M; idx += BLOCK_SIZE) {
    const int64_t n = idx / HW;
    const int64_t hw = idx % HW;
    const int64_t offset = (n * C + c) * HW + hw;
    const double dy =
        static_cast<double>(common::cuda::Cast<float>(grad_output[offset]));
    const double x =
        static_cast<double>(common::cuda::Cast<float>(input[offset]));
    d_beta += dy;
    d_gamma += dy * (x - mean_c) * invstd_c;
  }
  const double sum_gamma = BlockReduce(temp_w).Sum(d_gamma);
  const double sum_beta = BlockReduce(temp_b).Sum(d_beta);
  if (threadIdx.x == 0) {
    grad_weight[c] = common::cuda::Cast<T>(static_cast<float>(sum_gamma));
    grad_bias[c] = common::cuda::Cast<T>(static_cast<float>(sum_beta));
  }
}

template <typename T>
__global__ void BatchNorm2dInputGradKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const T *__restrict__ grad_output, const T *__restrict__ grad_weight,
    const T *__restrict__ grad_bias, T *__restrict__ grad_input,
    int64_t total_numel, int64_t M, int64_t C, int64_t HW, bool training) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_numel) {
    return;
  }
  const int64_t c = (idx / HW) % C;
  const double gamma_c =
      static_cast<double>(common::cuda::Cast<float>(weight[c]));
  const double invstd_c = static_cast<double>(save_invstd[c]);
  const double dy =
      static_cast<double>(common::cuda::Cast<float>(grad_output[idx]));

  if (training) {
    const double mean_c = static_cast<double>(save_mean[c]);
    const double x = static_cast<double>(common::cuda::Cast<float>(input[idx]));
    const double x_hat = (x - mean_c) * invstd_c;
    const double d_beta =
        static_cast<double>(common::cuda::Cast<float>(grad_bias[c]));
    const double d_gamma =
        static_cast<double>(common::cuda::Cast<float>(grad_weight[c]));
    const double scale = (gamma_c * invstd_c) / static_cast<double>(M);
    grad_input[idx] = common::cuda::Cast<T>(static_cast<float>(
        scale * (static_cast<double>(M) * dy - d_beta - x_hat * d_gamma)));
  } else {
    grad_input[idx] =
        common::cuda::Cast<T>(static_cast<float>(dy * gamma_c * invstd_c));
  }
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var,
                   const std::shared_ptr<Tensor> &num_batches_tracked,
                   bool training, float eps, float momentum) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "BatchNorm2d expects 4D NCHW input";
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t HW = H * W;
  const int64_t total_numel = N * C * HW;

  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(dims, dtype, device);
  auto save_mean = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, device);
  auto save_invstd = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, device);

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  if (training && num_batches_tracked != nullptr) {
    IncrementInt64Kernel<<<1, 1, 0, cuda_stream>>>(
        static_cast<int64_t *>(num_batches_tracked->DataPtr()));
  }

  constexpr int kThreads = 256;
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if (training) {
          BatchNorm2dTrainStatsKernel<kThreads>
              <<<static_cast<int>(C), kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<float *>(running_mean->DataPtr()),
                  static_cast<float *>(running_var->DataPtr()),
                  static_cast<float *>(save_mean->DataPtr()),
                  static_cast<float *>(save_invstd->DataPtr()), N, C, HW, eps,
                  momentum);
        } else {
          const int c_blocks = static_cast<int>((C + kThreads - 1) / kThreads);
          BatchNorm2dEvalStatsKernel<<<c_blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const float *>(running_mean->DataPtr()),
              static_cast<const float *>(running_var->DataPtr()),
              static_cast<float *>(save_mean->DataPtr()),
              static_cast<float *>(save_invstd->DataPtr()), C, eps);
        }

        const int blocks =
            static_cast<int>((total_numel + kThreads - 1) / kThreads);
        BatchNorm2dForwardApplyKernel<<<blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<const T *>(weight->DataPtr()),
            static_cast<const T *>(bias->DataPtr()),
            static_cast<const float *>(save_mean->DataPtr()),
            static_cast<const float *>(save_invstd->DataPtr()),
            static_cast<T *>(output->DataPtr()), total_numel, C, HW);
      },
      "CUDA BatchNorm2dForward");

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    const std::shared_ptr<Tensor> &grad_output, bool training) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t HW = H * W;
  const int64_t M = N * HW;
  const int64_t total_numel = N * C * HW;

  const auto device = input->GetDevice();
  const auto dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(dims, dtype, device);
  auto grad_weight =
      std::make_shared<Tensor>(std::vector<int64_t>{C}, dtype, device);
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{C}, dtype, device);

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  constexpr int kThreads = 256;
  const int elem_blocks =
      static_cast<int>((total_numel + kThreads - 1) / kThreads);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        BatchNorm2dParamGradKernel<kThreads>
            <<<static_cast<int>(C), kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const float *>(save_mean->DataPtr()),
                static_cast<const float *>(save_invstd->DataPtr()),
                static_cast<T *>(grad_weight->DataPtr()),
                static_cast<T *>(grad_bias->DataPtr()), N, C, HW);

        BatchNorm2dInputGradKernel<<<elem_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<const T *>(weight->DataPtr()),
            static_cast<const float *>(save_mean->DataPtr()),
            static_cast<const float *>(save_invstd->DataPtr()),
            static_cast<const T *>(grad_output->DataPtr()),
            static_cast<const T *>(grad_weight->DataPtr()),
            static_cast<const T *>(grad_bias->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), total_numel, M, C, HW,
            training);
      },
      "CUDA BatchNorm2dBackward");

  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM2D_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM2D_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM2D_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CUDA_BATCHNORM2D_KERNEL
