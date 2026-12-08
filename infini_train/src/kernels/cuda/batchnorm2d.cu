#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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

struct Double2 {
  double a;
  double b;
};

struct Double2Sum {
  __device__ __forceinline__ Double2 operator()(const Double2 &x,
                                                const Double2 &y) const {
    return {x.a + y.a, x.b + y.b};
  }
};

inline bool IsAligned16(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 0xFu) == 0;
}

Double2 *GetBnPartialWorkspace(size_t num_pairs, Device device) {
  if (num_pairs == 0) {
    return nullptr;
  }
  thread_local auto *ws_table = new std::array<std::shared_ptr<Tensor>, 16>();
  const size_t dev_idx =
      static_cast<size_t>(std::max(0, static_cast<int>(device.index())));
  CHECK_LT(dev_idx, ws_table->size());
  auto &buf = (*ws_table)[dev_idx];
  const size_t bytes = num_pairs * sizeof(Double2);
  if (!buf || buf->GetDevice() != device ||
      static_cast<size_t>(buf->SizeInBytes()) < bytes) {
    const int64_t alloc_bytes =
        static_cast<int64_t>(((bytes + 255) / 256) * 256);
    buf = std::make_shared<Tensor>(std::vector<int64_t>{alloc_bytes},
                                   DataType::kUINT8, device);
  }
  return static_cast<Double2 *>(buf->DataPtr());
}

int ChooseSplitFactor(int64_t C, int64_t N, int64_t HW) {
  const int64_t M = N * HW;
  if (C >= 256 || M < 2048) {
    return 1;
  }
  const int64_t target_blocks = 256;
  const int64_t want = (target_blocks + C - 1) / std::max<int64_t>(1, C);
  const int64_t max_by_work = M / 1024;
  return static_cast<int>(
      std::min<int64_t>(32, std::max<int64_t>(1, std::min(want, max_by_work))));
}

__global__ void IncrementInt64Kernel(int64_t *ptr) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    ptr[0] += 1;
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void BatchNorm2dTrainStatsPartialKernel(
    const T *__restrict__ input, Double2 *__restrict__ partials, int64_t N,
    int64_t C, int64_t HW, int splits) {
  using BlockReduce = cub::BlockReduce<Double2, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t c = blockIdx.x;
  const int g = blockIdx.y;
  if (c >= C || g >= splits) {
    return;
  }

  double sum = 0.0;
  double sum_sq = 0.0;
  if (HW >= 32 && N >= splits) {
    const int64_t n_per = (N + splits - 1) / splits;
    const int64_t n0 = static_cast<int64_t>(g) * n_per;
    const int64_t n1 = n0 + n_per < N ? (n0 + n_per) : N;
    for (int64_t n = n0; n < n1; ++n) {
      const T *__restrict__ row = input + (n * C + c) * HW;
      for (int64_t hw = threadIdx.x; hw < HW; hw += BLOCK_SIZE) {
        const double x =
            static_cast<double>(common::cuda::Cast<float>(row[hw]));
        sum += x;
        sum_sq += x * x;
      }
    }
  } else {
    const int64_t M = N * HW;
    const int64_t chunk = (M + splits - 1) / splits;
    const int64_t m0 = static_cast<int64_t>(g) * chunk;
    const int64_t m1 = m0 + chunk < M ? (m0 + chunk) : M;
    for (int64_t idx = m0 + threadIdx.x; idx < m1; idx += BLOCK_SIZE) {
      const int64_t n = idx / HW;
      const int64_t hw = idx % HW;
      const double x = static_cast<double>(
          common::cuda::Cast<float>(input[(n * C + c) * HW + hw]));
      sum += x;
      sum_sq += x * x;
    }
  }

  const Double2 reduced =
      BlockReduce(temp_storage).Reduce(Double2{sum, sum_sq}, Double2Sum{});
  if (threadIdx.x == 0) {
    partials[c * splits + g] = reduced;
  }
}

__global__ void BatchNorm2dTrainStatsFinalizeKernel(
    const Double2 *__restrict__ partials, float *__restrict__ running_mean,
    float *__restrict__ running_var, float *__restrict__ save_mean,
    float *__restrict__ save_invstd, int64_t C, int64_t M, int splits,
    float eps, float momentum) {
  const int64_t c = blockIdx.x;
  if (c >= C) {
    return;
  }
  const int lane = threadIdx.x;
  double sum = (lane < splits) ? partials[c * splits + lane].a : 0.0;
  double sum_sq = (lane < splits) ? partials[c * splits + lane].b : 0.0;
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
    sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, offset);
  }
  if (lane == 0) {
    const double mean_val = sum / static_cast<double>(M);
    const double total_sq_diff = fmax(0.0, sum_sq - sum * mean_val);
    const double var_val = total_sq_diff / static_cast<double>(M);
    const double invstd = rsqrt(var_val + static_cast<double>(eps));
    save_mean[c] = static_cast<float>(mean_val);
    save_invstd[c] = static_cast<float>(invstd);

    const double unbiased_var =
        M > 1 ? total_sq_diff / static_cast<double>(M - 1) : var_val;
    const double mom = static_cast<double>(momentum);
    running_mean[c] = static_cast<float>(
        (1.0 - mom) * static_cast<double>(running_mean[c]) + mom * mean_val);
    running_var[c] = static_cast<float>(
        (1.0 - mom) * static_cast<double>(running_var[c]) + mom * unbiased_var);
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
  using BlockReduce = cub::BlockReduce<Double2, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t c = blockIdx.x;
  if (c >= C) {
    return;
  }
  const int64_t M = N * HW;

  double sum = 0.0;
  double sum_sq = 0.0;
  if (HW >= 32) {
    for (int64_t n = 0; n < N; ++n) {
      const T *__restrict__ row = input + (n * C + c) * HW;
      for (int64_t hw = threadIdx.x; hw < HW; hw += BLOCK_SIZE) {
        const double x =
            static_cast<double>(common::cuda::Cast<float>(row[hw]));
        sum += x;
        sum_sq += x * x;
      }
    }
  } else {
    const uint32_t M_u = static_cast<uint32_t>(M);
    const uint32_t HW_u = static_cast<uint32_t>(HW);
    for (uint32_t idx = threadIdx.x; idx < M_u; idx += BLOCK_SIZE) {
      const uint32_t n = idx / HW_u;
      const uint32_t hw = idx % HW_u;
      const double x = static_cast<double>(common::cuda::Cast<float>(
          input[(static_cast<int64_t>(n) * C + c) * HW + hw]));
      sum += x;
      sum_sq += x * x;
    }
  }

  const Double2 reduced =
      BlockReduce(temp_storage).Reduce(Double2{sum, sum_sq}, Double2Sum{});
  if (threadIdx.x == 0) {
    const double mean_val = reduced.a / static_cast<double>(M);
    const double total_sq_diff = fmax(0.0, reduced.b - reduced.a * mean_val);
    const double var_val = total_sq_diff / static_cast<double>(M);
    const double invstd = rsqrt(var_val + static_cast<double>(eps));
    save_mean[c] = static_cast<float>(mean_val);
    save_invstd[c] = static_cast<float>(invstd);

    const double unbiased_var =
        M > 1 ? total_sq_diff / static_cast<double>(M - 1) : var_val;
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

__global__ void BatchNorm2dForwardApplyFloat4Kernel(
    const float *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, float *__restrict__ output,
    int64_t total_vec4, int64_t C, int64_t HW_vec4, int hw4_shift) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec4) {
    return;
  }
  int64_t c;
  if (hw4_shift >= 0 && total_vec4 <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) >> hw4_shift) % static_cast<uint32_t>(C);
  } else if (total_vec4 <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) / static_cast<uint32_t>(HW_vec4)) %
        static_cast<uint32_t>(C);
  } else {
    c = (idx / HW_vec4) % C;
  }
  const float gamma = weight[c];
  const float beta = bias[c];
  const float mean_c = save_mean[c];
  const float invstd_c = save_invstd[c];
  const float scale = gamma * invstd_c;
  const float shift = beta - mean_c * scale;
  const float4 v = reinterpret_cast<const float4 *>(input)[idx];
  float4 out;
  out.x = v.x * scale + shift;
  out.y = v.y * scale + shift;
  out.z = v.z * scale + shift;
  out.w = v.w * scale + shift;
  reinterpret_cast<float4 *>(output)[idx] = out;
}

template <typename T>
__global__ void BatchNorm2dForwardApplyKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const T *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, T *__restrict__ output,
    int64_t total_numel, int64_t C, int64_t HW, int hw_shift) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_numel) {
    return;
  }
  int64_t c;
  if (hw_shift >= 0 && total_numel <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) >> hw_shift) % static_cast<uint32_t>(C);
  } else if (total_numel <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) / static_cast<uint32_t>(HW)) %
        static_cast<uint32_t>(C);
  } else {
    c = (idx / HW) % C;
  }
  const float x = common::cuda::Cast<float>(input[idx]);
  const float gamma = common::cuda::Cast<float>(weight[c]);
  const float beta = common::cuda::Cast<float>(bias[c]);
  const float x_hat = (x - save_mean[c]) * save_invstd[c];
  output[idx] = common::cuda::Cast<T>(gamma * x_hat + beta);
}

template <int BLOCK_SIZE, typename T>
__global__ void BatchNorm2dParamGradPartialKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    Double2 *__restrict__ partials, int64_t N, int64_t C, int64_t HW,
    int splits) {
  using BlockReduce = cub::BlockReduce<Double2, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t c = blockIdx.x;
  const int g = blockIdx.y;
  if (c >= C || g >= splits) {
    return;
  }
  const double mean_c = static_cast<double>(save_mean[c]);
  const double invstd_c = static_cast<double>(save_invstd[c]);

  double d_gamma = 0.0;
  double d_beta = 0.0;
  if (HW >= 32 && N >= splits) {
    const int64_t n_per = (N + splits - 1) / splits;
    const int64_t n0 = static_cast<int64_t>(g) * n_per;
    const int64_t n1 = n0 + n_per < N ? (n0 + n_per) : N;
    for (int64_t n = n0; n < n1; ++n) {
      const int64_t base = (n * C + c) * HW;
      for (int64_t hw = threadIdx.x; hw < HW; hw += BLOCK_SIZE) {
        const double dy = static_cast<double>(
            common::cuda::Cast<float>(grad_output[base + hw]));
        const double x =
            static_cast<double>(common::cuda::Cast<float>(input[base + hw]));
        d_beta += dy;
        d_gamma += dy * (x - mean_c) * invstd_c;
      }
    }
  } else {
    const int64_t M = N * HW;
    const int64_t chunk = (M + splits - 1) / splits;
    const int64_t m0 = static_cast<int64_t>(g) * chunk;
    const int64_t m1 = m0 + chunk < M ? (m0 + chunk) : M;
    for (int64_t idx = m0 + threadIdx.x; idx < m1; idx += BLOCK_SIZE) {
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
  }
  const Double2 reduced =
      BlockReduce(temp_storage).Reduce(Double2{d_gamma, d_beta}, Double2Sum{});
  if (threadIdx.x == 0) {
    partials[c * splits + g] = reduced;
  }
}

template <typename T>
__global__ void BatchNorm2dParamGradFinalizeKernel(
    const Double2 *__restrict__ partials, T *__restrict__ grad_weight,
    T *__restrict__ grad_bias, int64_t C, int splits) {
  const int64_t c = blockIdx.x;
  if (c >= C) {
    return;
  }
  const int lane = threadIdx.x;
  double d_gamma = (lane < splits) ? partials[c * splits + lane].a : 0.0;
  double d_beta = (lane < splits) ? partials[c * splits + lane].b : 0.0;
  for (int offset = 16; offset > 0; offset >>= 1) {
    d_gamma += __shfl_down_sync(0xffffffffu, d_gamma, offset);
    d_beta += __shfl_down_sync(0xffffffffu, d_beta, offset);
  }
  if (lane == 0) {
    grad_weight[c] = common::cuda::Cast<T>(static_cast<float>(d_gamma));
    grad_bias[c] = common::cuda::Cast<T>(static_cast<float>(d_beta));
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void BatchNorm2dParamGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    T *__restrict__ grad_weight, T *__restrict__ grad_bias, int64_t N,
    int64_t C, int64_t HW) {
  using BlockReduce = cub::BlockReduce<Double2, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t c = blockIdx.x;
  if (c >= C) {
    return;
  }
  const int64_t M = N * HW;
  const double mean_c = static_cast<double>(save_mean[c]);
  const double invstd_c = static_cast<double>(save_invstd[c]);

  double d_gamma = 0.0;
  double d_beta = 0.0;
  if (HW >= 32) {
    for (int64_t n = 0; n < N; ++n) {
      const int64_t base = (n * C + c) * HW;
      for (int64_t hw = threadIdx.x; hw < HW; hw += BLOCK_SIZE) {
        const double dy = static_cast<double>(
            common::cuda::Cast<float>(grad_output[base + hw]));
        const double x =
            static_cast<double>(common::cuda::Cast<float>(input[base + hw]));
        d_beta += dy;
        d_gamma += dy * (x - mean_c) * invstd_c;
      }
    }
  } else {
    const uint32_t M_u = static_cast<uint32_t>(M);
    const uint32_t HW_u = static_cast<uint32_t>(HW);
    for (uint32_t idx = threadIdx.x; idx < M_u; idx += BLOCK_SIZE) {
      const uint32_t n = idx / HW_u;
      const uint32_t hw = idx % HW_u;
      const int64_t offset = (static_cast<int64_t>(n) * C + c) * HW + hw;
      const double dy =
          static_cast<double>(common::cuda::Cast<float>(grad_output[offset]));
      const double x =
          static_cast<double>(common::cuda::Cast<float>(input[offset]));
      d_beta += dy;
      d_gamma += dy * (x - mean_c) * invstd_c;
    }
  }
  const Double2 reduced =
      BlockReduce(temp_storage).Reduce(Double2{d_gamma, d_beta}, Double2Sum{});
  if (threadIdx.x == 0) {
    grad_weight[c] = common::cuda::Cast<T>(static_cast<float>(reduced.a));
    grad_bias[c] = common::cuda::Cast<T>(static_cast<float>(reduced.b));
  }
}

__global__ void BatchNorm2dInputGradFloat4Kernel(
    const float *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const float *__restrict__ grad_output,
    const float *__restrict__ grad_weight, const float *__restrict__ grad_bias,
    float *__restrict__ grad_input, int64_t total_vec4, int64_t M, int64_t C,
    int64_t HW_vec4, int hw4_shift, bool training) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec4) {
    return;
  }
  int64_t c;
  if (hw4_shift >= 0 && total_vec4 <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) >> hw4_shift) % static_cast<uint32_t>(C);
  } else if (total_vec4 <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) / static_cast<uint32_t>(HW_vec4)) %
        static_cast<uint32_t>(C);
  } else {
    c = (idx / HW_vec4) % C;
  }

  const double gamma_c = static_cast<double>(weight[c]);
  const double invstd_c = static_cast<double>(save_invstd[c]);
  const float4 dy4 = reinterpret_cast<const float4 *>(grad_output)[idx];
  float4 dx4;

  if (training) {
    const double mean_c = static_cast<double>(save_mean[c]);
    const double d_beta = static_cast<double>(grad_bias[c]);
    const double d_gamma = static_cast<double>(grad_weight[c]);
    const double m_d = static_cast<double>(M);
    const double scale = (gamma_c * invstd_c) / m_d;
    const float4 x4 = reinterpret_cast<const float4 *>(input)[idx];
    dx4.x = static_cast<float>(
        scale * (m_d * dy4.x - d_beta - (x4.x - mean_c) * invstd_c * d_gamma));
    dx4.y = static_cast<float>(
        scale * (m_d * dy4.y - d_beta - (x4.y - mean_c) * invstd_c * d_gamma));
    dx4.z = static_cast<float>(
        scale * (m_d * dy4.z - d_beta - (x4.z - mean_c) * invstd_c * d_gamma));
    dx4.w = static_cast<float>(
        scale * (m_d * dy4.w - d_beta - (x4.w - mean_c) * invstd_c * d_gamma));
  } else {
    const float s = static_cast<float>(gamma_c * invstd_c);
    dx4.x = dy4.x * s;
    dx4.y = dy4.y * s;
    dx4.z = dy4.z * s;
    dx4.w = dy4.w * s;
  }
  reinterpret_cast<float4 *>(grad_input)[idx] = dx4;
}

template <typename T>
__global__ void BatchNorm2dInputGradKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    const T *__restrict__ grad_output, const T *__restrict__ grad_weight,
    const T *__restrict__ grad_bias, T *__restrict__ grad_input,
    int64_t total_numel, int64_t M, int64_t C, int64_t HW, int hw_shift,
    bool training) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_numel) {
    return;
  }
  int64_t c;
  if (hw_shift >= 0 && total_numel <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) >> hw_shift) % static_cast<uint32_t>(C);
  } else if (total_numel <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) / static_cast<uint32_t>(HW)) %
        static_cast<uint32_t>(C);
  } else {
    c = (idx / HW) % C;
  }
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

int Pow2Shift(int64_t val) {
  if (val <= 0 || (val & (val - 1)) != 0) {
    return -1;
  }
  int shift = 0;
  while ((1LL << shift) < val) {
    ++shift;
  }
  return shift;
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
  const int64_t M = N * HW;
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

  const int splits = training ? ChooseSplitFactor(C, N, HW) : 1;
  Double2 *partials = splits > 1 ? GetBnPartialWorkspace(
                                       static_cast<size_t>(C * splits), device)
                                 : nullptr;

  const int hw_shift = Pow2Shift(HW);
  const bool use_vec4 =
      (dtype == DataType::kFLOAT32 && (HW % 4 == 0) && total_numel >= 4 &&
       IsAligned16(input->DataPtr()) && IsAligned16(output->DataPtr()));
  constexpr int kThreads = 256;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if (training) {
          if (splits > 1) {
            const dim3 grid(static_cast<unsigned>(C),
                            static_cast<unsigned>(splits));
            BatchNorm2dTrainStatsPartialKernel<kThreads>
                <<<grid, kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()), partials, N, C,
                    HW, splits);
            BatchNorm2dTrainStatsFinalizeKernel<<<static_cast<int>(C), 32, 0,
                                                  cuda_stream>>>(
                partials, static_cast<float *>(running_mean->DataPtr()),
                static_cast<float *>(running_var->DataPtr()),
                static_cast<float *>(save_mean->DataPtr()),
                static_cast<float *>(save_invstd->DataPtr()), C, M, splits, eps,
                momentum);
          } else {
            BatchNorm2dTrainStatsKernel<kThreads>
                <<<static_cast<int>(C), kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<float *>(running_mean->DataPtr()),
                    static_cast<float *>(running_var->DataPtr()),
                    static_cast<float *>(save_mean->DataPtr()),
                    static_cast<float *>(save_invstd->DataPtr()), N, C, HW, eps,
                    momentum);
          }
        } else {
          const int c_blocks = static_cast<int>((C + kThreads - 1) / kThreads);
          BatchNorm2dEvalStatsKernel<<<c_blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const float *>(running_mean->DataPtr()),
              static_cast<const float *>(running_var->DataPtr()),
              static_cast<float *>(save_mean->DataPtr()),
              static_cast<float *>(save_invstd->DataPtr()), C, eps);
        }

        if (use_vec4) {
          const int64_t total_vec4 = total_numel / 4;
          const int64_t hw_vec4 = HW / 4;
          const int hw4_shift = Pow2Shift(hw_vec4);
          const int v_blocks =
              static_cast<int>((total_vec4 + kThreads - 1) / kThreads);
          BatchNorm2dForwardApplyFloat4Kernel<<<v_blocks, kThreads, 0,
                                                cuda_stream>>>(
              static_cast<const float *>(input->DataPtr()),
              static_cast<const float *>(weight->DataPtr()),
              static_cast<const float *>(bias->DataPtr()),
              static_cast<const float *>(save_mean->DataPtr()),
              static_cast<const float *>(save_invstd->DataPtr()),
              static_cast<float *>(output->DataPtr()), total_vec4, C, hw_vec4,
              hw4_shift);
        } else {
          const int blocks =
              static_cast<int>((total_numel + kThreads - 1) / kThreads);
          BatchNorm2dForwardApplyKernel<<<blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              static_cast<const T *>(bias->DataPtr()),
              static_cast<const float *>(save_mean->DataPtr()),
              static_cast<const float *>(save_invstd->DataPtr()),
              static_cast<T *>(output->DataPtr()), total_numel, C, HW,
              hw_shift);
        }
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

  const int splits = ChooseSplitFactor(C, N, HW);
  Double2 *partials = splits > 1 ? GetBnPartialWorkspace(
                                       static_cast<size_t>(C * splits), device)
                                 : nullptr;

  const int hw_shift = Pow2Shift(HW);
  const bool use_vec4 =
      (dtype == DataType::kFLOAT32 && (HW % 4 == 0) && total_numel >= 4 &&
       IsAligned16(input->DataPtr()) && IsAligned16(grad_output->DataPtr()) &&
       IsAligned16(grad_input->DataPtr()));
  constexpr int kThreads = 256;
  const int elem_blocks =
      static_cast<int>((total_numel + kThreads - 1) / kThreads);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        if (splits > 1) {
          const dim3 grid(static_cast<unsigned>(C),
                          static_cast<unsigned>(splits));
          BatchNorm2dParamGradPartialKernel<kThreads>
              <<<grid, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const float *>(save_mean->DataPtr()),
                  static_cast<const float *>(save_invstd->DataPtr()), partials,
                  N, C, HW, splits);
          BatchNorm2dParamGradFinalizeKernel<<<static_cast<int>(C), 32, 0,
                                               cuda_stream>>>(
              partials, static_cast<T *>(grad_weight->DataPtr()),
              static_cast<T *>(grad_bias->DataPtr()), C, splits);
        } else {
          BatchNorm2dParamGradKernel<kThreads>
              <<<static_cast<int>(C), kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const float *>(save_mean->DataPtr()),
                  static_cast<const float *>(save_invstd->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()),
                  static_cast<T *>(grad_bias->DataPtr()), N, C, HW);
        }

        if (use_vec4) {
          const int64_t total_vec4 = total_numel / 4;
          const int64_t hw_vec4 = HW / 4;
          const int hw4_shift = Pow2Shift(hw_vec4);
          const int v_blocks =
              static_cast<int>((total_vec4 + kThreads - 1) / kThreads);
          BatchNorm2dInputGradFloat4Kernel<<<v_blocks, kThreads, 0,
                                             cuda_stream>>>(
              static_cast<const float *>(input->DataPtr()),
              static_cast<const float *>(weight->DataPtr()),
              static_cast<const float *>(save_mean->DataPtr()),
              static_cast<const float *>(save_invstd->DataPtr()),
              static_cast<const float *>(grad_output->DataPtr()),
              static_cast<const float *>(grad_weight->DataPtr()),
              static_cast<const float *>(grad_bias->DataPtr()),
              static_cast<float *>(grad_input->DataPtr()), total_vec4, M, C,
              hw_vec4, hw4_shift, training);
        } else {
          BatchNorm2dInputGradKernel<<<elem_blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              static_cast<const float *>(save_mean->DataPtr()),
              static_cast<const float *>(save_invstd->DataPtr()),
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<const T *>(grad_weight->DataPtr()),
              static_cast<const T *>(grad_bias->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), total_numel, M, C, HW,
              hw_shift, training);
        }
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
