#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
#include <type_traits>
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

template <typename T>
struct BnVec128Traits;

template <>
struct BnVec128Traits<float> {
  static constexpr int kElems = 4;
  __device__ __forceinline__ static void Load(const float *ptr, int64_t vec_idx,
                                              float (&out)[4]) {
    const float4 v = reinterpret_cast<const float4 *>(ptr)[vec_idx];
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
  }
  __device__ __forceinline__ static void Store(float *ptr, int64_t vec_idx,
                                               const float (&in)[4]) {
    float4 v{in[0], in[1], in[2], in[3]};
    reinterpret_cast<float4 *>(ptr)[vec_idx] = v;
  }
};

template <>
struct BnVec128Traits<__half> {
  static constexpr int kElems = 8;
  __device__ __forceinline__ static void Load(const __half *ptr,
                                              int64_t vec_idx,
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
  __device__ __forceinline__ static void Store(__half *ptr, int64_t vec_idx,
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
struct BnVec128Traits<__nv_bfloat16> {
  static constexpr int kElems = 8;
  __device__ __forceinline__ static void Load(const __nv_bfloat16 *ptr,
                                              int64_t vec_idx,
                                              float (&out)[8]) {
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
                                               int64_t vec_idx,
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

template <typename T, int ACT>
__device__ __forceinline__ float ApplyBnActFloat(float z_f) {
  if constexpr (ACT == 0) {
    return z_f;
  } else {
    const float z_q = common::cuda::Cast<float>(common::cuda::Cast<T>(z_f));
    if constexpr (ACT == 1) {
      return z_q > 0.0f ? z_f : 0.0f;
    } else {
      return z_q <= 0.0f ? 0.0f : (z_q >= 6.0f ? 6.0f : z_f);
    }
  }
}

template <typename T, int ACT>
__device__ __forceinline__ float MaskBnActGrad(float x_f, float dy_f,
                                               float scale, float shift) {
  if constexpr (ACT == 0) {
    return dy_f;
  } else {
    const float z_q =
        common::cuda::Cast<float>(common::cuda::Cast<T>(x_f * scale + shift));
    if constexpr (ACT == 1) {
      return z_q > 0.0f ? dy_f : 0.0f;
    } else {
      return (z_q > 0.0f && z_q < 6.0f) ? dy_f : 0.0f;
    }
  }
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
    int64_t C, int64_t HW, int splits, bool use_vec_row) {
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
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, __half> ||
                  std::is_same_v<T, __nv_bfloat16>) {
      if (use_vec_row) {
        constexpr int kVec = BnVec128Traits<T>::kElems;
        const int64_t hw_vec = HW / kVec;
        for (int64_t n = n0; n < n1; ++n) {
          const T *__restrict__ row = input + (n * C + c) * HW;
          for (int64_t v = threadIdx.x; v < hw_vec; v += BLOCK_SIZE) {
            float vals[kVec];
            BnVec128Traits<T>::Load(row, v, vals);
#pragma unroll
            for (int k = 0; k < kVec; ++k) {
              const double x = static_cast<double>(vals[k]);
              sum += x;
              sum_sq += x * x;
            }
          }
        }
        const Double2 reduced = BlockReduce(temp_storage)
                                    .Reduce(Double2{sum, sum_sq}, Double2Sum{});
        if (threadIdx.x == 0) {
          partials[c * splits + g] = reduced;
        }
        return;
      }
    }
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

    if (running_mean != nullptr && running_var != nullptr) {
      const double unbiased_var =
          M > 1 ? total_sq_diff / static_cast<double>(M - 1) : var_val;
      const double mom = static_cast<double>(momentum);
      running_mean[c] = static_cast<float>(
          (1.0 - mom) * static_cast<double>(running_mean[c]) + mom * mean_val);
      running_var[c] =
          static_cast<float>((1.0 - mom) * static_cast<double>(running_var[c]) +
                             mom * unbiased_var);
    }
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

    if (running_mean != nullptr && running_var != nullptr) {
      const double unbiased_var =
          M > 1 ? total_sq_diff / static_cast<double>(M - 1) : var_val;
      const double mom = static_cast<double>(momentum);
      running_mean[c] = static_cast<float>(
          (1.0 - mom) * static_cast<double>(running_mean[c]) + mom * mean_val);
      running_var[c] =
          static_cast<float>((1.0 - mom) * static_cast<double>(running_var[c]) +
                             mom * unbiased_var);
    }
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

template <typename T, int ACT>
__global__ void BatchNorm2dForwardApplyVec128Kernel(
    const T *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, T *__restrict__ output,
    int64_t total_vec, int64_t C, int64_t HW_vec, int hw_vec_shift) {
  constexpr int kVec = BnVec128Traits<T>::kElems;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) {
    return;
  }
  int64_t c;
  if (hw_vec_shift >= 0 && total_vec <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) >> hw_vec_shift) % static_cast<uint32_t>(C);
  } else if (total_vec <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) / static_cast<uint32_t>(HW_vec)) %
        static_cast<uint32_t>(C);
  } else {
    c = (idx / HW_vec) % C;
  }
  const float gamma = weight ? weight[c] : 1.0f;
  const float beta = bias ? bias[c] : 0.0f;
  const float mean_c = save_mean[c];
  const float invstd_c = save_invstd[c];
  const float scale = gamma * invstd_c;
  const float shift = beta - mean_c * scale;

  float vals[kVec];
  BnVec128Traits<T>::Load(input, idx, vals);
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    vals[k] = ApplyBnActFloat<T, ACT>(vals[k] * scale + shift);
  }
  BnVec128Traits<T>::Store(output, idx, vals);
}

template <typename T, int ACT>
__global__ void BatchNorm2dForwardApplyKernel(
    const T *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, const float *__restrict__ save_mean,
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
  const float gamma = weight ? weight[c] : 1.0f;
  const float beta = bias ? bias[c] : 0.0f;
  const float scale = gamma * save_invstd[c];
  const float shift = beta - save_mean[c] * scale;
  output[idx] =
      common::cuda::Cast<T>(ApplyBnActFloat<T, ACT>(x * scale + shift));
}

template <int BLOCK_SIZE, typename T, int ACT>
__global__ void BatchNorm2dParamGradPartialKernel(
    const T *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, const T *__restrict__ grad_output,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    Double2 *__restrict__ partials, int64_t N, int64_t C, int64_t HW,
    int splits, bool use_vec_row) {
  using BlockReduce = cub::BlockReduce<Double2, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  const int64_t c = blockIdx.x;
  const int g = blockIdx.y;
  if (c >= C || g >= splits) {
    return;
  }
  const double mean_c = static_cast<double>(save_mean[c]);
  const double invstd_c = static_cast<double>(save_invstd[c]);
  const float gamma_f = weight ? weight[c] : 1.0f;
  const float beta_f = bias ? bias[c] : 0.0f;
  const float scale_f = gamma_f * static_cast<float>(invstd_c);
  const float shift_f = beta_f - static_cast<float>(mean_c) * scale_f;

  double d_gamma = 0.0;
  double d_beta = 0.0;
  if (HW >= 32 && N >= splits) {
    const int64_t n_per = (N + splits - 1) / splits;
    const int64_t n0 = static_cast<int64_t>(g) * n_per;
    const int64_t n1 = n0 + n_per < N ? (n0 + n_per) : N;
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, __half> ||
                  std::is_same_v<T, __nv_bfloat16>) {
      if (use_vec_row) {
        constexpr int kVec = BnVec128Traits<T>::kElems;
        const int64_t hw_vec = HW / kVec;
        for (int64_t n = n0; n < n1; ++n) {
          const int64_t base = (n * C + c) * HW;
          for (int64_t v = threadIdx.x; v < hw_vec; v += BLOCK_SIZE) {
            float xs[kVec];
            float dys[kVec];
            BnVec128Traits<T>::Load(input + base, v, xs);
            BnVec128Traits<T>::Load(grad_output + base, v, dys);
#pragma unroll
            for (int k = 0; k < kVec; ++k) {
              const float dy_eff =
                  MaskBnActGrad<T, ACT>(xs[k], dys[k], scale_f, shift_f);
              const double dy_d = static_cast<double>(dy_eff);
              d_beta += dy_d;
              d_gamma +=
                  dy_d * (static_cast<double>(xs[k]) - mean_c) * invstd_c;
            }
          }
        }
        const Double2 reduced =
            BlockReduce(temp_storage)
                .Reduce(Double2{d_gamma, d_beta}, Double2Sum{});
        if (threadIdx.x == 0) {
          partials[c * splits + g] = reduced;
        }
        return;
      }
    }
    for (int64_t n = n0; n < n1; ++n) {
      const int64_t base = (n * C + c) * HW;
      for (int64_t hw = threadIdx.x; hw < HW; hw += BLOCK_SIZE) {
        const float dy_raw = common::cuda::Cast<float>(grad_output[base + hw]);
        const float x_f = common::cuda::Cast<float>(input[base + hw]);
        const double dy = static_cast<double>(
            MaskBnActGrad<T, ACT>(x_f, dy_raw, scale_f, shift_f));
        d_beta += dy;
        d_gamma += dy * (static_cast<double>(x_f) - mean_c) * invstd_c;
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
      const float dy_raw = common::cuda::Cast<float>(grad_output[offset]);
      const float x_f = common::cuda::Cast<float>(input[offset]);
      const double dy = static_cast<double>(
          MaskBnActGrad<T, ACT>(x_f, dy_raw, scale_f, shift_f));
      d_beta += dy;
      d_gamma += dy * (static_cast<double>(x_f) - mean_c) * invstd_c;
    }
  }
  const Double2 reduced =
      BlockReduce(temp_storage).Reduce(Double2{d_gamma, d_beta}, Double2Sum{});
  if (threadIdx.x == 0) {
    partials[c * splits + g] = reduced;
  }
}

__global__ void BatchNorm2dParamGradFinalizeKernel(
    const Double2 *__restrict__ partials, float *__restrict__ grad_weight,
    float *__restrict__ grad_bias, int64_t C, int splits) {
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
    grad_weight[c] = static_cast<float>(d_gamma);
    grad_bias[c] = static_cast<float>(d_beta);
  }
}

template <int BLOCK_SIZE, typename T, int ACT>
__global__ void BatchNorm2dParamGradKernel(
    const T *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, const T *__restrict__ grad_output,
    const float *__restrict__ save_mean, const float *__restrict__ save_invstd,
    float *__restrict__ grad_weight, float *__restrict__ grad_bias, int64_t N,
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
  const float gamma_f = weight ? weight[c] : 1.0f;
  const float beta_f = bias ? bias[c] : 0.0f;
  const float scale_f = gamma_f * static_cast<float>(invstd_c);
  const float shift_f = beta_f - static_cast<float>(mean_c) * scale_f;

  double d_gamma = 0.0;
  double d_beta = 0.0;
  if (HW >= 32) {
    for (int64_t n = 0; n < N; ++n) {
      const int64_t base = (n * C + c) * HW;
      for (int64_t hw = threadIdx.x; hw < HW; hw += BLOCK_SIZE) {
        const float dy_raw = common::cuda::Cast<float>(grad_output[base + hw]);
        const float x_f = common::cuda::Cast<float>(input[base + hw]);
        const double dy = static_cast<double>(
            MaskBnActGrad<T, ACT>(x_f, dy_raw, scale_f, shift_f));
        d_beta += dy;
        d_gamma += dy * (static_cast<double>(x_f) - mean_c) * invstd_c;
      }
    }
  } else {
    const uint32_t M_u = static_cast<uint32_t>(M);
    const uint32_t HW_u = static_cast<uint32_t>(HW);
    for (uint32_t idx = threadIdx.x; idx < M_u; idx += BLOCK_SIZE) {
      const uint32_t n = idx / HW_u;
      const uint32_t hw = idx % HW_u;
      const int64_t offset = (static_cast<int64_t>(n) * C + c) * HW + hw;
      const float dy_raw = common::cuda::Cast<float>(grad_output[offset]);
      const float x_f = common::cuda::Cast<float>(input[offset]);
      const double dy = static_cast<double>(
          MaskBnActGrad<T, ACT>(x_f, dy_raw, scale_f, shift_f));
      d_beta += dy;
      d_gamma += dy * (static_cast<double>(x_f) - mean_c) * invstd_c;
    }
  }
  const Double2 reduced =
      BlockReduce(temp_storage).Reduce(Double2{d_gamma, d_beta}, Double2Sum{});
  if (threadIdx.x == 0) {
    grad_weight[c] = static_cast<float>(reduced.a);
    grad_bias[c] = static_cast<float>(reduced.b);
  }
}

template <typename T, int ACT>
__global__ void BatchNorm2dInputGradVec128Kernel(
    const T *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, const T *__restrict__ grad_output,
    const float *__restrict__ grad_weight, const float *__restrict__ grad_bias,
    T *__restrict__ grad_input, int64_t total_vec, int64_t M, int64_t C,
    int64_t HW_vec, int hw_vec_shift, bool training) {
  constexpr int kVec = BnVec128Traits<T>::kElems;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) {
    return;
  }
  int64_t c;
  if (hw_vec_shift >= 0 && total_vec <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) >> hw_vec_shift) % static_cast<uint32_t>(C);
  } else if (total_vec <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) / static_cast<uint32_t>(HW_vec)) %
        static_cast<uint32_t>(C);
  } else {
    c = (idx / HW_vec) % C;
  }

  const double gamma_c = weight ? static_cast<double>(weight[c]) : 1.0;
  const double invstd_c = static_cast<double>(save_invstd[c]);
  const float beta_f = bias ? bias[c] : 0.0f;
  const float mean_f = save_mean[c];
  const float act_scale = static_cast<float>(gamma_c * invstd_c);
  const float act_shift = beta_f - mean_f * act_scale;

  float dys[kVec];
  float xs[kVec];
  float dxs[kVec];
  BnVec128Traits<T>::Load(grad_output, idx, dys);
  if (training || ACT != 0) {
    BnVec128Traits<T>::Load(input, idx, xs);
  }

  if (training) {
    const double mean_c = static_cast<double>(mean_f);
    const double d_beta = static_cast<double>(grad_bias[c]);
    const double d_gamma = static_cast<double>(grad_weight[c]);
    const double m_d = static_cast<double>(M);
    const double scale = (gamma_c * invstd_c) / m_d;
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      const float dy_eff =
          MaskBnActGrad<T, ACT>(xs[k], dys[k], act_scale, act_shift);
      const double x_hat = (static_cast<double>(xs[k]) - mean_c) * invstd_c;
      dxs[k] = static_cast<float>(scale * (m_d * static_cast<double>(dy_eff) -
                                           d_beta - x_hat * d_gamma));
    }
  } else {
    const float s = static_cast<float>(gamma_c * invstd_c);
#pragma unroll
    for (int k = 0; k < kVec; ++k) {
      const float dy_eff =
          MaskBnActGrad<T, ACT>(xs[k], dys[k], act_scale, act_shift);
      dxs[k] = dy_eff * s;
    }
  }
  BnVec128Traits<T>::Store(grad_input, idx, dxs);
}

template <typename T, int ACT>
__global__ void BatchNorm2dInputGradKernel(
    const T *__restrict__ input, const float *__restrict__ weight,
    const float *__restrict__ bias, const float *__restrict__ save_mean,
    const float *__restrict__ save_invstd, const T *__restrict__ grad_output,
    const float *__restrict__ grad_weight, const float *__restrict__ grad_bias,
    T *__restrict__ grad_input, int64_t total_numel, int64_t M, int64_t C,
    int64_t HW, int hw_shift, bool training) {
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
  const double gamma_c = weight ? static_cast<double>(weight[c]) : 1.0;
  const double invstd_c = static_cast<double>(save_invstd[c]);
  const float beta_f = bias ? bias[c] : 0.0f;
  const float mean_f = save_mean[c];
  const float act_scale = static_cast<float>(gamma_c * invstd_c);
  const float act_shift = beta_f - mean_f * act_scale;

  const float dy_raw = common::cuda::Cast<float>(grad_output[idx]);
  const float x_f =
      (training || ACT != 0) ? common::cuda::Cast<float>(input[idx]) : 0.0f;
  const double dy = static_cast<double>(
      MaskBnActGrad<T, ACT>(x_f, dy_raw, act_scale, act_shift));

  if (training) {
    const double mean_c = static_cast<double>(mean_f);
    const double x_hat = (static_cast<double>(x_f) - mean_c) * invstd_c;
    const double d_beta = static_cast<double>(grad_bias[c]);
    const double d_gamma = static_cast<double>(grad_weight[c]);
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

template <typename Fn>
void DispatchAct(int activation, Fn &&fn) {
  switch (activation) {
    case 0:
      fn(std::integral_constant<int, 0>{});
      break;
    case 1:
      fn(std::integral_constant<int, 1>{});
      break;
    case 2:
      fn(std::integral_constant<int, 2>{});
      break;
    default:
      LOG(FATAL) << "Unsupported BnActivation: " << activation;
  }
}

std::shared_ptr<Tensor> EnsureFloat32Param(const std::shared_ptr<Tensor> &t) {
  if (!t || t->Dtype() == DataType::kFLOAT32) {
    return t;
  }
  return std::make_shared<Tensor>(t->To(DataType::kFLOAT32));
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight_arg,
                   const std::shared_ptr<Tensor> &bias_arg,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var,
                   const std::shared_ptr<Tensor> &num_batches_tracked,
                   bool training, float eps, float momentum, int activation) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "BatchNorm2d expects 4D NCHW input";
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t HW = H * W;
  const int64_t M = N * HW;
  const int64_t total_numel = N * C * HW;

  const auto weight = EnsureFloat32Param(weight_arg);
  const auto bias = EnsureFloat32Param(bias_arg);
  const auto rm_fp32 = EnsureFloat32Param(running_mean);
  const auto rv_fp32 = EnsureFloat32Param(running_var);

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

  const float *w_ptr =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const float *b_ptr =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *rm_ptr = rm_fp32 ? static_cast<float *>(rm_fp32->DataPtr()) : nullptr;
  float *rv_ptr = rv_fp32 ? static_cast<float *>(rv_fp32->DataPtr()) : nullptr;

  const int hw_shift = Pow2Shift(HW);
  constexpr int kThreads = 256;

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        constexpr bool kSupportsVec128 = std::is_same_v<T, float> ||
                                         std::is_same_v<T, __half> ||
                                         std::is_same_v<T, __nv_bfloat16>;
        const bool aligned16 =
            IsAligned16(input->DataPtr()) && IsAligned16(output->DataPtr());

        if (training) {
          if (splits > 1) {
            const dim3 grid(static_cast<unsigned>(C),
                            static_cast<unsigned>(splits));
            bool use_vec_row = false;
            if constexpr (kSupportsVec128) {
              constexpr int kVec = BnVec128Traits<T>::kElems;
              use_vec_row = IsAligned16(input->DataPtr()) && (HW % kVec == 0);
            }
            BatchNorm2dTrainStatsPartialKernel<kThreads>
                <<<grid, kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()), partials, N, C,
                    HW, splits, use_vec_row);
            BatchNorm2dTrainStatsFinalizeKernel<<<static_cast<int>(C), 32, 0,
                                                  cuda_stream>>>(
                partials, rm_ptr, rv_ptr,
                static_cast<float *>(save_mean->DataPtr()),
                static_cast<float *>(save_invstd->DataPtr()), C, M, splits, eps,
                momentum);
          } else {
            BatchNorm2dTrainStatsKernel<kThreads>
                <<<static_cast<int>(C), kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()), rm_ptr, rv_ptr,
                    static_cast<float *>(save_mean->DataPtr()),
                    static_cast<float *>(save_invstd->DataPtr()), N, C, HW, eps,
                    momentum);
          }
        } else {
          CHECK(rm_ptr != nullptr && rv_ptr != nullptr)
              << "Eval BatchNorm2d requires running_mean and running_var";
          const int c_blocks = static_cast<int>((C + kThreads - 1) / kThreads);
          BatchNorm2dEvalStatsKernel<<<c_blocks, kThreads, 0, cuda_stream>>>(
              rm_ptr, rv_ptr, static_cast<float *>(save_mean->DataPtr()),
              static_cast<float *>(save_invstd->DataPtr()), C, eps);
        }

        DispatchAct(activation, [&]<int ACT>(std::integral_constant<int, ACT>) {
          if constexpr (kSupportsVec128) {
            constexpr int kVec = BnVec128Traits<T>::kElems;
            if (aligned16 && (HW % kVec == 0) && total_numel >= kVec) {
              const int64_t total_vec = total_numel / kVec;
              const int64_t hw_vec = HW / kVec;
              const int hw_vec_shift = Pow2Shift(hw_vec);
              const int v_blocks =
                  static_cast<int>((total_vec + kThreads - 1) / kThreads);
              BatchNorm2dForwardApplyVec128Kernel<T, ACT>
                  <<<v_blocks, kThreads, 0, cuda_stream>>>(
                      static_cast<const T *>(input->DataPtr()), w_ptr, b_ptr,
                      static_cast<const float *>(save_mean->DataPtr()),
                      static_cast<const float *>(save_invstd->DataPtr()),
                      static_cast<T *>(output->DataPtr()), total_vec, C, hw_vec,
                      hw_vec_shift);
              return;
            }
          }
          const int blocks =
              static_cast<int>((total_numel + kThreads - 1) / kThreads);
          BatchNorm2dForwardApplyKernel<T, ACT>
              <<<blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()), w_ptr, b_ptr,
                  static_cast<const float *>(save_mean->DataPtr()),
                  static_cast<const float *>(save_invstd->DataPtr()),
                  static_cast<T *>(output->DataPtr()), total_numel, C, HW,
                  hw_shift);
        });
      },
      "CUDA BatchNorm2dForward");

  if (training && running_mean && running_mean->Dtype() != DataType::kFLOAT32) {
    running_mean->CopyFrom(rm_fp32->To(running_mean->Dtype()));
  }
  if (training && running_var && running_var->Dtype() != DataType::kFLOAT32) {
    running_var->CopyFrom(rv_fp32->To(running_var->Dtype()));
  }

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight_arg,
                    const std::shared_ptr<Tensor> &bias_arg,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    const std::shared_ptr<Tensor> &grad_output, bool training,
                    int activation, bool affine) {
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t HW = H * W;
  const int64_t M = N * HW;
  const int64_t total_numel = N * C * HW;

  const auto weight = EnsureFloat32Param(weight_arg);
  const auto bias = EnsureFloat32Param(bias_arg);

  const auto device = input->GetDevice();
  const auto dtype = grad_output->Dtype();
  auto grad_input = std::make_shared<Tensor>(dims, dtype, device);
  auto grad_weight = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                              DataType::kFLOAT32, device);
  auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{C},
                                            DataType::kFLOAT32, device);

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const int splits = ChooseSplitFactor(C, N, HW);
  Double2 *partials = splits > 1 ? GetBnPartialWorkspace(
                                       static_cast<size_t>(C * splits), device)
                                 : nullptr;

  const float *w_ptr =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const float *b_ptr =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;

  const int hw_shift = Pow2Shift(HW);
  constexpr int kThreads = 256;
  const int elem_blocks =
      static_cast<int>((total_numel + kThreads - 1) / kThreads);

  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        constexpr bool kSupportsVec128 = std::is_same_v<T, float> ||
                                         std::is_same_v<T, __half> ||
                                         std::is_same_v<T, __nv_bfloat16>;
        const bool aligned16 = IsAligned16(input->DataPtr()) &&
                               IsAligned16(grad_output->DataPtr()) &&
                               IsAligned16(grad_input->DataPtr());

        DispatchAct(activation, [&]<int ACT>(std::integral_constant<int, ACT>) {
          if (splits > 1) {
            const dim3 grid(static_cast<unsigned>(C),
                            static_cast<unsigned>(splits));
            bool use_vec_row = false;
            if constexpr (kSupportsVec128) {
              constexpr int kVec = BnVec128Traits<T>::kElems;
              use_vec_row = IsAligned16(input->DataPtr()) &&
                            IsAligned16(grad_output->DataPtr()) &&
                            (HW % kVec == 0);
            }
            BatchNorm2dParamGradPartialKernel<kThreads, T, ACT>
                <<<grid, kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()), w_ptr, b_ptr,
                    static_cast<const T *>(grad_output->DataPtr()),
                    static_cast<const float *>(save_mean->DataPtr()),
                    static_cast<const float *>(save_invstd->DataPtr()),
                    partials, N, C, HW, splits, use_vec_row);
            BatchNorm2dParamGradFinalizeKernel<<<static_cast<int>(C), 32, 0,
                                                 cuda_stream>>>(
                partials, static_cast<float *>(grad_weight->DataPtr()),
                static_cast<float *>(grad_bias->DataPtr()), C, splits);
          } else {
            BatchNorm2dParamGradKernel<kThreads, T, ACT>
                <<<static_cast<int>(C), kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()), w_ptr, b_ptr,
                    static_cast<const T *>(grad_output->DataPtr()),
                    static_cast<const float *>(save_mean->DataPtr()),
                    static_cast<const float *>(save_invstd->DataPtr()),
                    static_cast<float *>(grad_weight->DataPtr()),
                    static_cast<float *>(grad_bias->DataPtr()), N, C, HW);
          }

          if constexpr (kSupportsVec128) {
            constexpr int kVec = BnVec128Traits<T>::kElems;
            if (aligned16 && (HW % kVec == 0) && total_numel >= kVec) {
              const int64_t total_vec = total_numel / kVec;
              const int64_t hw_vec = HW / kVec;
              const int hw_vec_shift = Pow2Shift(hw_vec);
              const int v_blocks =
                  static_cast<int>((total_vec + kThreads - 1) / kThreads);
              BatchNorm2dInputGradVec128Kernel<T, ACT>
                  <<<v_blocks, kThreads, 0, cuda_stream>>>(
                      static_cast<const T *>(input->DataPtr()), w_ptr, b_ptr,
                      static_cast<const float *>(save_mean->DataPtr()),
                      static_cast<const float *>(save_invstd->DataPtr()),
                      static_cast<const T *>(grad_output->DataPtr()),
                      static_cast<const float *>(grad_weight->DataPtr()),
                      static_cast<const float *>(grad_bias->DataPtr()),
                      static_cast<T *>(grad_input->DataPtr()), total_vec, M, C,
                      hw_vec, hw_vec_shift, training);
              return;
            }
          }
          BatchNorm2dInputGradKernel<T, ACT>
              <<<elem_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()), w_ptr, b_ptr,
                  static_cast<const float *>(save_mean->DataPtr()),
                  static_cast<const float *>(save_invstd->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<const float *>(grad_weight->DataPtr()),
                  static_cast<const float *>(grad_bias->DataPtr()),
                  static_cast<T *>(grad_input->DataPtr()), total_numel, M, C,
                  HW, hw_shift, training);
        });
      },
      "CUDA BatchNorm2dBackward");

  return {grad_input, affine ? grad_weight : nullptr,
          affine ? grad_bias : nullptr};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_BATCHNORM2D_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_BATCHNORM2D_KERNEL(BatchNorm2dForward)
REGISTER_CUDA_BATCHNORM2D_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CUDA_BATCHNORM2D_KERNEL
