#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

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
namespace {
constexpr int kMaxMultiTensors = 64;
constexpr int kMultiThreads = 256;
constexpr int kMaxBlocksPerTensor = 4096;
constexpr int64_t kElemsPerThread = 4;

__device__ __host__ __forceinline__ bool IsAligned16Ptr(const void *ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 0xFu) == 0;
}

__device__ __forceinline__ int FindTensorIdx(const int32_t *offsets,
                                             int num_tensors, int block_id) {
  int lo = 0;
  int hi = num_tensors;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (offsets[mid] <= block_id) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

template <typename T>
struct MultiUnscalePack {
  T *grads[kMaxMultiTensors];
  int64_t numels[kMaxMultiTensors];
  int32_t block_offsets[kMaxMultiTensors + 1];
  int32_t num_tensors;
};

template <typename GradT, typename ParamT>
struct MultiSgdPack {
  const GradT *grads[kMaxMultiTensors];
  ParamT *params[kMaxMultiTensors];
  ParamT *vels[kMaxMultiTensors];
  int64_t numels[kMaxMultiTensors];
  int32_t block_offsets[kMaxMultiTensors + 1];
  int32_t num_tensors;
};

static_assert(sizeof(MultiUnscalePack<float>) <= 4096);
static_assert(sizeof(MultiSgdPack<float, float>) <= 4096);

template <typename T>
__global__ void GradUnscaleMultiKernel(MultiUnscalePack<T> pack,
                                       float inv_scale,
                                       int32_t *__restrict__ found_inf_flag) {
  const int tensor_id =
      FindTensorIdx(pack.block_offsets, pack.num_tensors, blockIdx.x);
  const int local_block = blockIdx.x - pack.block_offsets[tensor_id];
  const int tensor_blocks =
      pack.block_offsets[tensor_id + 1] - pack.block_offsets[tensor_id];
  const int64_t numel = pack.numels[tensor_id];
  T *__restrict__ g_ptr = pack.grads[tensor_id];
  const int64_t stride = static_cast<int64_t>(tensor_blocks) * kMultiThreads;

  bool local_inf = false;
  if constexpr (std::is_same_v<T, float>) {
    if (IsAligned16Ptr(g_ptr) && numel >= 4) {
      const int64_t vec_n = numel / 4;
      float4 *__restrict__ g_vec = reinterpret_cast<float4 *>(g_ptr);
      for (int64_t idx =
               static_cast<int64_t>(local_block) * kMultiThreads + threadIdx.x;
           idx < vec_n; idx += stride) {
        float4 v = g_vec[idx];
        v.x *= inv_scale;
        v.y *= inv_scale;
        v.z *= inv_scale;
        v.w *= inv_scale;
        g_vec[idx] = v;
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) ||
            !isfinite(v.w)) {
          local_inf = true;
        }
      }
      const int64_t tail_start = vec_n * 4;
      if (local_block == 0 && (tail_start + threadIdx.x) < numel) {
        const float unscaled = g_ptr[tail_start + threadIdx.x] * inv_scale;
        g_ptr[tail_start + threadIdx.x] = unscaled;
        if (!isfinite(unscaled)) {
          local_inf = true;
        }
      }
    } else {
      for (int64_t idx =
               static_cast<int64_t>(local_block) * kMultiThreads + threadIdx.x;
           idx < numel; idx += stride) {
        const float unscaled = g_ptr[idx] * inv_scale;
        g_ptr[idx] = unscaled;
        if (!isfinite(unscaled)) {
          local_inf = true;
        }
      }
    }
  } else {
    for (int64_t idx =
             static_cast<int64_t>(local_block) * kMultiThreads + threadIdx.x;
         idx < numel; idx += stride) {
      const float raw = common::cuda::Cast<float>(g_ptr[idx]);
      const float unscaled = raw * inv_scale;
      const T casted = common::cuda::Cast<T>(unscaled);
      g_ptr[idx] = casted;
      if (!isfinite(unscaled) || !isfinite(common::cuda::Cast<float>(casted))) {
        local_inf = true;
      }
    }
  }

  if (__any_sync(0xffffffffu, local_inf)) {
    if ((threadIdx.x & 31) == 0) {
      *found_inf_flag = 1;
    }
  }
}

template <typename GradT, typename ParamT>
__global__ void SGDAccumulateGradMultiKernel(MultiSgdPack<GradT, ParamT> pack,
                                             float learning_rate,
                                             float momentum, float dampening,
                                             float weight_decay, bool nesterov,
                                             int64_t t) {
  const int tensor_id =
      FindTensorIdx(pack.block_offsets, pack.num_tensors, blockIdx.x);
  const int local_block = blockIdx.x - pack.block_offsets[tensor_id];
  const int tensor_blocks =
      pack.block_offsets[tensor_id + 1] - pack.block_offsets[tensor_id];
  const int64_t numel = pack.numels[tensor_id];
  const GradT *__restrict__ g_ptr = pack.grads[tensor_id];
  ParamT *__restrict__ p_ptr = pack.params[tensor_id];
  ParamT *__restrict__ v_ptr = pack.vels[tensor_id];
  const int64_t stride = static_cast<int64_t>(tensor_blocks) * kMultiThreads;
  const bool use_mom = (momentum != 0.0f && v_ptr != nullptr);
  const float one_minus_damp = 1.0f - dampening;

  if constexpr (std::is_same_v<GradT, float> && std::is_same_v<ParamT, float>) {
    if (IsAligned16Ptr(g_ptr) && IsAligned16Ptr(p_ptr) &&
        (!use_mom || IsAligned16Ptr(v_ptr)) && numel >= 4) {
      const int64_t vec_n = numel / 4;
      const float4 *__restrict__ g_vec =
          reinterpret_cast<const float4 *>(g_ptr);
      float4 *__restrict__ p_vec = reinterpret_cast<float4 *>(p_ptr);
      float4 *__restrict__ v_vec =
          use_mom ? reinterpret_cast<float4 *>(v_ptr) : nullptr;
      for (int64_t idx =
               static_cast<int64_t>(local_block) * kMultiThreads + threadIdx.x;
           idx < vec_n; idx += stride) {
        float4 gv = g_vec[idx];
        float4 pv = p_vec[idx];
        if (weight_decay != 0.0f) {
          gv.x += weight_decay * pv.x;
          gv.y += weight_decay * pv.y;
          gv.z += weight_decay * pv.z;
          gv.w += weight_decay * pv.w;
        }
        if (use_mom) {
          float4 vv = (t == 1) ? float4{0.0f, 0.0f, 0.0f, 0.0f} : v_vec[idx];
          const float bx =
              (t == 1) ? gv.x : (momentum * vv.x + one_minus_damp * gv.x);
          const float by =
              (t == 1) ? gv.y : (momentum * vv.y + one_minus_damp * gv.y);
          const float bz =
              (t == 1) ? gv.z : (momentum * vv.z + one_minus_damp * gv.z);
          const float bw =
              (t == 1) ? gv.w : (momentum * vv.w + one_minus_damp * gv.w);
          v_vec[idx] = float4{bx, by, bz, bw};
          gv.x = nesterov ? (gv.x + momentum * bx) : bx;
          gv.y = nesterov ? (gv.y + momentum * by) : by;
          gv.z = nesterov ? (gv.z + momentum * bz) : bz;
          gv.w = nesterov ? (gv.w + momentum * bw) : bw;
        }
        pv.x -= learning_rate * gv.x;
        pv.y -= learning_rate * gv.y;
        pv.z -= learning_rate * gv.z;
        pv.w -= learning_rate * gv.w;
        p_vec[idx] = pv;
      }
      const int64_t tail_start = vec_n * 4;
      if (local_block == 0 && (tail_start + threadIdx.x) < numel) {
        const int64_t idx = tail_start + threadIdx.x;
        float g = g_ptr[idx];
        const float p = p_ptr[idx];
        if (weight_decay != 0.0f) {
          g += weight_decay * p;
        }
        if (use_mom) {
          const float b =
              (t == 1) ? g : (momentum * v_ptr[idx] + one_minus_damp * g);
          v_ptr[idx] = b;
          g = nesterov ? (g + momentum * b) : b;
        }
        p_ptr[idx] = p - learning_rate * g;
      }
      return;
    }
  }

  for (int64_t idx =
           static_cast<int64_t>(local_block) * kMultiThreads + threadIdx.x;
       idx < numel; idx += stride) {
    float g = common::cuda::Cast<float>(g_ptr[idx]);
    const float p = common::cuda::Cast<float>(p_ptr[idx]);
    if (weight_decay != 0.0f) {
      g += weight_decay * p;
    }
    if (use_mom) {
      const float b = (t == 1)
                          ? g
                          : (momentum * common::cuda::Cast<float>(v_ptr[idx]) +
                             one_minus_damp * g);
      v_ptr[idx] = common::cuda::Cast<ParamT>(b);
      g = nesterov ? (g + momentum * b) : b;
    }
    p_ptr[idx] = common::cuda::Cast<ParamT>(p - learning_rate * g);
  }
}

}  // namespace

void GradUnscaleAndCheckFiniteMulti(
    const std::vector<std::shared_ptr<Tensor>> *grads, float inv_scale,
    Tensor *found_inf_flag, bool zero_flag) {
  auto device = found_inf_flag->GetDevice();
  core::DeviceGuard guard(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  int32_t *flag_ptr = static_cast<int32_t *>(found_inf_flag->DataPtr());
  if (zero_flag) {
    CUDA_CHECK(cudaMemsetAsync(flag_ptr, 0, sizeof(int32_t), cuda_stream));
  }
  if (grads == nullptr || grads->empty()) {
    return;
  }

  const DataType dtype = grads->front()->Dtype();
  const size_t total_count = grads->size();
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        size_t idx = 0;
        while (idx < total_count) {
          MultiUnscalePack<T> pack{};
          int32_t block_cursor = 0;
          int32_t n_pack = 0;
          while (idx < total_count && n_pack < kMaxMultiTensors) {
            const auto &g = (*grads)[idx++];
            const int64_t numel = static_cast<int64_t>(g->NumElements());
            if (numel == 0) {
              continue;
            }
            const int32_t blocks = static_cast<int32_t>(std::clamp<int64_t>(
                (numel + kElemsPerThread * kMultiThreads - 1) /
                    (kElemsPerThread * kMultiThreads),
                1, kMaxBlocksPerTensor));
            pack.grads[n_pack] = static_cast<T *>(g->DataPtr());
            pack.numels[n_pack] = numel;
            pack.block_offsets[n_pack] = block_cursor;
            block_cursor += blocks;
            ++n_pack;
          }
          if (n_pack == 0) {
            continue;
          }
          pack.block_offsets[n_pack] = block_cursor;
          pack.num_tensors = n_pack;
          GradUnscaleMultiKernel<T>
              <<<block_cursor, kMultiThreads, 0, cuda_stream>>>(pack, inv_scale,
                                                                flag_ptr);
        }
      },
      "CUDA GradUnscaleAndCheckFiniteMulti");
  CUDA_CHECK(cudaGetLastError());
}

void SGDAccumulateGradMulti(
    const std::vector<std::shared_ptr<Tensor>> *grads,
    const std::vector<std::shared_ptr<Tensor>> *params,
    const std::vector<std::shared_ptr<Tensor>> *velocities, float learning_rate,
    float momentum, float dampening, float weight_decay, bool nesterov,
    int64_t t) {
  if (grads == nullptr || params == nullptr || velocities == nullptr ||
      grads->empty()) {
    return;
  }
  const size_t total_count = grads->size();
  auto device = params->front()->GetDevice();
  core::DeviceGuard guard(device);
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const DataType param_dtype = params->front()->Dtype();
  const DataType grad_dtype = grads->front()->Dtype();
  const bool same_dtype = (grad_dtype == param_dtype);

  std::vector<std::shared_ptr<Tensor>> temp_f32_grads;
  if (!same_dtype && grad_dtype != DataType::kFLOAT32) {
    temp_f32_grads.reserve(total_count);
    for (size_t i = 0; i < total_count; ++i) {
      temp_f32_grads.push_back(
          std::make_shared<Tensor>((*grads)[i]->To(DataType::kFLOAT32)));
    }
  }

  auto launch_typed = [&]<typename GradT, typename ParamT>(
                          const std::vector<std::shared_ptr<Tensor>> &g_list) {
    size_t idx = 0;
    while (idx < total_count) {
      MultiSgdPack<GradT, ParamT> pack{};
      int32_t block_cursor = 0;
      int32_t n_pack = 0;
      while (idx < total_count && n_pack < kMaxMultiTensors) {
        const auto &g = g_list[idx];
        const auto &p = (*params)[idx];
        const auto &v = (*velocities)[idx];
        ++idx;
        const int64_t numel = static_cast<int64_t>(g->NumElements());
        if (numel == 0) {
          continue;
        }
        const int32_t blocks = static_cast<int32_t>(
            std::clamp<int64_t>((numel + kElemsPerThread * kMultiThreads - 1) /
                                    (kElemsPerThread * kMultiThreads),
                                1, kMaxBlocksPerTensor));
        pack.grads[n_pack] = static_cast<const GradT *>(g->DataPtr());
        pack.params[n_pack] = static_cast<ParamT *>(p->DataPtr());
        pack.vels[n_pack] = v ? static_cast<ParamT *>(v->DataPtr()) : nullptr;
        pack.numels[n_pack] = numel;
        pack.block_offsets[n_pack] = block_cursor;
        block_cursor += blocks;
        ++n_pack;
      }
      if (n_pack == 0) {
        continue;
      }
      pack.block_offsets[n_pack] = block_cursor;
      pack.num_tensors = n_pack;
      SGDAccumulateGradMultiKernel<GradT, ParamT>
          <<<block_cursor, kMultiThreads, 0, cuda_stream>>>(
              pack, learning_rate, momentum, dampening, weight_decay, nesterov,
              t);
    }
  };

  if (same_dtype) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        param_dtype,
        [&]<typename ParamT>() {
          launch_typed.template operator()<ParamT, ParamT>(*grads);
        },
        "CUDA SGDAccumulateGradMulti");
  } else {
    const auto &g_src = temp_f32_grads.empty() ? *grads : temp_f32_grads;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        param_dtype,
        [&]<typename ParamT>() {
          launch_typed.template operator()<float, ParamT>(g_src);
        },
        "CUDA SGDAccumulateGradMultiMixed");
  }
  CUDA_CHECK(cudaGetLastError());
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGradMulti)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(GradUnscaleAndCheckFinite)
REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL(GradUnscaleAndCheckFiniteMulti)

#undef REGISTER_CUDA_ACCUMULATE_GRAD_KERNEL
