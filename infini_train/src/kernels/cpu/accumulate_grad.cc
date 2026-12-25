#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  const int64_t numel = static_cast<int64_t>(gradient->NumElements());
  if (gradient->Dtype() == tensor->Dtype()) {
    core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
        gradient->Dtype(),
        [=]<typename T>() {
          const T *grad_ptr = static_cast<const T *>(gradient->DataPtr());
          T *dst_ptr = static_cast<T *>(tensor->DataPtr());
          for (int64_t idx = 0; idx < numel; ++idx) {
            const float cur = common::cpu::Cast<float>(dst_ptr[idx]);
            const float g = common::cpu::Cast<float>(grad_ptr[idx]);
            dst_ptr[idx] = common::cpu::Cast<T>(cur + rate * g);
          }
        },
        "CPU AccumulateGrad");
    return;
  }
  auto grad_f32 =
      gradient->Dtype() == DataType::kFLOAT32
          ? gradient
          : std::make_shared<Tensor>(gradient->To(DataType::kFLOAT32));
  auto dst_f32 = tensor->Dtype() == DataType::kFLOAT32
                     ? tensor
                     : std::make_shared<Tensor>(tensor->To(DataType::kFLOAT32));
  const float *grad_ptr = static_cast<const float *>(grad_f32->DataPtr());
  float *dst_ptr = static_cast<float *>(dst_f32->DataPtr());
  for (int64_t idx = 0; idx < numel; ++idx) {
    dst_ptr[idx] += rate * grad_ptr[idx];
  }
  if (tensor->Dtype() != DataType::kFLOAT32) {
    tensor->CopyFrom(dst_f32->To(tensor->Dtype()));
  }
}

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                        const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m,
                        const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t t) {
  const float *grad_data = static_cast<const float *>(grad->DataPtr());
  float *m_data = static_cast<float *>(m->DataPtr());
  float *v_data = static_cast<float *>(v->DataPtr());
  float *param_data = static_cast<float *>(param->DataPtr());

  const float bias_correction_m = 1.0f - std::pow(beta1, t);
  const float bias_correction_v = 1.0f - std::pow(beta2, t);

#pragma omp parallel for
  for (size_t idx = 0; idx < grad->NumElements(); ++idx) {
    m_data[idx] = beta1 * m_data[idx] + (1 - beta1) * grad_data[idx];
    v_data[idx] =
        beta2 * v_data[idx] + (1 - beta2) * grad_data[idx] * grad_data[idx];

    const float m_hat = m_data[idx] / bias_correction_m;
    const float v_hat = v_data[idx] / bias_correction_v;

    param_data[idx] -= learning_rate * m_hat / (std::sqrt(v_hat) + eps);
  }
}

void SGDAccumulateGrad(const std::shared_ptr<Tensor> &grad,
                       const std::shared_ptr<Tensor> &param,
                       const std::shared_ptr<Tensor> &velocity,
                       float learning_rate, float momentum, float dampening,
                       float weight_decay, bool nesterov, int64_t t) {
  const int64_t numel = static_cast<int64_t>(grad->NumElements());
  if (grad->Dtype() == param->Dtype() &&
      (!velocity || velocity->Dtype() == param->Dtype())) {
    core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
        param->Dtype(),
        [=]<typename T>() {
          const T *grad_data = static_cast<const T *>(grad->DataPtr());
          T *param_data = static_cast<T *>(param->DataPtr());
          T *vel_data =
              velocity ? static_cast<T *>(velocity->DataPtr()) : nullptr;
#pragma omp parallel for if (numel >= 4096)
          for (int64_t idx = 0; idx < numel; ++idx) {
            float g = common::cpu::Cast<float>(grad_data[idx]);
            const float p = common::cpu::Cast<float>(param_data[idx]);
            if (weight_decay != 0.0f) {
              g += weight_decay * p;
            }
            if (momentum != 0.0f && vel_data != nullptr) {
              const float v_prev = common::cpu::Cast<float>(vel_data[idx]);
              const float b =
                  (t == 1) ? g : (momentum * v_prev + (1.0f - dampening) * g);
              vel_data[idx] = common::cpu::Cast<T>(b);
              g = nesterov ? (g + momentum * b) : b;
            }
            param_data[idx] = common::cpu::Cast<T>(p - learning_rate * g);
          }
        },
        "CPU SGDAccumulateGrad");
    return;
  }

  auto grad_f32 = grad->Dtype() == DataType::kFLOAT32
                      ? grad
                      : std::make_shared<Tensor>(grad->To(DataType::kFLOAT32));
  const float *grad_data = static_cast<const float *>(grad_f32->DataPtr());
  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      param->Dtype(),
      [=]<typename T>() {
        T *param_data = static_cast<T *>(param->DataPtr());
        T *vel_data =
            velocity ? static_cast<T *>(velocity->DataPtr()) : nullptr;
#pragma omp parallel for if (numel >= 4096)
        for (int64_t idx = 0; idx < numel; ++idx) {
          float g = grad_data[idx];
          const float p = common::cpu::Cast<float>(param_data[idx]);
          if (weight_decay != 0.0f) {
            g += weight_decay * p;
          }
          if (momentum != 0.0f && vel_data != nullptr) {
            const float v_prev = common::cpu::Cast<float>(vel_data[idx]);
            const float b =
                (t == 1) ? g : (momentum * v_prev + (1.0f - dampening) * g);
            vel_data[idx] = common::cpu::Cast<T>(b);
            g = nesterov ? (g + momentum * b) : b;
          }
          param_data[idx] = common::cpu::Cast<T>(p - learning_rate * g);
        }
      },
      "CPU SGDAccumulateGradMixed");
}

void GradUnscaleAndCheckFinite(const std::shared_ptr<Tensor> &grad,
                               float inv_scale,
                               const std::shared_ptr<Tensor> &found_inf_flag) {
  int32_t *flag_ptr = static_cast<int32_t *>(found_inf_flag->DataPtr());
  const int64_t numel = static_cast<int64_t>(grad->NumElements());
  int local_inf = 0;

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      grad->Dtype(),
      [&]<typename T>() {
        T *grad_data = static_cast<T *>(grad->DataPtr());
#pragma omp parallel for reduction(| : local_inf) if (numel >= 4096)
        for (int64_t idx = 0; idx < numel; ++idx) {
          const float v = common::cpu::Cast<float>(grad_data[idx]) * inv_scale;
          const T casted = common::cpu::Cast<T>(v);
          grad_data[idx] = casted;
          if (!std::isfinite(v) ||
              !std::isfinite(common::cpu::Cast<float>(casted))) {
            local_inf = 1;
          }
        }
      },
      "CPU GradUnscaleAndCheckFinite");
  if (local_inf != 0) {
    *flag_ptr = 1;
  }
}

void GradUnscaleAndCheckFiniteMulti(
    const std::vector<std::shared_ptr<Tensor>> *grads, float inv_scale,
    Tensor *found_inf_flag, bool zero_flag) {
  int32_t *flag_ptr = static_cast<int32_t *>(found_inf_flag->DataPtr());
  if (zero_flag) {
    *flag_ptr = 0;
  }
  if (grads == nullptr || grads->empty()) {
    return;
  }
  int local_inf = 0;
  for (const auto &grad : *grads) {
    const int64_t numel = static_cast<int64_t>(grad->NumElements());
    if (numel == 0) {
      continue;
    }
    core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
        grad->Dtype(),
        [&]<typename T>() {
          T *grad_data = static_cast<T *>(grad->DataPtr());
#pragma omp parallel for reduction(| : local_inf) if (numel >= 4096)
          for (int64_t idx = 0; idx < numel; ++idx) {
            const float v =
                common::cpu::Cast<float>(grad_data[idx]) * inv_scale;
            const T casted = common::cpu::Cast<T>(v);
            grad_data[idx] = casted;
            if (!std::isfinite(v) ||
                !std::isfinite(common::cpu::Cast<float>(casted))) {
              local_inf = 1;
            }
          }
        },
        "CPU GradUnscaleAndCheckFiniteMulti");
  }
  if (local_inf != 0) {
    *flag_ptr = 1;
  }
}

void SGDAccumulateGradMulti(
    const std::vector<std::shared_ptr<Tensor>> *grads,
    const std::vector<std::shared_ptr<Tensor>> *params,
    const std::vector<std::shared_ptr<Tensor>> *velocities, float learning_rate,
    float momentum, float dampening, float weight_decay, bool nesterov,
    int64_t t) {
  if (grads == nullptr || params == nullptr || velocities == nullptr) {
    return;
  }
  const size_t count = grads->size();
  for (size_t i = 0; i < count; ++i) {
    SGDAccumulateGrad((*grads)[i], (*params)[i], (*velocities)[i],
                      learning_rate, momentum, dampening, weight_decay,
                      nesterov, t);
  }
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGradMulti)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(GradUnscaleAndCheckFinite)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(GradUnscaleAndCheckFiniteMulti)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
