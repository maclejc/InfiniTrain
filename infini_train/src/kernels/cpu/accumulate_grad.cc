#include <stdint.h>

#include <cmath>
#include <cstddef>
#include <memory>

#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate,
                    const std::shared_ptr<Tensor> &tensor) {
  for (int64_t idx = 0; idx < gradient->NumElements(); ++idx) {
    static_cast<float *>(tensor->DataPtr())[idx] +=
        rate * static_cast<const float *>(gradient->DataPtr())[idx];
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
  const float *grad_data = static_cast<const float *>(grad->DataPtr());
  float *param_data = static_cast<float *>(param->DataPtr());
  float *vel_data =
      velocity ? static_cast<float *>(velocity->DataPtr()) : nullptr;
  const int64_t numel = static_cast<int64_t>(grad->NumElements());

#pragma omp parallel for if (numel >= 4096)
  for (int64_t idx = 0; idx < numel; ++idx) {
    float g = grad_data[idx];
    if (weight_decay != 0.0f) {
      g += weight_decay * param_data[idx];
    }
    if (momentum != 0.0f && vel_data != nullptr) {
      float b =
          (t == 1) ? g : (momentum * vel_data[idx] + (1.0f - dampening) * g);
      vel_data[idx] = b;
      g = nesterov ? (g + momentum * b) : b;
    }
    param_data[idx] -= learning_rate * g;
  }
}

void GradUnscaleAndCheckFinite(const std::shared_ptr<Tensor> &grad,
                               float inv_scale,
                               const std::shared_ptr<Tensor> &found_inf_flag) {
  float *grad_data = static_cast<float *>(grad->DataPtr());
  int32_t *flag_ptr = static_cast<int32_t *>(found_inf_flag->DataPtr());
  const int64_t numel = static_cast<int64_t>(grad->NumElements());
  int local_inf = 0;

#pragma omp parallel for reduction(| : local_inf) if (numel >= 4096)
  for (int64_t idx = 0; idx < numel; ++idx) {
    const float v = grad_data[idx] * inv_scale;
    grad_data[idx] = v;
    if (!std::isfinite(v)) {
      local_inf = 1;
    }
  }
  if (local_inf != 0) {
    *flag_ptr = 1;
  }
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(kernel_name)               \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(AdamAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(SGDAccumulateGrad)
REGISTER_CPU_ACCUMULATE_GRAD_KERNEL(GradUnscaleAndCheckFinite)

#undef REGISTER_CPU_ACCUMULATE_GRAD_KERNEL
