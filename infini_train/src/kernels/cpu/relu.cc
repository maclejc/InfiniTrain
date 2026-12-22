#include <cstdint>
#include <memory>

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train {
enum class DataType : int8_t;
}  // namespace infini_train

namespace infini_train::kernels::cpu {

std::shared_ptr<Tensor> ReLUForward(const std::shared_ptr<Tensor> &input) {
  const DataType dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(input->Dims(), dtype);
  const int64_t numel = static_cast<int64_t>(input->NumElements());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
#pragma omp parallel for if (numel >= 4096)
        for (int64_t i = 0; i < numel; ++i) {
          const float x = common::cpu::Cast<float>(in_ptr[i]);
          out_ptr[i] = common::cpu::Cast<T>(!(x <= 0.0f) ? x : 0.0f);
        }
      },
      "CPU ReLUForward");
  return output;
}

std::shared_ptr<Tensor> ReLUBackward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  const DataType dtype = input->Dtype();
  auto grad_input = std::make_shared<Tensor>(input->Dims(), dtype);
  const int64_t numel = static_cast<int64_t>(input->NumElements());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        const T *dy_ptr = static_cast<const T *>(grad_output->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());
#pragma omp parallel for if (numel >= 4096)
        for (int64_t i = 0; i < numel; ++i) {
          const float x = common::cpu::Cast<float>(in_ptr[i]);
          const float dy = common::cpu::Cast<float>(dy_ptr[i]);
          dx_ptr[i] = common::cpu::Cast<T>(!(x <= 0.0f) ? dy : 0.0f);
        }
      },
      "CPU ReLUBackward");
  return grad_input;
}

std::shared_ptr<Tensor> ReLU6Forward(const std::shared_ptr<Tensor> &input) {
  const DataType dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(input->Dims(), dtype);
  const int64_t numel = static_cast<int64_t>(input->NumElements());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
#pragma omp parallel for if (numel >= 4096)
        for (int64_t i = 0; i < numel; ++i) {
          const float x = common::cpu::Cast<float>(in_ptr[i]);
          out_ptr[i] =
              common::cpu::Cast<T>(x <= 0.0f ? 0.0f : (x >= 6.0f ? 6.0f : x));
        }
      },
      "CPU ReLU6Forward");
  return output;
}

std::shared_ptr<Tensor> ReLU6Backward(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output) {
  const DataType dtype = input->Dtype();
  auto grad_input = std::make_shared<Tensor>(input->Dims(), dtype);
  const int64_t numel = static_cast<int64_t>(input->NumElements());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        const T *dy_ptr = static_cast<const T *>(grad_output->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());
#pragma omp parallel for if (numel >= 4096)
        for (int64_t i = 0; i < numel; ++i) {
          const float x = common::cpu::Cast<float>(in_ptr[i]);
          const float dy = common::cpu::Cast<float>(dy_ptr[i]);
          dx_ptr[i] =
              common::cpu::Cast<T>((x <= 0.0f || x >= 6.0f) ? 0.0f : dy);
        }
      },
      "CPU ReLU6Backward");
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_RELU_KERNEL(kernel_name)                          \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_RELU_KERNEL(ReLUForward)
REGISTER_CPU_RELU_KERNEL(ReLUBackward)
REGISTER_CPU_RELU_KERNEL(ReLU6Forward)
REGISTER_CPU_RELU_KERNEL(ReLU6Backward)

#undef REGISTER_CPU_RELU_KERNEL
