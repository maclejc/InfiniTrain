#include <cmath>
#include <cstdint>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/cpu/common_cpu.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/dtype_dispatch.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cpu/cpu_dispatch.h"

namespace infini_train::kernels::cpu {
namespace {

template <typename T>
inline float QuantizeToInputFloat(float val) {
  return common::cpu::Cast<float>(common::cpu::Cast<T>(val));
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input_arg,
                   const std::shared_ptr<Tensor> &weight_arg,
                   const std::shared_ptr<Tensor> &bias_arg,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var,
                   const std::shared_ptr<Tensor> &num_batches_tracked,
                   bool training, float eps, float momentum, int activation) {
  const DataType orig_dtype = input_arg->Dtype();
  auto input =
      orig_dtype == DataType::kFLOAT32
          ? input_arg
          : std::make_shared<Tensor>(input_arg->To(DataType::kFLOAT32));
  std::shared_ptr<Tensor> weight = weight_arg;
  if (weight && weight->Dtype() != DataType::kFLOAT32) {
    weight = std::make_shared<Tensor>(weight->To(DataType::kFLOAT32));
  }
  std::shared_ptr<Tensor> bias = bias_arg;
  if (bias && bias->Dtype() != DataType::kFLOAT32) {
    bias = std::make_shared<Tensor>(bias->To(DataType::kFLOAT32));
  }
  std::shared_ptr<Tensor> rm_fp32 = running_mean;
  if (rm_fp32 && rm_fp32->Dtype() != DataType::kFLOAT32) {
    rm_fp32 = std::make_shared<Tensor>(rm_fp32->To(DataType::kFLOAT32));
  }
  std::shared_ptr<Tensor> rv_fp32 = running_var;
  if (rv_fp32 && rv_fp32->Dtype() != DataType::kFLOAT32) {
    rv_fp32 = std::make_shared<Tensor>(rv_fp32->To(DataType::kFLOAT32));
  }

  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "BatchNorm2d expects 4D NCHW input";
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  CHECK_GE(N, 0);
  CHECK_GE(C, 0);
  CHECK_GE(H, 0);
  CHECK_GE(W, 0);
  const int64_t HW = H * W;
  const int64_t M = N * HW;
  const int64_t total_numel = N * C * HW;
  if (weight) {
    CHECK_EQ(weight->Dims().size(), 1);
    CHECK_EQ(weight->Dims()[0], C);
  }
  if (bias) {
    CHECK_EQ(bias->Dims().size(), 1);
    CHECK_EQ(bias->Dims()[0], C);
  }

  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto save_mean =
      std::make_shared<Tensor>(std::vector<int64_t>{C}, DataType::kFLOAT32);
  auto save_invstd =
      std::make_shared<Tensor>(std::vector<int64_t>{C}, DataType::kFLOAT32);
  if (total_numel == 0) {
    if (C > 0) {
      save_mean->Fill(0.0f);
      save_invstd->Fill(0.0f);
    }
    if (orig_dtype != DataType::kFLOAT32) {
      output = std::make_shared<Tensor>(output->To(orig_dtype));
    }
    return {output, save_mean, save_invstd};
  }

  const float *x_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const float *b_ptr =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *rm_ptr = rm_fp32 ? static_cast<float *>(rm_fp32->DataPtr()) : nullptr;
  float *rv_ptr = rv_fp32 ? static_cast<float *>(rv_fp32->DataPtr()) : nullptr;
  float *y_ptr = static_cast<float *>(output->DataPtr());
  float *sm_ptr = static_cast<float *>(save_mean->DataPtr());
  float *si_ptr = static_cast<float *>(save_invstd->DataPtr());

  if (training && num_batches_tracked != nullptr) {
    int64_t *nbt_ptr = static_cast<int64_t *>(num_batches_tracked->DataPtr());
    nbt_ptr[0] += 1;
  }

#pragma omp parallel for if (C >= 16)
  for (int64_t c = 0; c < C; ++c) {
    double mean_val = 0.0;
    double var_val = 0.0;
    if (training) {
      double sum = 0.0;
      for (int64_t n = 0; n < N; ++n) {
        const float *x_nc = x_ptr + (n * C + c) * HW;
        for (int64_t hw = 0; hw < HW; ++hw) {
          sum += static_cast<double>(x_nc[hw]);
        }
      }
      mean_val = sum / static_cast<double>(M);

      double sq_sum = 0.0;
      for (int64_t n = 0; n < N; ++n) {
        const float *x_nc = x_ptr + (n * C + c) * HW;
        for (int64_t hw = 0; hw < HW; ++hw) {
          const double d = static_cast<double>(x_nc[hw]) - mean_val;
          sq_sum += d * d;
        }
      }
      var_val = sq_sum / static_cast<double>(M);

      if (rm_ptr != nullptr && rv_ptr != nullptr) {
        const double unbiased_var =
            M > 1 ? sq_sum / static_cast<double>(M - 1) : var_val;
        const double mom = static_cast<double>(momentum);
        rm_ptr[c] = static_cast<float>(
            (1.0 - mom) * static_cast<double>(rm_ptr[c]) + mom * mean_val);
        rv_ptr[c] = static_cast<float>(
            (1.0 - mom) * static_cast<double>(rv_ptr[c]) + mom * unbiased_var);
      }
    } else {
      CHECK(rm_ptr != nullptr && rv_ptr != nullptr)
          << "Eval BatchNorm2d requires running_mean and running_var";
      mean_val = static_cast<double>(rm_ptr[c]);
      var_val = static_cast<double>(rv_ptr[c]);
    }

    const double invstd = 1.0 / std::sqrt(var_val + static_cast<double>(eps));
    sm_ptr[c] = static_cast<float>(mean_val);
    si_ptr[c] = static_cast<float>(invstd);

    const float gamma = w_ptr ? w_ptr[c] : 1.0f;
    const float beta = b_ptr ? b_ptr[c] : 0.0f;
    const float mean_f = static_cast<float>(mean_val);
    const float invstd_f = static_cast<float>(invstd);
    const float scale = gamma * invstd_f;

    for (int64_t n = 0; n < N; ++n) {
      const float *x_nc = x_ptr + (n * C + c) * HW;
      float *y_nc = y_ptr + (n * C + c) * HW;
      for (int64_t hw = 0; hw < HW; ++hw) {
        float val = (x_nc[hw] - mean_f) * scale + beta;
        if (activation == 1) {
          val = !(val <= 0.0f) ? val : 0.0f;
        } else if (activation == 2) {
          val = val <= 0.0f ? 0.0f : (val >= 6.0f ? 6.0f : val);
        }
        y_nc[hw] = val;
      }
    }
  }

  if (training && running_mean && running_mean->Dtype() != DataType::kFLOAT32) {
    running_mean->CopyFrom(rm_fp32->To(running_mean->Dtype()));
  }
  if (training && running_var && running_var->Dtype() != DataType::kFLOAT32) {
    running_var->CopyFrom(rv_fp32->To(running_var->Dtype()));
  }

  if (orig_dtype != DataType::kFLOAT32) {
    output = std::make_shared<Tensor>(output->To(orig_dtype));
  }
  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &input_arg,
                    const std::shared_ptr<Tensor> &weight_arg,
                    const std::shared_ptr<Tensor> &bias_arg,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    const std::shared_ptr<Tensor> &grad_output_arg,
                    bool training, int activation, bool affine) {
  const DataType orig_dtype = input_arg->Dtype();
  auto input =
      orig_dtype == DataType::kFLOAT32
          ? input_arg
          : std::make_shared<Tensor>(input_arg->To(DataType::kFLOAT32));
  auto grad_output =
      grad_output_arg->Dtype() == DataType::kFLOAT32
          ? grad_output_arg
          : std::make_shared<Tensor>(grad_output_arg->To(DataType::kFLOAT32));
  std::shared_ptr<Tensor> weight = weight_arg;
  if (weight && weight->Dtype() != DataType::kFLOAT32) {
    weight = std::make_shared<Tensor>(weight->To(DataType::kFLOAT32));
  }
  std::shared_ptr<Tensor> bias = bias_arg;
  if (bias && bias->Dtype() != DataType::kFLOAT32) {
    bias = std::make_shared<Tensor>(bias->To(DataType::kFLOAT32));
  }

  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  CHECK_GE(N, 0);
  CHECK_GE(C, 0);
  CHECK_GE(H, 0);
  CHECK_GE(W, 0);
  const int64_t HW = H * W;
  const int64_t M = N * HW;
  const int64_t total_numel = N * C * HW;

  auto grad_input = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto grad_weight =
      std::make_shared<Tensor>(std::vector<int64_t>{C}, DataType::kFLOAT32);
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{C}, DataType::kFLOAT32);
  if (total_numel == 0) {
    if (C > 0) {
      grad_weight->Fill(0.0f);
      grad_bias->Fill(0.0f);
    }
    if (orig_dtype != DataType::kFLOAT32) {
      grad_input = std::make_shared<Tensor>(grad_input->To(orig_dtype));
    }
    return {grad_input, affine ? grad_weight : nullptr,
            affine ? grad_bias : nullptr};
  }

  const float *x_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr =
      weight ? static_cast<const float *>(weight->DataPtr()) : nullptr;
  const float *b_ptr =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  const float *sm_ptr = static_cast<const float *>(save_mean->DataPtr());
  const float *si_ptr = static_cast<const float *>(save_invstd->DataPtr());
  const float *dy_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *dx_ptr = static_cast<float *>(grad_input->DataPtr());
  float *dw_ptr = static_cast<float *>(grad_weight->DataPtr());
  float *db_ptr = static_cast<float *>(grad_bias->DataPtr());

  using QuantizeFn = float (*)(float);
  QuantizeFn quantize_fn = nullptr;
  if (activation != 0 && orig_dtype != DataType::kFLOAT32) {
    core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
        orig_dtype,
        [&]<typename T>() { quantize_fn = &QuantizeToInputFloat<T>; },
        "CPU BatchNorm2dMaskQuantize");
  }

  auto mask_dy = [activation, quantize_fn](float x_val, float dy_val,
                                           float mean_f, float scale,
                                           float beta_f) -> float {
    if (activation == 0) {
      return dy_val;
    }
    float z = (x_val - mean_f) * scale + beta_f;
    if (quantize_fn != nullptr) {
      z = quantize_fn(z);
    }
    if (activation == 1) {
      return !(z <= 0.0f) ? dy_val : 0.0f;
    }
    return (z <= 0.0f || z >= 6.0f) ? 0.0f : dy_val;
  };

#pragma omp parallel for if (C >= 16)
  for (int64_t c = 0; c < C; ++c) {
    const double mean_c = static_cast<double>(sm_ptr[c]);
    const double invstd_c = static_cast<double>(si_ptr[c]);
    const double gamma_c = w_ptr ? static_cast<double>(w_ptr[c]) : 1.0;
    const double beta_c = b_ptr ? static_cast<double>(b_ptr[c]) : 0.0;
    const float mean_f = static_cast<float>(mean_c);
    const float beta_f = static_cast<float>(beta_c);
    const float scale_f = static_cast<float>(gamma_c * invstd_c);

    double d_beta = 0.0;
    double d_gamma = 0.0;
    for (int64_t n = 0; n < N; ++n) {
      const float *x_nc = x_ptr + (n * C + c) * HW;
      const float *dy_nc = dy_ptr + (n * C + c) * HW;
      for (int64_t hw = 0; hw < HW; ++hw) {
        const double dy = static_cast<double>(
            mask_dy(x_nc[hw], dy_nc[hw], mean_f, scale_f, beta_f));
        const double x_hat =
            (static_cast<double>(x_nc[hw]) - mean_c) * invstd_c;
        d_beta += dy;
        d_gamma += dy * x_hat;
      }
    }
    db_ptr[c] = static_cast<float>(d_beta);
    dw_ptr[c] = static_cast<float>(d_gamma);

    if (training) {
      const double scale = (gamma_c * invstd_c) / static_cast<double>(M);
      for (int64_t n = 0; n < N; ++n) {
        const float *x_nc = x_ptr + (n * C + c) * HW;
        const float *dy_nc = dy_ptr + (n * C + c) * HW;
        float *dx_nc = dx_ptr + (n * C + c) * HW;
        for (int64_t hw = 0; hw < HW; ++hw) {
          const double dy = static_cast<double>(
              mask_dy(x_nc[hw], dy_nc[hw], mean_f, scale_f, beta_f));
          const double x_hat =
              (static_cast<double>(x_nc[hw]) - mean_c) * invstd_c;
          dx_nc[hw] = static_cast<float>(
              scale * (static_cast<double>(M) * dy - d_beta - x_hat * d_gamma));
        }
      }
    } else {
      const float scale = static_cast<float>(gamma_c * invstd_c);
      for (int64_t n = 0; n < N; ++n) {
        const float *x_nc = x_ptr + (n * C + c) * HW;
        const float *dy_nc = dy_ptr + (n * C + c) * HW;
        float *dx_nc = dx_ptr + (n * C + c) * HW;
        for (int64_t hw = 0; hw < HW; ++hw) {
          const float dy =
              mask_dy(x_nc[hw], dy_nc[hw], mean_f, scale_f, beta_f);
          dx_nc[hw] = dy * scale;
        }
      }
    }
  }

  if (orig_dtype != DataType::kFLOAT32) {
    grad_input = std::make_shared<Tensor>(grad_input->To(orig_dtype));
  }
  return {grad_input, affine ? grad_weight : nullptr,
          affine ? grad_bias : nullptr};
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_BATCHNORM2D_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dForward)
REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CPU_BATCHNORM2D_KERNEL
