#include <cmath>
#include <cstdint>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dForward(const std::shared_ptr<Tensor> &input,
                   const std::shared_ptr<Tensor> &weight,
                   const std::shared_ptr<Tensor> &bias,
                   const std::shared_ptr<Tensor> &running_mean,
                   const std::shared_ptr<Tensor> &running_var,
                   const std::shared_ptr<Tensor> &num_batches_tracked,
                   bool training, float eps, float momentum) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4) << "BatchNorm2d expects 4D NCHW input";
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t HW = H * W;
  const int64_t M = N * HW;
  CHECK_EQ(weight->Dims().size(), 1);
  CHECK_EQ(weight->Dims()[0], C);
  CHECK_EQ(bias->Dims().size(), 1);
  CHECK_EQ(bias->Dims()[0], C);

  auto output = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto save_mean =
      std::make_shared<Tensor>(std::vector<int64_t>{C}, DataType::kFLOAT32);
  auto save_invstd =
      std::make_shared<Tensor>(std::vector<int64_t>{C}, DataType::kFLOAT32);

  const float *x_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *b_ptr = static_cast<const float *>(bias->DataPtr());
  float *rm_ptr = static_cast<float *>(running_mean->DataPtr());
  float *rv_ptr = static_cast<float *>(running_var->DataPtr());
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

      const double unbiased_var =
          M > 1 ? sq_sum / static_cast<double>(M - 1) : var_val;
      const double mom = static_cast<double>(momentum);
      rm_ptr[c] = static_cast<float>(
          (1.0 - mom) * static_cast<double>(rm_ptr[c]) + mom * mean_val);
      rv_ptr[c] = static_cast<float>(
          (1.0 - mom) * static_cast<double>(rv_ptr[c]) + mom * unbiased_var);
    } else {
      mean_val = static_cast<double>(rm_ptr[c]);
      var_val = static_cast<double>(rv_ptr[c]);
    }

    const double invstd = 1.0 / std::sqrt(var_val + static_cast<double>(eps));
    sm_ptr[c] = static_cast<float>(mean_val);
    si_ptr[c] = static_cast<float>(invstd);

    const float gamma = w_ptr[c];
    const float beta = b_ptr[c];
    const float mean_f = static_cast<float>(mean_val);
    const float invstd_f = static_cast<float>(invstd);

    for (int64_t n = 0; n < N; ++n) {
      const float *x_nc = x_ptr + (n * C + c) * HW;
      float *y_nc = y_ptr + (n * C + c) * HW;
      for (int64_t hw = 0; hw < HW; ++hw) {
        const float x_hat = (x_nc[hw] - mean_f) * invstd_f;
        y_nc[hw] = gamma * x_hat + beta;
      }
    }
  }

  return {output, save_mean, save_invstd};
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
BatchNorm2dBackward(const std::shared_ptr<Tensor> &input,
                    const std::shared_ptr<Tensor> &weight,
                    const std::shared_ptr<Tensor> &save_mean,
                    const std::shared_ptr<Tensor> &save_invstd,
                    const std::shared_ptr<Tensor> &grad_output, bool training) {
  CHECK_EQ(static_cast<int>(input->Dtype()),
           static_cast<int>(DataType::kFLOAT32));
  const auto &dims = input->Dims();
  CHECK_EQ(dims.size(), 4);
  const int64_t N = dims[0];
  const int64_t C = dims[1];
  const int64_t H = dims[2];
  const int64_t W = dims[3];
  const int64_t HW = H * W;
  const int64_t M = N * HW;

  auto grad_input = std::make_shared<Tensor>(dims, DataType::kFLOAT32);
  auto grad_weight =
      std::make_shared<Tensor>(std::vector<int64_t>{C}, DataType::kFLOAT32);
  auto grad_bias =
      std::make_shared<Tensor>(std::vector<int64_t>{C}, DataType::kFLOAT32);

  const float *x_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *sm_ptr = static_cast<const float *>(save_mean->DataPtr());
  const float *si_ptr = static_cast<const float *>(save_invstd->DataPtr());
  const float *dy_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *dx_ptr = static_cast<float *>(grad_input->DataPtr());
  float *dw_ptr = static_cast<float *>(grad_weight->DataPtr());
  float *db_ptr = static_cast<float *>(grad_bias->DataPtr());

#pragma omp parallel for if (C >= 16)
  for (int64_t c = 0; c < C; ++c) {
    const double mean_c = static_cast<double>(sm_ptr[c]);
    const double invstd_c = static_cast<double>(si_ptr[c]);
    const double gamma_c = static_cast<double>(w_ptr[c]);

    double d_beta = 0.0;
    double d_gamma = 0.0;
    for (int64_t n = 0; n < N; ++n) {
      const float *x_nc = x_ptr + (n * C + c) * HW;
      const float *dy_nc = dy_ptr + (n * C + c) * HW;
      for (int64_t hw = 0; hw < HW; ++hw) {
        const double dy = static_cast<double>(dy_nc[hw]);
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
          const double dy = static_cast<double>(dy_nc[hw]);
          const double x_hat =
              (static_cast<double>(x_nc[hw]) - mean_c) * invstd_c;
          dx_nc[hw] = static_cast<float>(
              scale * (static_cast<double>(M) * dy - d_beta - x_hat * d_gamma));
        }
      }
    } else {
      const float scale = static_cast<float>(gamma_c * invstd_c);
      for (int64_t n = 0; n < N; ++n) {
        const float *dy_nc = dy_ptr + (n * C + c) * HW;
        float *dx_nc = dx_ptr + (n * C + c) * HW;
        for (int64_t hw = 0; hw < HW; ++hw) {
          dx_nc[hw] = dy_nc[hw] * scale;
        }
      }
    }
  }

  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_BATCHNORM2D_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dForward)
REGISTER_CPU_BATCHNORM2D_KERNEL(BatchNorm2dBackward)

#undef REGISTER_CPU_BATCHNORM2D_KERNEL
