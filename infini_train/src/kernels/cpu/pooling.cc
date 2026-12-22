#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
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

inline int64_t AdaptiveStart(int64_t out_idx, int64_t in_size,
                             int64_t out_size) {
  return (out_idx * in_size) / out_size;
}

inline int64_t AdaptiveEnd(int64_t out_idx, int64_t in_size, int64_t out_size) {
  return ((out_idx + 1) * in_size + out_size - 1) / out_size;
}

}  // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MaxPool2dForward(
    const std::shared_ptr<Tensor> &input, std::array<int64_t, 2> kernel_size,
    std::array<int64_t, 2> stride, std::array<int64_t, 2> padding) {
  const DataType dtype = input->Dtype();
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

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{N, C, out_H, out_W}, dtype);
  auto indices = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C, out_H, out_W}, DataType::kINT64);

  int64_t *idx_ptr = static_cast<int64_t *>(indices->DataPtr());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
#pragma omp parallel for collapse(2) if (N * C >= 16)
        for (int64_t n = 0; n < N; ++n) {
          for (int64_t c = 0; c < C; ++c) {
            const T *in_nc = in_ptr + (n * C + c) * H * W;
            T *out_nc = out_ptr + (n * C + c) * out_H * out_W;
            int64_t *idx_nc = idx_ptr + (n * C + c) * out_H * out_W;

            for (int64_t oh = 0; oh < out_H; ++oh) {
              const int64_t h_start = oh * sH - pH;
              const int64_t h_end = h_start + kH;
              const int64_t h0 = h_start < 0 ? 0 : h_start;
              const int64_t h1 = h_end > H ? H : h_end;
              for (int64_t ow = 0; ow < out_W; ++ow) {
                const int64_t w_start = ow * sW - pW;
                const int64_t w_end = w_start + kW;
                const int64_t w0 = w_start < 0 ? 0 : w_start;
                const int64_t w1 = w_end > W ? W : w_end;

                float max_val = -std::numeric_limits<float>::infinity();
                int64_t max_idx = -1;
                for (int64_t ih = h0; ih < h1; ++ih) {
                  for (int64_t iw = w0; iw < w1; ++iw) {
                    const float v =
                        common::cpu::Cast<float>(in_nc[ih * W + iw]);
                    if (v > max_val || max_idx == -1 ||
                        (std::isnan(v) && !std::isnan(max_val))) {
                      max_val = v;
                      max_idx = ih * W + iw;
                    }
                  }
                }
                const int64_t out_offset = oh * out_W + ow;
                out_nc[out_offset] = common::cpu::Cast<T>(max_val);
                idx_nc[out_offset] = max_idx;
              }
            }
          }
        }
      },
      "CPU MaxPool2dForward");

  return {output, indices};
}

std::shared_ptr<Tensor> MaxPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &indices,
    const std::vector<int64_t> &input_dims) {
  const DataType dtype = grad_output->Dtype();
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0];
  const int64_t C = input_dims[1];
  const int64_t H = input_dims[2];
  const int64_t W = input_dims[3];
  const int64_t out_HW = grad_output->Dims()[2] * grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, dtype);
  grad_input->Fill(0.0f);

  const int64_t *idx_ptr = static_cast<const int64_t *>(indices->DataPtr());

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *dy_ptr = static_cast<const T *>(grad_output->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());
#pragma omp parallel for collapse(2) if (N * C >= 16)
        for (int64_t n = 0; n < N; ++n) {
          for (int64_t c = 0; c < C; ++c) {
            const T *dy_nc = dy_ptr + (n * C + c) * out_HW;
            const int64_t *idx_nc = idx_ptr + (n * C + c) * out_HW;
            T *dx_nc = dx_ptr + (n * C + c) * H * W;
            for (int64_t i = 0; i < out_HW; ++i) {
              const int64_t max_idx = idx_nc[i];
              if (max_idx >= 0) {
                const float cur = common::cpu::Cast<float>(dx_nc[max_idx]);
                const float dy = common::cpu::Cast<float>(dy_nc[i]);
                dx_nc[max_idx] = common::cpu::Cast<T>(cur + dy);
              }
            }
          }
        }
      },
      "CPU MaxPool2dBackward");
  return grad_input;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dForward(
    const std::shared_ptr<Tensor> &input, std::array<int64_t, 2> output_size) {
  const DataType dtype = input->Dtype();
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

  auto output =
      std::make_shared<Tensor>(std::vector<int64_t>{N, C, out_H, out_W}, dtype);

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *in_ptr = static_cast<const T *>(input->DataPtr());
        T *out_ptr = static_cast<T *>(output->DataPtr());
#pragma omp parallel for collapse(2) if (N * C >= 16)
        for (int64_t n = 0; n < N; ++n) {
          for (int64_t c = 0; c < C; ++c) {
            const T *in_nc = in_ptr + (n * C + c) * H * W;
            T *out_nc = out_ptr + (n * C + c) * out_H * out_W;
            if (out_H == 1 && out_W == 1) {
              double sum = 0.0;
              const int64_t hw = H * W;
              for (int64_t i = 0; i < hw; ++i) {
                sum += static_cast<double>(common::cpu::Cast<float>(in_nc[i]));
              }
              out_nc[0] = common::cpu::Cast<T>(
                  static_cast<float>(sum / static_cast<double>(hw)));
            } else {
              for (int64_t oh = 0; oh < out_H; ++oh) {
                const int64_t ih0 = AdaptiveStart(oh, H, out_H);
                const int64_t ih1 = AdaptiveEnd(oh, H, out_H);
                for (int64_t ow = 0; ow < out_W; ++ow) {
                  const int64_t iw0 = AdaptiveStart(ow, W, out_W);
                  const int64_t iw1 = AdaptiveEnd(ow, W, out_W);
                  double sum = 0.0;
                  for (int64_t ih = ih0; ih < ih1; ++ih) {
                    for (int64_t iw = iw0; iw < iw1; ++iw) {
                      sum += static_cast<double>(
                          common::cpu::Cast<float>(in_nc[ih * W + iw]));
                    }
                  }
                  const int64_t area = (ih1 - ih0) * (iw1 - iw0);
                  out_nc[oh * out_W + ow] = common::cpu::Cast<T>(
                      static_cast<float>(sum / static_cast<double>(area)));
                }
              }
            }
          }
        }
      },
      "CPU AdaptiveAvgPool2dForward");
  return output;
}

std::shared_ptr<Tensor> AdaptiveAvgPool2dBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  const DataType dtype = grad_output->Dtype();
  CHECK_EQ(input_dims.size(), 4);
  const int64_t N = input_dims[0];
  const int64_t C = input_dims[1];
  const int64_t H = input_dims[2];
  const int64_t W = input_dims[3];
  const int64_t out_H = grad_output->Dims()[2];
  const int64_t out_W = grad_output->Dims()[3];

  auto grad_input = std::make_shared<Tensor>(input_dims, dtype);
  grad_input->Fill(0.0f);

  core::cpu::DispatchCpuFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        const T *dy_ptr = static_cast<const T *>(grad_output->DataPtr());
        T *dx_ptr = static_cast<T *>(grad_input->DataPtr());
#pragma omp parallel for collapse(2) if (N * C >= 16)
        for (int64_t n = 0; n < N; ++n) {
          for (int64_t c = 0; c < C; ++c) {
            const T *dy_nc = dy_ptr + (n * C + c) * out_H * out_W;
            T *dx_nc = dx_ptr + (n * C + c) * H * W;
            if (out_H == 1 && out_W == 1) {
              const float val = common::cpu::Cast<float>(dy_nc[0]) /
                                static_cast<float>(H * W);
              const T val_t = common::cpu::Cast<T>(val);
              const int64_t hw = H * W;
              for (int64_t i = 0; i < hw; ++i) {
                dx_nc[i] = val_t;
              }
            } else {
              for (int64_t oh = 0; oh < out_H; ++oh) {
                const int64_t ih0 = AdaptiveStart(oh, H, out_H);
                const int64_t ih1 = AdaptiveEnd(oh, H, out_H);
                for (int64_t ow = 0; ow < out_W; ++ow) {
                  const int64_t iw0 = AdaptiveStart(ow, W, out_W);
                  const int64_t iw1 = AdaptiveEnd(ow, W, out_W);
                  const float grad_val =
                      common::cpu::Cast<float>(dy_nc[oh * out_W + ow]) /
                      static_cast<float>((ih1 - ih0) * (iw1 - iw0));
                  for (int64_t ih = ih0; ih < ih1; ++ih) {
                    for (int64_t iw = iw0; iw < iw1; ++iw) {
                      const float cur =
                          common::cpu::Cast<float>(dx_nc[ih * W + iw]);
                      dx_nc[ih * W + iw] = common::cpu::Cast<T>(cur + grad_val);
                    }
                  }
                }
              }
            }
          }
        }
      },
      "CPU AdaptiveAvgPool2dBackward");
  return grad_input;
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_POOLING_KERNEL(kernel_name)                       \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_POOLING_KERNEL(MaxPool2dForward)
REGISTER_CPU_POOLING_KERNEL(MaxPool2dBackward)
REGISTER_CPU_POOLING_KERNEL(AdaptiveAvgPool2dForward)
REGISTER_CPU_POOLING_KERNEL(AdaptiveAvgPool2dBackward)

#undef REGISTER_CPU_POOLING_KERNEL
