#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <tuple>
#include <vector>

#include "Eigen/Dense"
#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

using RowMajorMatrix =
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

void Im2ColCpu(const float *data_im, int64_t C, int64_t H, int64_t W,
               int64_t kH, int64_t kW, int64_t pH, int64_t pW, int64_t sH,
               int64_t sW, int64_t dH, int64_t dW, int64_t out_H, int64_t out_W,
               float *data_col) {
  const int64_t channels_col = C * kH * kW;
  const int64_t out_HW = out_H * out_W;
  for (int64_t c = 0; c < channels_col; ++c) {
    const int64_t w_offset = c % kW;
    const int64_t h_offset = (c / kW) % kH;
    const int64_t c_im = c / (kH * kW);
    const float *im_c = data_im + c_im * H * W;
    float *col_c = data_col + c * out_HW;
    for (int64_t oh = 0; oh < out_H; ++oh) {
      const int64_t ih = oh * sH - pH + h_offset * dH;
      if (ih < 0 || ih >= H) {
        std::memset(col_c + oh * out_W, 0, sizeof(float) * out_W);
      } else {
        for (int64_t ow = 0; ow < out_W; ++ow) {
          const int64_t iw = ow * sW - pW + w_offset * dW;
          col_c[oh * out_W + ow] =
              (iw >= 0 && iw < W) ? im_c[ih * W + iw] : 0.0f;
        }
      }
    }
  }
}

void Col2ImCpu(const float *data_col, int64_t C, int64_t H, int64_t W,
               int64_t kH, int64_t kW, int64_t pH, int64_t pW, int64_t sH,
               int64_t sW, int64_t dH, int64_t dW, int64_t out_H, int64_t out_W,
               float *data_im) {
  std::memset(data_im, 0, sizeof(float) * C * H * W);
  const int64_t channels_col = C * kH * kW;
  const int64_t out_HW = out_H * out_W;
  for (int64_t c = 0; c < channels_col; ++c) {
    const int64_t w_offset = c % kW;
    const int64_t h_offset = (c / kW) % kH;
    const int64_t c_im = c / (kH * kW);
    float *im_c = data_im + c_im * H * W;
    const float *col_c = data_col + c * out_HW;
    for (int64_t oh = 0; oh < out_H; ++oh) {
      const int64_t ih = oh * sH - pH + h_offset * dH;
      if (ih < 0 || ih >= H) {
        continue;
      }
      for (int64_t ow = 0; ow < out_W; ++ow) {
        const int64_t iw = ow * sW - pW + w_offset * dW;
        if (iw >= 0 && iw < W) {
          im_c[ih * W + iw] += col_c[oh * out_W + ow];
        }
      }
    }
  }
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input_arg,
                                      const std::shared_ptr<Tensor> &weight_arg,
                                      const std::shared_ptr<Tensor> &bias_arg,
                                      std::array<int64_t, 2> stride,
                                      std::array<int64_t, 2> padding,
                                      std::array<int64_t, 2> dilation,
                                      int64_t groups) {
  const DataType orig_dtype = input_arg->Dtype();
  auto input =
      orig_dtype == DataType::kFLOAT32
          ? input_arg
          : std::make_shared<Tensor>(input_arg->To(DataType::kFLOAT32));
  auto weight =
      weight_arg->Dtype() == DataType::kFLOAT32
          ? weight_arg
          : std::make_shared<Tensor>(weight_arg->To(DataType::kFLOAT32));
  std::shared_ptr<Tensor> bias = bias_arg;
  if (bias_arg && bias_arg->Dtype() != DataType::kFLOAT32) {
    bias = std::make_shared<Tensor>(bias_arg->To(DataType::kFLOAT32));
  }
  const auto &in_dims = input->Dims();
  const auto &w_dims = weight->Dims();
  CHECK_EQ(in_dims.size(), 4) << "Conv2d expects 4D NCHW input";
  CHECK_EQ(w_dims.size(), 4) << "Conv2d expects 4D weight";
  CHECK_GT(dilation[0], 0);
  CHECK_GT(dilation[1], 0);

  const int64_t N = in_dims[0];
  CHECK_GE(N, 0);
  const int64_t C_in = in_dims[1];
  const int64_t H = in_dims[2];
  const int64_t W = in_dims[3];
  const int64_t C_out = w_dims[0];
  const int64_t C_in_g = w_dims[1];
  const int64_t kH = w_dims[2];
  const int64_t kW = w_dims[3];

  CHECK_GT(groups, 0);
  CHECK_EQ(C_in % groups, 0);
  CHECK_EQ(C_out % groups, 0);
  CHECK_EQ(C_in / groups, C_in_g);

  const int64_t sH = stride[0];
  const int64_t sW = stride[1];
  const int64_t pH = padding[0];
  const int64_t pW = padding[1];
  const int64_t dH = dilation[0];
  const int64_t dW = dilation[1];
  const int64_t eff_kH = dH * (kH - 1) + 1;
  const int64_t eff_kW = dW * (kW - 1) + 1;
  const int64_t out_H = (H + 2 * pH - eff_kH) / sH + 1;
  const int64_t out_W = (W + 2 * pW - eff_kW) / sW + 1;
  CHECK_GT(out_H, 0);
  CHECK_GT(out_W, 0);

  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C_out, out_H, out_W}, DataType::kFLOAT32);

  const float *x_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *b_ptr =
      bias ? static_cast<const float *>(bias->DataPtr()) : nullptr;
  float *y_ptr = static_cast<float *>(output->DataPtr());

  const int64_t out_HW = out_H * out_W;
  const int64_t HW = H * W;
  const int64_t C_out_g = C_out / groups;
  const int64_t K = C_in_g * kH * kW;

  auto wrap_out = [orig_dtype](const std::shared_ptr<Tensor> &out) {
    return orig_dtype == DataType::kFLOAT32
               ? out
               : std::make_shared<Tensor>(out->To(orig_dtype));
  };
  if (output->NumElements() == 0) {
    return wrap_out(output);
  }

  if (groups == C_in) {
    // Specialized depthwise convolution path (supports channel multiplier >= 1)
    const int64_t mult = C_out / C_in;
#pragma omp parallel for collapse(2) if (N * C_out >= 16)
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t oc = 0; oc < C_out; ++oc) {
        const int64_t ic = oc / mult;
        const float *x_nc = x_ptr + (n * C_in + ic) * HW;
        const float *w_c = w_ptr + oc * kH * kW;
        float *y_nc = y_ptr + (n * C_out + oc) * out_HW;
        const float b_val = b_ptr ? b_ptr[oc] : 0.0f;
        for (int64_t oh = 0; oh < out_H; ++oh) {
          for (int64_t ow = 0; ow < out_W; ++ow) {
            float acc = b_val;
            for (int64_t kh = 0; kh < kH; ++kh) {
              const int64_t ih = oh * sH - pH + kh * dH;
              if (ih < 0 || ih >= H) {
                continue;
              }
              for (int64_t kw = 0; kw < kW; ++kw) {
                const int64_t iw = ow * sW - pW + kw * dW;
                if (iw >= 0 && iw < W) {
                  acc += x_nc[ih * W + iw] * w_c[kh * kW + kw];
                }
              }
            }
            y_nc[oh * out_W + ow] = acc;
          }
        }
      }
    }
    return wrap_out(output);
  }

  if (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0 &&
      groups == 1) {
#pragma omp parallel for if (N >= 4)
    for (int64_t n = 0; n < N; ++n) {
      Eigen::Map<const RowMajorMatrix> w_mat(w_ptr, C_out, C_in);
      Eigen::Map<const RowMajorMatrix> x_mat(x_ptr + n * C_in * HW, C_in, HW);
      Eigen::Map<RowMajorMatrix> y_mat(y_ptr + n * C_out * out_HW, C_out,
                                       out_HW);
      y_mat.noalias() = w_mat * x_mat;
      if (b_ptr != nullptr) {
        Eigen::Map<const Eigen::VectorXf> b_vec(b_ptr, C_out);
        y_mat.colwise() += b_vec;
      }
    }
    return wrap_out(output);
  }

#pragma omp parallel if (N >= 2)
  {
    std::vector<float> col_buf(C_in * kH * kW * out_HW);
#pragma omp for
    for (int64_t n = 0; n < N; ++n) {
      const float *x_n = x_ptr + n * C_in * HW;
      float *y_n = y_ptr + n * C_out * out_HW;
      Im2ColCpu(x_n, C_in, H, W, kH, kW, pH, pW, sH, sW, dH, dW, out_H, out_W,
                col_buf.data());
      for (int64_t g = 0; g < groups; ++g) {
        Eigen::Map<const RowMajorMatrix> w_g(w_ptr + g * C_out_g * K, C_out_g,
                                             K);
        Eigen::Map<const RowMajorMatrix> col_g(col_buf.data() + g * K * out_HW,
                                               K, out_HW);
        Eigen::Map<RowMajorMatrix> y_g(y_n + g * C_out_g * out_HW, C_out_g,
                                       out_HW);
        y_g.noalias() = w_g * col_g;
      }
      if (b_ptr != nullptr) {
        Eigen::Map<RowMajorMatrix> y_mat(y_n, C_out, out_HW);
        Eigen::Map<const Eigen::VectorXf> b_vec(b_ptr, C_out);
        y_mat.colwise() += b_vec;
      }
    }
  }
  return wrap_out(output);
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
Conv2dBackward(const std::shared_ptr<Tensor> &input_arg,
               const std::shared_ptr<Tensor> &weight_arg,
               const std::shared_ptr<Tensor> &grad_output_arg,
               std::array<int64_t, 2> stride, std::array<int64_t, 2> padding,
               std::array<int64_t, 2> dilation, int64_t groups, bool has_bias) {
  const DataType orig_in_dtype = input_arg->Dtype();
  const DataType orig_w_dtype = weight_arg->Dtype();
  auto input =
      orig_in_dtype == DataType::kFLOAT32
          ? input_arg
          : std::make_shared<Tensor>(input_arg->To(DataType::kFLOAT32));
  auto weight =
      orig_w_dtype == DataType::kFLOAT32
          ? weight_arg
          : std::make_shared<Tensor>(weight_arg->To(DataType::kFLOAT32));
  auto grad_output =
      grad_output_arg->Dtype() == DataType::kFLOAT32
          ? grad_output_arg
          : std::make_shared<Tensor>(grad_output_arg->To(DataType::kFLOAT32));
  CHECK_GT(dilation[0], 0);
  CHECK_GT(dilation[1], 0);

  const auto &in_dims = input->Dims();
  const auto &w_dims = weight->Dims();
  const auto &dy_dims = grad_output->Dims();
  const int64_t N = in_dims[0];
  CHECK_GE(N, 0);
  const int64_t C_in = in_dims[1];
  const int64_t H = in_dims[2];
  const int64_t W = in_dims[3];
  const int64_t C_out = w_dims[0];
  const int64_t C_in_g = w_dims[1];
  const int64_t kH = w_dims[2];
  const int64_t kW = w_dims[3];
  const int64_t out_H = dy_dims[2];
  const int64_t out_W = dy_dims[3];
  const int64_t sH = stride[0];
  const int64_t sW = stride[1];
  const int64_t pH = padding[0];
  const int64_t pW = padding[1];
  const int64_t dH = dilation[0];
  const int64_t dW = dilation[1];

  const int64_t HW = H * W;
  const int64_t out_HW = out_H * out_W;
  const int64_t C_out_g = C_out / groups;
  const int64_t K = C_in_g * kH * kW;

  auto grad_input = std::make_shared<Tensor>(in_dims, DataType::kFLOAT32);
  auto grad_weight = std::make_shared<Tensor>(w_dims, DataType::kFLOAT32);
  std::shared_ptr<Tensor> grad_bias =
      has_bias ? std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                          DataType::kFLOAT32)
               : nullptr;
  if (grad_weight->NumElements() > 0) {
    grad_weight->Fill(0.0f);
  }

  auto wrap_grads = [orig_in_dtype, orig_w_dtype](std::shared_ptr<Tensor> dx,
                                                  std::shared_ptr<Tensor> dw,
                                                  std::shared_ptr<Tensor> db)
      -> std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                    std::shared_ptr<Tensor>> {
    if (dx && orig_in_dtype != DataType::kFLOAT32) {
      dx = std::make_shared<Tensor>(dx->To(orig_in_dtype));
    }
    if (dw && orig_w_dtype != DataType::kFLOAT32) {
      dw = std::make_shared<Tensor>(dw->To(orig_w_dtype));
    }
    if (db && orig_w_dtype != DataType::kFLOAT32) {
      db = std::make_shared<Tensor>(db->To(orig_w_dtype));
    }
    return {dx, dw, db};
  };

  if (N == 0 || grad_output->NumElements() == 0) {
    if (grad_bias && grad_bias->NumElements() > 0) {
      grad_bias->Fill(0.0f);
    }
    return wrap_grads(grad_input, grad_weight, grad_bias);
  }

  const float *x_ptr = static_cast<const float *>(input->DataPtr());
  const float *w_ptr = static_cast<const float *>(weight->DataPtr());
  const float *dy_ptr = static_cast<const float *>(grad_output->DataPtr());
  float *dx_ptr = static_cast<float *>(grad_input->DataPtr());
  float *dw_ptr = static_cast<float *>(grad_weight->DataPtr());

  if (has_bias) {
    float *db_ptr = static_cast<float *>(grad_bias->DataPtr());
#pragma omp parallel for if (C_out >= 16)
    for (int64_t c = 0; c < C_out; ++c) {
      double sum = 0.0;
      for (int64_t n = 0; n < N; ++n) {
        const float *dy_nc = dy_ptr + (n * C_out + c) * out_HW;
        for (int64_t i = 0; i < out_HW; ++i) {
          sum += static_cast<double>(dy_nc[i]);
        }
      }
      db_ptr[c] = static_cast<float>(sum);
    }
  }

  if (groups == C_in) {
    const int64_t mult = C_out / C_in;
    grad_input->Fill(0.0f);
#pragma omp parallel for collapse(2) if (N * C_in >= 16)
    for (int64_t n = 0; n < N; ++n) {
      for (int64_t ic = 0; ic < C_in; ++ic) {
        float *dx_nc = dx_ptr + (n * C_in + ic) * HW;
        for (int64_t m = 0; m < mult; ++m) {
          const int64_t oc = ic * mult + m;
          const float *dy_nc = dy_ptr + (n * C_out + oc) * out_HW;
          const float *w_c = w_ptr + oc * kH * kW;
          for (int64_t oh = 0; oh < out_H; ++oh) {
            for (int64_t ow = 0; ow < out_W; ++ow) {
              const float dy_val = dy_nc[oh * out_W + ow];
              for (int64_t kh = 0; kh < kH; ++kh) {
                const int64_t ih = oh * sH - pH + kh * dH;
                if (ih < 0 || ih >= H) {
                  continue;
                }
                for (int64_t kw = 0; kw < kW; ++kw) {
                  const int64_t iw = ow * sW - pW + kw * dW;
                  if (iw >= 0 && iw < W) {
                    dx_nc[ih * W + iw] += dy_val * w_c[kh * kW + kw];
                  }
                }
              }
            }
          }
        }
      }
    }

#pragma omp parallel for if (C_out >= 16)
    for (int64_t oc = 0; oc < C_out; ++oc) {
      const int64_t ic = oc / mult;
      float *dw_c = dw_ptr + oc * kH * kW;
      for (int64_t kh = 0; kh < kH; ++kh) {
        for (int64_t kw = 0; kw < kW; ++kw) {
          double acc = 0.0;
          for (int64_t n = 0; n < N; ++n) {
            const float *x_nc = x_ptr + (n * C_in + ic) * HW;
            const float *dy_nc = dy_ptr + (n * C_out + oc) * out_HW;
            for (int64_t oh = 0; oh < out_H; ++oh) {
              const int64_t ih = oh * sH - pH + kh * dH;
              if (ih < 0 || ih >= H) {
                continue;
              }
              for (int64_t ow = 0; ow < out_W; ++ow) {
                const int64_t iw = ow * sW - pW + kw * dW;
                if (iw >= 0 && iw < W) {
                  acc += static_cast<double>(dy_nc[oh * out_W + ow]) *
                         static_cast<double>(x_nc[ih * W + iw]);
                }
              }
            }
          }
          dw_c[kh * kW + kw] = static_cast<float>(acc);
        }
      }
    }
    return wrap_grads(grad_input, grad_weight, grad_bias);
  }

  if (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0 &&
      groups == 1) {
#pragma omp parallel for if (N >= 4)
    for (int64_t n = 0; n < N; ++n) {
      Eigen::Map<const RowMajorMatrix> w_mat(w_ptr, C_out, C_in);
      Eigen::Map<const RowMajorMatrix> dy_mat(dy_ptr + n * C_out * out_HW,
                                              C_out, out_HW);
      Eigen::Map<RowMajorMatrix> dx_mat(dx_ptr + n * C_in * HW, C_in, HW);
      dx_mat.noalias() = w_mat.transpose() * dy_mat;
    }
    constexpr int64_t kOcTile = 32;
    const int64_t num_oc_tiles = (C_out + kOcTile - 1) / kOcTile;
#pragma omp parallel for if (num_oc_tiles >= 2)
    for (int64_t tile = 0; tile < num_oc_tiles; ++tile) {
      const int64_t oc0 = tile * kOcTile;
      const int64_t blk = std::min(kOcTile, C_out - oc0);
      Eigen::Map<RowMajorMatrix> dw_rows(dw_ptr + oc0 * C_in, blk, C_in);
      for (int64_t n = 0; n < N; ++n) {
        Eigen::Map<const RowMajorMatrix> dy_rows(
            dy_ptr + n * C_out * out_HW + oc0 * out_HW, blk, out_HW);
        Eigen::Map<const RowMajorMatrix> x_mat(x_ptr + n * C_in * HW, C_in, HW);
        dw_rows.noalias() += dy_rows * x_mat.transpose();
      }
    }
    return wrap_grads(grad_input, grad_weight, grad_bias);
  }

  const int64_t num_chunks = std::min<int64_t>(N, 8);
  std::vector<float> dw_chunks(num_chunks * C_out * K, 0.0f);
#pragma omp parallel for if (num_chunks >= 2)
  for (int64_t chunk = 0; chunk < num_chunks; ++chunk) {
    const int64_t n_begin = (N * chunk) / num_chunks;
    const int64_t n_end = (N * (chunk + 1)) / num_chunks;
    std::vector<float> col_buf(C_in * kH * kW * out_HW);
    std::vector<float> dcol_buf(C_in * kH * kW * out_HW);
    float *dw_local = dw_chunks.data() + chunk * C_out * K;
    for (int64_t n = n_begin; n < n_end; ++n) {
      const float *x_n = x_ptr + n * C_in * HW;
      const float *dy_n = dy_ptr + n * C_out * out_HW;
      float *dx_n = dx_ptr + n * C_in * HW;

      Im2ColCpu(x_n, C_in, H, W, kH, kW, pH, pW, sH, sW, dH, dW, out_H, out_W,
                col_buf.data());
      for (int64_t g = 0; g < groups; ++g) {
        Eigen::Map<const RowMajorMatrix> w_g(w_ptr + g * C_out_g * K, C_out_g,
                                             K);
        Eigen::Map<const RowMajorMatrix> dy_g(dy_n + g * C_out_g * out_HW,
                                              C_out_g, out_HW);
        Eigen::Map<const RowMajorMatrix> col_g(col_buf.data() + g * K * out_HW,
                                               K, out_HW);
        Eigen::Map<RowMajorMatrix> dw_g(dw_local + g * C_out_g * K, C_out_g, K);
        Eigen::Map<RowMajorMatrix> dcol_g(dcol_buf.data() + g * K * out_HW, K,
                                          out_HW);

        dw_g.noalias() += dy_g * col_g.transpose();
        dcol_g.noalias() = w_g.transpose() * dy_g;
      }
      Col2ImCpu(dcol_buf.data(), C_in, H, W, kH, kW, pH, pW, sH, sW, dH, dW,
                out_H, out_W, dx_n);
    }
  }
  for (int64_t chunk = 0; chunk < num_chunks; ++chunk) {
    const float *dw_local = dw_chunks.data() + chunk * C_out * K;
    for (int64_t i = 0; i < C_out * K; ++i) {
      dw_ptr[i] += dw_local[i];
    }
  }
  return wrap_grads(grad_input, grad_weight, grad_bias);
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_CONV2D_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_CONV2D_KERNEL(Conv2dForward)
REGISTER_CPU_CONV2D_KERNEL(Conv2dBackward)

#undef REGISTER_CPU_CONV2D_KERNEL
