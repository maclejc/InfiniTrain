#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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
#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {

bool UseNaiveConv2dAlgo() {
  const char *env = std::getenv("INFINITRAIN_CONV2D_ALGO");
  return env != nullptr && std::strcmp(env, "naive") == 0;
}

template <typename T>
__global__ void AddConvBiasKernel(T *__restrict__ output,
                                  const T *__restrict__ bias,
                                  int64_t total_numel, int64_t C_out,
                                  int64_t out_HW) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_numel) {
    return;
  }
  const int64_t c = (idx / out_HW) % C_out;
  output[idx] = common::cuda::Add(output[idx], bias[c]);
}

template <typename T>
__global__ void ReduceDwBatchSumKernel(const T *__restrict__ dw_batched,
                                       T *__restrict__ grad_weight,
                                       int64_t chunk, int64_t num_weights,
                                       bool accumulate) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_weights) {
    return;
  }
  double sum =
      accumulate
          ? static_cast<double>(common::cuda::Cast<float>(grad_weight[idx]))
          : 0.0;
  for (int64_t b = 0; b < chunk; ++b) {
    sum += static_cast<double>(
        common::cuda::Cast<float>(dw_batched[b * num_weights + idx]));
  }
  grad_weight[idx] = common::cuda::Cast<T>(static_cast<float>(sum));
}

template <int BLOCK_SIZE, typename T>
__global__ void Conv2dBiasGradKernel(const T *__restrict__ grad_output,
                                     T *__restrict__ grad_bias, int64_t N,
                                     int64_t C_out, int64_t out_HW) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  const int64_t c = blockIdx.x;
  if (c >= C_out) {
    return;
  }
  const int64_t total_per_c = N * out_HW;
  double sum = 0.0;
  for (int64_t idx = threadIdx.x; idx < total_per_c; idx += BLOCK_SIZE) {
    const int64_t n = idx / out_HW;
    const int64_t hw = idx % out_HW;
    sum += static_cast<double>(
        common::cuda::Cast<float>(grad_output[(n * C_out + c) * out_HW + hw]));
  }
  const double reduced = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) {
    grad_bias[c] = common::cuda::Cast<T>(static_cast<float>(reduced));
  }
}

template <typename T>
__global__ void Im2ColBatchedKernel(const T *__restrict__ data_im,
                                    T *__restrict__ data_col,
                                    int64_t total_col_elements, int64_t C_in,
                                    int64_t H, int64_t W, int64_t kH,
                                    int64_t kW, int64_t pH, int64_t pW,
                                    int64_t sH, int64_t sW, int64_t out_H,
                                    int64_t out_W) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_col_elements) {
    return;
  }
  const int64_t out_HW = out_H * out_W;
  const int64_t col_per_sample = C_in * kH * kW * out_HW;
  const int64_t n = idx / col_per_sample;
  const int64_t rem = idx % col_per_sample;
  const int64_t c_col = rem / out_HW;
  const int64_t out_idx = rem % out_HW;
  const int64_t oh = out_idx / out_W;
  const int64_t ow = out_idx % out_W;

  const int64_t kw = c_col % kW;
  const int64_t kh = (c_col / kW) % kH;
  const int64_t c_im = c_col / (kH * kW);

  const int64_t ih = oh * sH - pH + kh;
  const int64_t iw = ow * sW - pW + kw;
  if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
    data_col[idx] = data_im[((n * C_in + c_im) * H + ih) * W + iw];
  } else {
    data_col[idx] = common::cuda::Cast<T>(0.0f);
  }
}

template <typename T>
__global__ void Col2ImBatchedKernel(const T *__restrict__ data_col,
                                    T *__restrict__ data_im,
                                    int64_t total_im_elements, int64_t C_in,
                                    int64_t H, int64_t W, int64_t kH,
                                    int64_t kW, int64_t pH, int64_t pW,
                                    int64_t sH, int64_t sW, int64_t out_H,
                                    int64_t out_W) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_im_elements) {
    return;
  }
  const int64_t iw = idx % W;
  const int64_t ih = (idx / W) % H;
  const int64_t c_im = (idx / (H * W)) % C_in;
  const int64_t n = idx / (C_in * H * W);

  const int64_t out_HW = out_H * out_W;
  const int64_t col_per_sample = C_in * kH * kW * out_HW;
  const T *col_n = data_col + n * col_per_sample;

  float val = 0.0f;
  const int64_t ih_p = ih + pH;
  const int64_t iw_p = iw + pW;
  for (int64_t kh = 0; kh < kH; ++kh) {
    const int64_t oh_num = ih_p - kh;
    if (oh_num < 0 || (oh_num % sH) != 0) {
      continue;
    }
    const int64_t oh = oh_num / sH;
    if (oh >= out_H) {
      continue;
    }
    for (int64_t kw = 0; kw < kW; ++kw) {
      const int64_t ow_num = iw_p - kw;
      if (ow_num < 0 || (ow_num % sW) != 0) {
        continue;
      }
      const int64_t ow = ow_num / sW;
      if (ow >= out_W) {
        continue;
      }
      const int64_t c_col = (c_im * kH + kh) * kW + kw;
      val += common::cuda::Cast<float>(col_n[c_col * out_HW + oh * out_W + ow]);
    }
  }
  data_im[idx] = common::cuda::Cast<T>(val);
}

template <typename T>
__global__ void DepthwiseConv2dForwardKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const T *__restrict__ bias, T *__restrict__ output, int64_t total_out,
    int64_t C, int64_t H, int64_t W, int64_t out_H, int64_t out_W, int64_t kH,
    int64_t kW, int64_t sH, int64_t sW, int64_t pH, int64_t pW) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_out) {
    return;
  }
  const int64_t ow = idx % out_W;
  const int64_t oh = (idx / out_W) % out_H;
  const int64_t c = (idx / (out_H * out_W)) % C;
  const int64_t n = idx / (C * out_H * out_W);

  const T *in_nc = input + (n * C + c) * H * W;
  const T *w_c = weight + c * kH * kW;
  float acc = bias != nullptr ? common::cuda::Cast<float>(bias[c]) : 0.0f;
  for (int64_t kh = 0; kh < kH; ++kh) {
    const int64_t ih = oh * sH - pH + kh;
    if (ih < 0 || ih >= H) {
      continue;
    }
    for (int64_t kw = 0; kw < kW; ++kw) {
      const int64_t iw = ow * sW - pW + kw;
      if (iw >= 0 && iw < W) {
        acc += common::cuda::Cast<float>(in_nc[ih * W + iw]) *
               common::cuda::Cast<float>(w_c[kh * kW + kw]);
      }
    }
  }
  output[idx] = common::cuda::Cast<T>(acc);
}

template <typename T>
__global__ void DepthwiseConv2dInputGradKernel(
    const T *__restrict__ grad_output, const T *__restrict__ weight,
    T *__restrict__ grad_input, int64_t total_in, int64_t C, int64_t H,
    int64_t W, int64_t out_H, int64_t out_W, int64_t kH, int64_t kW, int64_t sH,
    int64_t sW, int64_t pH, int64_t pW) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_in) {
    return;
  }
  const int64_t iw = idx % W;
  const int64_t ih = (idx / W) % H;
  const int64_t c = (idx / (H * W)) % C;
  const int64_t n = idx / (C * H * W);

  const T *dy_nc = grad_output + (n * C + c) * out_H * out_W;
  const T *w_c = weight + c * kH * kW;
  float acc = 0.0f;
  const int64_t ih_p = ih + pH;
  const int64_t iw_p = iw + pW;
  for (int64_t kh = 0; kh < kH; ++kh) {
    const int64_t oh_num = ih_p - kh;
    if (oh_num < 0 || (oh_num % sH) != 0) {
      continue;
    }
    const int64_t oh = oh_num / sH;
    if (oh >= out_H) {
      continue;
    }
    for (int64_t kw = 0; kw < kW; ++kw) {
      const int64_t ow_num = iw_p - kw;
      if (ow_num < 0 || (ow_num % sW) != 0) {
        continue;
      }
      const int64_t ow = ow_num / sW;
      if (ow >= out_W) {
        continue;
      }
      acc += common::cuda::Cast<float>(dy_nc[oh * out_W + ow]) *
             common::cuda::Cast<float>(w_c[kh * kW + kw]);
    }
  }
  grad_input[idx] = common::cuda::Cast<T>(acc);
}

template <int BLOCK_SIZE, typename T>
__global__ void DepthwiseConv2dWeightGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    T *__restrict__ grad_weight, int64_t N, int64_t C, int64_t H, int64_t W,
    int64_t out_H, int64_t out_W, int64_t kH, int64_t kW, int64_t sH,
    int64_t sW, int64_t pH, int64_t pW) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  const int64_t wk = blockIdx.x;
  const int64_t kw = wk % kW;
  const int64_t kh = (wk / kW) % kH;
  const int64_t c = wk / (kH * kW);
  if (c >= C) {
    return;
  }
  const int64_t out_HW = out_H * out_W;
  const int64_t total_per_c = N * out_HW;
  double acc = 0.0;
  for (int64_t idx = threadIdx.x; idx < total_per_c; idx += BLOCK_SIZE) {
    const int64_t n = idx / out_HW;
    const int64_t out_idx = idx % out_HW;
    const int64_t oh = out_idx / out_W;
    const int64_t ow = out_idx % out_W;
    const int64_t ih = oh * sH - pH + kh;
    const int64_t iw = ow * sW - pW + kw;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
      const float x_val =
          common::cuda::Cast<float>(input[((n * C + c) * H + ih) * W + iw]);
      const float dy_val = common::cuda::Cast<float>(
          grad_output[((n * C + c) * out_H + oh) * out_W + ow]);
      acc += static_cast<double>(x_val) * static_cast<double>(dy_val);
    }
  }
  const double reduced = BlockReduce(temp_storage).Sum(acc);
  if (threadIdx.x == 0) {
    grad_weight[wk] = common::cuda::Cast<T>(static_cast<float>(reduced));
  }
}

template <typename T>
__global__ void NaiveConv2dForwardKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const T *__restrict__ bias, T *__restrict__ output, int64_t total_out,
    int64_t C_in, int64_t C_out, int64_t H, int64_t W, int64_t out_H,
    int64_t out_W, int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t groups) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_out) {
    return;
  }
  const int64_t ow = idx % out_W;
  const int64_t oh = (idx / out_W) % out_H;
  const int64_t oc = (idx / (out_H * out_W)) % C_out;
  const int64_t n = idx / (C_out * out_H * out_W);

  const int64_t C_in_g = C_in / groups;
  const int64_t C_out_g = C_out / groups;
  const int64_t g = oc / C_out_g;

  const T *w_oc = weight + oc * C_in_g * kH * kW;
  float acc = bias != nullptr ? common::cuda::Cast<float>(bias[oc]) : 0.0f;
  for (int64_t ic = 0; ic < C_in_g; ++ic) {
    const T *in_nc = input + (n * C_in + g * C_in_g + ic) * H * W;
    const T *w_oc_ic = w_oc + ic * kH * kW;
    for (int64_t kh = 0; kh < kH; ++kh) {
      const int64_t ih = oh * sH - pH + kh;
      if (ih < 0 || ih >= H) {
        continue;
      }
      for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t iw = ow * sW - pW + kw;
        if (iw >= 0 && iw < W) {
          acc += common::cuda::Cast<float>(in_nc[ih * W + iw]) *
                 common::cuda::Cast<float>(w_oc_ic[kh * kW + kw]);
        }
      }
    }
  }
  output[idx] = common::cuda::Cast<T>(acc);
}

template <typename T>
__global__ void NaiveConv2dInputGradKernel(
    const T *__restrict__ grad_output, const T *__restrict__ weight,
    T *__restrict__ grad_input, int64_t total_in, int64_t C_in, int64_t C_out,
    int64_t H, int64_t W, int64_t out_H, int64_t out_W, int64_t kH, int64_t kW,
    int64_t sH, int64_t sW, int64_t pH, int64_t pW, int64_t groups) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_in) {
    return;
  }
  const int64_t iw = idx % W;
  const int64_t ih = (idx / W) % H;
  const int64_t ic_abs = (idx / (H * W)) % C_in;
  const int64_t n = idx / (C_in * H * W);

  const int64_t C_in_g = C_in / groups;
  const int64_t C_out_g = C_out / groups;
  const int64_t g = ic_abs / C_in_g;
  const int64_t ic = ic_abs % C_in_g;

  float acc = 0.0f;
  const int64_t ih_p = ih + pH;
  const int64_t iw_p = iw + pW;
  for (int64_t oc_l = 0; oc_l < C_out_g; ++oc_l) {
    const int64_t oc = g * C_out_g + oc_l;
    const T *dy_noc = grad_output + (n * C_out + oc) * out_H * out_W;
    const T *w_oc_ic = weight + (oc * C_in_g + ic) * kH * kW;
    for (int64_t kh = 0; kh < kH; ++kh) {
      const int64_t oh_num = ih_p - kh;
      if (oh_num < 0 || (oh_num % sH) != 0) {
        continue;
      }
      const int64_t oh = oh_num / sH;
      if (oh >= out_H) {
        continue;
      }
      for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t ow_num = iw_p - kw;
        if (ow_num < 0 || (ow_num % sW) != 0) {
          continue;
        }
        const int64_t ow = ow_num / sW;
        if (ow >= out_W) {
          continue;
        }
        acc += common::cuda::Cast<float>(dy_noc[oh * out_W + ow]) *
               common::cuda::Cast<float>(w_oc_ic[kh * kW + kw]);
      }
    }
  }
  grad_input[idx] = common::cuda::Cast<T>(acc);
}

template <int BLOCK_SIZE, typename T>
__global__ void NaiveConv2dWeightGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    T *__restrict__ grad_weight, int64_t N, int64_t C_in, int64_t C_out,
    int64_t H, int64_t W, int64_t out_H, int64_t out_W, int64_t kH, int64_t kW,
    int64_t sH, int64_t sW, int64_t pH, int64_t pW, int64_t groups) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  const int64_t C_in_g = C_in / groups;
  const int64_t C_out_g = C_out / groups;
  const int64_t total_w = C_out * C_in_g * kH * kW;
  const int64_t wk = blockIdx.x;
  if (wk >= total_w) {
    return;
  }
  const int64_t kw = wk % kW;
  const int64_t kh = (wk / kW) % kH;
  const int64_t ic = (wk / (kH * kW)) % C_in_g;
  const int64_t oc = wk / (C_in_g * kH * kW);
  const int64_t g = oc / C_out_g;
  const int64_t ic_abs = g * C_in_g + ic;

  const int64_t out_HW = out_H * out_W;
  const int64_t total_items = N * out_HW;
  double acc = 0.0;
  for (int64_t idx = threadIdx.x; idx < total_items; idx += BLOCK_SIZE) {
    const int64_t n = idx / out_HW;
    const int64_t out_idx = idx % out_HW;
    const int64_t oh = out_idx / out_W;
    const int64_t ow = out_idx % out_W;
    const int64_t ih = oh * sH - pH + kh;
    const int64_t iw = ow * sW - pW + kw;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
      const float x_val = common::cuda::Cast<float>(
          input[((n * C_in + ic_abs) * H + ih) * W + iw]);
      const float dy_val = common::cuda::Cast<float>(
          grad_output[((n * C_out + oc) * out_H + oh) * out_W + ow]);
      acc += static_cast<double>(x_val) * static_cast<double>(dy_val);
    }
  }
  const double reduced = BlockReduce(temp_storage).Sum(acc);
  if (threadIdx.x == 0) {
    grad_weight[wk] = common::cuda::Cast<T>(static_cast<float>(reduced));
  }
}

}  // namespace

std::shared_ptr<Tensor> Conv2dForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &weight,
                                      const std::shared_ptr<Tensor> &bias,
                                      std::array<int64_t, 2> stride,
                                      std::array<int64_t, 2> padding,
                                      std::array<int64_t, 2> dilation,
                                      int64_t groups) {
  const auto &in_dims = input->Dims();
  const auto &w_dims = weight->Dims();
  CHECK_EQ(in_dims.size(), 4) << "Conv2d expects 4D NCHW input";
  CHECK_EQ(w_dims.size(), 4) << "Conv2d expects 4D weight";
  CHECK_EQ(dilation[0], 1);
  CHECK_EQ(dilation[1], 1);

  const int64_t N = in_dims[0];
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
  const int64_t out_H = (H + 2 * pH - kH) / sH + 1;
  const int64_t out_W = (W + 2 * pW - kW) / sW + 1;
  CHECK_GT(out_H, 0);
  CHECK_GT(out_W, 0);

  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C_out, out_H, out_W}, dtype, device);

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const int64_t HW = H * W;
  const int64_t out_HW = out_H * out_W;
  const int64_t total_out = N * C_out * out_HW;
  constexpr int kThreads = 256;

  if (UseNaiveConv2dAlgo()) {
    const int blocks = static_cast<int>((total_out + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          NaiveConv2dForwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              bias ? static_cast<const T *>(bias->DataPtr()) : nullptr,
              static_cast<T *>(output->DataPtr()), total_out, C_in, C_out, H, W,
              out_H, out_W, kH, kW, sH, sW, pH, pW, groups);
        },
        "CUDA NaiveConv2dForward");
    return output;
  }

  if (groups == C_in && C_out == C_in) {
    const int blocks = static_cast<int>((total_out + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          DepthwiseConv2dForwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              bias ? static_cast<const T *>(bias->DataPtr()) : nullptr,
              static_cast<T *>(output->DataPtr()), total_out, C_out, H, W,
              out_H, out_W, kH, kW, sH, sW, pH, pW);
        },
        "CUDA DepthwiseConv2dForward");
    return output;
  }

  const int64_t C_out_g = C_out / groups;
  const int64_t K = C_in_g * kH * kW;
  const size_t elem_size = kDataTypeToSize.at(dtype);

  if (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0 &&
      groups == 1) {
    Gemm(device, GemmParams{
                     .trans_a = GemmTranspose::kNoTranspose,
                     .trans_b = GemmTranspose::kNoTranspose,
                     .m = static_cast<int>(out_HW),
                     .n = static_cast<int>(C_out),
                     .k = static_cast<int>(C_in),
                     .A = input->DataPtr(),
                     .lda = static_cast<int>(out_HW),
                     .B = weight->DataPtr(),
                     .ldb = static_cast<int>(C_in),
                     .C = output->DataPtr(),
                     .ldc = static_cast<int>(out_HW),
                     .alpha = 1.0f,
                     .beta = 0.0f,
                     .batch_count = static_cast<int>(N),
                     .stride_a = static_cast<long long>(C_in * HW),
                     .stride_b = 0,
                     .stride_c = static_cast<long long>(C_out * out_HW),
                     .input_dtype = dtype,
                     .output_dtype = dtype,
                 });
  } else {
    auto col = std::make_shared<Tensor>(
        std::vector<int64_t>{N, C_in * kH * kW, out_HW}, dtype, device);
    const int64_t total_col = N * C_in * kH * kW * out_HW;
    const int col_blocks =
        static_cast<int>((total_col + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          Im2ColBatchedKernel<<<col_blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(col->DataPtr()), total_col, C_in, H, W, kH, kW,
              pH, pW, sH, sW, out_H, out_W);
        },
        "CUDA Conv2d Im2Col");

    const uint8_t *col_bytes = static_cast<const uint8_t *>(col->DataPtr());
    const uint8_t *w_bytes = static_cast<const uint8_t *>(weight->DataPtr());
    uint8_t *y_bytes = static_cast<uint8_t *>(output->DataPtr());
    for (int64_t g = 0; g < groups; ++g) {
      Gemm(device, GemmParams{
                       .trans_a = GemmTranspose::kNoTranspose,
                       .trans_b = GemmTranspose::kNoTranspose,
                       .m = static_cast<int>(out_HW),
                       .n = static_cast<int>(C_out_g),
                       .k = static_cast<int>(K),
                       .A = col_bytes + g * K * out_HW * elem_size,
                       .lda = static_cast<int>(out_HW),
                       .B = w_bytes + g * C_out_g * K * elem_size,
                       .ldb = static_cast<int>(K),
                       .C = y_bytes + g * C_out_g * out_HW * elem_size,
                       .ldc = static_cast<int>(out_HW),
                       .alpha = 1.0f,
                       .beta = 0.0f,
                       .batch_count = static_cast<int>(N),
                       .stride_a = static_cast<long long>(groups * K * out_HW),
                       .stride_b = 0,
                       .stride_c = static_cast<long long>(C_out * out_HW),
                       .input_dtype = dtype,
                       .output_dtype = dtype,
                   });
    }
  }

  if (bias) {
    const int blocks = static_cast<int>((total_out + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          AddConvBiasKernel<<<blocks, kThreads, 0, cuda_stream>>>(
              static_cast<T *>(output->DataPtr()),
              static_cast<const T *>(bias->DataPtr()), total_out, C_out,
              out_HW);
        },
        "CUDA Conv2d AddBias");
  }
  return output;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
Conv2dBackward(const std::shared_ptr<Tensor> &input,
               const std::shared_ptr<Tensor> &weight,
               const std::shared_ptr<Tensor> &grad_output,
               std::array<int64_t, 2> stride, std::array<int64_t, 2> padding,
               std::array<int64_t, 2> dilation, int64_t groups, bool has_bias) {
  CHECK_EQ(dilation[0], 1);
  CHECK_EQ(dilation[1], 1);

  const auto &in_dims = input->Dims();
  const auto &w_dims = weight->Dims();
  const auto &dy_dims = grad_output->Dims();
  const int64_t N = in_dims[0];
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

  const int64_t HW = H * W;
  const int64_t out_HW = out_H * out_W;
  const int64_t C_out_g = C_out / groups;
  const int64_t K = C_in_g * kH * kW;
  const int64_t total_in = N * C_in * HW;

  const auto device = input->GetDevice();
  const auto dtype = input->Dtype();
  auto grad_input = std::make_shared<Tensor>(in_dims, dtype, device);
  auto grad_weight = std::make_shared<Tensor>(w_dims, dtype, device);
  std::shared_ptr<Tensor> grad_bias =
      has_bias
          ? std::make_shared<Tensor>(std::vector<int64_t>{C_out}, dtype, device)
          : nullptr;

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();
  constexpr int kThreads = 256;

  if (has_bias) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          Conv2dBiasGradKernel<kThreads>
              <<<static_cast<int>(C_out), kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<T *>(grad_bias->DataPtr()), N, C_out, out_HW);
        },
        "CUDA Conv2d BiasGrad");
  }

  if (UseNaiveConv2dAlgo()) {
    const int dx_blocks =
        static_cast<int>((total_in + kThreads - 1) / kThreads);
    const int dw_blocks = static_cast<int>(C_out * C_in_g * kH * kW);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          NaiveConv2dInputGradKernel<<<dx_blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), total_in, C_in, C_out, H,
              W, out_H, out_W, kH, kW, sH, sW, pH, pW, groups);
          NaiveConv2dWeightGradKernel<kThreads>
              <<<dw_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()), N, C_in, C_out, H,
                  W, out_H, out_W, kH, kW, sH, sW, pH, pW, groups);
        },
        "CUDA NaiveConv2dBackward");
    return {grad_input, grad_weight, grad_bias};
  }

  if (groups == C_in && C_out == C_in) {
    const int dx_blocks =
        static_cast<int>((total_in + kThreads - 1) / kThreads);
    const int dw_blocks = static_cast<int>(C_out * kH * kW);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          DepthwiseConv2dInputGradKernel<<<dx_blocks, kThreads, 0,
                                           cuda_stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), total_in, C_in, H, W,
              out_H, out_W, kH, kW, sH, sW, pH, pW);
          DepthwiseConv2dWeightGradKernel<kThreads>
              <<<dw_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()), N, C_out, H, W,
                  out_H, out_W, kH, kW, sH, sW, pH, pW);
        },
        "CUDA DepthwiseConv2dBackward");
    return {grad_input, grad_weight, grad_bias};
  }

  const size_t elem_size = kDataTypeToSize.at(dtype);
  const uint8_t *w_bytes = static_cast<const uint8_t *>(weight->DataPtr());
  const uint8_t *dy_bytes =
      static_cast<const uint8_t *>(grad_output->DataPtr());
  uint8_t *dw_bytes = static_cast<uint8_t *>(grad_weight->DataPtr());

  if (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0 &&
      groups == 1) {
    Gemm(device, GemmParams{
                     .trans_a = GemmTranspose::kNoTranspose,
                     .trans_b = GemmTranspose::kTranspose,
                     .m = static_cast<int>(out_HW),
                     .n = static_cast<int>(C_in),
                     .k = static_cast<int>(C_out),
                     .A = dy_bytes,
                     .lda = static_cast<int>(out_HW),
                     .B = w_bytes,
                     .ldb = static_cast<int>(C_in),
                     .C = grad_input->DataPtr(),
                     .ldc = static_cast<int>(out_HW),
                     .alpha = 1.0f,
                     .beta = 0.0f,
                     .batch_count = static_cast<int>(N),
                     .stride_a = static_cast<long long>(C_out * out_HW),
                     .stride_b = 0,
                     .stride_c = static_cast<long long>(C_in * HW),
                     .input_dtype = dtype,
                     .output_dtype = dtype,
                 });

    const uint8_t *x_bytes = static_cast<const uint8_t *>(input->DataPtr());
    const int64_t num_w = C_out * C_in;
    const int64_t max_chunk = std::max<int64_t>(
        1, (128LL * 1024 * 1024) / std::max<int64_t>(1, num_w * elem_size));
    const int64_t chunk_cap = std::min<int64_t>(N, max_chunk);
    std::shared_ptr<Tensor> dw_ws;
    if (chunk_cap > 1) {
      dw_ws = std::make_shared<Tensor>(
          std::vector<int64_t>{chunk_cap, C_out, C_in}, dtype, device);
    }
    const int w_blocks = static_cast<int>((num_w + kThreads - 1) / kThreads);
    for (int64_t start = 0; start < N; start += chunk_cap) {
      const int64_t cur_chunk = std::min<int64_t>(chunk_cap, N - start);
      if (cur_chunk == 1) {
        Gemm(device, GemmParams{
                         .trans_a = GemmTranspose::kTranspose,
                         .trans_b = GemmTranspose::kNoTranspose,
                         .m = static_cast<int>(C_in),
                         .n = static_cast<int>(C_out),
                         .k = static_cast<int>(out_HW),
                         .A = x_bytes + start * C_in * HW * elem_size,
                         .lda = static_cast<int>(out_HW),
                         .B = dy_bytes + start * C_out * out_HW * elem_size,
                         .ldb = static_cast<int>(out_HW),
                         .C = dw_bytes,
                         .ldc = static_cast<int>(C_in),
                         .alpha = 1.0f,
                         .beta = start == 0 ? 0.0f : 1.0f,
                         .batch_count = 1,
                         .input_dtype = dtype,
                         .output_dtype = dtype,
                     });
      } else {
        Gemm(device, GemmParams{
                         .trans_a = GemmTranspose::kTranspose,
                         .trans_b = GemmTranspose::kNoTranspose,
                         .m = static_cast<int>(C_in),
                         .n = static_cast<int>(C_out),
                         .k = static_cast<int>(out_HW),
                         .A = x_bytes + start * C_in * HW * elem_size,
                         .lda = static_cast<int>(out_HW),
                         .B = dy_bytes + start * C_out * out_HW * elem_size,
                         .ldb = static_cast<int>(out_HW),
                         .C = dw_ws->DataPtr(),
                         .ldc = static_cast<int>(C_in),
                         .alpha = 1.0f,
                         .beta = 0.0f,
                         .batch_count = static_cast<int>(cur_chunk),
                         .stride_a = static_cast<long long>(C_in * HW),
                         .stride_b = static_cast<long long>(C_out * out_HW),
                         .stride_c = static_cast<long long>(num_w),
                         .input_dtype = dtype,
                         .output_dtype = dtype,
                     });
        const bool accumulate = (start > 0);
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              ReduceDwBatchSumKernel<<<w_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(dw_ws->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()), cur_chunk, num_w,
                  accumulate);
            },
            "CUDA Conv2d DwReduce1x1");
      }
    }
    return {grad_input, grad_weight, grad_bias};
  }

  auto col = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C_in * kH * kW, out_HW}, dtype, device);
  auto dcol = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C_in * kH * kW, out_HW}, dtype, device);
  const int64_t total_col = N * C_in * kH * kW * out_HW;
  const int col_blocks =
      static_cast<int>((total_col + kThreads - 1) / kThreads);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        Im2ColBatchedKernel<<<col_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()),
            static_cast<T *>(col->DataPtr()), total_col, C_in, H, W, kH, kW, pH,
            pW, sH, sW, out_H, out_W);
      },
      "CUDA Conv2dBackward Im2Col");

  const uint8_t *col_bytes = static_cast<const uint8_t *>(col->DataPtr());
  uint8_t *dcol_bytes = static_cast<uint8_t *>(dcol->DataPtr());

  const int64_t num_w_g = C_out_g * K;
  const int64_t max_chunk_g = std::max<int64_t>(
      1, (128LL * 1024 * 1024) / std::max<int64_t>(1, num_w_g * elem_size));
  const int64_t chunk_cap_g = std::min<int64_t>(N, max_chunk_g);
  std::shared_ptr<Tensor> dw_ws_g;
  if (chunk_cap_g > 1) {
    dw_ws_g = std::make_shared<Tensor>(
        std::vector<int64_t>{chunk_cap_g, C_out_g, K}, dtype, device);
  }
  const int wg_blocks = static_cast<int>((num_w_g + kThreads - 1) / kThreads);

  for (int64_t g = 0; g < groups; ++g) {
    Gemm(device, GemmParams{
                     .trans_a = GemmTranspose::kNoTranspose,
                     .trans_b = GemmTranspose::kTranspose,
                     .m = static_cast<int>(out_HW),
                     .n = static_cast<int>(K),
                     .k = static_cast<int>(C_out_g),
                     .A = dy_bytes + g * C_out_g * out_HW * elem_size,
                     .lda = static_cast<int>(out_HW),
                     .B = w_bytes + g * C_out_g * K * elem_size,
                     .ldb = static_cast<int>(K),
                     .C = dcol_bytes + g * K * out_HW * elem_size,
                     .ldc = static_cast<int>(out_HW),
                     .alpha = 1.0f,
                     .beta = 0.0f,
                     .batch_count = static_cast<int>(N),
                     .stride_a = static_cast<long long>(C_out * out_HW),
                     .stride_b = 0,
                     .stride_c = static_cast<long long>(groups * K * out_HW),
                     .input_dtype = dtype,
                     .output_dtype = dtype,
                 });

    for (int64_t start = 0; start < N; start += chunk_cap_g) {
      const int64_t cur_chunk = std::min<int64_t>(chunk_cap_g, N - start);
      if (cur_chunk == 1) {
        Gemm(device,
             GemmParams{
                 .trans_a = GemmTranspose::kTranspose,
                 .trans_b = GemmTranspose::kNoTranspose,
                 .m = static_cast<int>(K),
                 .n = static_cast<int>(C_out_g),
                 .k = static_cast<int>(out_HW),
                 .A = col_bytes + (start * groups + g) * K * out_HW * elem_size,
                 .lda = static_cast<int>(out_HW),
                 .B = dy_bytes +
                      (start * C_out + g * C_out_g) * out_HW * elem_size,
                 .ldb = static_cast<int>(out_HW),
                 .C = dw_bytes + g * C_out_g * K * elem_size,
                 .ldc = static_cast<int>(K),
                 .alpha = 1.0f,
                 .beta = start == 0 ? 0.0f : 1.0f,
                 .batch_count = 1,
                 .input_dtype = dtype,
                 .output_dtype = dtype,
             });
      } else {
        Gemm(device,
             GemmParams{
                 .trans_a = GemmTranspose::kTranspose,
                 .trans_b = GemmTranspose::kNoTranspose,
                 .m = static_cast<int>(K),
                 .n = static_cast<int>(C_out_g),
                 .k = static_cast<int>(out_HW),
                 .A = col_bytes + (start * groups + g) * K * out_HW * elem_size,
                 .lda = static_cast<int>(out_HW),
                 .B = dy_bytes +
                      (start * C_out + g * C_out_g) * out_HW * elem_size,
                 .ldb = static_cast<int>(out_HW),
                 .C = dw_ws_g->DataPtr(),
                 .ldc = static_cast<int>(K),
                 .alpha = 1.0f,
                 .beta = 0.0f,
                 .batch_count = static_cast<int>(cur_chunk),
                 .stride_a = static_cast<long long>(groups * K * out_HW),
                 .stride_b = static_cast<long long>(C_out * out_HW),
                 .stride_c = static_cast<long long>(num_w_g),
                 .input_dtype = dtype,
                 .output_dtype = dtype,
             });
        const bool accumulate = (start > 0);
        const int64_t gw_offset = g * C_out_g * K;
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              ReduceDwBatchSumKernel<<<wg_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(dw_ws_g->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()) + gw_offset,
                  cur_chunk, num_w_g, accumulate);
            },
            "CUDA Conv2d DwReduce");
      }
    }
  }

  const int dx_blocks = static_cast<int>((total_in + kThreads - 1) / kThreads);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        Col2ImBatchedKernel<<<dx_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(dcol->DataPtr()),
            static_cast<T *>(grad_input->DataPtr()), total_in, C_in, H, W, kH,
            kW, pH, pW, sH, sW, out_H, out_W);
      },
      "CUDA Conv2dBackward Col2Im");

  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV2D_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONV2D_KERNEL(Conv2dForward)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackward)

#undef REGISTER_CUDA_CONV2D_KERNEL
