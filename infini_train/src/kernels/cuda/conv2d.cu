#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <tuple>
#include <vector>

#include <cub/block/block_reduce.cuh>
#ifdef USE_CUDNN
#include <cudnn.h>
#endif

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

enum class Conv2dAlgo {
  kAuto,
  kWinograd,
  kGemm,
  kStridedGemm,
  kNaive,
  kCudnn,
};

Conv2dAlgo GetConv2dAlgo() {
  const char *env = std::getenv("INFINITRAIN_CONV2D_ALGO");
  if (env == nullptr || env[0] == '\0' || std::strcmp(env, "auto") == 0) {
    return Conv2dAlgo::kAuto;
  }
  if (std::strcmp(env, "winograd") == 0) {
    return Conv2dAlgo::kWinograd;
  }
  if (std::strcmp(env, "gemm") == 0) {
    return Conv2dAlgo::kGemm;
  }
  if (std::strcmp(env, "strided_gemm") == 0) {
    return Conv2dAlgo::kStridedGemm;
  }
  if (std::strcmp(env, "naive") == 0) {
    return Conv2dAlgo::kNaive;
  }
  if (std::strcmp(env, "cudnn") == 0) {
    return Conv2dAlgo::kCudnn;
  }
  return Conv2dAlgo::kAuto;
}

struct DeviceWorkspace {
  std::shared_ptr<Tensor> buf_a;
  std::shared_ptr<Tensor> buf_b;
};

void *GetWorkspacePtr(int slot, size_t bytes, Device device) {
  if (bytes == 0) {
    return nullptr;
  }
  // Intentionally heap-allocated without static-exit destruction to avoid
  // freeing CUDA memory after CUDA runtime teardown (matches CudaStream).
  thread_local auto *ws_table = new std::array<DeviceWorkspace, 16>();
  const size_t dev_idx =
      static_cast<size_t>(std::max(0, static_cast<int>(device.index())));
  CHECK_LT(dev_idx, ws_table->size());
  auto &entry = (*ws_table)[dev_idx];
  std::shared_ptr<Tensor> &buf = (slot == 0) ? entry.buf_a : entry.buf_b;
  if (!buf || buf->GetDevice() != device ||
      static_cast<size_t>(buf->SizeInBytes()) < bytes) {
    const int64_t alloc_bytes =
        static_cast<int64_t>(((bytes + 255) / 256) * 256);
    buf = std::make_shared<Tensor>(std::vector<int64_t>{alloc_bytes},
                                   DataType::kUINT8, device);
  }
  return buf->DataPtr();
}

#ifdef USE_CUDNN
#define CUDNN_CHECK(expr)                                                   \
  do {                                                                      \
    const cudnnStatus_t _status = (expr);                                   \
    CHECK_EQ(_status, CUDNN_STATUS_SUCCESS)                                 \
        << "cuDNN error: " << cudnnGetErrorString(_status) << " (" << #expr \
        << ")";                                                             \
  } while (0)

cudnnHandle_t GetCudnnHandle(Device device, cudaStream_t stream) {
  thread_local auto *handles = new std::array<cudnnHandle_t, 16>();
  const size_t dev_idx =
      static_cast<size_t>(std::max(0, static_cast<int>(device.index())));
  CHECK_LT(dev_idx, handles->size());
  if ((*handles)[dev_idx] == nullptr) {
    CUDNN_CHECK(cudnnCreate(&(*handles)[dev_idx]));
  }
  CUDNN_CHECK(cudnnSetStream((*handles)[dev_idx], stream));
  return (*handles)[dev_idx];
}

cudnnDataType_t ToCudnnDataType(DataType dtype) {
  switch (dtype) {
    case DataType::kFLOAT32:
      return CUDNN_DATA_FLOAT;
    case DataType::kBFLOAT16:
      return CUDNN_DATA_BFLOAT16;
    case DataType::kFLOAT16:
      return CUDNN_DATA_HALF;
    default:
      LOG(FATAL) << "Unsupported cuDNN DataType: " << static_cast<int>(dtype);
      return CUDNN_DATA_FLOAT;
  }
}
#endif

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
  int64_t c;
  if (total_numel <= 0x7fffffffLL) {
    c = (static_cast<uint32_t>(idx) / static_cast<uint32_t>(out_HW)) %
        static_cast<uint32_t>(C_out);
  } else {
    c = (idx / out_HW) % C_out;
  }
  output[idx] = common::cuda::Add(output[idx], bias[c]);
}

inline bool IsAlignedPtr(const void *ptr, uintptr_t align) {
  return (reinterpret_cast<uintptr_t>(ptr) & (align - 1)) == 0;
}

template <typename VecT, typename T>
__global__ void TransposeNCHWToCNHWVecKernel(const VecT *__restrict__ src,
                                             VecT *__restrict__ dst,
                                             int64_t total_vec, int64_t N,
                                             int64_t C, int64_t HW_vec) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) {
    return;
  }
  int64_t hw_v, n, c;
  if (total_vec <= 0x7fffffffLL) {
    const uint32_t u_idx = static_cast<uint32_t>(idx);
    const uint32_t hw_u = static_cast<uint32_t>(HW_vec);
    const uint32_t n_u = static_cast<uint32_t>(N);
    hw_v = u_idx % hw_u;
    const uint32_t t = u_idx / hw_u;
    n = t % n_u;
    c = t / n_u;
  } else {
    hw_v = idx % HW_vec;
    const int64_t t = idx / HW_vec;
    n = t % N;
    c = t / N;
  }
  dst[idx] = src[(n * C + c) * HW_vec + hw_v];
}

template <typename VecT, typename T>
__global__ void TransposeCNHWToNCHWBiasVecKernel(const VecT *__restrict__ src,
                                                 const T *__restrict__ bias,
                                                 VecT *__restrict__ dst,
                                                 int64_t total_vec, int64_t N,
                                                 int64_t C, int64_t HW_vec) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vec) {
    return;
  }
  int64_t hw_v, c, n;
  if (total_vec <= 0x7fffffffLL) {
    const uint32_t u_idx = static_cast<uint32_t>(idx);
    const uint32_t hw_u = static_cast<uint32_t>(HW_vec);
    const uint32_t c_u = static_cast<uint32_t>(C);
    hw_v = u_idx % hw_u;
    const uint32_t t = u_idx / hw_u;
    c = t % c_u;
    n = t / c_u;
  } else {
    hw_v = idx % HW_vec;
    const int64_t t = idx / HW_vec;
    c = t % C;
    n = t / C;
  }
  VecT val = src[(c * N + n) * HW_vec + hw_v];
  if (bias != nullptr) {
    constexpr int kElems = static_cast<int>(sizeof(VecT) / sizeof(T));
    T *elems = reinterpret_cast<T *>(&val);
    const T b_val = bias[c];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      elems[i] = common::cuda::Add(elems[i], b_val);
    }
  }
  dst[idx] = val;
}

template <typename T>
__global__ void TransposeNCHWToCNHWTiledKernel(const T *__restrict__ src,
                                               T *__restrict__ dst, int64_t N,
                                               int64_t C, int64_t HW) {
  __shared__ T tile[32][33];
  const int64_t hw = static_cast<int64_t>(blockIdx.z);
  const int64_t c0 = static_cast<int64_t>(blockIdx.x) * 32;
  const int64_t n0 = static_cast<int64_t>(blockIdx.y) * 32;

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int64_t n = n0 + ty + i;
    const int64_t c = c0 + tx;
    if (n < N && c < C) {
      tile[ty + i][tx] = src[(n * C + c) * HW + hw];
    }
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int64_t c = c0 + ty + i;
    const int64_t n = n0 + tx;
    if (c < C && n < N) {
      dst[(c * N + n) * HW + hw] = tile[tx][ty + i];
    }
  }
}

template <typename T>
__global__ void TransposeCNHWToNCHWBiasTiledKernel(const T *__restrict__ src,
                                                   const T *__restrict__ bias,
                                                   T *__restrict__ dst,
                                                   int64_t N, int64_t C,
                                                   int64_t HW) {
  __shared__ T tile[32][33];
  const int64_t hw = static_cast<int64_t>(blockIdx.z);
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 32;
  const int64_t c0 = static_cast<int64_t>(blockIdx.y) * 32;

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int64_t c = c0 + ty + i;
    const int64_t n = n0 + tx;
    if (c < C && n < N) {
      T val = src[(c * N + n) * HW + hw];
      if (bias != nullptr) {
        val = common::cuda::Add(val, bias[c]);
      }
      tile[ty + i][tx] = val;
    }
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int64_t n = n0 + ty + i;
    const int64_t c = c0 + tx;
    if (n < N && c < C) {
      dst[(n * C + c) * HW + hw] = tile[tx][ty + i];
    }
  }
}

template <typename T>
__global__ void TransposeNCHWToCNHWKernel(const T *__restrict__ src,
                                          T *__restrict__ dst,
                                          int64_t total_numel, int64_t N,
                                          int64_t C, int64_t HW) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_numel) {
    return;
  }
  if (total_numel <= 0x7fffffffLL) {
    const uint32_t u_idx = static_cast<uint32_t>(idx);
    const uint32_t hw = u_idx % static_cast<uint32_t>(HW);
    const uint32_t t = u_idx / static_cast<uint32_t>(HW);
    const uint32_t n = t % static_cast<uint32_t>(N);
    const uint32_t c = t / static_cast<uint32_t>(N);
    dst[idx] = src[(static_cast<int64_t>(n) * C + c) * HW + hw];
  } else {
    const int64_t hw = idx % HW;
    const int64_t t = idx / HW;
    const int64_t n = t % N;
    const int64_t c = t / N;
    dst[idx] = src[(n * C + c) * HW + hw];
  }
}

template <typename T>
__global__ void TransposeCNHWToNCHWBiasKernel(const T *__restrict__ src,
                                              const T *__restrict__ bias,
                                              T *__restrict__ dst,
                                              int64_t total_numel, int64_t N,
                                              int64_t C, int64_t HW) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_numel) {
    return;
  }
  int64_t c;
  int64_t src_idx;
  if (total_numel <= 0x7fffffffLL) {
    const uint32_t u_idx = static_cast<uint32_t>(idx);
    const uint32_t hw = u_idx % static_cast<uint32_t>(HW);
    const uint32_t t = u_idx / static_cast<uint32_t>(HW);
    const uint32_t cu = t % static_cast<uint32_t>(C);
    const uint32_t n = t / static_cast<uint32_t>(C);
    c = static_cast<int64_t>(cu);
    src_idx = (c * N + n) * HW + hw;
  } else {
    const int64_t hw = idx % HW;
    const int64_t t = idx / HW;
    c = t % C;
    const int64_t n = t / C;
    src_idx = (c * N + n) * HW + hw;
  }
  T val = src[src_idx];
  if (bias != nullptr) {
    val = common::cuda::Add(val, bias[c]);
  }
  dst[idx] = val;
}

template <typename T>
void LaunchTransposeNCHWToCNHW(const T *src, T *dst, int64_t N, int64_t C,
                               int64_t HW, cudaStream_t stream) {
  constexpr int kThreads = 256;
  const int64_t slice_bytes = HW * static_cast<int64_t>(sizeof(T));
  if (slice_bytes % 16 == 0 && IsAlignedPtr(src, 16) && IsAlignedPtr(dst, 16)) {
    const int64_t hw_vec = slice_bytes / 16;
    const int64_t total_vec = N * C * hw_vec;
    const int blocks = static_cast<int>((total_vec + kThreads - 1) / kThreads);
    TransposeNCHWToCNHWVecKernel<uint4, T><<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4 *>(src), reinterpret_cast<uint4 *>(dst),
        total_vec, N, C, hw_vec);
    return;
  }
  if (slice_bytes % 8 == 0 && IsAlignedPtr(src, 8) && IsAlignedPtr(dst, 8)) {
    const int64_t hw_vec = slice_bytes / 8;
    const int64_t total_vec = N * C * hw_vec;
    const int blocks = static_cast<int>((total_vec + kThreads - 1) / kThreads);
    TransposeNCHWToCNHWVecKernel<uint2, T><<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint2 *>(src), reinterpret_cast<uint2 *>(dst),
        total_vec, N, C, hw_vec);
    return;
  }
  if (HW == 1 || (HW <= 64 && N >= 8 && C >= 8)) {
    const dim3 grid(static_cast<unsigned int>((C + 31) / 32),
                    static_cast<unsigned int>((N + 31) / 32),
                    static_cast<unsigned int>(HW));
    const dim3 block(32, 8);
    TransposeNCHWToCNHWTiledKernel<T>
        <<<grid, block, 0, stream>>>(src, dst, N, C, HW);
    return;
  }
  const int64_t total_numel = N * C * HW;
  const int blocks = static_cast<int>((total_numel + kThreads - 1) / kThreads);
  TransposeNCHWToCNHWKernel<T>
      <<<blocks, kThreads, 0, stream>>>(src, dst, total_numel, N, C, HW);
}

template <typename T>
void LaunchTransposeCNHWToNCHWBias(const T *src, const T *bias, T *dst,
                                   int64_t N, int64_t C, int64_t HW,
                                   cudaStream_t stream) {
  constexpr int kThreads = 256;
  const int64_t slice_bytes = HW * static_cast<int64_t>(sizeof(T));
  if (slice_bytes % 16 == 0 && IsAlignedPtr(src, 16) && IsAlignedPtr(dst, 16)) {
    const int64_t hw_vec = slice_bytes / 16;
    const int64_t total_vec = N * C * hw_vec;
    const int blocks = static_cast<int>((total_vec + kThreads - 1) / kThreads);
    TransposeCNHWToNCHWBiasVecKernel<uint4, T><<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4 *>(src), bias,
        reinterpret_cast<uint4 *>(dst), total_vec, N, C, hw_vec);
    return;
  }
  if (slice_bytes % 8 == 0 && IsAlignedPtr(src, 8) && IsAlignedPtr(dst, 8)) {
    const int64_t hw_vec = slice_bytes / 8;
    const int64_t total_vec = N * C * hw_vec;
    const int blocks = static_cast<int>((total_vec + kThreads - 1) / kThreads);
    TransposeCNHWToNCHWBiasVecKernel<uint2, T><<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint2 *>(src), bias,
        reinterpret_cast<uint2 *>(dst), total_vec, N, C, hw_vec);
    return;
  }
  if (HW == 1 || (HW <= 64 && N >= 8 && C >= 8)) {
    const dim3 grid(static_cast<unsigned int>((N + 31) / 32),
                    static_cast<unsigned int>((C + 31) / 32),
                    static_cast<unsigned int>(HW));
    const dim3 block(32, 8);
    TransposeCNHWToNCHWBiasTiledKernel<T>
        <<<grid, block, 0, stream>>>(src, bias, dst, N, C, HW);
    return;
  }
  const int64_t total_numel = N * C * HW;
  const int blocks = static_cast<int>((total_numel + kThreads - 1) / kThreads);
  TransposeCNHWToNCHWBiasKernel<T>
      <<<blocks, kThreads, 0, stream>>>(src, bias, dst, total_numel, N, C, HW);
}

template <typename T>
__global__ void Im2ColCNHWKernel(const T *__restrict__ data_im,
                                 T *__restrict__ data_col,
                                 int64_t total_col_elements, int64_t N,
                                 int64_t C_in, int64_t H, int64_t W, int64_t kH,
                                 int64_t kW, int64_t pH, int64_t pW, int64_t sH,
                                 int64_t sW, int64_t dH, int64_t dW,
                                 int64_t out_H, int64_t out_W) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_col_elements) {
    return;
  }
  const int64_t out_HW = out_H * out_W;
  const int64_t M_sp = N * out_HW;
  int64_t n, oh, ow, kw, kh, c_im;
  if (total_col_elements <= 0x7fffffffLL) {
    const uint32_t u_idx = static_cast<uint32_t>(idx);
    const uint32_t m_sp_u = static_cast<uint32_t>(M_sp);
    const uint32_t out_hw_u = static_cast<uint32_t>(out_HW);
    const uint32_t out_w_u = static_cast<uint32_t>(out_W);
    const uint32_t kw_u = static_cast<uint32_t>(kW);
    const uint32_t kh_u = static_cast<uint32_t>(kH);

    const uint32_t col_idx = u_idx % m_sp_u;
    const uint32_t c_col = u_idx / m_sp_u;
    n = col_idx / out_hw_u;
    const uint32_t out_idx = col_idx % out_hw_u;
    oh = out_idx / out_w_u;
    ow = out_idx % out_w_u;
    kw = c_col % kw_u;
    kh = (c_col / kw_u) % kh_u;
    c_im = c_col / (kh_u * kw_u);
  } else {
    const int64_t col_idx = idx % M_sp;
    const int64_t c_col = idx / M_sp;
    n = col_idx / out_HW;
    const int64_t out_idx = col_idx % out_HW;
    oh = out_idx / out_W;
    ow = out_idx % out_W;
    kw = c_col % kW;
    kh = (c_col / kW) % kH;
    c_im = c_col / (kH * kW);
  }

  const int64_t ih = oh * sH - pH + kh * dH;
  const int64_t iw = ow * sW - pW + kw * dW;
  if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
    data_col[idx] = data_im[((n * C_in + c_im) * H + ih) * W + iw];
  } else {
    data_col[idx] = common::cuda::Cast<T>(0.0f);
  }
}

template <typename T>
__global__ void Col2ImCNHWKernel(const T *__restrict__ data_col,
                                 T *__restrict__ data_im,
                                 int64_t total_im_elements, int64_t N,
                                 int64_t C_in, int64_t H, int64_t W, int64_t kH,
                                 int64_t kW, int64_t pH, int64_t pW, int64_t sH,
                                 int64_t sW, int64_t dH, int64_t dW,
                                 int64_t out_H, int64_t out_W) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_im_elements) {
    return;
  }
  int64_t iw, ih, c_im, n;
  if (total_im_elements <= 0x7fffffffLL) {
    const uint32_t u_idx = static_cast<uint32_t>(idx);
    const uint32_t w_u = static_cast<uint32_t>(W);
    const uint32_t h_u = static_cast<uint32_t>(H);
    const uint32_t cin_u = static_cast<uint32_t>(C_in);
    iw = u_idx % w_u;
    ih = (u_idx / w_u) % h_u;
    c_im = (u_idx / (h_u * w_u)) % cin_u;
    n = u_idx / (cin_u * h_u * w_u);
  } else {
    iw = idx % W;
    ih = (idx / W) % H;
    c_im = (idx / (H * W)) % C_in;
    n = idx / (C_in * H * W);
  }

  const int64_t out_HW = out_H * out_W;
  const int64_t M_sp = N * out_HW;
  const int64_t n_base = n * out_HW;

  float val = 0.0f;
  const int64_t ih_p = ih + pH;
  const int64_t iw_p = iw + pW;
  for (int64_t kh = 0; kh < kH; ++kh) {
    const int64_t oh_num = ih_p - kh * dH;
    if (oh_num < 0 || (oh_num % sH) != 0) {
      continue;
    }
    const int64_t oh = oh_num / sH;
    if (oh >= out_H) {
      continue;
    }
    for (int64_t kw = 0; kw < kW; ++kw) {
      const int64_t ow_num = iw_p - kw * dW;
      if (ow_num < 0 || (ow_num % sW) != 0) {
        continue;
      }
      const int64_t ow = ow_num / sW;
      if (ow >= out_W) {
        continue;
      }
      const int64_t c_col = (c_im * kH + kh) * kW + kw;
      val += common::cuda::Cast<float>(
          data_col[c_col * M_sp + n_base + oh * out_W + ow]);
    }
  }
  data_im[idx] = common::cuda::Cast<T>(val);
}

// Winograd F(2x2, 3x3) filter transform: U = G * g * G^T -> [16, C_dst, C_src]
// Transform arithmetic runs in FP32; U is stored in T (FP32 / BF16 / FP16).
template <typename T>
__global__ void WinogradFilterTransformKernel(const T *__restrict__ weight,
                                              T *__restrict__ U, int64_t C_dst,
                                              int64_t C_src,
                                              bool flip_transpose) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t plane = C_dst * C_src;
  if (idx >= plane) {
    return;
  }
  const int64_t src_c = idx % C_src;
  const int64_t dst_c = idx / C_src;
  const T *w_ptr = flip_transpose ? (weight + (src_c * C_dst + dst_c) * 9)
                                  : (weight + (dst_c * C_src + src_c) * 9);

  float g[3][3];
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      g[r][s] = common::cuda::Cast<float>(
          flip_transpose ? w_ptr[(2 - r) * 3 + (2 - s)] : w_ptr[r * 3 + s]);
    }
  }

  float t[4][3];
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    t[0][s] = g[0][s];
    t[1][s] = 0.5f * (g[0][s] + g[1][s] + g[2][s]);
    t[2][s] = 0.5f * (g[0][s] - g[1][s] + g[2][s]);
    t[3][s] = g[2][s];
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float u0 = t[i][0];
    const float u1 = 0.5f * (t[i][0] + t[i][1] + t[i][2]);
    const float u2 = 0.5f * (t[i][0] - t[i][1] + t[i][2]);
    const float u3 = t[i][2];
    U[(i * 4 + 0) * plane + idx] = common::cuda::Cast<T>(u0);
    U[(i * 4 + 1) * plane + idx] = common::cuda::Cast<T>(u1);
    U[(i * 4 + 2) * plane + idx] = common::cuda::Cast<T>(u2);
    U[(i * 4 + 3) * plane + idx] = common::cuda::Cast<T>(u3);
  }
}

// Winograd F(2x2, 3x3) input transform: V = B^T * d * B -> [16, C_src, P]
template <typename T>
__global__ void WinogradInputTransformKernel(const T *__restrict__ src,
                                             T *__restrict__ V, int64_t C_src,
                                             int64_t H, int64_t W, int64_t P_H,
                                             int64_t P_W, int64_t P) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t plane = C_src * P;
  if (idx >= plane) {
    return;
  }
  int64_t tile_p, c, tw, th, n;
  const int64_t tiles_per_img = P_H * P_W;
  if (plane <= 0x7fffffffLL) {
    const uint32_t u_idx = static_cast<uint32_t>(idx);
    const uint32_t p_u = static_cast<uint32_t>(P);
    const uint32_t pw_u = static_cast<uint32_t>(P_W);
    const uint32_t tpi_u = static_cast<uint32_t>(tiles_per_img);
    tile_p = u_idx % p_u;
    c = u_idx / p_u;
    n = static_cast<uint32_t>(tile_p) / tpi_u;
    const uint32_t rem = static_cast<uint32_t>(tile_p) % tpi_u;
    th = rem / pw_u;
    tw = rem % pw_u;
  } else {
    tile_p = idx % P;
    c = idx / P;
    n = tile_p / tiles_per_img;
    const int64_t rem = tile_p % tiles_per_img;
    th = rem / P_W;
    tw = rem % P_W;
  }

  const int64_t ih0 = th * 2 - 1;
  const int64_t iw0 = tw * 2 - 1;
  const T *src_nc = src + (n * C_src + c) * H * W;

  float d[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int64_t ih = ih0 + i;
    const bool valid_h = (ih >= 0 && ih < H);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int64_t iw = iw0 + j;
      d[i][j] = (valid_h && iw >= 0 && iw < W)
                    ? common::cuda::Cast<float>(src_nc[ih * W + iw])
                    : 0.0f;
    }
  }

  float t[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    t[0][j] = d[0][j] - d[2][j];
    t[1][j] = d[1][j] + d[2][j];
    t[2][j] = d[2][j] - d[1][j];
    t[3][j] = d[1][j] - d[3][j];
  }

  constexpr float kScale = std::is_same_v<T, __half> ? 0.25f : 1.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    V[(i * 4 + 0) * plane + idx] =
        common::cuda::Cast<T>((t[i][0] - t[i][2]) * kScale);
    V[(i * 4 + 1) * plane + idx] =
        common::cuda::Cast<T>((t[i][1] + t[i][2]) * kScale);
    V[(i * 4 + 2) * plane + idx] =
        common::cuda::Cast<T>((t[i][2] - t[i][1]) * kScale);
    V[(i * 4 + 3) * plane + idx] =
        common::cuda::Cast<T>((t[i][1] - t[i][3]) * kScale);
  }
}

// Winograd F(2x2, 3x3) output inverse transform: Y = A^T * M * A + bias
// M is always FP32 directly from cuBLAS CUBLAS_COMPUTE_32F accumulators.
template <typename T>
__global__ void WinogradOutputTransformKernel(const float *__restrict__ M,
                                              const T *__restrict__ bias,
                                              T *__restrict__ dst,
                                              int64_t C_dst, int64_t H,
                                              int64_t W, int64_t P_H,
                                              int64_t P_W, int64_t P) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t plane = C_dst * P;
  if (idx >= plane) {
    return;
  }
  int64_t tile_p, c, tw, th, n;
  const int64_t tiles_per_img = P_H * P_W;
  if (plane <= 0x7fffffffLL) {
    const uint32_t u_idx = static_cast<uint32_t>(idx);
    const uint32_t p_u = static_cast<uint32_t>(P);
    const uint32_t pw_u = static_cast<uint32_t>(P_W);
    const uint32_t tpi_u = static_cast<uint32_t>(tiles_per_img);
    tile_p = u_idx % p_u;
    c = u_idx / p_u;
    n = static_cast<uint32_t>(tile_p) / tpi_u;
    const uint32_t rem = static_cast<uint32_t>(tile_p) % tpi_u;
    th = rem / pw_u;
    tw = rem % pw_u;
  } else {
    tile_p = idx % P;
    c = idx / P;
    n = tile_p / tiles_per_img;
    const int64_t rem = tile_p % tiles_per_img;
    th = rem / P_W;
    tw = rem % P_W;
  }

  float m[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      m[i][j] = M[(i * 4 + j) * plane + idx];
    }
  }

  float t[2][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    t[0][j] = m[0][j] + m[1][j] + m[2][j];
    t[1][j] = m[1][j] - m[2][j] - m[3][j];
  }

  const float b_val =
      bias != nullptr ? common::cuda::Cast<float>(bias[c]) : 0.0f;
  T *dst_nc = dst + (n * C_dst + c) * H * W;
  const int64_t oh0 = th * 2;
  const int64_t ow0 = tw * 2;

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int64_t oh = oh0 + i;
    if (oh < H) {
      const float y0 = t[i][0] + t[i][1] + t[i][2] + b_val;
      const float y1 = t[i][1] - t[i][2] - t[i][3] + b_val;
      if (ow0 < W) {
        dst_nc[oh * W + ow0] = common::cuda::Cast<T>(y0);
      }
      if (ow0 + 1 < W) {
        dst_nc[oh * W + ow0 + 1] = common::cuda::Cast<T>(y1);
      }
    }
  }
}

// Winograd F(2x2, 3x3) grad_output transform:
// Delta = A * dY_tile * A^T -> [16, C_out, P]
template <typename T>
__global__ void WinogradGradOutputTransformKernel(const T *__restrict__ dy,
                                                  T *__restrict__ Delta,
                                                  int64_t C_out, int64_t H,
                                                  int64_t W, int64_t P_H,
                                                  int64_t P_W, int64_t P) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t plane = C_out * P;
  if (idx >= plane) {
    return;
  }
  int64_t tile_p, c, tw, th, n;
  const int64_t tiles_per_img = P_H * P_W;
  if (plane <= 0x7fffffffLL) {
    const uint32_t u_idx = static_cast<uint32_t>(idx);
    const uint32_t p_u = static_cast<uint32_t>(P);
    const uint32_t pw_u = static_cast<uint32_t>(P_W);
    const uint32_t tpi_u = static_cast<uint32_t>(tiles_per_img);
    tile_p = u_idx % p_u;
    c = u_idx / p_u;
    n = static_cast<uint32_t>(tile_p) / tpi_u;
    const uint32_t rem = static_cast<uint32_t>(tile_p) % tpi_u;
    th = rem / pw_u;
    tw = rem % pw_u;
  } else {
    tile_p = idx % P;
    c = idx / P;
    n = tile_p / tiles_per_img;
    const int64_t rem = tile_p % tiles_per_img;
    th = rem / P_W;
    tw = rem % P_W;
  }

  const int64_t oh0 = th * 2;
  const int64_t ow0 = tw * 2;
  const T *dy_nc = dy + (n * C_out + c) * H * W;

  float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
  if (oh0 < H) {
    if (ow0 < W) {
      d00 = common::cuda::Cast<float>(dy_nc[oh0 * W + ow0]);
    }
    if (ow0 + 1 < W) {
      d01 = common::cuda::Cast<float>(dy_nc[oh0 * W + ow0 + 1]);
    }
  }
  if (oh0 + 1 < H) {
    if (ow0 < W) {
      d10 = common::cuda::Cast<float>(dy_nc[(oh0 + 1) * W + ow0]);
    }
    if (ow0 + 1 < W) {
      d11 = common::cuda::Cast<float>(dy_nc[(oh0 + 1) * W + ow0 + 1]);
    }
  }

  // T = A * d (4x2):
  const float t[4][2] = {
      {d00, d01},
      {d00 + d10, d01 + d11},
      {d00 - d10, d01 - d11},
      {-d10, -d11},
  };

  constexpr float kScale = std::is_same_v<T, __half> ? 0.25f : 1.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    Delta[(i * 4 + 0) * plane + idx] = common::cuda::Cast<T>(t[i][0] * kScale);
    Delta[(i * 4 + 1) * plane + idx] =
        common::cuda::Cast<T>((t[i][0] + t[i][1]) * kScale);
    Delta[(i * 4 + 2) * plane + idx] =
        common::cuda::Cast<T>((t[i][0] - t[i][1]) * kScale);
    Delta[(i * 4 + 3) * plane + idx] = common::cuda::Cast<T>(-t[i][1] * kScale);
  }
}

// Winograd F(2x2, 3x3) weight gradient inverse transform:
// dW = G^T * M_W * G -> [C_out, C_in, 3, 3]
template <typename OutT>
__global__ void WinogradWeightInverseTransformKernel(
    const float *__restrict__ M, OutT *__restrict__ grad_weight, int64_t C_out,
    int64_t C_in) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t plane = C_out * C_in;
  if (idx >= plane) {
    return;
  }

  float m[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      m[i][j] = M[(i * 4 + j) * plane + idx];
    }
  }

  float r[3][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float s12 = 0.5f * (m[1][j] + m[2][j]);
    r[0][j] = m[0][j] + s12;
    r[1][j] = 0.5f * (m[1][j] - m[2][j]);
    r[2][j] = s12 + m[3][j];
  }

  OutT *w_ptr = grad_weight + idx * 9;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const float s12 = 0.5f * (r[i][1] + r[i][2]);
    w_ptr[i * 3 + 0] = common::cuda::Cast<OutT>(r[i][0] + s12);
    w_ptr[i * 3 + 1] = common::cuda::Cast<OutT>(0.5f * (r[i][1] - r[i][2]));
    w_ptr[i * 3 + 2] = common::cuda::Cast<OutT>(s12 + r[i][3]);
  }
}

int64_t ChooseWinogradChunkN(DataType dtype, int64_t N, int64_t P_H,
                             int64_t P_W) {
  const int64_t tiles_per_img = P_H * P_W;
  constexpr int64_t kTargetTiles = 4096;
  int64_t n_chunk =
      std::max<int64_t>(1, kTargetTiles / std::max<int64_t>(1, tiles_per_img));
  if (n_chunk >= N) {
    return N;
  }
  if (dtype != DataType::kFLOAT32 && (tiles_per_img % 4) != 0) {
    if ((N % 4) != 0) {
      return N;
    }
    n_chunk = std::max<int64_t>(4, (n_chunk / 4) * 4);
  }
  return std::min(N, n_chunk);
}

bool CanUseWinograd3x3S1P1(Conv2dAlgo algo, DataType dtype, int64_t N,
                           int64_t C_src, int64_t C_dst, int64_t H, int64_t W,
                           int64_t out_H, int64_t out_W, int64_t kH, int64_t kW,
                           int64_t sH, int64_t sW, int64_t pH, int64_t pW,
                           int64_t dH, int64_t dW, int64_t groups) {
  if (algo != Conv2dAlgo::kAuto && algo != Conv2dAlgo::kWinograd) {
    return false;
  }
  if (groups != 1 || kH != 3 || kW != 3 || sH != 1 || sW != 1 || pH != 1 ||
      pW != 1 || dH != 1 || dW != 1 || H != out_H || W != out_W) {
    return false;
  }
  const int64_t P = N * ((H + 1) / 2) * ((W + 1) / 2);
  if (P <= 0 || P > 0x7fffffffLL) {
    return false;
  }
  if (dtype != DataType::kFLOAT32 && dtype != DataType::kBFLOAT16 &&
      dtype != DataType::kFLOAT16) {
    return false;
  }
  if (dtype != DataType::kFLOAT32 &&
      (C_src % 8 != 0 || C_dst % 8 != 0 || P % 4 != 0)) {
    return false;
  }
  if (algo == Conv2dAlgo::kAuto && (C_src < 16 || C_dst < 16)) {
    return false;
  }
  return true;
}

template <typename T>
void RunWinograd3x3S1P1(Device device, cudaStream_t cuda_stream, DataType dtype,
                        const T *src, const T *weight, const T *bias, T *dst,
                        int64_t N, int64_t C_src, int64_t C_dst, int64_t H,
                        int64_t W, bool flip_transpose) {
  constexpr int kThreads = 256;
  const int64_t P_H = (H + 1) / 2;
  const int64_t P_W = (W + 1) / 2;
  const int64_t tiles_per_img = P_H * P_W;
  const int64_t n_chunk = ChooseWinogradChunkN(dtype, N, P_H, P_W);
  const int64_t P_max = n_chunk * tiles_per_img;

  const size_t u_bytes_raw =
      static_cast<size_t>(16 * C_dst * C_src) * sizeof(T);
  const size_t u_bytes = ((u_bytes_raw + 255) / 256) * 256;
  const size_t v_bytes = static_cast<size_t>(16 * C_src * P_max) * sizeof(T);
  const size_t m_bytes =
      static_cast<size_t>(16 * C_dst * P_max) * sizeof(float);

  auto *ws0 =
      static_cast<uint8_t *>(GetWorkspacePtr(0, u_bytes + v_bytes, device));
  T *U_ws = reinterpret_cast<T *>(ws0);
  T *V_ws = reinterpret_cast<T *>(ws0 + u_bytes);
  float *M_ws = static_cast<float *>(GetWorkspacePtr(1, m_bytes, device));

  const int64_t u_plane = C_dst * C_src;
  const int u_blocks = static_cast<int>((u_plane + kThreads - 1) / kThreads);
  WinogradFilterTransformKernel<<<u_blocks, kThreads, 0, cuda_stream>>>(
      weight, U_ws, C_dst, C_src, flip_transpose);

  const int64_t img_hw = H * W;
  for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
    const int64_t cur_n = std::min(n_chunk, N - n0);
    const int64_t P = cur_n * tiles_per_img;
    const T *src_chunk = src + n0 * C_src * img_hw;
    T *dst_chunk = dst + n0 * C_dst * img_hw;

    const int64_t v_plane = C_src * P;
    const int v_blocks = static_cast<int>((v_plane + kThreads - 1) / kThreads);
    WinogradInputTransformKernel<<<v_blocks, kThreads, 0, cuda_stream>>>(
        src_chunk, V_ws, C_src, H, W, P_H, P_W, P);

    Gemm(device, GemmParams{
                     .trans_a = GemmTranspose::kNoTranspose,
                     .trans_b = GemmTranspose::kNoTranspose,
                     .m = static_cast<int>(P),
                     .n = static_cast<int>(C_dst),
                     .k = static_cast<int>(C_src),
                     .A = V_ws,
                     .lda = static_cast<int>(P),
                     .B = U_ws,
                     .ldb = static_cast<int>(C_src),
                     .C = M_ws,
                     .ldc = static_cast<int>(P),
                     .alpha = std::is_same_v<T, __half> ? 4.0f : 1.0f,
                     .beta = 0.0f,
                     .batch_count = 16,
                     .stride_a = static_cast<long long>(C_src * P),
                     .stride_b = static_cast<long long>(C_dst * C_src),
                     .stride_c = static_cast<long long>(C_dst * P),
                     .input_dtype = dtype,
                     .output_dtype = DataType::kFLOAT32,
                 });

    const int64_t m_plane = C_dst * P;
    const int m_blocks = static_cast<int>((m_plane + kThreads - 1) / kThreads);
    WinogradOutputTransformKernel<<<m_blocks, kThreads, 0, cuda_stream>>>(
        M_ws, bias, dst_chunk, C_dst, H, W, P_H, P_W, P);
  }
}

template <typename T, typename OutT>
void RunWinograd3x3S1P1WeightGrad(Device device, cudaStream_t cuda_stream,
                                  DataType dtype, const T *input,
                                  const T *grad_output, OutT *grad_weight,
                                  int64_t N, int64_t C_in, int64_t C_out,
                                  int64_t H, int64_t W) {
  constexpr int kThreads = 256;
  const int64_t P_H = (H + 1) / 2;
  const int64_t P_W = (W + 1) / 2;
  const int64_t tiles_per_img = P_H * P_W;
  const int64_t n_chunk = ChooseWinogradChunkN(dtype, N, P_H, P_W);
  const int64_t P_max = n_chunk * tiles_per_img;

  const size_t v_bytes_raw = static_cast<size_t>(16 * C_in * P_max) * sizeof(T);
  const size_t v_bytes = ((v_bytes_raw + 255) / 256) * 256;
  const size_t delta_bytes =
      static_cast<size_t>(16 * C_out * P_max) * sizeof(T);
  const size_t mw_bytes =
      static_cast<size_t>(16 * C_out * C_in) * sizeof(float);

  auto *ws0 =
      static_cast<uint8_t *>(GetWorkspacePtr(0, v_bytes + delta_bytes, device));
  T *V_ws = reinterpret_cast<T *>(ws0);
  T *Delta_ws = reinterpret_cast<T *>(ws0 + v_bytes);
  float *MW_ws = static_cast<float *>(GetWorkspacePtr(1, mw_bytes, device));

  const int64_t img_hw = H * W;
  for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
    const int64_t cur_n = std::min(n_chunk, N - n0);
    const int64_t P = cur_n * tiles_per_img;
    const T *in_chunk = input + n0 * C_in * img_hw;
    const T *dy_chunk = grad_output + n0 * C_out * img_hw;

    const int64_t v_plane = C_in * P;
    const int v_blocks = static_cast<int>((v_plane + kThreads - 1) / kThreads);
    WinogradInputTransformKernel<<<v_blocks, kThreads, 0, cuda_stream>>>(
        in_chunk, V_ws, C_in, H, W, P_H, P_W, P);

    const int64_t d_plane = C_out * P;
    const int d_blocks = static_cast<int>((d_plane + kThreads - 1) / kThreads);
    WinogradGradOutputTransformKernel<<<d_blocks, kThreads, 0, cuda_stream>>>(
        dy_chunk, Delta_ws, C_out, H, W, P_H, P_W, P);

    Gemm(device, GemmParams{
                     .trans_a = GemmTranspose::kTranspose,
                     .trans_b = GemmTranspose::kNoTranspose,
                     .m = static_cast<int>(C_in),
                     .n = static_cast<int>(C_out),
                     .k = static_cast<int>(P),
                     .A = V_ws,
                     .lda = static_cast<int>(P),
                     .B = Delta_ws,
                     .ldb = static_cast<int>(P),
                     .C = MW_ws,
                     .ldc = static_cast<int>(C_in),
                     .alpha = std::is_same_v<T, __half> ? 16.0f : 1.0f,
                     .beta = n0 == 0 ? 0.0f : 1.0f,
                     .batch_count = 16,
                     .stride_a = static_cast<long long>(C_in * P),
                     .stride_b = static_cast<long long>(C_out * P),
                     .stride_c = static_cast<long long>(C_out * C_in),
                     .input_dtype = dtype,
                     .output_dtype = DataType::kFLOAT32,
                 });
  }

  const int64_t w_plane = C_out * C_in;
  const int w_blocks = static_cast<int>((w_plane + kThreads - 1) / kThreads);
  WinogradWeightInverseTransformKernel<<<w_blocks, kThreads, 0, cuda_stream>>>(
      MW_ws, grad_weight, C_out, C_in);
}

template <typename T, typename OutT>
__global__ void ReduceDwBatchSumKernel(const T *__restrict__ dw_batched,
                                       OutT *__restrict__ grad_weight,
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
  grad_weight[idx] = common::cuda::Cast<OutT>(static_cast<float>(sum));
}

template <int BLOCK_SIZE, typename T, typename OutT>
__global__ void Conv2dBiasGradKernel(const T *__restrict__ grad_output,
                                     OutT *__restrict__ grad_bias, int64_t N,
                                     int64_t C_out, int64_t out_HW) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  const int64_t c = blockIdx.x;
  if (c >= C_out) {
    return;
  }
  float sum_f = 0.0f;
  if (out_HW >= 32) {
    for (int64_t n = 0; n < N; ++n) {
      const T *row = grad_output + (n * C_out + c) * out_HW;
      for (int64_t hw = threadIdx.x; hw < out_HW; hw += BLOCK_SIZE) {
        sum_f += common::cuda::Cast<float>(row[hw]);
      }
    }
  } else {
    const int64_t total_per_c = N * out_HW;
    for (int64_t idx = threadIdx.x; idx < total_per_c; idx += BLOCK_SIZE) {
      const int64_t n = idx / out_HW;
      const int64_t hw = idx % out_HW;
      sum_f +=
          common::cuda::Cast<float>(grad_output[(n * C_out + c) * out_HW + hw]);
    }
  }
  const double reduced =
      BlockReduce(temp_storage).Sum(static_cast<double>(sum_f));
  if (threadIdx.x == 0) {
    grad_bias[c] = common::cuda::Cast<OutT>(static_cast<float>(reduced));
  }
}

template <typename T>
__global__ void Im2ColBatchedKernel(const T *__restrict__ data_im,
                                    T *__restrict__ data_col,
                                    int64_t total_col_elements, int64_t C_in,
                                    int64_t H, int64_t W, int64_t kH,
                                    int64_t kW, int64_t pH, int64_t pW,
                                    int64_t sH, int64_t sW, int64_t dH,
                                    int64_t dW, int64_t out_H, int64_t out_W) {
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

  const int64_t ih = oh * sH - pH + kh * dH;
  const int64_t iw = ow * sW - pW + kw * dW;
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
                                    int64_t sH, int64_t sW, int64_t dH,
                                    int64_t dW, int64_t out_H, int64_t out_W) {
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
    const int64_t oh_num = ih_p - kh * dH;
    if (oh_num < 0 || (oh_num % sH) != 0) {
      continue;
    }
    const int64_t oh = oh_num / sH;
    if (oh >= out_H) {
      continue;
    }
    for (int64_t kw = 0; kw < kW; ++kw) {
      const int64_t ow_num = iw_p - kw * dW;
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
    int64_t C_in, int64_t C_out, int64_t H, int64_t W, int64_t out_H,
    int64_t out_W, int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_out) {
    return;
  }
  int64_t ow, oh, oc, n;
  if (total_out <= 0x7fffffffLL) {
    const uint32_t u_idx = static_cast<uint32_t>(idx);
    const uint32_t ow_u = static_cast<uint32_t>(out_W);
    const uint32_t oh_u = static_cast<uint32_t>(out_H);
    const uint32_t c_u = static_cast<uint32_t>(C_out);
    ow = u_idx % ow_u;
    oh = (u_idx / ow_u) % oh_u;
    oc = (u_idx / (oh_u * ow_u)) % c_u;
    n = u_idx / (c_u * oh_u * ow_u);
  } else {
    ow = idx % out_W;
    oh = (idx / out_W) % out_H;
    oc = (idx / (out_H * out_W)) % C_out;
    n = idx / (C_out * out_H * out_W);
  }

  const int64_t mult = C_out / C_in;
  const int64_t ic = oc / mult;
  const T *in_nc = input + (n * C_in + ic) * H * W;
  const T *w_c = weight + oc * kH * kW;
  float acc = bias != nullptr ? common::cuda::Cast<float>(bias[oc]) : 0.0f;
  if (kH == 3 && kW == 3 && dH == 1 && dW == 1) {
#pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
      const int64_t ih = oh * sH - pH + kh;
      if (ih >= 0 && ih < H) {
#pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
          const int64_t iw = ow * sW - pW + kw;
          if (iw >= 0 && iw < W) {
            acc += common::cuda::Cast<float>(in_nc[ih * W + iw]) *
                   common::cuda::Cast<float>(w_c[kh * 3 + kw]);
          }
        }
      }
    }
  } else {
    for (int64_t kh = 0; kh < kH; ++kh) {
      const int64_t ih = oh * sH - pH + kh * dH;
      if (ih < 0 || ih >= H) {
        continue;
      }
      for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t iw = ow * sW - pW + kw * dW;
        if (iw >= 0 && iw < W) {
          acc += common::cuda::Cast<float>(in_nc[ih * W + iw]) *
                 common::cuda::Cast<float>(w_c[kh * kW + kw]);
        }
      }
    }
  }
  output[idx] = common::cuda::Cast<T>(acc);
}

template <typename T>
__global__ void DepthwiseConv2dInputGradKernel(
    const T *__restrict__ grad_output, const T *__restrict__ weight,
    T *__restrict__ grad_input, int64_t total_in, int64_t C_in, int64_t C_out,
    int64_t H, int64_t W, int64_t out_H, int64_t out_W, int64_t kH, int64_t kW,
    int64_t sH, int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_in) {
    return;
  }
  int64_t iw, ih, ic, n;
  if (total_in <= 0x7fffffffLL) {
    const uint32_t u_idx = static_cast<uint32_t>(idx);
    const uint32_t w_u = static_cast<uint32_t>(W);
    const uint32_t h_u = static_cast<uint32_t>(H);
    const uint32_t c_u = static_cast<uint32_t>(C_in);
    iw = u_idx % w_u;
    ih = (u_idx / w_u) % h_u;
    ic = (u_idx / (h_u * w_u)) % c_u;
    n = u_idx / (c_u * h_u * w_u);
  } else {
    iw = idx % W;
    ih = (idx / W) % H;
    ic = (idx / (H * W)) % C_in;
    n = idx / (C_in * H * W);
  }

  const int64_t mult = C_out / C_in;
  float acc = 0.0f;
  const int64_t ih_p = ih + pH;
  const int64_t iw_p = iw + pW;
  if (kH == 3 && kW == 3 && dH == 1 && dW == 1 && mult == 1) {
    const T *dy_nc = grad_output + (n * C_out + ic) * out_H * out_W;
    const T *w_c = weight + ic * 9;
    if (sH == 1 && sW == 1) {
#pragma unroll
      for (int kh = 0; kh < 3; ++kh) {
        const int64_t oh = ih_p - kh;
        if (oh >= 0 && oh < out_H) {
#pragma unroll
          for (int kw = 0; kw < 3; ++kw) {
            const int64_t ow = iw_p - kw;
            if (ow >= 0 && ow < out_W) {
              acc += common::cuda::Cast<float>(dy_nc[oh * out_W + ow]) *
                     common::cuda::Cast<float>(w_c[kh * 3 + kw]);
            }
          }
        }
      }
      grad_input[idx] = common::cuda::Cast<T>(acc);
      return;
    }
    if (sH == 2 && sW == 2) {
#pragma unroll
      for (int kh = 0; kh < 3; ++kh) {
        const int64_t oh_num = ih_p - kh;
        if (oh_num >= 0 && ((oh_num & 1) == 0)) {
          const int64_t oh = oh_num >> 1;
          if (oh < out_H) {
#pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
              const int64_t ow_num = iw_p - kw;
              if (ow_num >= 0 && ((ow_num & 1) == 0)) {
                const int64_t ow = ow_num >> 1;
                if (ow < out_W) {
                  acc += common::cuda::Cast<float>(dy_nc[oh * out_W + ow]) *
                         common::cuda::Cast<float>(w_c[kh * 3 + kw]);
                }
              }
            }
          }
        }
      }
      grad_input[idx] = common::cuda::Cast<T>(acc);
      return;
    }
  }
  for (int64_t m = 0; m < mult; ++m) {
    const int64_t oc = ic * mult + m;
    const T *dy_nc = grad_output + (n * C_out + oc) * out_H * out_W;
    const T *w_c = weight + oc * kH * kW;
    for (int64_t kh = 0; kh < kH; ++kh) {
      const int64_t oh_num = ih_p - kh * dH;
      if (oh_num < 0 || (oh_num % sH) != 0) {
        continue;
      }
      const int64_t oh = oh_num / sH;
      if (oh >= out_H) {
        continue;
      }
      for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t ow_num = iw_p - kw * dW;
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
  }
  grad_input[idx] = common::cuda::Cast<T>(acc);
}

template <int BLOCK_SIZE, typename T, typename OutT>
__global__ void DepthwiseConv2dWeightGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    OutT *__restrict__ grad_weight, int64_t N, int64_t C_in, int64_t C_out,
    int64_t H, int64_t W, int64_t out_H, int64_t out_W, int64_t kH, int64_t kW,
    int64_t sH, int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  const int64_t wk = blockIdx.x;
  const int64_t kw = wk % kW;
  const int64_t kh = (wk / kW) % kH;
  const int64_t oc = wk / (kH * kW);
  if (oc >= C_out) {
    return;
  }
  const int64_t ic = oc / (C_out / C_in);
  const int64_t out_HW = out_H * out_W;
  const int64_t total_per_c = N * out_HW;
  float acc_f = 0.0f;
  const uint32_t out_hw_u = static_cast<uint32_t>(out_HW);
  const uint32_t out_w_u = static_cast<uint32_t>(out_W);
  for (int64_t idx = threadIdx.x; idx < total_per_c; idx += BLOCK_SIZE) {
    int64_t n, oh, ow;
    if (total_per_c <= 0x7fffffffLL) {
      const uint32_t u = static_cast<uint32_t>(idx);
      n = u / out_hw_u;
      const uint32_t out_idx = u % out_hw_u;
      oh = out_idx / out_w_u;
      ow = out_idx % out_w_u;
    } else {
      n = idx / out_HW;
      const int64_t out_idx = idx % out_HW;
      oh = out_idx / out_W;
      ow = out_idx % out_W;
    }
    const int64_t ih = oh * sH - pH + kh * dH;
    const int64_t iw = ow * sW - pW + kw * dW;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
      const float x_val =
          common::cuda::Cast<float>(input[((n * C_in + ic) * H + ih) * W + iw]);
      const float dy_val = common::cuda::Cast<float>(
          grad_output[((n * C_out + oc) * out_H + oh) * out_W + ow]);
      acc_f += x_val * dy_val;
    }
  }
  const double reduced =
      BlockReduce(temp_storage).Sum(static_cast<double>(acc_f));
  if (threadIdx.x == 0) {
    grad_weight[wk] = common::cuda::Cast<OutT>(static_cast<float>(reduced));
  }
}

template <int BLOCK_SIZE, typename T>
__global__ void DepthwiseConv2dWeightGradPartialKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    double *__restrict__ partial, int64_t N, int64_t C_in, int64_t C_out,
    int64_t H, int64_t W, int64_t out_H, int64_t out_W, int64_t kH, int64_t kW,
    int64_t sH, int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW,
    int64_t splits) {
  using BlockReduce = cub::BlockReduce<double, BLOCK_SIZE>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  const int64_t wk = blockIdx.x;
  const int64_t split_id = blockIdx.y;
  const int64_t kw = wk % kW;
  const int64_t kh = (wk / kW) % kH;
  const int64_t oc = wk / (kH * kW);
  if (oc >= C_out || split_id >= splits) {
    return;
  }
  const int64_t ic = oc / (C_out / C_in);
  const int64_t out_HW = out_H * out_W;
  const int64_t total_per_c = N * out_HW;
  const int64_t chunk = (total_per_c + splits - 1) / splits;
  const int64_t start = split_id * chunk;
  const int64_t end = start + chunk < total_per_c ? start + chunk : total_per_c;

  float acc_f = 0.0f;
  const uint32_t out_hw_u = static_cast<uint32_t>(out_HW);
  const uint32_t out_w_u = static_cast<uint32_t>(out_W);
  for (int64_t idx = start + threadIdx.x; idx < end; idx += BLOCK_SIZE) {
    int64_t n, oh, ow;
    if (total_per_c <= 0x7fffffffLL) {
      const uint32_t u = static_cast<uint32_t>(idx);
      n = u / out_hw_u;
      const uint32_t out_idx = u % out_hw_u;
      oh = out_idx / out_w_u;
      ow = out_idx % out_w_u;
    } else {
      n = idx / out_HW;
      const int64_t out_idx = idx % out_HW;
      oh = out_idx / out_W;
      ow = out_idx % out_W;
    }
    const int64_t ih = oh * sH - pH + kh * dH;
    const int64_t iw = ow * sW - pW + kw * dW;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
      const float x_val =
          common::cuda::Cast<float>(input[((n * C_in + ic) * H + ih) * W + iw]);
      const float dy_val = common::cuda::Cast<float>(
          grad_output[((n * C_out + oc) * out_H + oh) * out_W + ow]);
      acc_f += x_val * dy_val;
    }
  }
  const double reduced =
      BlockReduce(temp_storage).Sum(static_cast<double>(acc_f));
  if (threadIdx.x == 0) {
    partial[wk * splits + split_id] = reduced;
  }
}

template <typename OutT>
__global__ void DepthwiseConv2dWeightGradFinalizeKernel(
    const double *__restrict__ partial, OutT *__restrict__ grad_weight,
    int64_t total_w, int64_t splits) {
  const int64_t wk = blockIdx.x;
  if (wk >= total_w) {
    return;
  }
  const int lane = threadIdx.x;
  double v = (lane < splits) ? partial[wk * splits + lane] : 0.0;
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffU, v, offset);
  }
  if (lane == 0) {
    grad_weight[wk] = common::cuda::Cast<OutT>(static_cast<float>(v));
  }
}

template <typename T>
__global__ void NaiveConv2dForwardKernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const T *__restrict__ bias, T *__restrict__ output, int64_t total_out,
    int64_t C_in, int64_t C_out, int64_t H, int64_t W, int64_t out_H,
    int64_t out_W, int64_t kH, int64_t kW, int64_t sH, int64_t sW, int64_t pH,
    int64_t pW, int64_t dH, int64_t dW, int64_t groups) {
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
      const int64_t ih = oh * sH - pH + kh * dH;
      if (ih < 0 || ih >= H) {
        continue;
      }
      for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t iw = ow * sW - pW + kw * dW;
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
    int64_t sH, int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW,
    int64_t groups) {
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
      const int64_t oh_num = ih_p - kh * dH;
      if (oh_num < 0 || (oh_num % sH) != 0) {
        continue;
      }
      const int64_t oh = oh_num / sH;
      if (oh >= out_H) {
        continue;
      }
      for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t ow_num = iw_p - kw * dW;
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

template <int BLOCK_SIZE, typename T, typename OutT>
__global__ void NaiveConv2dWeightGradKernel(
    const T *__restrict__ input, const T *__restrict__ grad_output,
    OutT *__restrict__ grad_weight, int64_t N, int64_t C_in, int64_t C_out,
    int64_t H, int64_t W, int64_t out_H, int64_t out_W, int64_t kH, int64_t kW,
    int64_t sH, int64_t sW, int64_t pH, int64_t pW, int64_t dH, int64_t dW,
    int64_t groups) {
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
    const int64_t ih = oh * sH - pH + kh * dH;
    const int64_t iw = ow * sW - pW + kw * dW;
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
    grad_weight[wk] = common::cuda::Cast<OutT>(static_cast<float>(reduced));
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

  const auto device = input->GetDevice();
  infini_train::core::DeviceGuard guard(device);
  const auto dtype = input->Dtype();
  auto output = std::make_shared<Tensor>(
      std::vector<int64_t>{N, C_out, out_H, out_W}, dtype, device);
  if (output->NumElements() == 0) {
    return output;
  }

  const auto cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  const int64_t HW = H * W;
  const int64_t out_HW = out_H * out_W;
  const int64_t total_out = N * C_out * out_HW;
  constexpr int kThreads = 256;
  const Conv2dAlgo algo = GetConv2dAlgo();

  if (algo == Conv2dAlgo::kNaive) {
    const int blocks = static_cast<int>((total_out + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          NaiveConv2dForwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              bias ? static_cast<const T *>(bias->DataPtr()) : nullptr,
              static_cast<T *>(output->DataPtr()), total_out, C_in, C_out, H, W,
              out_H, out_W, kH, kW, sH, sW, pH, pW, dH, dW, groups);
        },
        "CUDA NaiveConv2dForward");
    CUDA_CHECK(cudaGetLastError());
    return output;
  }

#ifdef USE_CUDNN
  if (algo == Conv2dAlgo::kCudnn) {
    cudnnHandle_t handle = GetCudnnHandle(device, cuda_stream);
    cudnnTensorDescriptor_t x_desc, y_desc;
    cudnnFilterDescriptor_t w_desc;
    cudnnConvolutionDescriptor_t conv_desc;
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&x_desc));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&y_desc));
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&w_desc));
    CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_desc));

    const cudnnDataType_t cd_dtype = ToCudnnDataType(dtype);
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        x_desc, CUDNN_TENSOR_NCHW, cd_dtype, static_cast<int>(N),
        static_cast<int>(C_in), static_cast<int>(H), static_cast<int>(W)));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        y_desc, CUDNN_TENSOR_NCHW, cd_dtype, static_cast<int>(N),
        static_cast<int>(C_out), static_cast<int>(out_H),
        static_cast<int>(out_W)));
    CUDNN_CHECK(cudnnSetFilter4dDescriptor(
        w_desc, cd_dtype, CUDNN_TENSOR_NCHW, static_cast<int>(C_out),
        static_cast<int>(C_in_g), static_cast<int>(kH), static_cast<int>(kW)));
    CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
        conv_desc, static_cast<int>(pH), static_cast<int>(pW),
        static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(dH),
        static_cast<int>(dW), CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    CUDNN_CHECK(
        cudnnSetConvolutionGroupCount(conv_desc, static_cast<int>(groups)));
    CUDNN_CHECK(cudnnSetConvolutionMathType(
        conv_desc,
        dtype == DataType::kFLOAT32 ? CUDNN_FMA_MATH : CUDNN_DEFAULT_MATH));

    int returned_cnt = 0;
    cudnnConvolutionFwdAlgoPerf_t perf{};
    CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithm_v7(
        handle, x_desc, w_desc, conv_desc, y_desc, 1, &returned_cnt, &perf));
    size_t ws_bytes = 0;
    CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
        handle, x_desc, w_desc, conv_desc, y_desc, perf.algo, &ws_bytes));
    void *ws = GetWorkspacePtr(0, ws_bytes, device);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionForward(
        handle, &alpha, x_desc, input->DataPtr(), w_desc, weight->DataPtr(),
        conv_desc, perf.algo, ws, ws_bytes, &beta, y_desc, output->DataPtr()));

    CUDNN_CHECK(cudnnDestroyConvolutionDescriptor(conv_desc));
    CUDNN_CHECK(cudnnDestroyFilterDescriptor(w_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(y_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(x_desc));

    if (bias) {
      const int blocks =
          static_cast<int>((total_out + kThreads - 1) / kThreads);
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
    CUDA_CHECK(cudaGetLastError());
    return output;
  }
#endif

  if (groups == C_in) {
    const int blocks = static_cast<int>((total_out + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          DepthwiseConv2dForwardKernel<<<blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              bias ? static_cast<const T *>(bias->DataPtr()) : nullptr,
              static_cast<T *>(output->DataPtr()), total_out, C_in, C_out, H, W,
              out_H, out_W, kH, kW, sH, sW, pH, pW, dH, dW);
        },
        "CUDA DepthwiseConv2dForward");
    CUDA_CHECK(cudaGetLastError());
    return output;
  }

  // Winograd F(2x2, 3x3) fast path for standard 3x3 stride-1 pad-1 convs
  // (FP32 + BF16/FP16 Tensor Cores with FP32 inverse transform)
  if (CanUseWinograd3x3S1P1(algo, dtype, N, C_in, C_out, H, W, out_H, out_W, kH,
                            kW, sH, sW, pH, pW, dH, dW, groups)) {
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          RunWinograd3x3S1P1<T>(
              device, cuda_stream, dtype,
              static_cast<const T *>(input->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              bias ? static_cast<const T *>(bias->DataPtr()) : nullptr,
              static_cast<T *>(output->DataPtr()), N, C_in, C_out, H, W, false);
        },
        "CUDA Winograd3x3Forward");
    CUDA_CHECK(cudaGetLastError());
    return output;
  }

  const int64_t C_out_g = C_out / groups;
  const int64_t K = C_in_g * kH * kW;
  const size_t elem_size = kDataTypeToSize.at(dtype);
  const int64_t M_sp = N * out_HW;
  const bool is_1x1 =
      (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0);

  // Zero-transpose strided batched GEMM fast path for 1x1 convs with large
  // spatial area
  if (algo != Conv2dAlgo::kGemm && algo != Conv2dAlgo::kStridedGemm &&
      groups == 1 && is_1x1 && N > 1 && out_HW >= 256 &&
      (dtype == DataType::kFLOAT32 ||
       (out_HW % 8 == 0 && C_in % 8 == 0 && C_out % 8 == 0))) {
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
    if (bias) {
      const int blocks =
          static_cast<int>((total_out + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            AddConvBiasKernel<<<blocks, kThreads, 0, cuda_stream>>>(
                static_cast<T *>(output->DataPtr()),
                static_cast<const T *>(bias->DataPtr()), total_out, C_out,
                out_HW);
          },
          "CUDA Conv2d 1x1 AddBias");
    }
    CUDA_CHECK(cudaGetLastError());
    return output;
  }

  // Coalesced CNHW Single-GEMM fast path (groups == 1)
  if (algo != Conv2dAlgo::kStridedGemm && groups == 1 && M_sp <= 0x7fffffffLL) {
    if (N == 1) {
      const void *a_ptr = input->DataPtr();
      if (!is_1x1) {
        const int64_t total_col = K * out_HW;
        void *col_ws = GetWorkspacePtr(
            0, static_cast<size_t>(total_col) * elem_size, device);
        const int col_blocks =
            static_cast<int>((total_col + kThreads - 1) / kThreads);
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              Im2ColCNHWKernel<<<col_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(col_ws), total_col, 1, C_in, H, W, kH, kW,
                  pH, pW, sH, sW, dH, dW, out_H, out_W);
            },
            "CUDA Conv2d Im2ColCNHW N1");
        a_ptr = col_ws;
      }
      Gemm(device, GemmParams{
                       .trans_a = GemmTranspose::kNoTranspose,
                       .trans_b = GemmTranspose::kNoTranspose,
                       .m = static_cast<int>(out_HW),
                       .n = static_cast<int>(C_out),
                       .k = static_cast<int>(K),
                       .A = a_ptr,
                       .lda = static_cast<int>(out_HW),
                       .B = weight->DataPtr(),
                       .ldb = static_cast<int>(K),
                       .C = output->DataPtr(),
                       .ldc = static_cast<int>(out_HW),
                       .alpha = 1.0f,
                       .beta = 0.0f,
                       .batch_count = 1,
                       .input_dtype = dtype,
                       .output_dtype = dtype,
                   });
      if (bias) {
        const int blocks =
            static_cast<int>((total_out + kThreads - 1) / kThreads);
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
      CUDA_CHECK(cudaGetLastError());
      return output;
    }

    const int64_t total_col = K * M_sp;
    void *col_cnhw =
        GetWorkspacePtr(0, static_cast<size_t>(total_col) * elem_size, device);
    void *y_cnhw =
        GetWorkspacePtr(1, static_cast<size_t>(total_out) * elem_size, device);

    if (is_1x1) {
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            LaunchTransposeNCHWToCNHW<T>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<T *>(col_cnhw), N, C_in, HW, cuda_stream);
          },
          "CUDA Conv2d 1x1 NCHW->CNHW");
    } else {
      const int col_blocks =
          static_cast<int>((total_col + kThreads - 1) / kThreads);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            Im2ColCNHWKernel<<<col_blocks, kThreads, 0, cuda_stream>>>(
                static_cast<const T *>(input->DataPtr()),
                static_cast<T *>(col_cnhw), total_col, N, C_in, H, W, kH, kW,
                pH, pW, sH, sW, dH, dW, out_H, out_W);
          },
          "CUDA Conv2d Im2ColCNHW");
    }

    Gemm(device, GemmParams{
                     .trans_a = GemmTranspose::kNoTranspose,
                     .trans_b = GemmTranspose::kNoTranspose,
                     .m = static_cast<int>(M_sp),
                     .n = static_cast<int>(C_out),
                     .k = static_cast<int>(K),
                     .A = col_cnhw,
                     .lda = static_cast<int>(M_sp),
                     .B = weight->DataPtr(),
                     .ldb = static_cast<int>(K),
                     .C = y_cnhw,
                     .ldc = static_cast<int>(M_sp),
                     .alpha = 1.0f,
                     .beta = 0.0f,
                     .batch_count = 1,
                     .input_dtype = dtype,
                     .output_dtype = dtype,
                 });

    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          LaunchTransposeCNHWToNCHWBias<T>(
              static_cast<const T *>(y_cnhw),
              bias ? static_cast<const T *>(bias->DataPtr()) : nullptr,
              static_cast<T *>(output->DataPtr()), N, C_out, out_HW,
              cuda_stream);
        },
        "CUDA Conv2d CNHW->NCHW+Bias");
    CUDA_CHECK(cudaGetLastError());
    return output;
  }

  // Fallback for groups > 1 or explicit strided_gemm ablation mode
  if (is_1x1 && groups == 1) {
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
    const int64_t total_col = N * C_in * kH * kW * out_HW;
    void *col_ptr =
        GetWorkspacePtr(0, static_cast<size_t>(total_col) * elem_size, device);
    const int col_blocks =
        static_cast<int>((total_col + kThreads - 1) / kThreads);
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          Im2ColBatchedKernel<<<col_blocks, kThreads, 0, cuda_stream>>>(
              static_cast<const T *>(input->DataPtr()),
              static_cast<T *>(col_ptr), total_col, C_in, H, W, kH, kW, pH, pW,
              sH, sW, dH, dW, out_H, out_W);
        },
        "CUDA Conv2d Im2Col");

    const uint8_t *col_bytes = static_cast<const uint8_t *>(col_ptr);
    const uint8_t *w_bytes = static_cast<const uint8_t *>(weight->DataPtr());
    uint8_t *y_bytes = static_cast<uint8_t *>(output->DataPtr());
    for (int64_t g = 0; g < groups; ++g) {
      Gemm(
          device,
          GemmParams{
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
              .stride_a =
                  N == 1 ? 0LL : static_cast<long long>(groups * K * out_HW),
              .stride_b = 0,
              .stride_c = N == 1 ? 0LL : static_cast<long long>(C_out * out_HW),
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
  CUDA_CHECK(cudaGetLastError());
  return output;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
           std::shared_ptr<Tensor>>
Conv2dBackward(const std::shared_ptr<Tensor> &input,
               const std::shared_ptr<Tensor> &weight,
               const std::shared_ptr<Tensor> &grad_output,
               std::array<int64_t, 2> stride, std::array<int64_t, 2> padding,
               std::array<int64_t, 2> dilation, int64_t groups, bool has_bias) {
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
  const int64_t total_in = N * C_in * HW;
  const int64_t total_out = N * C_out * out_HW;

  const auto device = input->GetDevice();
  infini_train::core::DeviceGuard guard(device);
  const auto dtype = input->Dtype();
  const Conv2dAlgo algo = GetConv2dAlgo();
  DataType grad_w_dtype =
      (dtype == DataType::kFLOAT16 || dtype == DataType::kBFLOAT16)
          ? DataType::kFLOAT32
          : dtype;
#ifdef USE_CUDNN
  if (algo == Conv2dAlgo::kCudnn) {
    grad_w_dtype = dtype;
  }
#endif
  const bool gw_f32 = (grad_w_dtype == DataType::kFLOAT32);

  auto grad_input = std::make_shared<Tensor>(in_dims, dtype, device);
  auto grad_weight = std::make_shared<Tensor>(w_dims, grad_w_dtype, device);
  std::shared_ptr<Tensor> grad_bias =
      has_bias ? std::make_shared<Tensor>(std::vector<int64_t>{C_out},
                                          grad_w_dtype, device)
               : nullptr;
  if (N == 0 || grad_output->NumElements() == 0) {
    if (grad_weight->NumElements() > 0) {
      grad_weight->Fill(0.0f);
    }
    if (grad_bias && grad_bias->NumElements() > 0) {
      grad_bias->Fill(0.0f);
    }
    return {grad_input, grad_weight, grad_bias};
  }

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
          if (gw_f32) {
            Conv2dBiasGradKernel<kThreads, T, float>
                <<<static_cast<int>(C_out), kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(grad_output->DataPtr()),
                    static_cast<float *>(grad_bias->DataPtr()), N, C_out,
                    out_HW);
          } else {
            Conv2dBiasGradKernel<kThreads, T, T>
                <<<static_cast<int>(C_out), kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(grad_output->DataPtr()),
                    static_cast<T *>(grad_bias->DataPtr()), N, C_out, out_HW);
          }
        },
        "CUDA Conv2d BiasGrad");
  }

  if (algo == Conv2dAlgo::kNaive) {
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
              W, out_H, out_W, kH, kW, sH, sW, pH, pW, dH, dW, groups);
          if (gw_f32) {
            NaiveConv2dWeightGradKernel<kThreads, T, float>
                <<<dw_blocks, kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const T *>(grad_output->DataPtr()),
                    static_cast<float *>(grad_weight->DataPtr()), N, C_in,
                    C_out, H, W, out_H, out_W, kH, kW, sH, sW, pH, pW, dH, dW,
                    groups);
          } else {
            NaiveConv2dWeightGradKernel<kThreads, T, T>
                <<<dw_blocks, kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const T *>(grad_output->DataPtr()),
                    static_cast<T *>(grad_weight->DataPtr()), N, C_in, C_out, H,
                    W, out_H, out_W, kH, kW, sH, sW, pH, pW, dH, dW, groups);
          }
        },
        "CUDA NaiveConv2dBackward");
    CUDA_CHECK(cudaGetLastError());
    return {grad_input, grad_weight, grad_bias};
  }

#ifdef USE_CUDNN
  if (algo == Conv2dAlgo::kCudnn) {
    cudnnHandle_t handle = GetCudnnHandle(device, cuda_stream);
    cudnnTensorDescriptor_t x_desc, dy_desc;
    cudnnFilterDescriptor_t w_desc;
    cudnnConvolutionDescriptor_t conv_desc;
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&x_desc));
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&dy_desc));
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&w_desc));
    CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_desc));

    const cudnnDataType_t cd_dtype = ToCudnnDataType(dtype);
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        x_desc, CUDNN_TENSOR_NCHW, cd_dtype, static_cast<int>(N),
        static_cast<int>(C_in), static_cast<int>(H), static_cast<int>(W)));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(
        dy_desc, CUDNN_TENSOR_NCHW, cd_dtype, static_cast<int>(N),
        static_cast<int>(C_out), static_cast<int>(out_H),
        static_cast<int>(out_W)));
    CUDNN_CHECK(cudnnSetFilter4dDescriptor(
        w_desc, cd_dtype, CUDNN_TENSOR_NCHW, static_cast<int>(C_out),
        static_cast<int>(C_in_g), static_cast<int>(kH), static_cast<int>(kW)));
    CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
        conv_desc, static_cast<int>(pH), static_cast<int>(pW),
        static_cast<int>(sH), static_cast<int>(sW), static_cast<int>(dH),
        static_cast<int>(dW), CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    CUDNN_CHECK(
        cudnnSetConvolutionGroupCount(conv_desc, static_cast<int>(groups)));
    CUDNN_CHECK(cudnnSetConvolutionMathType(
        conv_desc,
        dtype == DataType::kFLOAT32 ? CUDNN_FMA_MATH : CUDNN_DEFAULT_MATH));

    int cnt_dx = 0;
    cudnnConvolutionBwdDataAlgoPerf_t perf_dx{};
    CUDNN_CHECK(cudnnGetConvolutionBackwardDataAlgorithm_v7(
        handle, w_desc, dy_desc, conv_desc, x_desc, 1, &cnt_dx, &perf_dx));
    size_t ws_dx = 0;
    CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
        handle, w_desc, dy_desc, conv_desc, x_desc, perf_dx.algo, &ws_dx));

    int cnt_dw = 0;
    cudnnConvolutionBwdFilterAlgoPerf_t perf_dw{};
    CUDNN_CHECK(cudnnGetConvolutionBackwardFilterAlgorithm_v7(
        handle, x_desc, dy_desc, conv_desc, w_desc, 1, &cnt_dw, &perf_dw));
    size_t ws_dw = 0;
    CUDNN_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
        handle, x_desc, dy_desc, conv_desc, w_desc, perf_dw.algo, &ws_dw));

    const size_t ws_bytes = std::max(ws_dx, ws_dw);
    void *ws = GetWorkspacePtr(0, ws_bytes, device);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionBackwardData(
        handle, &alpha, w_desc, weight->DataPtr(), dy_desc,
        grad_output->DataPtr(), conv_desc, perf_dx.algo, ws, ws_bytes, &beta,
        x_desc, grad_input->DataPtr()));
    CUDNN_CHECK(cudnnConvolutionBackwardFilter(
        handle, &alpha, x_desc, input->DataPtr(), dy_desc,
        grad_output->DataPtr(), conv_desc, perf_dw.algo, ws, ws_bytes, &beta,
        w_desc, grad_weight->DataPtr()));

    CUDNN_CHECK(cudnnDestroyConvolutionDescriptor(conv_desc));
    CUDNN_CHECK(cudnnDestroyFilterDescriptor(w_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(dy_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(x_desc));
    CUDA_CHECK(cudaGetLastError());
    return {grad_input, grad_weight, grad_bias};
  }
#endif

  if (groups == C_in) {
    const int dx_blocks =
        static_cast<int>((total_in + kThreads - 1) / kThreads);
    const int64_t total_dw = C_out * kH * kW;
    const int64_t total_per_c = N * out_HW;
    const int64_t splits =
        total_per_c >= 4096 ? std::min<int64_t>(32, (total_per_c + 1023) / 1024)
                            : 1;
    double *partial_dw =
        splits > 1
            ? static_cast<double *>(GetWorkspacePtr(
                  0, static_cast<size_t>(total_dw * splits) * sizeof(double),
                  device))
            : nullptr;
    core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
        dtype,
        [=]<typename T>() {
          DepthwiseConv2dInputGradKernel<<<dx_blocks, kThreads, 0,
                                           cuda_stream>>>(
              static_cast<const T *>(grad_output->DataPtr()),
              static_cast<const T *>(weight->DataPtr()),
              static_cast<T *>(grad_input->DataPtr()), total_in, C_in, C_out, H,
              W, out_H, out_W, kH, kW, sH, sW, pH, pW, dH, dW);
          if (splits > 1) {
            const dim3 grid_dw(static_cast<unsigned int>(total_dw),
                               static_cast<unsigned int>(splits));
            DepthwiseConv2dWeightGradPartialKernel<kThreads>
                <<<grid_dw, kThreads, 0, cuda_stream>>>(
                    static_cast<const T *>(input->DataPtr()),
                    static_cast<const T *>(grad_output->DataPtr()), partial_dw,
                    N, C_in, C_out, H, W, out_H, out_W, kH, kW, sH, sW, pH, pW,
                    dH, dW, splits);
            if (gw_f32) {
              DepthwiseConv2dWeightGradFinalizeKernel<float>
                  <<<static_cast<int>(total_dw), 32, 0, cuda_stream>>>(
                      partial_dw, static_cast<float *>(grad_weight->DataPtr()),
                      total_dw, splits);
            } else {
              DepthwiseConv2dWeightGradFinalizeKernel<T>
                  <<<static_cast<int>(total_dw), 32, 0, cuda_stream>>>(
                      partial_dw, static_cast<T *>(grad_weight->DataPtr()),
                      total_dw, splits);
            }
          } else {
            if (gw_f32) {
              DepthwiseConv2dWeightGradKernel<kThreads, T, float>
                  <<<static_cast<int>(total_dw), kThreads, 0, cuda_stream>>>(
                      static_cast<const T *>(input->DataPtr()),
                      static_cast<const T *>(grad_output->DataPtr()),
                      static_cast<float *>(grad_weight->DataPtr()), N, C_in,
                      C_out, H, W, out_H, out_W, kH, kW, sH, sW, pH, pW, dH,
                      dW);
            } else {
              DepthwiseConv2dWeightGradKernel<kThreads, T, T>
                  <<<static_cast<int>(total_dw), kThreads, 0, cuda_stream>>>(
                      static_cast<const T *>(input->DataPtr()),
                      static_cast<const T *>(grad_output->DataPtr()),
                      static_cast<T *>(grad_weight->DataPtr()), N, C_in, C_out,
                      H, W, out_H, out_W, kH, kW, sH, sW, pH, pW, dH, dW);
            }
          }
        },
        "CUDA DepthwiseConv2dBackward");
    CUDA_CHECK(cudaGetLastError());
    return {grad_input, grad_weight, grad_bias};
  }

  const size_t elem_size = kDataTypeToSize.at(dtype);
  const int64_t M_sp = N * out_HW;
  const bool is_1x1 =
      (kH == 1 && kW == 1 && sH == 1 && sW == 1 && pH == 0 && pW == 0);

  // Coalesced CNHW Single-GEMM (+ Winograd F(2x2, 3x3) dX/dW) fast path for
  // groups=1
  if (algo != Conv2dAlgo::kStridedGemm && groups == 1 && M_sp <= 0x7fffffffLL) {
    const bool use_winograd_dx =
        CanUseWinograd3x3S1P1(algo, dtype, N, C_out, C_in, H, W, out_H, out_W,
                              kH, kW, sH, sW, pH, pW, dH, dW, groups);

    if (use_winograd_dx) {
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            RunWinograd3x3S1P1<T>(
                device, cuda_stream, dtype,
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<const T *>(weight->DataPtr()),
                static_cast<const T *>(nullptr),
                static_cast<T *>(grad_input->DataPtr()), N, C_out, C_in, H, W,
                true);
            if (gw_f32) {
              RunWinograd3x3S1P1WeightGrad<T, float>(
                  device, cuda_stream, dtype,
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<float *>(grad_weight->DataPtr()), N, C_in, C_out,
                  H, W);
            } else {
              RunWinograd3x3S1P1WeightGrad<T, T>(
                  device, cuda_stream, dtype,
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<const T *>(grad_output->DataPtr()),
                  static_cast<T *>(grad_weight->DataPtr()), N, C_in, C_out, H,
                  W);
            }
          },
          "CUDA Winograd3x3Backward");
      CUDA_CHECK(cudaGetLastError());
      return {grad_input, grad_weight, grad_bias};
    }

    const int64_t total_col = K * M_sp;
    const void *col_cnhw = nullptr;
    void *ws0 = nullptr;
    if (is_1x1 && N == 1) {
      col_cnhw = input->DataPtr();
    } else {
      ws0 = GetWorkspacePtr(0, static_cast<size_t>(total_col) * elem_size,
                            device);
      if (is_1x1) {
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              LaunchTransposeNCHWToCNHW<T>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(ws0), N, C_in, HW, cuda_stream);
            },
            "CUDA Conv2dBackward 1x1 NCHW->CNHW");
      } else {
        const int col_blocks =
            static_cast<int>((total_col + kThreads - 1) / kThreads);
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              Im2ColCNHWKernel<<<col_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(input->DataPtr()),
                  static_cast<T *>(ws0), total_col, N, C_in, H, W, kH, kW, pH,
                  pW, sH, sW, dH, dW, out_H, out_W);
            },
            "CUDA Conv2dBackward Im2ColCNHW");
      }
      col_cnhw = ws0;
    }

    const void *dy_cnhw = grad_output->DataPtr();
    if (N > 1) {
      void *ws1 = GetWorkspacePtr(1, static_cast<size_t>(total_out) * elem_size,
                                  device);
      core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
          dtype,
          [=]<typename T>() {
            LaunchTransposeNCHWToCNHW<T>(
                static_cast<const T *>(grad_output->DataPtr()),
                static_cast<T *>(ws1), N, C_out, out_HW, cuda_stream);
          },
          "CUDA Conv2dBackward dY NCHW->CNHW");
      dy_cnhw = ws1;
    }

    // Single-GEMM dW: grad_weight [C_out, K] = dy_cnhw [C_out, M_sp] *
    // col_cnhw^T [M_sp, K]
    Gemm(device, GemmParams{
                     .trans_a = GemmTranspose::kTranspose,
                     .trans_b = GemmTranspose::kNoTranspose,
                     .m = static_cast<int>(K),
                     .n = static_cast<int>(C_out),
                     .k = static_cast<int>(M_sp),
                     .A = col_cnhw,
                     .lda = static_cast<int>(M_sp),
                     .B = dy_cnhw,
                     .ldb = static_cast<int>(M_sp),
                     .C = grad_weight->DataPtr(),
                     .ldc = static_cast<int>(K),
                     .alpha = 1.0f,
                     .beta = 0.0f,
                     .batch_count = 1,
                     .input_dtype = dtype,
                     .output_dtype = grad_w_dtype,
                 });

    const bool use_direct_1x1_dx =
        (algo != Conv2dAlgo::kGemm && is_1x1 && N > 1 && out_HW >= 256 &&
         (dtype == DataType::kFLOAT32 ||
          (out_HW % 8 == 0 && C_in % 8 == 0 && C_out % 8 == 0)));
    if (use_direct_1x1_dx) {
      Gemm(device, GemmParams{
                       .trans_a = GemmTranspose::kNoTranspose,
                       .trans_b = GemmTranspose::kTranspose,
                       .m = static_cast<int>(out_HW),
                       .n = static_cast<int>(C_in),
                       .k = static_cast<int>(C_out),
                       .A = grad_output->DataPtr(),
                       .lda = static_cast<int>(out_HW),
                       .B = weight->DataPtr(),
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
    } else if (is_1x1 && N == 1) {
      Gemm(device, GemmParams{
                       .trans_a = GemmTranspose::kNoTranspose,
                       .trans_b = GemmTranspose::kTranspose,
                       .m = static_cast<int>(out_HW),
                       .n = static_cast<int>(C_in),
                       .k = static_cast<int>(C_out),
                       .A = dy_cnhw,
                       .lda = static_cast<int>(out_HW),
                       .B = weight->DataPtr(),
                       .ldb = static_cast<int>(C_in),
                       .C = grad_input->DataPtr(),
                       .ldc = static_cast<int>(out_HW),
                       .alpha = 1.0f,
                       .beta = 0.0f,
                       .batch_count = 1,
                       .input_dtype = dtype,
                       .output_dtype = dtype,
                   });
    } else {
      // Reuse ws0 for dcol_cnhw since col_cnhw is no longer needed
      void *dcol_cnhw = GetWorkspacePtr(
          0, static_cast<size_t>(total_col) * elem_size, device);
      Gemm(device, GemmParams{
                       .trans_a = GemmTranspose::kNoTranspose,
                       .trans_b = GemmTranspose::kTranspose,
                       .m = static_cast<int>(M_sp),
                       .n = static_cast<int>(K),
                       .k = static_cast<int>(C_out),
                       .A = dy_cnhw,
                       .lda = static_cast<int>(M_sp),
                       .B = weight->DataPtr(),
                       .ldb = static_cast<int>(K),
                       .C = dcol_cnhw,
                       .ldc = static_cast<int>(M_sp),
                       .alpha = 1.0f,
                       .beta = 0.0f,
                       .batch_count = 1,
                       .input_dtype = dtype,
                       .output_dtype = dtype,
                   });
      const int dx_blocks =
          static_cast<int>((total_in + kThreads - 1) / kThreads);
      if (is_1x1) {
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              LaunchTransposeCNHWToNCHWBias<T>(
                  static_cast<const T *>(dcol_cnhw),
                  static_cast<const T *>(nullptr),
                  static_cast<T *>(grad_input->DataPtr()), N, C_in, HW,
                  cuda_stream);
            },
            "CUDA Conv2dBackward 1x1 CNHW->NCHW");
      } else {
        core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
            dtype,
            [=]<typename T>() {
              Col2ImCNHWKernel<<<dx_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const T *>(dcol_cnhw),
                  static_cast<T *>(grad_input->DataPtr()), total_in, N, C_in, H,
                  W, kH, kW, pH, pW, sH, sW, dH, dW, out_H, out_W);
            },
            "CUDA Conv2dBackward Col2ImCNHW");
      }
    }

    CUDA_CHECK(cudaGetLastError());
    return {grad_input, grad_weight, grad_bias};
  }

  // Fallback for groups > 1 or explicit strided_gemm ablation mode
  const size_t grad_w_elem_size = kDataTypeToSize.at(grad_w_dtype);
  const uint8_t *w_bytes = static_cast<const uint8_t *>(weight->DataPtr());
  const uint8_t *dy_bytes =
      static_cast<const uint8_t *>(grad_output->DataPtr());
  uint8_t *dw_bytes = static_cast<uint8_t *>(grad_weight->DataPtr());

  if (is_1x1 && groups == 1) {
    Gemm(device,
         GemmParams{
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
             .stride_a = N == 1 ? 0LL : static_cast<long long>(C_out * out_HW),
             .stride_b = 0,
             .stride_c = N == 1 ? 0LL : static_cast<long long>(C_in * HW),
             .input_dtype = dtype,
             .output_dtype = dtype,
         });

    const uint8_t *x_bytes = static_cast<const uint8_t *>(input->DataPtr());
    const int64_t num_w = C_out * C_in;
    const int64_t max_chunk = std::max<int64_t>(
        1, (128LL * 1024 * 1024) /
               std::max<int64_t>(
                   1, num_w * static_cast<int64_t>(grad_w_elem_size)));
    const int64_t chunk_cap = std::min<int64_t>(N, max_chunk);
    void *dw_ws =
        chunk_cap > 1
            ? GetWorkspacePtr(
                  0, static_cast<size_t>(chunk_cap * num_w) * grad_w_elem_size,
                  device)
            : nullptr;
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
                         .output_dtype = grad_w_dtype,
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
                         .C = dw_ws,
                         .ldc = static_cast<int>(C_in),
                         .alpha = 1.0f,
                         .beta = 0.0f,
                         .batch_count = static_cast<int>(cur_chunk),
                         .stride_a = static_cast<long long>(C_in * HW),
                         .stride_b = static_cast<long long>(C_out * out_HW),
                         .stride_c = static_cast<long long>(num_w),
                         .input_dtype = dtype,
                         .output_dtype = grad_w_dtype,
                     });
        const bool accumulate = (start > 0);
        if (gw_f32) {
          ReduceDwBatchSumKernel<float, float>
              <<<w_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const float *>(dw_ws),
                  static_cast<float *>(grad_weight->DataPtr()), cur_chunk,
                  num_w, accumulate);
        } else {
          core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
              dtype,
              [=]<typename T>() {
                ReduceDwBatchSumKernel<T, T>
                    <<<w_blocks, kThreads, 0, cuda_stream>>>(
                        static_cast<const T *>(dw_ws),
                        static_cast<T *>(grad_weight->DataPtr()), cur_chunk,
                        num_w, accumulate);
              },
              "CUDA Conv2d DwReduce1x1");
        }
      }
    }
    CUDA_CHECK(cudaGetLastError());
    return {grad_input, grad_weight, grad_bias};
  }

  const int64_t total_col = N * C_in * kH * kW * out_HW;
  const size_t col_bytes_sz = static_cast<size_t>(total_col) * elem_size;
  const size_t col_aligned = ((col_bytes_sz + 255) / 256) * 256;
  const int64_t num_w_g = C_out_g * K;
  const int64_t max_chunk_g = std::max<int64_t>(
      1, (128LL * 1024 * 1024) /
             std::max<int64_t>(
                 1, num_w_g * static_cast<int64_t>(grad_w_elem_size)));
  const int64_t chunk_cap_g = std::min<int64_t>(N, max_chunk_g);
  const size_t dw_ws_bytes =
      chunk_cap_g > 1
          ? static_cast<size_t>(chunk_cap_g * num_w_g) * grad_w_elem_size
          : 0;

  auto *ws0_bytes = static_cast<uint8_t *>(
      GetWorkspacePtr(0, col_aligned + col_bytes_sz, device));
  void *col_ptr = ws0_bytes;
  void *dcol_ptr = ws0_bytes + col_aligned;
  void *dw_ws_g =
      dw_ws_bytes > 0 ? GetWorkspacePtr(1, dw_ws_bytes, device) : nullptr;

  const int col_blocks =
      static_cast<int>((total_col + kThreads - 1) / kThreads);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        Im2ColBatchedKernel<<<col_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(input->DataPtr()), static_cast<T *>(col_ptr),
            total_col, C_in, H, W, kH, kW, pH, pW, sH, sW, dH, dW, out_H,
            out_W);
      },
      "CUDA Conv2dBackward Im2Col");

  const uint8_t *col_bytes = static_cast<const uint8_t *>(col_ptr);
  uint8_t *dcol_bytes = static_cast<uint8_t *>(dcol_ptr);
  const int wg_blocks = static_cast<int>((num_w_g + kThreads - 1) / kThreads);

  for (int64_t g = 0; g < groups; ++g) {
    Gemm(device,
         GemmParams{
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
             .stride_a = N == 1 ? 0LL : static_cast<long long>(C_out * out_HW),
             .stride_b = 0,
             .stride_c =
                 N == 1 ? 0LL : static_cast<long long>(groups * K * out_HW),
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
                 .C = dw_bytes + g * C_out_g * K * grad_w_elem_size,
                 .ldc = static_cast<int>(K),
                 .alpha = 1.0f,
                 .beta = start == 0 ? 0.0f : 1.0f,
                 .batch_count = 1,
                 .input_dtype = dtype,
                 .output_dtype = grad_w_dtype,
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
                 .C = dw_ws_g,
                 .ldc = static_cast<int>(K),
                 .alpha = 1.0f,
                 .beta = 0.0f,
                 .batch_count = static_cast<int>(cur_chunk),
                 .stride_a = static_cast<long long>(groups * K * out_HW),
                 .stride_b = static_cast<long long>(C_out * out_HW),
                 .stride_c = static_cast<long long>(num_w_g),
                 .input_dtype = dtype,
                 .output_dtype = grad_w_dtype,
             });
        const bool accumulate = (start > 0);
        const int64_t gw_offset = g * C_out_g * K;
        if (gw_f32) {
          ReduceDwBatchSumKernel<float, float>
              <<<wg_blocks, kThreads, 0, cuda_stream>>>(
                  static_cast<const float *>(dw_ws_g),
                  static_cast<float *>(grad_weight->DataPtr()) + gw_offset,
                  cur_chunk, num_w_g, accumulate);
        } else {
          core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
              dtype,
              [=]<typename T>() {
                ReduceDwBatchSumKernel<T, T>
                    <<<wg_blocks, kThreads, 0, cuda_stream>>>(
                        static_cast<const T *>(dw_ws_g),
                        static_cast<T *>(grad_weight->DataPtr()) + gw_offset,
                        cur_chunk, num_w_g, accumulate);
              },
              "CUDA Conv2d DwReduce");
        }
      }
    }
  }

  const int dx_blocks = static_cast<int>((total_in + kThreads - 1) / kThreads);
  core::cuda::DispatchCudaFunc<INFINI_ALL_FLOATING_TYPES>(
      dtype,
      [=]<typename T>() {
        Col2ImBatchedKernel<<<dx_blocks, kThreads, 0, cuda_stream>>>(
            static_cast<const T *>(dcol_ptr),
            static_cast<T *>(grad_input->DataPtr()), total_in, C_in, H, W, kH,
            kW, pH, pW, sH, sW, dH, dW, out_H, out_W);
      },
      "CUDA Conv2dBackward Col2Im");

  CUDA_CHECK(cudaGetLastError());
  return {grad_input, grad_weight, grad_bias};
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_CONV2D_KERNEL(kernel_name)                        \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, kernel_name, \
                  infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_CONV2D_KERNEL(Conv2dForward)
REGISTER_CUDA_CONV2D_KERNEL(Conv2dBackward)

#undef REGISTER_CUDA_CONV2D_KERNEL
