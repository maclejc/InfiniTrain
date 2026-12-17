#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cpu {
namespace {

std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input_arg,
                                     std::function<float(float)> unary_fn) {
  const DataType orig_dtype = input_arg->Dtype();
  const bool is_low_prec =
      (orig_dtype == DataType::kFLOAT16 || orig_dtype == DataType::kBFLOAT16);
  auto input = is_low_prec
                   ? std::make_shared<Tensor>(input_arg->To(DataType::kFLOAT32))
                   : input_arg;
  auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32);
  for (int64_t idx = 0; idx < output->NumElements(); ++idx) {
    static_cast<float *>(output->DataPtr())[idx] =
        unary_fn(static_cast<float *>(input->DataPtr())[idx]);
  }
  if (is_low_prec) {
    return std::make_shared<Tensor>(output->To(orig_dtype));
  }
  return output;
}

std::shared_ptr<Tensor> UnaryBackward(
    const std::shared_ptr<Tensor> &grad_output_arg,
    const std::shared_ptr<Tensor> &a_arg,
    std::function<float(float)> unary_fn) {
  const DataType grad_dtype = grad_output_arg->Dtype();
  const DataType a_dtype = a_arg ? a_arg->Dtype() : grad_dtype;
  const DataType promoted_type = PromoteDataTypes(grad_dtype, a_dtype);
  auto grad_output =
      grad_dtype == DataType::kFLOAT32
          ? grad_output_arg
          : std::make_shared<Tensor>(grad_output_arg->To(DataType::kFLOAT32));
  auto a = (a_arg && a_arg->Dtype() != DataType::kFLOAT32)
               ? std::make_shared<Tensor>(a_arg->To(DataType::kFLOAT32))
               : a_arg;
  auto grad_input =
      std::make_shared<Tensor>(grad_output->Dims(), DataType::kFLOAT32);
  for (int idx = 0; idx < grad_input->NumElements(); ++idx) {
    const float x = a ? static_cast<float *>(a->DataPtr())[idx] : 0.0f;
    const float grad = static_cast<float *>(grad_output->DataPtr())[idx];
    static_cast<float *>(grad_input->DataPtr())[idx] = grad * unary_fn(x);
  }
  if (promoted_type == DataType::kFLOAT16 ||
      promoted_type == DataType::kBFLOAT16) {
    return std::make_shared<Tensor>(grad_input->To(promoted_type));
  }
  return grad_input;
}

std::shared_ptr<Tensor> BinaryForward(
    const std::shared_ptr<Tensor> &a_arg, const std::shared_ptr<Tensor> &b_arg,
    std::function<float(float, float)> binary_fn) {
  const DataType a_dtype = a_arg->Dtype();
  const DataType b_dtype = b_arg->Dtype();
  const DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);
  const bool has_low_prec =
      (a_dtype == DataType::kFLOAT16 || a_dtype == DataType::kBFLOAT16 ||
       b_dtype == DataType::kFLOAT16 || b_dtype == DataType::kBFLOAT16);
  if (!has_low_prec) {
    CHECK(a_dtype == b_dtype);
  }
  CHECK(a_arg->NumElements() >= b_arg->NumElements() &&
        a_arg->NumElements() % b_arg->NumElements() == 0);
  auto a = (a_dtype != DataType::kFLOAT32 && has_low_prec)
               ? std::make_shared<Tensor>(a_arg->To(DataType::kFLOAT32))
               : a_arg;
  auto b = (b_dtype != DataType::kFLOAT32 && has_low_prec)
               ? std::make_shared<Tensor>(b_arg->To(DataType::kFLOAT32))
               : b_arg;
  auto out_dims = a->Dims();
  auto output = std::make_shared<Tensor>(out_dims, DataType::kFLOAT32);
  int64_t num_elements = output->NumElements();

  auto out_strides = ComputeStrides(out_dims);
  auto b_strides = ComputeStrides(b->Dims());

  int ndim = out_dims.size();
  std::vector<int64_t> b_padded_dims = b->Dims();
  b_padded_dims.insert(b_padded_dims.begin(), ndim - b_padded_dims.size(), 1);
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);

  float *out_ptr = static_cast<float *>(output->DataPtr());
  const float *a_ptr = static_cast<float *>(a->DataPtr());
  const float *b_ptr = static_cast<float *>(b->DataPtr());

  for (int64_t idx = 0; idx < num_elements; ++idx) {
    int64_t tmp = idx, b_offset = 0;
    for (int i = 0; i < ndim; ++i) {
      int64_t index = tmp / out_strides[i];
      tmp %= out_strides[i];
      b_offset += (b_padded_dims[i] == 1 ? 0 : index) * b_strides[i];
    }
    out_ptr[idx] = binary_fn(a_ptr[idx], b_ptr[b_offset]);
  }

  if (promoted_type == DataType::kFLOAT16 ||
      promoted_type == DataType::kBFLOAT16) {
    return std::make_shared<Tensor>(output->To(promoted_type));
  }
  return output;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> BinaryBackward(
    const std::shared_ptr<Tensor> &grad_output_arg,
    const std::shared_ptr<Tensor> &a_arg, const std::shared_ptr<Tensor> &b_arg,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
    std::function<float(float, float)> fn_a,
    std::function<float(float, float)> fn_b) {
  CHECK(a_dims.size() >= b_dims.size());

  const DataType grad_dtype = grad_output_arg->Dtype();
  const DataType a_dtype = a_arg ? a_arg->Dtype() : grad_dtype;
  const DataType b_dtype = b_arg ? b_arg->Dtype() : grad_dtype;
  const DataType promoted_type = PromoteDataTypes(a_dtype, b_dtype);
  auto grad_output =
      grad_dtype == DataType::kFLOAT32
          ? grad_output_arg
          : std::make_shared<Tensor>(grad_output_arg->To(DataType::kFLOAT32));
  auto a = (a_arg && a_arg->Dtype() != DataType::kFLOAT32)
               ? std::make_shared<Tensor>(a_arg->To(DataType::kFLOAT32))
               : a_arg;
  auto b = (b_arg && b_arg->Dtype() != DataType::kFLOAT32)
               ? std::make_shared<Tensor>(b_arg->To(DataType::kFLOAT32))
               : b_arg;

  const int64_t a_num_elements = std::accumulate(
      a_dims.begin(), a_dims.end(), 1LL, std::multiplies<int64_t>());
  const int64_t b_num_elements = std::accumulate(
      b_dims.begin(), b_dims.end(), 1LL, std::multiplies<int64_t>());

  CHECK(a_num_elements == grad_output->NumElements());
  if (a) {
    CHECK_EQ(a_num_elements, a->NumElements());
  }
  if (b) {
    CHECK_EQ(b_num_elements, b->NumElements());
  }

  auto grad_a = std::make_shared<Tensor>(a_dims, DataType::kFLOAT32);
  auto grad_b = std::make_shared<Tensor>(b_dims, DataType::kFLOAT32);
  grad_a->Fill(0.0);
  grad_b->Fill(0.0);

  int ndim = a_dims.size();
  auto out_strides = ComputeStrides(a_dims);
  auto b_strides = ComputeStrides(b_dims);
  std::vector<int64_t> b_padded_dims = b_dims;
  b_padded_dims.insert(b_padded_dims.begin(), ndim - b_dims.size(), 1);
  b_strides.insert(b_strides.begin(), ndim - b_strides.size(), 0);

  for (int64_t idx = 0; idx < a_num_elements; ++idx) {
    int64_t tmp = idx, b_offset = 0;
    for (size_t i = 0; i < ndim; ++i) {
      int64_t index = tmp / out_strides[i];
      tmp %= out_strides[i];
      b_offset += (b_padded_dims[i] == 1 ? 0 : index) * b_strides[i];
    }

    const float x = a ? static_cast<const float *>(a->DataPtr())[idx] : 0.0f;
    const float y =
        b ? static_cast<const float *>(b->DataPtr())[b_offset] : 0.0f;
    const float grad = static_cast<const float *>(grad_output->DataPtr())[idx];

    static_cast<float *>(grad_a->DataPtr())[idx] = grad * fn_a(x, y);
    static_cast<float *>(grad_b->DataPtr())[b_offset] += grad * fn_b(x, y);
  }
  if (promoted_type == DataType::kFLOAT16 ||
      promoted_type == DataType::kBFLOAT16) {
    return {std::make_shared<Tensor>(grad_a->To(promoted_type)),
            std::make_shared<Tensor>(grad_b->To(promoted_type))};
  }
  return {grad_a, grad_b};
}
}  // namespace

std::shared_ptr<Tensor> NegForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return -x; });
}

std::shared_ptr<Tensor> NegBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  return UnaryBackward(grad_output, nullptr, [](float) { return -1.0f; });
}

std::shared_ptr<Tensor> ReciprocalForward(
    const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return 1.0f / x; });
}

std::shared_ptr<Tensor> ReciprocalBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input,
                       [](float x) { return -1.0f / (x * x); });
}

std::shared_ptr<Tensor> SinForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return sinf(x); });
}

std::shared_ptr<Tensor> SinBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input, [](float x) { return cosf(x); });
}

std::shared_ptr<Tensor> CosForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return cosf(x); });
}

std::shared_ptr<Tensor> CosBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input, [](float x) { return -sinf(x); });
}

std::shared_ptr<Tensor> TanhForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return tanhf(x); });
}

std::shared_ptr<Tensor> TanhBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &output) {
  return UnaryBackward(grad_output, output,
                       [](float x) { return 1.0 - x * x; });
}

std::shared_ptr<Tensor> PowForward(const std::shared_ptr<Tensor> &input,
                                   float scalar, bool scalar_is_base) {
  if (scalar_is_base) {
    return UnaryForward(input, [scalar](float x) { return powf(scalar, x); });
  } else {
    return UnaryForward(input, [scalar](float x) { return powf(x, scalar); });
  }
}

std::shared_ptr<Tensor> PowBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input,
                                    float scalar, bool scalar_is_base) {
  if (scalar_is_base) {
    return UnaryBackward(grad_output, input, [scalar](float x) {
      return std::log(scalar) * powf(scalar, x);
    });
  } else {
    return UnaryBackward(grad_output, input, [scalar](float x) {
      return scalar * powf(x, scalar - 1.0f);
    });
  }
}

std::shared_ptr<Tensor> RsqrtForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return 1.0f / std::sqrt(x); });
}

std::shared_ptr<Tensor> RsqrtBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input,
                       [](float x) { return -0.5f / (x * std::sqrt(x)); });
}

std::shared_ptr<Tensor> ExpForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return std::exp(x); });
}

std::shared_ptr<Tensor> ExpBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &output) {
  return UnaryBackward(grad_output, output, [](float y) { return y; });
}

std::shared_ptr<Tensor> LogForward(const std::shared_ptr<Tensor> &input) {
  return UnaryForward(input, [](float x) { return std::log(x); });
}

std::shared_ptr<Tensor> LogBackward(const std::shared_ptr<Tensor> &grad_output,
                                    const std::shared_ptr<Tensor> &input) {
  return UnaryBackward(grad_output, input, [](float x) { return 1.0f / x; });
}

std::shared_ptr<Tensor> EqualsForward(const std::shared_ptr<Tensor> &a,
                                      const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b,
                       [](float x, float y) { return (x == y) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> EqualsScalarForward(const std::shared_ptr<Tensor> &a,
                                            float scalar) {
  return UnaryForward(a,
                      [scalar](float x) { return x == scalar ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> LtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b,
                       [](float x, float y) { return x < y ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> LtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(a,
                      [scalar](float x) { return (x < scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> LeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b,
                       [](float x, float y) { return (x <= y) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> LeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(
      a, [scalar](float x) { return (x <= scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> GtForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b,
                       [](float x, float y) { return x > y ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> GtScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(a,
                      [scalar](float x) { return (x > scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> GeForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b,
                       [](float x, float y) { return (x >= y) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> GeScalarForward(const std::shared_ptr<Tensor> &a,
                                        float scalar) {
  return UnaryForward(
      a, [scalar](float x) { return (x >= scalar) ? 1.0f : 0.0f; });
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor> &a,
                                  const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) {
    return (x != 0.0f || y != 0.0f) ? 1.0f : 0.0f;
  });
}

std::shared_ptr<Tensor> AndForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) {
    return (x != 0.0f && y != 0.0f) ? 1.0f : 0.0f;
  });
}

std::shared_ptr<Tensor> AddForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) { return x + y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  return BinaryBackward(
      grad_output, nullptr, nullptr, a_dims, b_dims,
      [](float, float) { return 1.0f; }, [](float, float) { return 1.0f; });
}

std::shared_ptr<Tensor> AddScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  return UnaryForward(a, [scalar](float x) { return x + scalar; });
}

std::shared_ptr<Tensor> AddScalarBackward(
    const std::shared_ptr<Tensor> &grad_output) {
  return UnaryBackward(grad_output, nullptr, [](float) { return 1.0f; });
}

std::shared_ptr<Tensor> SubForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) { return x - y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> SubBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims) {
  return BinaryBackward(
      grad_output, nullptr, nullptr, a_dims, b_dims,
      [](float, float) { return 1.f; }, [](float, float) { return -1.f; });
}

std::shared_ptr<Tensor> MulForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) { return x * y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MulBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  return BinaryBackward(
      grad_output, a, b, a->Dims(), b->Dims(), [](float, float y) { return y; },
      [](float x, float) { return x; });
}

std::shared_ptr<Tensor> MulScalarForward(const std::shared_ptr<Tensor> &a,
                                         float scalar) {
  return UnaryForward(a, [scalar](float x) { return x * scalar; });
}

std::shared_ptr<Tensor> MulScalarBackward(
    const std::shared_ptr<Tensor> &grad_output, float scalar) {
  return UnaryBackward(grad_output, nullptr,
                       [scalar](float) { return scalar; });
}

std::shared_ptr<Tensor> DivForward(const std::shared_ptr<Tensor> &a,
                                   const std::shared_ptr<Tensor> &b) {
  return BinaryForward(a, b, [](float x, float y) { return x / y; });
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DivBackward(
    const std::shared_ptr<Tensor> &grad_output,
    const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
  return BinaryBackward(
      grad_output, a, b, a->Dims(), b->Dims(),
      [](float, float y) { return 1 / y; },
      [](float x, float y) { return -x / (y * y); });
}

}  // namespace infini_train::kernels::cpu

#define REGISTER_CPU_ELEMENTWISE_KERNEL(kernel_name)                   \
  REGISTER_KERNEL(infini_train::Device::DeviceType::kCPU, kernel_name, \
                  infini_train::kernels::cpu::kernel_name)

REGISTER_CPU_ELEMENTWISE_KERNEL(NegForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(NegBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ReciprocalForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ReciprocalBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SinForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SinBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(CosForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(CosBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(TanhForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(TanhBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(PowForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(PowBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(RsqrtForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(RsqrtBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ExpForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(ExpBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LogForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LogBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(EqualsForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(EqualsScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LtForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LtScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LeForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(LeScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GtForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GtScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GeForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(GeScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(OrForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AndForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(AddScalarBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SubForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(SubBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulScalarForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(MulScalarBackward)
REGISTER_CPU_ELEMENTWISE_KERNEL(DivForward)
REGISTER_CPU_ELEMENTWISE_KERNEL(DivBackward)

#undef REGISTER_CPU_ELEMENTWISE_KERNEL
