#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/datatype.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::autograd {

class Conv2d : public Function {
 public:
  static constexpr char kType[] = "Conv2dFunction";

  Conv2d(std::array<int64_t, 2> stride, std::array<int64_t, 2> padding,
         std::array<int64_t, 2> dilation, int64_t groups,
         DataType orig_input_dtype = DataType::kFLOAT32,
         DataType orig_weight_dtype = DataType::kFLOAT32);

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
  void SetupContext(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors,
      const std::vector<std::shared_ptr<Tensor>> &output_tensors) override;
  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override;

 private:
  const std::array<int64_t, 2> stride_;
  const std::array<int64_t, 2> padding_;
  const std::array<int64_t, 2> dilation_;
  const int64_t groups_ = 1;
  const DataType orig_input_dtype_ = DataType::kFLOAT32;
  const DataType orig_weight_dtype_ = DataType::kFLOAT32;
  bool has_bias_ = false;
};

}  // namespace infini_train::autograd
