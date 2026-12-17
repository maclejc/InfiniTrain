#include "infini_train/include/nn/modules/pooling.h"

#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/pooling.h"

namespace infini_train::nn {

MaxPool2d::MaxPool2d(int64_t kernel_size, int64_t stride, int64_t padding)
    : MaxPool2d({kernel_size, kernel_size},
                {stride > 0 ? stride : kernel_size,
                 stride > 0 ? stride : kernel_size},
                {padding, padding}) {}

MaxPool2d::MaxPool2d(std::array<int64_t, 2> kernel_size,
                     std::array<int64_t, 2> stride,
                     std::array<int64_t, 2> padding)
    : CloneableModule(kType),
      kernel_size_(kernel_size),
      stride_({stride[0] > 0 ? stride[0] : kernel_size[0],
               stride[1] > 0 ? stride[1] : kernel_size[1]}),
      padding_(padding) {
  CHECK_GT(kernel_size_[0], 0);
  CHECK_GT(kernel_size_[1], 0);
  CHECK_GT(stride_[0], 0);
  CHECK_GT(stride_[1], 0);
  CHECK_GE(padding_[0], 0);
  CHECK_GE(padding_[1], 0);
  CHECK_LE(padding_[0], kernel_size_[0] / 2)
      << "pad should be at most half of effective kernel size";
  CHECK_LE(padding_[1], kernel_size_[1] / 2)
      << "pad should be at most half of effective kernel size";
}

std::vector<std::shared_ptr<Tensor>> MaxPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  auto outputs =
      std::make_shared<autograd::MaxPool2d>(kernel_size_, stride_, padding_)
          ->Apply(input_tensors);
  return {outputs[0]};
}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(int64_t output_size)
    : AdaptiveAvgPool2d({output_size, output_size}) {}

AdaptiveAvgPool2d::AdaptiveAvgPool2d(std::array<int64_t, 2> output_size)
    : CloneableModule(kType), output_size_(output_size) {
  CHECK_GT(output_size_[0], 0);
  CHECK_GT(output_size_[1], 0);
}

std::vector<std::shared_ptr<Tensor>> AdaptiveAvgPool2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  return std::make_shared<autograd::AdaptiveAvgPool2d>(output_size_)
      ->Apply(input_tensors);
}

}  // namespace infini_train::nn
