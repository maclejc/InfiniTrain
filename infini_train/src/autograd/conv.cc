#include "infini_train/include/autograd/conv.h"

#include <tuple>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

Conv2d::Conv2d(std::array<int64_t, 2> stride, std::array<int64_t, 2> padding,
               std::array<int64_t, 2> dilation, int64_t groups)
    : Function(kType),
      stride_(stride),
      padding_(padding),
      dilation_(dilation),
      groups_(groups) {}

std::vector<std::shared_ptr<Tensor>> Conv2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK(input_tensors.size() == 2 || input_tensors.size() == 3);
  const auto input = EnsureContiguous(input_tensors[0]);
  const auto weight = EnsureContiguous(input_tensors[1]);
  const std::shared_ptr<Tensor> bias =
      input_tensors.size() == 3 ? EnsureContiguous(input_tensors[2]) : nullptr;

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "Conv2dForward"}, input, weight, bias, stride_, padding_,
      dilation_, groups_)};
}

void Conv2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  has_bias_ = input_tensors.size() == 3 && input_tensors[2] != nullptr;
  const auto input = EnsureContiguous(input_tensors[0]);
  const auto weight = EnsureContiguous(input_tensors[1]);
  ctx_.SaveForBackward({input, weight});
}

std::vector<std::shared_ptr<Tensor>> Conv2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 2);
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  auto grad_output = EnsureContiguous(grad_outputs[0]);

  if (grad_output->Dtype() != input->Dtype()) {
    grad_output = std::make_shared<Tensor>(grad_output->To(input->Dtype()));
  }

  auto device = input->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "Conv2dBackward"}, input, weight, grad_output, stride_,
              padding_, dilation_, groups_, has_bias_);

  if (ctx_.forward_autocast_context().enabled) {
    if (grad_input && grad_input->Dtype() != DataType::kFLOAT32) {
      grad_input = std::make_shared<Tensor>(grad_input->To(DataType::kFLOAT32));
    }
    if (grad_weight && grad_weight->Dtype() != DataType::kFLOAT32) {
      grad_weight =
          std::make_shared<Tensor>(grad_weight->To(DataType::kFLOAT32));
    }
    if (grad_bias && grad_bias->Dtype() != DataType::kFLOAT32) {
      grad_bias = std::make_shared<Tensor>(grad_bias->To(DataType::kFLOAT32));
    }
  }

  if (has_bias_) {
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input, grad_weight};
}

}  // namespace infini_train::autograd
