#include "infini_train/include/autograd/normalization.h"

#include <tuple>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::autograd {

std::vector<std::shared_ptr<Tensor>> LayerNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];

  auto device = input->GetDevice().type();
  auto [output, mean, rstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "LayerNormForward"}, input, weight, bias, eps_);
  return {output, mean, rstd};
}

void LayerNorm::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3);
  const auto &input = input_tensors[0];
  const auto &weight = input_tensors[1];
  const auto &bias = input_tensors[2];
  const auto &mean = output_tensors[1];
  const auto &rstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({mean, rstd});
  ctx_.SaveForBackward({input, weight, bias, mean, rstd});
}

std::vector<std::shared_ptr<Tensor>> LayerNorm::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  CHECK_EQ(saved_tensors.size(), 5);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const auto &bias = saved_tensors[2];
  const auto &mean = saved_tensors[3];
  const auto &rstd = saved_tensors[4];
  CHECK_GE(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  auto device = input->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "LayerNormBackward"}, input, weight, bias, mean, rstd,
              grad_output);
  return {grad_input, grad_weight, grad_bias};
}

BatchNorm2d::BatchNorm2d(std::shared_ptr<Tensor> running_mean,
                         std::shared_ptr<Tensor> running_var,
                         std::shared_ptr<Tensor> num_batches_tracked,
                         bool training, float eps, float momentum,
                         BnActivation activation, bool affine)
    : Function(kType),
      running_mean_(std::move(running_mean)),
      running_var_(std::move(running_var)),
      num_batches_tracked_(std::move(num_batches_tracked)),
      training_(training),
      eps_(eps),
      momentum_(momentum),
      activation_(activation),
      affine_(affine) {}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  if (affine_) {
    CHECK_EQ(input_tensors.size(), 3);
  } else {
    CHECK_EQ(input_tensors.size(), 1);
  }
  const auto input = EnsureContiguous(input_tensors[0]);
  const std::shared_ptr<Tensor> weight =
      affine_ ? EnsureContiguous(input_tensors[1]) : nullptr;
  const std::shared_ptr<Tensor> bias =
      affine_ ? EnsureContiguous(input_tensors[2]) : nullptr;

  auto device = input->GetDevice().type();
  auto [output, save_mean, save_invstd] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dForward"}, input, weight, bias,
              running_mean_, running_var_, num_batches_tracked_, training_,
              eps_, momentum_, static_cast<int>(activation_));
  return {output, save_mean, save_invstd};
}

void BatchNorm2d::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  CHECK_EQ(output_tensors.size(), 3);
  const auto input = EnsureContiguous(input_tensors[0]);
  const std::shared_ptr<Tensor> weight =
      affine_ ? EnsureContiguous(input_tensors[1]) : nullptr;
  const std::shared_ptr<Tensor> bias =
      affine_ ? EnsureContiguous(input_tensors[2]) : nullptr;
  orig_weight_dtype_ = weight ? weight->Dtype() : DataType::kFLOAT32;
  const auto &save_mean = output_tensors[1];
  const auto &save_invstd = output_tensors[2];
  ctx_.MarkNonDifferentiable({save_mean, save_invstd});
  if (activation_ != BnActivation::kNone) {
    ctx_.SaveForBackward({input, weight, bias, save_mean, save_invstd});
  } else {
    ctx_.SaveForBackward({input, weight, save_mean, save_invstd});
  }
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  auto saved_tensors = ctx_.GetSavedTensors();
  const bool has_bias_saved = (activation_ != BnActivation::kNone);
  CHECK_EQ(saved_tensors.size(), has_bias_saved ? 5u : 4u);
  CHECK_GE(grad_outputs.size(), 1);
  const auto &input = saved_tensors[0];
  const auto &weight = saved_tensors[1];
  const std::shared_ptr<Tensor> bias =
      has_bias_saved ? saved_tensors[2] : nullptr;
  const auto &save_mean = saved_tensors[has_bias_saved ? 3 : 2];
  const auto &save_invstd = saved_tensors[has_bias_saved ? 4 : 3];
  auto grad_output = EnsureContiguous(grad_outputs[0]);
  if (grad_output->Dtype() != input->Dtype()) {
    grad_output = std::make_shared<Tensor>(grad_output->To(input->Dtype()));
  }

  auto device = input->GetDevice().type();
  auto [grad_input, grad_weight, grad_bias] =
      Dispatcher::Instance()
          .Call<std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>,
                           std::shared_ptr<Tensor>>>(
              {device, "BatchNorm2dBackward"}, input, weight, bias, save_mean,
              save_invstd, grad_output, training_,
              static_cast<int>(activation_), affine_);
  if (affine_) {
    if (grad_weight && grad_weight->Dtype() != orig_weight_dtype_) {
      grad_weight =
          std::make_shared<Tensor>(grad_weight->To(orig_weight_dtype_));
    }
    if (grad_bias && grad_bias->Dtype() != orig_weight_dtype_) {
      grad_bias = std::make_shared<Tensor>(grad_bias->To(orig_weight_dtype_));
    }
    return {grad_input, grad_weight, grad_bias};
  }
  return {grad_input};
}
}  // namespace infini_train::autograd
