#include "infini_train/include/nn/modules/normalization.h"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/activations.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/tensor.h"

namespace infini_train::nn {
LayerNorm::LayerNorm(const std::vector<int64_t> &normalized_shape, float eps,
                     Device device)
    : CloneableModule(kType), eps_(eps) {
  device_ = device;

  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(normalized_shape, DataType::kFLOAT32, device_)
          ->RequiresGrad();
  parameters_[kParamBiasName] =
      std::make_shared<Tensor>(normalized_shape, DataType::kFLOAT32, device_)
          ->RequiresGrad();
  if (parallel::global::GetSequenceParallelEnabled()) {
    parameters_[kParamWeightName]->set_sequence_parallel(true);
    parameters_[kParamBiasName]->set_sequence_parallel(true);
  }
  ResetParameters();
}

std::vector<std::shared_ptr<Tensor>> LayerNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  auto outputs = std::make_shared<autograd::LayerNorm>(eps_)->Apply(
      {input_tensors[0], parameters_[kParamWeightName],
       parameters_[kParamBiasName]});
  return {outputs[0]};
}

void LayerNorm::ResetParameters() {
  init::Ones(parameters_[kParamWeightName]);
  init::Zeros(parameters_[kParamBiasName]);
}

RMSNorm::RMSNorm(int64_t dim, float eps, Device device)
    : CloneableModule(kType), eps_(eps) {
  parameters_[kParamWeightName] =
      std::make_shared<Tensor>(std::vector<int64_t>{dim}, DataType::kFLOAT32,
                               device)
          ->RequiresGrad();
  if (parallel::global::GetSequenceParallelEnabled()) {
    parameters_[kParamWeightName]->set_sequence_parallel(true);
  }
  nn::init::Ones(parameters_[kParamWeightName]);
}

std::vector<std::shared_ptr<Tensor>> RMSNorm::Forward(
    const std::vector<std::shared_ptr<Tensor>> &x) {
  // broadcasted Mul([4, 64, 2048] * [4, 64, 1])
  auto norm =
      x[0] *
      function::Rsqrt(function::Mean(function::Pow(x[0], 2), -1, true) + eps_);
  return {norm * parameters_[kParamWeightName]};
}

BatchNorm2d::BatchNorm2d(int64_t num_features, float eps, float momentum,
                         Device device, bool affine, bool track_running_stats)
    : CloneableModule(kType),
      num_features_(num_features),
      eps_(eps),
      momentum_(momentum),
      affine_(affine),
      track_running_stats_(track_running_stats) {
  CHECK_GT(num_features_, 0);
  CHECK_GT(eps_, 0.0f);
  CHECK_GE(momentum_, 0.0f);
  CHECK_LE(momentum_, 1.0f);
  device_ = device;

  if (affine_) {
    parameters_[kParamWeightName] =
        std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
    parameters_[kParamBiasName] =
        std::make_shared<Tensor>(std::vector<int64_t>{num_features_},
                                 DataType::kFLOAT32, device_)
            ->RequiresGrad();
  }

  if (track_running_stats_) {
    buffers_[kBufferRunningMeanName] = std::make_shared<Tensor>(
        std::vector<int64_t>{num_features_}, DataType::kFLOAT32, device_);
    buffers_[kBufferRunningVarName] = std::make_shared<Tensor>(
        std::vector<int64_t>{num_features_}, DataType::kFLOAT32, device_);
    buffers_[kBufferNumBatchesTrackedName] = std::make_shared<Tensor>(
        std::vector<int64_t>{1}, DataType::kINT64, device_);
  }

  ResetParameters();
}

std::vector<std::shared_ptr<Tensor>> BatchNorm2d::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto running_mean =
      track_running_stats_ ? buffers_[kBufferRunningMeanName] : nullptr;
  const auto running_var =
      track_running_stats_ ? buffers_[kBufferRunningVarName] : nullptr;
  const auto num_batches_tracked =
      track_running_stats_ ? buffers_[kBufferNumBatchesTrackedName] : nullptr;
  const bool use_batch_stats = is_training_ || !track_running_stats_;

  const char *fuse_env = std::getenv("INFINITRAIN_FUSE_BN_ACT");
  const bool fuse_act =
      (fuse_env == nullptr || std::strcmp(fuse_env, "0") != 0);
  const BnActivation fn_act = fuse_act ? activation_ : BnActivation::kNone;

  std::vector<std::shared_ptr<Tensor>> bn_inputs =
      affine_
          ? std::vector<std::shared_ptr<Tensor>>{input_tensors[0],
                                                 parameters_[kParamWeightName],
                                                 parameters_[kParamBiasName]}
          : std::vector<std::shared_ptr<Tensor>>{input_tensors[0]};

  auto outputs = std::make_shared<autograd::BatchNorm2d>(
                     running_mean, running_var, num_batches_tracked,
                     use_batch_stats, eps_, momentum_, fn_act, affine_)
                     ->Apply(bn_inputs);
  if (!fuse_act && activation_ == BnActivation::kRelu) {
    return std::make_shared<autograd::ReLU>()->Apply({outputs[0]});
  }
  if (!fuse_act && activation_ == BnActivation::kRelu6) {
    return std::make_shared<autograd::ReLU6>()->Apply({outputs[0]});
  }
  return {outputs[0]};
}

int64_t BatchNorm2d::num_features() const { return num_features_; }

float BatchNorm2d::eps() const { return eps_; }

float BatchNorm2d::momentum() const { return momentum_; }

bool BatchNorm2d::affine() const { return affine_; }

bool BatchNorm2d::track_running_stats() const { return track_running_stats_; }

void BatchNorm2d::set_activation(BnActivation activation) {
  activation_ = activation;
}

BnActivation BatchNorm2d::activation() const { return activation_; }

void BatchNorm2d::ResetParameters() {
  if (affine_) {
    init::Ones(parameters_[kParamWeightName]);
    init::Zeros(parameters_[kParamBiasName]);
  }
  if (track_running_stats_) {
    init::Zeros(buffers_[kBufferRunningMeanName]);
    init::Ones(buffers_[kBufferRunningVarName]);
    buffers_[kBufferNumBatchesTrackedName]->Fill(int64_t{0});
  }
}
}  // namespace infini_train::nn
