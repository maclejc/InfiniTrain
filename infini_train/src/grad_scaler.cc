#include "infini_train/include/grad_scaler.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

namespace infini_train {

GradScaler::GradScaler(float init_scale, float growth_factor,
                       float backoff_factor, int64_t growth_interval,
                       bool enabled)
    : scale_(init_scale),
      growth_factor_(growth_factor),
      backoff_factor_(backoff_factor),
      growth_interval_(growth_interval),
      enabled_(enabled) {
  CHECK_GT(scale_, 0.0f);
  CHECK_GT(growth_factor_, 1.0f);
  CHECK_GT(backoff_factor_, 0.0f);
  CHECK_LT(backoff_factor_, 1.0f);
  CHECK_GT(growth_interval_, 0);
}

std::shared_ptr<Tensor> GradScaler::Scale(
    const std::shared_ptr<Tensor> &loss) const {
  if (!enabled_) {
    return loss;
  }
  return loss->Mul(scale_);
}

void GradScaler::Unscale(Optimizer &optimizer,
                         const nn::parallel::ProcessGroup *pg) {
  if (!enabled_ || unscaled_) {
    return;
  }
  const float inv_scale = 1.0f / scale_;
  std::shared_ptr<Tensor> found_inf_flag;
  Device flag_device;

  for (const auto &[_, param] : optimizer.NamedParameters()) {
    auto grad = param->grad();
    if (!grad || grad->NumElements() == 0) {
      continue;
    }
    if (!found_inf_flag || grad->GetDevice() != flag_device) {
      if (found_inf_flag) {
        if (pg != nullptr) {
          nn::parallel::comm::AllReduce(
              found_inf_flag, nn::parallel::comm::ReduceOpType::kMax, pg);
        }
        Tensor cpu_flag = found_inf_flag->To(Device());
        if (*static_cast<const int32_t *>(cpu_flag.DataPtr()) != 0) {
          found_inf_ = true;
        }
      }
      flag_device = grad->GetDevice();
      found_inf_flag = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                                DataType::kINT32, flag_device);
      found_inf_flag->Fill(0);
    }
    {
      core::DeviceGuard guard(flag_device);
      Dispatcher::Instance().Call<void>(
          {flag_device.type(), "GradUnscaleAndCheckFinite"}, grad, inv_scale,
          found_inf_flag);
    }
  }

  if (found_inf_flag) {
    if (pg != nullptr) {
      nn::parallel::comm::AllReduce(found_inf_flag,
                                    nn::parallel::comm::ReduceOpType::kMax, pg);
    }
    Tensor cpu_flag = found_inf_flag->To(Device());
    if (*static_cast<const int32_t *>(cpu_flag.DataPtr()) != 0) {
      found_inf_ = true;
    }
  } else if (pg != nullptr && !optimizer.NamedParameters().empty()) {
    const auto fallback_dev =
        optimizer.NamedParameters().front().second->GetDevice();
    auto empty_flag = std::make_shared<Tensor>(std::vector<int64_t>{1},
                                               DataType::kINT32, fallback_dev);
    empty_flag->Fill(0);
    nn::parallel::comm::AllReduce(empty_flag,
                                  nn::parallel::comm::ReduceOpType::kMax, pg);
    Tensor cpu_flag = empty_flag->To(Device());
    if (*static_cast<const int32_t *>(cpu_flag.DataPtr()) != 0) {
      found_inf_ = true;
    }
  }
  unscaled_ = true;
}

bool GradScaler::Step(Optimizer &optimizer,
                      const nn::parallel::ProcessGroup *pg) {
  if (!enabled_) {
    optimizer.Step();
    return true;
  }
  if (!unscaled_) {
    Unscale(optimizer, pg);
  }
  if (found_inf_) {
    ++found_inf_steps_;
    return false;
  }
  optimizer.Step();
  return true;
}

void GradScaler::Update() {
  if (!enabled_) {
    return;
  }
  if (found_inf_) {
    scale_ = std::max(1.0f, scale_ * backoff_factor_);
    growth_tracker_ = 0;
  } else {
    ++growth_tracker_;
    if (growth_tracker_ >= growth_interval_) {
      scale_ = std::min(65536.0f * 65536.0f, scale_ * growth_factor_);
      growth_tracker_ = 0;
    }
  }
  unscaled_ = false;
  found_inf_ = false;
}

float GradScaler::get_scale() const { return scale_; }

bool GradScaler::is_enabled() const { return enabled_; }

int64_t GradScaler::found_inf_steps() const { return found_inf_steps_; }

std::unordered_map<std::string, std::shared_ptr<Tensor>> GradScaler::StateDict()
    const {
  auto scale_t =
      std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT32);
  *static_cast<float *>(scale_t->DataPtr()) = scale_;
  auto tracker_t =
      std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kINT64);
  *static_cast<int64_t *>(tracker_t->DataPtr()) = growth_tracker_;
  return {{"grad_scaler.scale", scale_t},
          {"grad_scaler.growth_tracker", tracker_t}};
}

void GradScaler::LoadStateDict(
    const std::unordered_map<std::string, std::shared_ptr<Tensor>>
        &state_dict) {
  if (auto it = state_dict.find("grad_scaler.scale"); it != state_dict.end()) {
    Tensor cpu_t = it->second->To(Device());
    scale_ = *static_cast<const float *>(cpu_t.DataPtr());
  }
  if (auto it = state_dict.find("grad_scaler.growth_tracker");
      it != state_dict.end()) {
    Tensor cpu_t = it->second->To(Device());
    growth_tracker_ = *static_cast<const int64_t *>(cpu_t.DataPtr());
  }
  unscaled_ = false;
  found_inf_ = false;
}

}  // namespace infini_train
