#include "infini_train/include/grad_scaler.h"

#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {

class GradScaleLossFunction final : public autograd::Function {
 public:
  static constexpr char kType[] = "GradScaleLossFunction";

  GradScaleLossFunction(float scale, DataType orig_dtype)
      : Function(kType), scale_(scale), orig_dtype_(orig_dtype) {}

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override {
    const auto &loss = input_tensors[0];
    auto loss_f32 =
        loss->Dtype() == DataType::kFLOAT32
            ? loss
            : std::make_shared<Tensor>(loss->To(DataType::kFLOAT32));
    auto device = loss_f32->GetDevice();
    return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "MulScalarForward"}, loss_f32, scale_)};
  }

  std::vector<std::shared_ptr<Tensor>> Backward(
      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) override {
    const auto &grad_output = grad_outputs[0];
    auto grad_f32 =
        grad_output->Dtype() == DataType::kFLOAT32
            ? grad_output
            : std::make_shared<Tensor>(grad_output->To(DataType::kFLOAT32));
    auto device = grad_f32->GetDevice();
    auto scaled_grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
        {device.type(), "MulScalarBackward"}, grad_f32, scale_);
    if (orig_dtype_ != DataType::kFLOAT32) {
      scaled_grad = std::make_shared<Tensor>(scaled_grad->To(orig_dtype_));
    }
    return {scaled_grad};
  }

 private:
  float scale_ = 1.0f;
  DataType orig_dtype_ = DataType::kFLOAT32;
};

}  // namespace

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
  if (loss->Dtype() != DataType::kFLOAT32) {
    return std::make_shared<GradScaleLossFunction>(scale_, loss->Dtype())
        ->Apply({loss})[0];
  }
  return loss->Mul(scale_);
}

void GradScaler::Unscale(Optimizer &optimizer,
                         const nn::parallel::ProcessGroup *pg) {
  if (!enabled_ || unscaled_) {
    return;
  }
  const float inv_scale = 1.0f / scale_;
  std::unordered_set<const Tensor *> visited_grads;
  std::vector<std::pair<Device, std::vector<std::shared_ptr<Tensor>>>>
      device_groups;

  const auto &params = optimizer.params();
  for (const auto &param : params) {
    auto grad = param->grad();
    if (!grad || grad->NumElements() == 0) {
      continue;
    }
    if (!visited_grads.insert(grad.get()).second) {
      continue;
    }
    const Device grad_dev = grad->GetDevice();
    std::vector<std::shared_ptr<Tensor>> *bucket = nullptr;
    for (auto &[dev, vec] : device_groups) {
      if (dev == grad_dev) {
        bucket = &vec;
        break;
      }
    }
    if (bucket == nullptr) {
      device_groups.emplace_back(grad_dev,
                                 std::vector<std::shared_ptr<Tensor>>{});
      bucket = &device_groups.back().second;
    }
    bucket->push_back(std::move(grad));
  }

  auto ensure_flag_tensor = [&](const Device &flag_device) {
    if (!cached_found_inf_flag_ ||
        cached_found_inf_flag_->GetDevice() != flag_device) {
      cached_found_inf_flag_ = std::make_shared<Tensor>(
          std::vector<int64_t>{1}, DataType::kINT32, flag_device);
    }
    return cached_found_inf_flag_;
  };

  auto flush_flag = [&](const Device &flag_device,
                        const std::shared_ptr<Tensor> &found_inf_flag) {
    if (pg != nullptr) {
      nn::parallel::comm::AllReduce(found_inf_flag,
                                    nn::parallel::comm::ReduceOpType::kMax, pg);
    }
    if (flag_device.type() == Device::DeviceType::kCPU) {
      if (*static_cast<const int32_t *>(found_inf_flag->DataPtr()) != 0) {
        found_inf_ = true;
      }
      return;
    }
    auto *impl = core::GetDeviceGuardImpl(flag_device.type());
    if (!cached_host_inf_flag_ ||
        cached_host_inf_device_.type() != flag_device.type()) {
      void *raw_ptr = nullptr;
      impl->MallocHost(&raw_ptr, sizeof(int32_t));
      cached_host_inf_flag_ = std::shared_ptr<int32_t>(
          static_cast<int32_t *>(raw_ptr), [impl](int32_t *p) {
            if (p != nullptr) {
              impl->FreeHost(p);
            }
          });
      cached_host_inf_device_ = flag_device;
    }
    core::DeviceGuard guard(flag_device);
    auto *stream = impl->GetStream(flag_device);
    impl->MemcpyAsync(cached_host_inf_flag_.get(), found_inf_flag->DataPtr(),
                      sizeof(int32_t), core::MemcpyKind::kD2H, stream);
    impl->SynchronizeStream(stream);
    if (*cached_host_inf_flag_ != 0) {
      found_inf_ = true;
    }
  };

  for (auto &[flag_device, grads_on_dev] : device_groups) {
    auto found_inf_flag = ensure_flag_tensor(flag_device);
    std::vector<std::pair<DataType, std::vector<std::shared_ptr<Tensor>>>>
        dtype_groups;
    for (auto &grad : grads_on_dev) {
      const DataType dt = grad->Dtype();
      std::vector<std::shared_ptr<Tensor>> *dtype_bucket = nullptr;
      for (auto &[bucket_dt, vec] : dtype_groups) {
        if (bucket_dt == dt) {
          dtype_bucket = &vec;
          break;
        }
      }
      if (dtype_bucket == nullptr) {
        dtype_groups.emplace_back(dt, std::vector<std::shared_ptr<Tensor>>{});
        dtype_bucket = &dtype_groups.back().second;
      }
      dtype_bucket->push_back(std::move(grad));
    }

    for (size_t sub_idx = 0; sub_idx < dtype_groups.size(); ++sub_idx) {
      const bool zero_flag = (sub_idx == 0);
      core::DeviceGuard guard(flag_device);
      Dispatcher::Instance().Call<void>(
          {flag_device.type(), "GradUnscaleAndCheckFiniteMulti"},
          &dtype_groups[sub_idx].second, inv_scale, found_inf_flag.get(),
          zero_flag);
    }
    flush_flag(flag_device, found_inf_flag);
  }

  if (device_groups.empty() && pg != nullptr && !params.empty()) {
    const auto fallback_dev = params.front()->GetDevice();
    auto found_inf_flag = ensure_flag_tensor(fallback_dev);
    found_inf_flag->Fill(0);
    flush_flag(fallback_dev, found_inf_flag);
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
