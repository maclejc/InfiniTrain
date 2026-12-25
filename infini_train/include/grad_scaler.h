#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

#include "infini_train/include/device.h"

namespace infini_train {
class Optimizer;
class Tensor;
namespace nn::parallel {
class ProcessGroup;
}  // namespace nn::parallel

class GradScaler {
 public:
  explicit GradScaler(float init_scale = 65536.0f, float growth_factor = 2.0f,
                      float backoff_factor = 0.5f,
                      int64_t growth_interval = 2000, bool enabled = true);

  std::shared_ptr<Tensor> Scale(const std::shared_ptr<Tensor> &loss) const;
  void Unscale(Optimizer &optimizer,
               const nn::parallel::ProcessGroup *pg = nullptr);
  bool Step(Optimizer &optimizer,
            const nn::parallel::ProcessGroup *pg = nullptr);
  void Update();

  float get_scale() const;
  bool is_enabled() const;
  int64_t found_inf_steps() const;

  std::unordered_map<std::string, std::shared_ptr<Tensor>> StateDict() const;
  void LoadStateDict(
      const std::unordered_map<std::string, std::shared_ptr<Tensor>>
          &state_dict);

 private:
  float scale_ = 65536.0f;
  float growth_factor_ = 2.0f;
  float backoff_factor_ = 0.5f;
  int64_t growth_interval_ = 2000;
  int64_t growth_tracker_ = 0;
  int64_t found_inf_steps_ = 0;
  bool enabled_ = true;
  bool unscaled_ = false;
  bool found_inf_ = false;
  mutable std::shared_ptr<Tensor> cached_found_inf_flag_;
  mutable std::shared_ptr<int32_t> cached_host_inf_flag_;
  mutable Device cached_host_inf_device_;
};

}  // namespace infini_train
