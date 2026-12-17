#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/module.h"

namespace infini_train {
class Tensor;
}

namespace infini_train::vision {

struct ResNetStageConfig {
  int64_t out_channels = 64;
  int blocks = 2;
  int64_t stride = 1;
};

struct ResNetConfig {
  bool cifar_stem = true;
  int64_t stem_channels = 64;
  std::vector<ResNetStageConfig> stages;
  int64_t num_classes = 10;
};

struct MobileNetStageConfig {
  int t = 1;
  int64_t c = 16;
  int n = 1;
  int64_t s = 1;
};

struct MobileNetV2Config {
  bool cifar_stem = true;
  float width_mult = 1.0f;
  int64_t initial_channels = 32;
  int64_t last_channels = 1280;
  std::vector<MobileNetStageConfig> inverted_residual_setting;
  int64_t num_classes = 10;
};

struct VisionModelConfig {
  ResNetConfig resnet18;
  MobileNetV2Config mobilenet_v2;
};

VisionModelConfig LoadVisionModelConfig(const std::string &config_path);

class BasicBlock : public nn::CloneableModule<BasicBlock> {
 public:
  static constexpr char kType[] = "BasicBlock";

  BasicBlock(int64_t in_channels, int64_t out_channels, int64_t stride = 1,
             Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool has_downsample_ = false;
};

class ResNet18 : public nn::CloneableModule<ResNet18> {
 public:
  static constexpr char kType[] = "ResNet18";

  explicit ResNet18(const ResNetConfig &cfg, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  std::shared_ptr<nn::Module> MakeLayer(int64_t &in_channels,
                                        int64_t out_channels, int blocks,
                                        int64_t stride, Device device);
};

class InvertedResidual : public nn::CloneableModule<InvertedResidual> {
 public:
  static constexpr char kType[] = "InvertedResidual";

  InvertedResidual(int64_t inp, int64_t oup, int64_t stride, int expand_ratio,
                   Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;

 private:
  bool use_res_connect_ = false;
};

class MobileNetV2 : public nn::CloneableModule<MobileNetV2> {
 public:
  static constexpr char kType[] = "MobileNetV2";

  explicit MobileNetV2(const MobileNetV2Config &cfg, Device device = Device());

  std::vector<std::shared_ptr<Tensor>> Forward(
      const std::vector<std::shared_ptr<Tensor>> &input_tensors) override;
};

std::shared_ptr<nn::Module> BuildVisionModel(const std::string &model_name,
                                             const std::string &config_path,
                                             Device device = Device(),
                                             uint64_t seed = 42,
                                             int cifar_stem_override = -1);

void SaveTensorMapBin(
    const std::string &path,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &tensors);

std::unordered_map<std::string, std::shared_ptr<Tensor>> ReadTensorMapBin(
    const std::string &path);

void SaveNamedTensorsBin(
    const std::string &path,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &tensors);

void LoadNamedTensorsBin(const std::string &path, nn::Module &model,
                         bool strict = true);

void SaveSafetensors(
    const std::string &path,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &tensors);

std::unordered_map<std::string, std::shared_ptr<Tensor>> ReadSafetensors(
    const std::string &path);

void LoadSafetensors(const std::string &path, nn::Module &model,
                     bool strict = true);

}  // namespace infini_train::vision
