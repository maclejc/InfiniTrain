#include "example/cifar10/models.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/tensor.h"

namespace infini_train::vision {
namespace {

struct JsonValue {
  enum Type { kNull, kBool, kNumber, kString, kArray, kObject };
  Type type = kNull;
  bool bool_val = false;
  double num_val = 0.0;
  std::string str_val;
  std::vector<JsonValue> arr_val;
  std::unordered_map<std::string, JsonValue> obj_val;

  const JsonValue &At(const std::string &k) const {
    auto it = obj_val.find(k);
    CHECK(it != obj_val.end()) << "Missing JSON key: " << k;
    return it->second;
  }
  int64_t AsInt() const { return static_cast<int64_t>(std::llround(num_val)); }
  float AsFloat() const { return static_cast<float>(num_val); }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string &src) : src_(src) {}

  JsonValue Parse() {
    SkipWs();
    return ParseValue();
  }

 private:
  void SkipWs() {
    while (pos_ < src_.size() &&
           std::isspace(static_cast<unsigned char>(src_[pos_]))) {
      ++pos_;
    }
  }

  char Peek() {
    SkipWs();
    CHECK_LT(pos_, src_.size()) << "Unexpected end of JSON";
    return src_[pos_];
  }

  char Get() {
    SkipWs();
    CHECK_LT(pos_, src_.size()) << "Unexpected end of JSON";
    return src_[pos_++];
  }

  std::string ParseString() {
    CHECK_EQ(Get(), '"');
    std::string out;
    while (pos_ < src_.size() && src_[pos_] != '"') {
      if (src_[pos_] == '\\') {
        ++pos_;
        CHECK_LT(pos_, src_.size());
      }
      out.push_back(src_[pos_++]);
    }
    CHECK_LT(pos_, src_.size());
    ++pos_;
    return out;
  }

  JsonValue ParseValue() {
    const char c = Peek();
    if (c == '{') {
      ++pos_;
      JsonValue v;
      v.type = JsonValue::kObject;
      if (Peek() == '}') {
        ++pos_;
        return v;
      }
      while (true) {
        std::string key = ParseString();
        CHECK_EQ(Get(), ':');
        v.obj_val.emplace(std::move(key), ParseValue());
        const char sep = Get();
        if (sep == '}') {
          break;
        }
        CHECK_EQ(sep, ',');
      }
      return v;
    }
    if (c == '[') {
      ++pos_;
      JsonValue v;
      v.type = JsonValue::kArray;
      if (Peek() == ']') {
        ++pos_;
        return v;
      }
      while (true) {
        v.arr_val.push_back(ParseValue());
        const char sep = Get();
        if (sep == ']') {
          break;
        }
        CHECK_EQ(sep, ',');
      }
      return v;
    }
    if (c == '"') {
      JsonValue v;
      v.type = JsonValue::kString;
      v.str_val = ParseString();
      return v;
    }
    if (c == 't' || c == 'f') {
      JsonValue v;
      v.type = JsonValue::kBool;
      if (src_.compare(pos_, 4, "true") == 0) {
        pos_ += 4;
        v.bool_val = true;
      } else {
        CHECK_EQ(src_.compare(pos_, 5, "false"), 0);
        pos_ += 5;
        v.bool_val = false;
      }
      return v;
    }
    if (c == 'n') {
      CHECK_EQ(src_.compare(pos_, 4, "null"), 0);
      pos_ += 4;
      return JsonValue{};
    }
    size_t idx = 0;
    const double num = std::stod(src_.substr(pos_), &idx);
    CHECK_GT(idx, 0u) << "Invalid JSON number near pos " << pos_;
    pos_ += idx;
    JsonValue v;
    v.type = JsonValue::kNumber;
    v.num_val = num;
    return v;
  }

  const std::string &src_;
  size_t pos_ = 0;
};

int64_t MakeDivisible(float v, int64_t divisor = 8) {
  int64_t new_v = std::max(
      divisor, static_cast<int64_t>(v + static_cast<float>(divisor) / 2.0f) /
                   divisor * divisor);
  if (static_cast<float>(new_v) < 0.9f * v) {
    new_v += divisor;
  }
  return new_v;
}

std::shared_ptr<nn::Sequential> MakeConvBNReLU6(int64_t in_ch, int64_t out_ch,
                                                int64_t kernel_size,
                                                int64_t stride, int64_t padding,
                                                int64_t groups, Device device) {
  std::vector<std::shared_ptr<nn::Module>> layers;
  layers.push_back(std::make_shared<nn::Conv2d>(
      in_ch, out_ch, kernel_size, stride, padding, 1, groups, false, device));
  auto bn = std::make_shared<nn::BatchNorm2d>(out_ch, 1e-5f, 0.1f, device);
  bn->set_activation(nn::BnActivation::kRelu6);
  layers.push_back(bn);
  return std::make_shared<nn::Sequential>(std::move(layers));
}

void FillNormalDeterministic(const std::shared_ptr<Tensor> &w, float mean,
                             float std_val, std::mt19937 &gen) {
  auto cpu_t =
      std::make_shared<Tensor>(w->Dims(), DataType::kFLOAT32, Device());
  std::normal_distribution<float> dis(mean, std_val);
  float *ptr = static_cast<float *>(cpu_t->DataPtr());
  const size_t n = cpu_t->NumElements();
  for (size_t i = 0; i < n; ++i) {
    ptr[i] = dis(gen);
  }
  auto moved = std::make_shared<Tensor>(cpu_t->To(w->GetDevice()));
  if (moved->Dtype() != w->Dtype()) {
    moved = std::make_shared<Tensor>(moved->To(w->Dtype()));
  }
  w->CopyFrom(*moved);
}

void InitVisionWeights(const std::shared_ptr<nn::Module> &root,
                       bool linear_small_std, uint64_t seed) {
  uint64_t layer_idx = 1;
  for (auto &mod : root->modules()) {
    std::mt19937 gen(static_cast<uint32_t>(seed + layer_idx * 9973ULL));
    ++layer_idx;
    if (mod->type() == nn::Conv2d::kType) {
      auto *w = mod->mutable_parameter(nn::Conv2d::kParamWeightName);
      auto [fan_in, fan_out] = nn::init::CalculateFanInAndFanOut(*w);
      (void)fan_in;
      const float std_val = std::sqrt(2.0f / static_cast<float>(fan_out));
      FillNormalDeterministic(*w, 0.0f, std_val, gen);
      if (mod->has_parameter(nn::Conv2d::kParamBiasName)) {
        nn::init::Zeros(*mod->mutable_parameter(nn::Conv2d::kParamBiasName));
      }
    } else if (mod->type() == nn::BatchNorm2d::kType) {
      nn::init::Ones(
          *mod->mutable_parameter(nn::BatchNorm2d::kParamWeightName));
      nn::init::Zeros(*mod->mutable_parameter(nn::BatchNorm2d::kParamBiasName));
    } else if (mod->type() == nn::Linear::kType) {
      auto *w = mod->mutable_parameter(nn::Linear::kParamWeightName);
      if (linear_small_std) {
        FillNormalDeterministic(*w, 0.0f, 0.01f, gen);
      } else {
        auto [fan_in, fan_out] = nn::init::CalculateFanInAndFanOut(*w);
        (void)fan_in;
        FillNormalDeterministic(
            *w, 0.0f, std::sqrt(1.0f / static_cast<float>(fan_out)), gen);
      }
      if (mod->has_parameter(nn::Linear::kParamBiasName)) {
        nn::init::Zeros(*mod->mutable_parameter(nn::Linear::kParamBiasName));
      }
    }
  }
}

}  // namespace

VisionModelConfig LoadVisionModelConfig(const std::string &config_path) {
  std::ifstream ifs(config_path);
  CHECK(ifs.is_open()) << "Failed to open model config: " << config_path;
  std::string content((std::istreambuf_iterator<char>(ifs)),
                      std::istreambuf_iterator<char>());
  JsonValue root = JsonParser(content).Parse();

  VisionModelConfig cfg;
  const auto &rn = root.At("resnet18");
  cfg.resnet18.cifar_stem = rn.At("cifar_stem").bool_val;
  cfg.resnet18.stem_channels = rn.At("stem_channels").AsInt();
  cfg.resnet18.num_classes = rn.At("num_classes").AsInt();
  for (const auto &s : rn.At("stages").arr_val) {
    ResNetStageConfig st;
    st.out_channels = s.At("out_channels").AsInt();
    st.blocks = static_cast<int>(s.At("blocks").AsInt());
    st.stride = s.At("stride").AsInt();
    cfg.resnet18.stages.push_back(st);
  }

  const auto &mv = root.At("mobilenet_v2");
  cfg.mobilenet_v2.cifar_stem = mv.At("cifar_stem").bool_val;
  cfg.mobilenet_v2.width_mult = mv.At("width_mult").AsFloat();
  cfg.mobilenet_v2.initial_channels = mv.At("initial_channels").AsInt();
  cfg.mobilenet_v2.last_channels = mv.At("last_channels").AsInt();
  cfg.mobilenet_v2.num_classes = mv.At("num_classes").AsInt();
  for (const auto &s : mv.At("inverted_residual_setting").arr_val) {
    MobileNetStageConfig st;
    st.t = static_cast<int>(s.At("t").AsInt());
    st.c = s.At("c").AsInt();
    st.n = static_cast<int>(s.At("n").AsInt());
    st.s = s.At("s").AsInt();
    cfg.mobilenet_v2.inverted_residual_setting.push_back(st);
  }
  return cfg;
}

BasicBlock::BasicBlock(int64_t in_channels, int64_t out_channels,
                       int64_t stride, Device device)
    : CloneableModule(kType) {
  modules_["conv1"] = std::make_shared<nn::Conv2d>(
      in_channels, out_channels, 3, stride, 1, 1, 1, false, device);
  auto bn1 =
      std::make_shared<nn::BatchNorm2d>(out_channels, 1e-5f, 0.1f, device);
  bn1->set_activation(nn::BnActivation::kRelu);
  modules_["bn1"] = bn1;
  modules_["relu"] = std::make_shared<nn::ReLU>();
  modules_["conv2"] = std::make_shared<nn::Conv2d>(
      out_channels, out_channels, 3, 1, 1, 1, 1, false, device);
  modules_["bn2"] =
      std::make_shared<nn::BatchNorm2d>(out_channels, 1e-5f, 0.1f, device);

  if (stride != 1 || in_channels != out_channels) {
    has_downsample_ = true;
    std::vector<std::shared_ptr<nn::Module>> ds_layers;
    ds_layers.push_back(std::make_shared<nn::Conv2d>(
        in_channels, out_channels, 1, stride, 0, 1, 1, false, device));
    ds_layers.push_back(
        std::make_shared<nn::BatchNorm2d>(out_channels, 1e-5f, 0.1f, device));
    modules_["downsample"] =
        std::make_shared<nn::Sequential>(std::move(ds_layers));
  }
}

std::vector<std::shared_ptr<Tensor>> BasicBlock::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  const auto &identity = input_tensors[0];

  auto out = (*modules_["conv1"])({identity});
  out = (*modules_["bn1"])(out);
  out = (*modules_["conv2"])(out);
  out = (*modules_["bn2"])(out);

  auto shortcut =
      has_downsample_ ? (*modules_["downsample"])({identity})[0] : identity;
  auto sum = out[0] + shortcut;
  return (*modules_["relu"])({sum});
}

ResNet18::ResNet18(const ResNetConfig &cfg, Device device)
    : CloneableModule(kType) {
  int64_t in_channels = cfg.stem_channels;
  if (cfg.cifar_stem) {
    modules_["conv1"] = std::make_shared<nn::Conv2d>(3, in_channels, 3, 1, 1, 1,
                                                     1, false, device);
  } else {
    modules_["conv1"] = std::make_shared<nn::Conv2d>(3, in_channels, 7, 2, 3, 1,
                                                     1, false, device);
    modules_["maxpool"] = std::make_shared<nn::MaxPool2d>(3, 2, 1);
  }
  auto bn1 =
      std::make_shared<nn::BatchNorm2d>(in_channels, 1e-5f, 0.1f, device);
  bn1->set_activation(nn::BnActivation::kRelu);
  modules_["bn1"] = bn1;

  for (size_t i = 0; i < cfg.stages.size(); ++i) {
    const auto &st = cfg.stages[i];
    modules_["layer" + std::to_string(i + 1)] =
        MakeLayer(in_channels, st.out_channels, st.blocks, st.stride, device);
  }

  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["flatten"] = std::make_shared<nn::Flatten>(1, -1);
  modules_["fc"] =
      std::make_shared<nn::Linear>(in_channels, cfg.num_classes, true, device);
}

std::shared_ptr<nn::Module> ResNet18::MakeLayer(int64_t &in_channels,
                                                int64_t out_channels,
                                                int blocks, int64_t stride,
                                                Device device) {
  std::vector<std::shared_ptr<nn::Module>> layers;
  layers.push_back(
      std::make_shared<BasicBlock>(in_channels, out_channels, stride, device));
  in_channels = out_channels;
  for (int i = 1; i < blocks; ++i) {
    layers.push_back(
        std::make_shared<BasicBlock>(in_channels, out_channels, 1, device));
  }
  return std::make_shared<nn::Sequential>(std::move(layers));
}

std::vector<std::shared_ptr<Tensor>> ResNet18::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  auto x = (*modules_["conv1"])(input_tensors);
  x = (*modules_["bn1"])(x);
  if (modules_.count("maxpool") > 0) {
    x = (*modules_["maxpool"])(x);
  }
  for (int i = 1; modules_.count("layer" + std::to_string(i)) > 0; ++i) {
    x = (*modules_["layer" + std::to_string(i)])(x);
  }
  x = (*modules_["avgpool"])(x);
  x = (*modules_["flatten"])(x);
  x = (*modules_["fc"])(x);
  return x;
}

InvertedResidual::InvertedResidual(int64_t inp, int64_t oup, int64_t stride,
                                   int expand_ratio, Device device)
    : CloneableModule(kType), use_res_connect_(stride == 1 && inp == oup) {
  const int64_t hidden_dim = static_cast<int64_t>(inp * expand_ratio);
  std::vector<std::shared_ptr<nn::Module>> layers;
  if (expand_ratio != 1) {
    layers.push_back(MakeConvBNReLU6(inp, hidden_dim, 1, 1, 0, 1, device));
  }
  layers.push_back(MakeConvBNReLU6(hidden_dim, hidden_dim, 3, stride, 1,
                                   hidden_dim, device));
  layers.push_back(std::make_shared<nn::Conv2d>(hidden_dim, oup, 1, 1, 0, 1, 1,
                                                false, device));
  layers.push_back(std::make_shared<nn::BatchNorm2d>(oup, 1e-5f, 0.1f, device));
  modules_["conv"] = std::make_shared<nn::Sequential>(std::move(layers));
}

std::vector<std::shared_ptr<Tensor>> InvertedResidual::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1u);
  auto out = (*modules_["conv"])(input_tensors);
  if (use_res_connect_) {
    return {input_tensors[0] + out[0]};
  }
  return out;
}

MobileNetV2::MobileNetV2(const MobileNetV2Config &cfg, Device device)
    : CloneableModule(kType) {
  int64_t input_channel =
      MakeDivisible(static_cast<float>(cfg.initial_channels) * cfg.width_mult);
  const int64_t last_channel =
      cfg.width_mult > 1.0f
          ? MakeDivisible(static_cast<float>(cfg.last_channels) *
                          cfg.width_mult)
          : cfg.last_channels;

  std::vector<std::shared_ptr<nn::Module>> features;
  const int64_t stem_stride = cfg.cifar_stem ? 1 : 2;
  features.push_back(
      MakeConvBNReLU6(3, input_channel, 3, stem_stride, 1, 1, device));

  for (const auto &st : cfg.inverted_residual_setting) {
    const int64_t output_channel =
        MakeDivisible(static_cast<float>(st.c) * cfg.width_mult);
    for (int i = 0; i < st.n; ++i) {
      const int64_t stride = (i == 0) ? st.s : 1;
      features.push_back(std::make_shared<InvertedResidual>(
          input_channel, output_channel, stride, st.t, device));
      input_channel = output_channel;
    }
  }

  features.push_back(
      MakeConvBNReLU6(input_channel, last_channel, 1, 1, 0, 1, device));
  modules_["features"] = std::make_shared<nn::Sequential>(std::move(features));
  modules_["avgpool"] = std::make_shared<nn::AdaptiveAvgPool2d>(1);
  modules_["flatten"] = std::make_shared<nn::Flatten>(1, -1);
  modules_["classifier"] =
      std::make_shared<nn::Linear>(last_channel, cfg.num_classes, true, device);
}

std::vector<std::shared_ptr<Tensor>> MobileNetV2::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  auto x = (*modules_["features"])(input_tensors);
  x = (*modules_["avgpool"])(x);
  x = (*modules_["flatten"])(x);
  x = (*modules_["classifier"])(x);
  return x;
}

std::shared_ptr<nn::Module> BuildVisionModel(const std::string &model_name,
                                             const std::string &config_path,
                                             Device device, uint64_t seed,
                                             int cifar_stem_override) {
  auto cfg = LoadVisionModelConfig(config_path);
  if (cifar_stem_override == 0 || cifar_stem_override == 1) {
    const bool override_val = (cifar_stem_override == 1);
    cfg.resnet18.cifar_stem = override_val;
    cfg.mobilenet_v2.cifar_stem = override_val;
  }
  if (model_name == "resnet18") {
    auto model = std::make_shared<ResNet18>(cfg.resnet18, device);
    InitVisionWeights(model, false, seed);
    return model;
  }
  if (model_name == "mobilenet_v2") {
    auto model = std::make_shared<MobileNetV2>(cfg.mobilenet_v2, device);
    InitVisionWeights(model, true, seed);
    return model;
  }
  LOG(FATAL) << "Unknown model name: " << model_name
             << " (expected resnet18 or mobilenet_v2)";
  return nullptr;
}

// Simple binary named-tensor format (v1) for PyTorch <-> InfiniTrain alignment:
// uint32 magic ("ITVT"), uint32 count,
// for each entry:
//   uint32 name_len, char[name_len] name,
//   uint8 dtype_code (0=float32, 1=int64),
//   uint32 ndim, int64[ndim] dims,
//   raw bytes in row-major CPU order
void SaveTensorMapBin(
    const std::string &path,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &tensors) {
  SaveNamedTensorsBin(path, tensors);
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> ReadTensorMapBin(
    const std::string &path) {
  std::ifstream ifs(path, std::ios::binary);
  CHECK(ifs.is_open()) << "Failed to open binary tensor file for read: "
                       << path;
  char magic[4] = {0, 0, 0, 0};
  ifs.read(magic, 4);
  CHECK(std::memcmp(magic, "ITVT", 4) == 0) << "Invalid ITVT magic in " << path;

  uint32_t count = 0;
  ifs.read(reinterpret_cast<char *>(&count), sizeof(count));

  std::unordered_map<std::string, std::shared_ptr<Tensor>> loaded;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t name_len = 0;
    ifs.read(reinterpret_cast<char *>(&name_len), sizeof(name_len));
    std::string name(name_len, '\0');
    ifs.read(name.data(), name_len);

    uint8_t dtype_code = 0;
    ifs.read(reinterpret_cast<char *>(&dtype_code), sizeof(dtype_code));
    const DataType dt =
        (dtype_code == 1) ? DataType::kINT64 : DataType::kFLOAT32;

    uint32_t ndim = 0;
    ifs.read(reinterpret_cast<char *>(&ndim), sizeof(ndim));
    std::vector<int64_t> dims(ndim);
    if (ndim > 0) {
      ifs.read(reinterpret_cast<char *>(dims.data()), ndim * sizeof(int64_t));
    }

    auto t = std::make_shared<Tensor>(dims, dt, Device());
    ifs.read(reinterpret_cast<char *>(t->DataPtr()), t->SizeInBytes());
    CHECK(ifs.good()) << "Truncated tensor data for key " << name << " in "
                      << path;
    loaded.emplace(std::move(name), std::move(t));
  }
  return loaded;
}

void SaveNamedTensorsBin(
    const std::string &path,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &tensors) {
  std::ofstream ofs(path, std::ios::binary);
  CHECK(ofs.is_open()) << "Failed to open binary tensor file for write: "
                       << path;
  const char magic[4] = {'I', 'T', 'V', 'T'};
  ofs.write(magic, 4);
  const uint32_t count = static_cast<uint32_t>(tensors.size());
  ofs.write(reinterpret_cast<const char *>(&count), sizeof(count));

  for (const auto &[name, t] : tensors) {
    const uint32_t name_len = static_cast<uint32_t>(name.size());
    ofs.write(reinterpret_cast<const char *>(&name_len), sizeof(name_len));
    ofs.write(name.data(), name_len);

    auto cpu_t = std::make_shared<Tensor>(t->To(Device()));
    const auto dt = cpu_t->Dtype();
    uint8_t dtype_code = 0;
    if (dt == DataType::kFLOAT32) {
      dtype_code = 0;
    } else if (dt == DataType::kINT64) {
      dtype_code = 1;
    } else {
      cpu_t = std::make_shared<Tensor>(cpu_t->To(DataType::kFLOAT32));
      dtype_code = 0;
    }
    ofs.write(reinterpret_cast<const char *>(&dtype_code), sizeof(dtype_code));

    const auto &dims = cpu_t->Dims();
    const uint32_t ndim = static_cast<uint32_t>(dims.size());
    ofs.write(reinterpret_cast<const char *>(&ndim), sizeof(ndim));
    if (ndim > 0) {
      ofs.write(reinterpret_cast<const char *>(dims.data()),
                ndim * sizeof(int64_t));
    }
    ofs.write(reinterpret_cast<const char *>(cpu_t->DataPtr()),
              cpu_t->SizeInBytes());
  }
  CHECK(ofs.good()) << "Failed writing binary tensor file: " << path;
}

void LoadNamedTensorsBin(const std::string &path, nn::Module &model,
                         bool strict) {
  const auto loaded = ReadTensorMapBin(path);

  auto state = model.StateDict();
  for (const auto &[key, target] : state) {
    auto it = loaded.find(key);
    if (it == loaded.end()) {
      CHECK(!strict) << "Missing key in ITVT file: " << key;
      continue;
    }
    std::shared_ptr<Tensor> src_t = it->second;
    if (src_t->Dims().empty() && target->Dims() == std::vector<int64_t>{1}) {
      auto reshaped =
          std::make_shared<Tensor>(target->Dims(), src_t->Dtype(), Device());
      std::memcpy(reshaped->DataPtr(), src_t->DataPtr(), src_t->SizeInBytes());
      src_t = reshaped;
    } else {
      CHECK(src_t->Dims() == target->Dims()) << "Shape mismatch for " << key;
    }
    auto moved = std::make_shared<Tensor>(src_t->To(target->GetDevice()));
    if (moved->Dtype() != target->Dtype()) {
      moved = std::make_shared<Tensor>(moved->To(target->Dtype()));
    }
    target->CopyFrom(*moved);
  }
}

namespace {

std::string EscapeJsonString(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
    }
    out.push_back(c);
  }
  return out;
}

std::string SafetensorsDtypeCode(DataType dt) {
  switch (dt) {
    case DataType::kFLOAT32:
      return "F32";
    case DataType::kFLOAT16:
      return "F16";
    case DataType::kBFLOAT16:
      return "BF16";
    case DataType::kINT64:
      return "I64";
    case DataType::kINT32:
      return "I32";
    case DataType::kUINT8:
      return "U8";
    case DataType::kBOOL:
      return "BOOL";
    default:
      LOG(FATAL) << "Unsupported DataType for safetensors export: "
                 << static_cast<int>(dt);
      return "F32";
  }
}

DataType ParseSafetensorsDtype(const std::string &code) {
  if (code == "F32") {
    return DataType::kFLOAT32;
  }
  if (code == "F16") {
    return DataType::kFLOAT16;
  }
  if (code == "BF16") {
    return DataType::kBFLOAT16;
  }
  if (code == "I64") {
    return DataType::kINT64;
  }
  if (code == "I32") {
    return DataType::kINT32;
  }
  if (code == "U8") {
    return DataType::kUINT8;
  }
  if (code == "BOOL") {
    return DataType::kBOOL;
  }
  LOG(FATAL) << "Unsupported safetensors dtype code: " << code;
  return DataType::kFLOAT32;
}

}  // namespace

void SaveSafetensors(
    const std::string &path,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &tensors) {
  std::vector<std::string> keys;
  keys.reserve(tensors.size());
  for (const auto &[k, _] : tensors) {
    keys.push_back(k);
  }
  std::sort(keys.begin(), keys.end());

  std::vector<Tensor> cpu_tensors;
  cpu_tensors.reserve(keys.size());
  std::string header = R"({"__metadata__":{"format":"infinitrain"})";
  uint64_t offset = 0;

  for (const auto &key : keys) {
    cpu_tensors.push_back(tensors.at(key)->To(Device()));
    const Tensor &cpu_t = cpu_tensors.back();
    const uint64_t nbytes = static_cast<uint64_t>(cpu_t.SizeInBytes());
    header += ",\"" + EscapeJsonString(key) + "\":{\"dtype\":\"" +
              SafetensorsDtypeCode(cpu_t.Dtype()) + "\",\"shape\":[";
    const auto &dims = cpu_t.Dims();
    for (size_t i = 0; i < dims.size(); ++i) {
      if (i > 0) {
        header.push_back(',');
      }
      header += std::to_string(dims[i]);
    }
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + nbytes) + "]}";
    offset += nbytes;
  }
  header.push_back('}');
  while (header.size() % 8 != 0) {
    header.push_back(' ');
  }

  std::ofstream ofs(path, std::ios::binary);
  CHECK(ofs.is_open()) << "Failed to open safetensors file for write: " << path;
  const uint64_t header_len = static_cast<uint64_t>(header.size());
  ofs.write(reinterpret_cast<const char *>(&header_len), sizeof(header_len));
  ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto &cpu_t : cpu_tensors) {
    ofs.write(reinterpret_cast<const char *>(cpu_t.DataPtr()),
              static_cast<std::streamsize>(cpu_t.SizeInBytes()));
  }
  CHECK(ofs.good()) << "Failed writing safetensors file: " << path;
}

std::unordered_map<std::string, std::shared_ptr<Tensor>> ReadSafetensors(
    const std::string &path) {
  std::ifstream ifs(path, std::ios::binary);
  CHECK(ifs.is_open()) << "Failed to open safetensors file for read: " << path;
  uint64_t header_len = 0;
  ifs.read(reinterpret_cast<char *>(&header_len), sizeof(header_len));
  CHECK(ifs.good() && header_len > 0 && header_len <= (100ULL << 20))
      << "Invalid safetensors header length in " << path;

  std::string header(static_cast<size_t>(header_len), '\0');
  ifs.read(header.data(), static_cast<std::streamsize>(header_len));
  CHECK(ifs.good()) << "Truncated safetensors JSON header in " << path;

  const JsonValue root = JsonParser(header).Parse();
  CHECK_EQ(static_cast<int>(root.type), static_cast<int>(JsonValue::kObject));
  const std::streamoff data_base =
      static_cast<std::streamoff>(sizeof(uint64_t) + header_len);

  std::unordered_map<std::string, std::shared_ptr<Tensor>> loaded;
  for (const auto &[key, meta] : root.obj_val) {
    if (key == "__metadata__") {
      continue;
    }
    const DataType dt = ParseSafetensorsDtype(meta.At("dtype").str_val);
    std::vector<int64_t> dims;
    for (const auto &d : meta.At("shape").arr_val) {
      dims.push_back(d.AsInt());
    }
    const auto &offsets = meta.At("data_offsets").arr_val;
    CHECK_EQ(offsets.size(), 2u);
    const int64_t begin = offsets[0].AsInt();
    const int64_t end = offsets[1].AsInt();
    CHECK_GE(begin, 0);
    CHECK_GE(end, begin);

    auto t = std::make_shared<Tensor>(dims, dt, Device());
    CHECK_EQ(static_cast<size_t>(end - begin), t->SizeInBytes())
        << "Safetensors byte size mismatch for tensor " << key;
    ifs.seekg(data_base + static_cast<std::streamoff>(begin));
    ifs.read(reinterpret_cast<char *>(t->DataPtr()),
             static_cast<std::streamsize>(t->SizeInBytes()));
    CHECK(ifs.good()) << "Truncated safetensors payload for tensor " << key;
    loaded.emplace(key, std::move(t));
  }
  return loaded;
}

void LoadSafetensors(const std::string &path, nn::Module &model, bool strict) {
  const auto loaded = ReadSafetensors(path);
  auto state = model.StateDict();
  for (const auto &[key, target] : state) {
    auto it = loaded.find(key);
    if (it == loaded.end()) {
      CHECK(!strict) << "Missing key in safetensors file: " << key;
      continue;
    }
    std::shared_ptr<Tensor> src_t = it->second;
    if (src_t->Dims().empty() && target->Dims() == std::vector<int64_t>{1}) {
      auto reshaped =
          std::make_shared<Tensor>(target->Dims(), src_t->Dtype(), Device());
      std::memcpy(reshaped->DataPtr(), src_t->DataPtr(), src_t->SizeInBytes());
      src_t = reshaped;
    } else {
      CHECK(src_t->Dims() == target->Dims()) << "Shape mismatch for " << key;
    }
    auto moved = std::make_shared<Tensor>(src_t->To(target->GetDevice()));
    if (moved->Dtype() != target->Dtype()) {
      moved = std::make_shared<Tensor>(moved->To(target->Dtype()));
    }
    target->CopyFrom(*moved);
  }
}

}  // namespace infini_train::vision
