#include "example/cifar10/dataset.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"

namespace {
namespace fs = std::filesystem;

std::string ResolveCifarBinDir(const std::string &root_dir) {
  fs::path p(root_dir);
  if (fs::exists(p / "data_batch_1.bin")) {
    return p.string();
  }
  if (fs::exists(p / "cifar-10-batches-bin" / "data_batch_1.bin")) {
    return (p / "cifar-10-batches-bin").string();
  }
  LOG(FATAL) << "Could not locate CIFAR-10 binary files (data_batch_1.bin) "
             << "under " << root_dir;
  return root_dir;
}
}  // namespace

CIFAR10Dataset::CIFAR10Dataset(const std::string &root_dir, bool train,
                               bool augment, uint64_t seed)
    : train_(train),
      augment_(augment && train),
      rng_(static_cast<uint32_t>(seed)) {
  const std::string bin_dir = ResolveCifarBinDir(root_dir);
  const size_t total_samples =
      train_ ? 5 * kSamplesPerBatchFile : kSamplesPerBatchFile;
  images_.resize(total_samples * kChannels * kHeight * kWidth);
  labels_.resize(total_samples);
  order_.resize(total_samples);
  std::iota(order_.begin(), order_.end(), 0);

  if (train_) {
    for (int i = 1; i <= 5; ++i) {
      const std::string path =
          (fs::path(bin_dir) / ("data_batch_" + std::to_string(i) + ".bin"))
              .string();
      LoadBinFile(path, static_cast<size_t>(i - 1) * kSamplesPerBatchFile);
    }
  } else {
    const std::string path = (fs::path(bin_dir) / "test_batch.bin").string();
    LoadBinFile(path, 0);
  }
}

void CIFAR10Dataset::LoadBinFile(const std::string &path,
                                 size_t offset_samples) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  CHECK(ifs.is_open()) << "Failed to open CIFAR-10 binary file: " << path;
  const std::streamsize file_size = ifs.tellg();
  CHECK_EQ(file_size, kSamplesPerBatchFile * kRecordBytes)
      << "Unexpected file size for " << path;
  ifs.seekg(0, std::ios::beg);

  std::vector<uint8_t> buf(static_cast<size_t>(file_size));
  ifs.read(reinterpret_cast<char *>(buf.data()), file_size);
  CHECK(ifs.good()) << "Failed to read CIFAR-10 binary file: " << path;

  constexpr size_t kImageBytes = kChannels * kHeight * kWidth;
  for (size_t i = 0; i < static_cast<size_t>(kSamplesPerBatchFile); ++i) {
    const size_t sample_idx = offset_samples + i;
    const size_t record_offset = i * static_cast<size_t>(kRecordBytes);
    labels_[sample_idx] = static_cast<int64_t>(buf[record_offset]);
    std::memcpy(&images_[sample_idx * kImageBytes], &buf[record_offset + 1],
                kImageBytes);
  }
}

void CIFAR10Dataset::Shuffle(uint64_t seed) {
  std::mt19937 gen(static_cast<uint32_t>(seed));
  std::shuffle(order_.begin(), order_.end(), gen);
}

size_t CIFAR10Dataset::MappedIndex(size_t logical_idx) const {
  CHECK_LT(logical_idx, order_.size());
  return order_[logical_idx];
}

const std::vector<size_t> &CIFAR10Dataset::Order() const { return order_; }

void CIFAR10Dataset::SetOrder(const std::vector<size_t> &order) {
  CHECK_EQ(order.size(), order_.size());
  order_ = order;
}

std::string CIFAR10Dataset::RNGStateString() const {
  std::lock_guard<std::mutex> lock(rng_mutex_);
  std::ostringstream oss;
  oss << rng_;
  return oss.str();
}

void CIFAR10Dataset::LoadRNGStateString(const std::string &state) {
  std::lock_guard<std::mutex> lock(rng_mutex_);
  std::istringstream iss(state);
  iss >> rng_;
  CHECK(!iss.fail()) << "Failed to parse RNG state string";
}

size_t CIFAR10Dataset::Size() const { return labels_.size(); }

std::pair<std::shared_ptr<infini_train::Tensor>,
          std::shared_ptr<infini_train::Tensor>>
CIFAR10Dataset::operator[](size_t idx) const {
  CHECK_LT(idx, order_.size());
  const size_t sample_idx = order_[idx];

  auto img = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{kChannels, kHeight, kWidth},
      infini_train::DataType::kFLOAT32, infini_train::Device());
  auto label = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{1}, infini_train::DataType::kINT64,
      infini_train::Device());

  float *dst = static_cast<float *>(img->DataPtr());
  *static_cast<int64_t *>(label->DataPtr()) = labels_[sample_idx];

  int crop_top = 0;
  int crop_left = 0;
  bool flip_h = false;
  if (augment_) {
    std::lock_guard<std::mutex> lock(rng_mutex_);
    std::uniform_int_distribution<int> crop_dist(0, 8);
    std::uniform_real_distribution<float> flip_dist(0.0f, 1.0f);
    crop_top = crop_dist(rng_);
    crop_left = crop_dist(rng_);
    flip_h = (flip_dist(rng_) < 0.5f);
  }

  constexpr int kPad = 4;
  constexpr size_t kImageBytes = kChannels * kHeight * kWidth;
  const uint8_t *src_base = &images_[sample_idx * kImageBytes];

  for (int c = 0; c < kChannels; ++c) {
    const uint8_t *src_c = src_base + c * kHeight * kWidth;
    float *dst_c = dst + c * kHeight * kWidth;
    const float m = mean_[c];
    const float inv_s = 1.0f / std_[c];
    for (int oh = 0; oh < kHeight; ++oh) {
      const int ih = oh + crop_top - kPad;
      for (int ow = 0; ow < kWidth; ++ow) {
        const int eff_ow = flip_h ? (kWidth - 1 - ow) : ow;
        const int iw = eff_ow + crop_left - kPad;
        float val = 0.0f;
        if (ih >= 0 && ih < kHeight && iw >= 0 && iw < kWidth) {
          val = static_cast<float>(src_c[ih * kWidth + iw]) / 255.0f;
        }
        dst_c[oh * kWidth + ow] = (val - m) * inv_s;
      }
    }
  }

  return {img, label};
}

std::pair<std::shared_ptr<infini_train::Tensor>,
          std::shared_ptr<infini_train::Tensor>>
CIFAR10Dataset::GetBatch(const std::vector<size_t> &logical_indices) const {
  const int64_t n = static_cast<int64_t>(logical_indices.size());
  auto imgs = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{n, kChannels, kHeight, kWidth},
      infini_train::DataType::kFLOAT32, infini_train::Device());
  auto labels = std::make_shared<infini_train::Tensor>(
      std::vector<int64_t>{n}, infini_train::DataType::kINT64,
      infini_train::Device());

  float *img_ptr = static_cast<float *>(imgs->DataPtr());
  int64_t *lbl_ptr = static_cast<int64_t *>(labels->DataPtr());
  constexpr size_t kPlane = kChannels * kHeight * kWidth;

  for (size_t i = 0; i < logical_indices.size(); ++i) {
    auto [sample_img, sample_lbl] = (*this)[logical_indices[i]];
    std::memcpy(img_ptr + i * kPlane, sample_img->DataPtr(),
                kPlane * sizeof(float));
    lbl_ptr[i] = *static_cast<const int64_t *>(sample_lbl->DataPtr());
  }
  return {imgs, labels};
}
