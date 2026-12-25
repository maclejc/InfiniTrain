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

void CIFAR10Dataset::FillBatchBuffers(const size_t *logical_indices,
                                      size_t start_idx, size_t count,
                                      float *img_ptr, int64_t *lbl_ptr) const {
  if (count == 0) {
    return;
  }
  const int64_t n = static_cast<int64_t>(count);
  constexpr int64_t kPlane = kChannels * kHeight * kWidth;

  std::vector<uint8_t> crop_tops;
  std::vector<uint8_t> crop_lefts;
  std::vector<uint8_t> flips;
  if (augment_) {
    crop_tops.resize(count);
    crop_lefts.resize(count);
    flips.resize(count);
    std::lock_guard<std::mutex> lock(rng_mutex_);
    std::uniform_int_distribution<int> crop_dist(0, 8);
    std::uniform_real_distribution<float> flip_dist(0.0f, 1.0f);
    for (size_t i = 0; i < count; ++i) {
      crop_tops[i] = static_cast<uint8_t>(crop_dist(rng_));
      crop_lefts[i] = static_cast<uint8_t>(crop_dist(rng_));
      flips[i] = static_cast<uint8_t>(flip_dist(rng_) < 0.5f ? 1 : 0);
    }
  }

  constexpr int kPad = 4;
  constexpr size_t kImageBytes =
      static_cast<size_t>(kChannels * kHeight * kWidth);
  const float inv_std0 = 1.0f / std_[0];
  const float inv_std1 = 1.0f / std_[1];
  const float inv_std2 = 1.0f / std_[2];
  const std::array<float, 3> inv_stds{inv_std0, inv_std1, inv_std2};

  [[maybe_unused]] const int omp_threads =
      static_cast<int>(std::clamp<int64_t>((n + 15) / 16, 1, 4));
#pragma omp parallel for schedule(static) num_threads(omp_threads) if (n >= 16)
  for (int64_t i = 0; i < n; ++i) {
    const size_t logical_idx = logical_indices != nullptr
                                   ? logical_indices[static_cast<size_t>(i)]
                                   : (start_idx + static_cast<size_t>(i));
    const size_t sample_idx = order_[logical_idx];
    lbl_ptr[i] = labels_[sample_idx];

    float *dst = img_ptr + i * kPlane;
    const uint8_t *src_base = &images_[sample_idx * kImageBytes];
    if (!augment_) {
      for (int c = 0; c < kChannels; ++c) {
        const uint8_t *src_c = src_base + c * kHeight * kWidth;
        float *dst_c = dst + c * kHeight * kWidth;
        const float m = mean_[c];
        const float inv_s = inv_stds[c];
        for (int p = 0; p < kHeight * kWidth; ++p) {
          dst_c[p] =
              (static_cast<float>(src_c[p]) * (1.0f / 255.0f) - m) * inv_s;
        }
      }
    } else {
      const int crop_top = static_cast<int>(crop_tops[static_cast<size_t>(i)]);
      const int crop_left =
          static_cast<int>(crop_lefts[static_cast<size_t>(i)]);
      const bool flip_h = (flips[static_cast<size_t>(i)] != 0);
      for (int c = 0; c < kChannels; ++c) {
        const uint8_t *src_c = src_base + c * kHeight * kWidth;
        float *dst_c = dst + c * kHeight * kWidth;
        const float m = mean_[c];
        const float inv_s = inv_stds[c];
        for (int oh = 0; oh < kHeight; ++oh) {
          const int ih = oh + crop_top - kPad;
          float *dst_row = dst_c + oh * kWidth;
          if (ih < 0 || ih >= kHeight) {
            const float pad_val = -m * inv_s;
            std::fill_n(dst_row, kWidth, pad_val);
            continue;
          }
          const uint8_t *src_row = src_c + ih * kWidth;
          for (int ow = 0; ow < kWidth; ++ow) {
            const int eff_ow = flip_h ? (kWidth - 1 - ow) : ow;
            const int iw = eff_ow + crop_left - kPad;
            float val = 0.0f;
            if (iw >= 0 && iw < kWidth) {
              val = static_cast<float>(src_row[iw]) * (1.0f / 255.0f);
            }
            dst_row[ow] = (val - m) * inv_s;
          }
        }
      }
    }
  }
}

std::pair<std::shared_ptr<infini_train::Tensor>,
          std::shared_ptr<infini_train::Tensor>>
CIFAR10Dataset::BuildBatchInternal(const size_t *logical_indices,
                                   size_t start_idx, size_t count,
                                   bool flat_2d) const {
  const int64_t n = static_cast<int64_t>(count);
  constexpr int64_t kPlane = kChannels * kHeight * kWidth;
  const std::vector<int64_t> img_dims =
      flat_2d ? std::vector<int64_t>{n, kPlane}
              : std::vector<int64_t>{n, kChannels, kHeight, kWidth};
  const std::vector<int64_t> lbl_dims =
      flat_2d ? std::vector<int64_t>{n, 1} : std::vector<int64_t>{n};

  auto imgs = std::make_shared<infini_train::Tensor>(
      img_dims, infini_train::DataType::kFLOAT32, infini_train::Device());
  auto labels = std::make_shared<infini_train::Tensor>(
      lbl_dims, infini_train::DataType::kINT64, infini_train::Device());
  FillBatchBuffers(logical_indices, start_idx, count,
                   static_cast<float *>(imgs->DataPtr()),
                   static_cast<int64_t *>(labels->DataPtr()));
  return {imgs, labels};
}

void CIFAR10Dataset::ReadBatchInto(size_t start_idx, size_t count,
                                   float *img_dst, int64_t *lbl_dst) const {
  CHECK_LE(start_idx + count, order_.size());
  FillBatchBuffers(nullptr, start_idx, count, img_dst, lbl_dst);
}

std::pair<std::shared_ptr<infini_train::Tensor>,
          std::shared_ptr<infini_train::Tensor>>
CIFAR10Dataset::GetBatchRange(size_t start_idx, size_t end_idx) const {
  CHECK_LE(start_idx, end_idx);
  CHECK_LE(end_idx, order_.size());
  return BuildBatchInternal(nullptr, start_idx, end_idx - start_idx, true);
}

std::pair<std::shared_ptr<infini_train::Tensor>,
          std::shared_ptr<infini_train::Tensor>>
CIFAR10Dataset::GetBatch(const std::vector<size_t> &logical_indices) const {
  for (size_t idx : logical_indices) {
    CHECK_LT(idx, order_.size());
  }
  return BuildBatchInternal(logical_indices.data(), 0, logical_indices.size(),
                            false);
}
