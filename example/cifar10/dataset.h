#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "infini_train/include/dataset.h"
#include "infini_train/include/tensor.h"

class CIFAR10Dataset : public infini_train::Dataset {
 public:
  static constexpr int64_t kChannels = 3;
  static constexpr int64_t kHeight = 32;
  static constexpr int64_t kWidth = 32;
  static constexpr int64_t kNumClasses = 10;
  static constexpr int64_t kRecordBytes = 1 + kChannels * kHeight * kWidth;
  static constexpr int64_t kSamplesPerBatchFile = 10000;

  CIFAR10Dataset(const std::string &root_dir, bool train, bool augment = false,
                 uint64_t seed = 42);

  std::pair<std::shared_ptr<infini_train::Tensor>,
            std::shared_ptr<infini_train::Tensor>>
  operator[](size_t idx) const override;

  size_t Size() const override;

  void Shuffle(uint64_t seed);
  size_t MappedIndex(size_t logical_idx) const;
  const std::vector<size_t> &Order() const;
  void SetOrder(const std::vector<size_t> &order);
  std::string RNGStateString() const;
  void LoadRNGStateString(const std::string &state);

  // Helpers for fast whole-batch construction (deterministic or multi-epoch)
  std::pair<std::shared_ptr<infini_train::Tensor>,
            std::shared_ptr<infini_train::Tensor>>
  GetBatchRange(size_t start_idx, size_t end_idx) const override;

  std::pair<std::shared_ptr<infini_train::Tensor>,
            std::shared_ptr<infini_train::Tensor>>
  GetBatch(const std::vector<size_t> &logical_indices) const;

  void ReadBatchInto(size_t start_idx, size_t count, float *img_dst,
                     int64_t *lbl_dst) const;

 private:
  void LoadBinFile(const std::string &path, size_t offset_samples);
  void FillBatchBuffers(const size_t *logical_indices, size_t start_idx,
                        size_t count, float *img_ptr, int64_t *lbl_ptr) const;
  std::pair<std::shared_ptr<infini_train::Tensor>,
            std::shared_ptr<infini_train::Tensor>>
  BuildBatchInternal(const size_t *logical_indices, size_t start_idx,
                     size_t count, bool flat_2d) const;

  bool train_ = true;
  bool augment_ = false;
  std::vector<uint8_t> images_;  // [N, 3, 32, 32] uint8
  std::vector<int64_t> labels_;  // [N] int64
  std::vector<size_t> order_;    // permutation of [0, N)
  std::array<float, 3> mean_{0.4914f, 0.4822f, 0.4465f};
  std::array<float, 3> std_{0.2470f, 0.2435f, 0.2616f};
  mutable std::mt19937 rng_;
  mutable std::mutex rng_mutex_;
};
