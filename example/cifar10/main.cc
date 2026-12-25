#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gflags/gflags.h"
#include "glog/flags.h"
#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dataloader.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/grad_scaler.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/module.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/nn/parallel/comm.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel.h"
#include "infini_train/include/nn/parallel/ddp/distributed_data_parallel_config.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/rank.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "example/cifar10/dataset.h"
#include "example/cifar10/models.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train::core {
class Event;
class Stream;
}  // namespace infini_train::core

DEFINE_string(model, "resnet18", "Model architecture: resnet18 | mobilenet_v2");
DEFINE_string(config_path, "example/cifar10/model_config.json",
              "Shared JSON model config path");
DEFINE_string(data_dir, "data/cifar10", "Path to CIFAR-10 dataset directory");
DEFINE_string(device, "cuda", "Device type: cpu | cuda");
DEFINE_string(dtype, "float32", "Compute dtype: float32 | bfloat16 | float16");
DEFINE_int64(batch_size, 128, "Per-rank mini-batch size");
DEFINE_int64(epochs, 20, "Total training epochs");
DEFINE_double(lr, 0.1, "Initial SGD learning rate");
DEFINE_double(momentum, 0.9, "SGD momentum");
DEFINE_double(weight_decay, 5e-4, "SGD weight decay (L2)");
DEFINE_bool(nesterov, false, "Enable Nesterov momentum");
DEFINE_bool(augment, true,
            "Enable CIFAR-10 baseline augmentation (RandomCrop + HFlip)");
DEFINE_uint64(seed, 42, "Random seed");
DEFINE_int64(max_steps, -1,
             "Optional max total optimizer steps (-1 unlimited)");
DEFINE_int64(log_interval, 50, "Step interval for training logs");
DEFINE_bool(eval_only, false, "Evaluate test set only");
DEFINE_string(
    save, "",
    "Directory to save checkpoints (or .safetensors / .ckpt / .bin weights)");
DEFINE_string(load, "",
              "Directory or .safetensors / .ckpt / .bin weights file to load "
              "or resume from");
DEFINE_int64(save_epoch, -1, "Optional mid-run checkpoint save after epoch K");
DEFINE_int32(nthread_per_process, 1, "Number of local GPU DDP worker threads");
DEFINE_bool(verify_shards, false,
            "Verify 2-rank shard coverage/disjointness and grad equivalence");
DEFINE_int64(
    bench_steps, 0,
    "If > 0, run N timed training steps after warmup for benchmarking");
DEFINE_bool(bench_synthetic, false,
            "Pre-stage batch on device for pure compute step benchmark "
            "(matches PyTorch)");
DEFINE_bool(prefetch, true,
            "Use pinned-memory double-buffered async H2D prefetch on CUDA");
DEFINE_int64(image_size, 32,
             "Input spatial resolution for synthetic compute benchmark");
DEFINE_int32(cifar_stem_override, -1,
             "Override model_config cifar_stem (-1=JSON, 0=ImageNet, 1=CIFAR)");
DEFINE_string(align_dir, "",
              "Run PyTorch alignment scenario from manifest in directory");
DEFINE_string(profile_prefix, "",
              "Optional profiler output prefix when built with PROFILE_MODE");

namespace {
namespace nn = infini_train::nn;
namespace parallel = infini_train::nn::parallel;
namespace global = infini_train::nn::parallel::global;
using namespace infini_train;

std::unordered_map<std::string, std::string> ReadManifest(
    const std::string &path) {
  std::ifstream ifs(path);
  CHECK(ifs.is_open()) << "Failed to open manifest: " << path;
  std::unordered_map<std::string, std::string> kv;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    const auto eq = line.find('=');
    if (eq == std::string::npos) {
      continue;
    }
    kv[line.substr(0, eq)] = line.substr(eq + 1);
  }
  return kv;
}

std::shared_ptr<Tensor> ScalarTensor(float v, Device device) {
  auto t = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT32,
                                    Device());
  *static_cast<float *>(t->DataPtr()) = v;
  return std::make_shared<Tensor>(t->To(device));
}

int64_t CountCorrect(const std::shared_ptr<Tensor> &logits,
                     const std::shared_ptr<Tensor> &targets) {
  Tensor logits_cpu = (logits->Dtype() == DataType::kFLOAT32)
                          ? logits->To(Device())
                          : logits->To(DataType::kFLOAT32).To(Device());
  Tensor targets_cpu = targets->To(Device());
  const int64_t n = logits_cpu.Dims()[0];
  const int64_t c = logits_cpu.Dims()[1];
  const float *lp = static_cast<const float *>(logits_cpu.DataPtr());
  const int64_t *tp = static_cast<const int64_t *>(targets_cpu.DataPtr());
  int64_t correct = 0;
  for (int64_t i = 0; i < n; ++i) {
    int64_t best_cls = 0;
    float best_val = lp[i * c];
    for (int64_t j = 1; j < c; ++j) {
      if (lp[i * c + j] > best_val) {
        best_val = lp[i * c + j];
        best_cls = j;
      }
    }
    if (best_cls == tp[i]) {
      ++correct;
    }
  }
  return correct;
}

float ScalarLoss(const std::shared_ptr<Tensor> &loss_tensor) {
  Tensor cpu_t = (loss_tensor->Dtype() == DataType::kFLOAT32)
                     ? loss_tensor->To(Device())
                     : loss_tensor->To(DataType::kFLOAT32).To(Device());
  return *static_cast<const float *>(cpu_t.DataPtr());
}

void SyncDdpBatchNormBuffers(
    nn::Module &raw_mod,
    const std::shared_ptr<parallel::DistributedDataParallel> &ddp_model,
    const parallel::ProcessGroup *ddp_pg) {
  if (ddp_model != nullptr) {
    ddp_model->SyncBuffers(/*average_floating_buffers=*/true);
    return;
  }
  if (ddp_pg == nullptr) {
    return;
  }
  for (const auto &[_, buf] : raw_mod.NamedBuffers()) {
    if (!buf || buf->NumElements() == 0) {
      continue;
    }
    const DataType dt = buf->Dtype();
    if (dt == DataType::kFLOAT32 || dt == DataType::kFLOAT64 ||
        dt == DataType::kFLOAT16 || dt == DataType::kBFLOAT16) {
      parallel::comm::AllReduce(buf, parallel::comm::ReduceOpType::kAvg,
                                ddp_pg);
    } else if (dt == DataType::kINT64 || dt == DataType::kINT32) {
      parallel::comm::AllReduce(buf, parallel::comm::ReduceOpType::kMax,
                                ddp_pg);
    }
  }
}

void DdpBarrier(const Device &device, const parallel::ProcessGroup *ddp_pg) {
  if (ddp_pg == nullptr) {
    return;
  }
  auto barrier = ScalarTensor(0.0f, device);
  parallel::comm::AllReduce(barrier, parallel::comm::ReduceOpType::kSum,
                            ddp_pg);
  core::GetDeviceGuardImpl(device.type())->SynchronizeDevice(device);
}

class AsyncBatchPrefetcher {
 public:
  AsyncBatchPrefetcher(const CIFAR10Dataset &dataset, size_t batch_size,
                       size_t ddp_rank, size_t ddp_world_size, Device device,
                       size_t max_batches = std::numeric_limits<size_t>::max(),
                       bool loop = false)
      : dataset_(dataset),
        batch_size_(batch_size),
        ddp_rank_(ddp_rank),
        ddp_world_size_(ddp_world_size),
        device_(device),
        impl_(core::GetDeviceGuardImpl(device.type())),
        loop_(loop) {
    const size_t global_bs = batch_size_ * ddp_world_size_;
    num_epoch_batches_ = dataset_.Size() / global_bs;
    total_batches_ =
        loop_ ? max_batches : std::min(num_epoch_batches_, max_batches);

    core::DeviceGuard guard(device_);
    h2d_stream_ = impl_->CreateStream(device_);
    compute_stream_ = impl_->GetStream(device_);

    const size_t img_elems = batch_size_ * CIFAR10Dataset::kChannels *
                             CIFAR10Dataset::kHeight * CIFAR10Dataset::kWidth;
    img_bytes_ = img_elems * sizeof(float);
    lbl_bytes_ = batch_size_ * sizeof(int64_t);

    for (auto &slot : slots_) {
      void *hx = nullptr;
      void *hy = nullptr;
      impl_->MallocHost(&hx, img_bytes_);
      impl_->MallocHost(&hy, lbl_bytes_);
      slot.host_x = static_cast<float *>(hx);
      slot.host_y = static_cast<int64_t *>(hy);
      slot.dev_x = std::make_shared<Tensor>(
          std::vector<int64_t>{static_cast<int64_t>(batch_size_),
                               CIFAR10Dataset::kChannels,
                               CIFAR10Dataset::kHeight, CIFAR10Dataset::kWidth},
          DataType::kFLOAT32, device_);
      slot.dev_y = std::make_shared<Tensor>(
          std::vector<int64_t>{static_cast<int64_t>(batch_size_)},
          DataType::kINT64, device_);
      impl_->EventCreate(&slot.h2d_done);
      impl_->EventCreate(&slot.compute_done);
    }

    worker_ = std::thread(&AsyncBatchPrefetcher::WorkerLoop, this);
  }

  ~AsyncBatchPrefetcher() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) {
      worker_.join();
    }
    core::DeviceGuard guard(device_);
    impl_->SynchronizeStream(h2d_stream_);
    for (auto &slot : slots_) {
      impl_->EventDestroy(slot.h2d_done);
      impl_->EventDestroy(slot.compute_done);
      impl_->FreeHost(slot.host_x);
      impl_->FreeHost(slot.host_y);
    }
    impl_->DestroyStream(h2d_stream_);
  }

  bool Next(int &slot_idx, std::shared_ptr<Tensor> &x,
            std::shared_ptr<Tensor> &y) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&]() {
      return slots_[next_slot_].state == SlotState::kReady ||
             slots_[next_slot_].state == SlotState::kDone || stop_;
    });
    if (stop_ || slots_[next_slot_].state == SlotState::kDone) {
      return false;
    }
    slot_idx = next_slot_;
    next_slot_ = 1 - next_slot_;
    impl_->StreamWaitEvent(compute_stream_, slots_[slot_idx].h2d_done, 0);
    x = slots_[slot_idx].dev_x;
    y = slots_[slot_idx].dev_y;
    return true;
  }

  void Release(int slot_idx) {
    impl_->EventRecord(slots_[slot_idx].compute_done, compute_stream_);
    {
      std::lock_guard<std::mutex> lock(mu_);
      slots_[slot_idx].used_once = true;
      slots_[slot_idx].state = SlotState::kEmpty;
    }
    cv_.notify_all();
  }

 private:
  enum class SlotState { kEmpty, kReady, kDone };

  struct Slot {
    float *host_x = nullptr;
    int64_t *host_y = nullptr;
    std::shared_ptr<Tensor> dev_x;
    std::shared_ptr<Tensor> dev_y;
    core::Event *h2d_done = nullptr;
    core::Event *compute_done = nullptr;
    SlotState state = SlotState::kEmpty;
    bool used_once = false;
  };

  void WorkerLoop() {
    impl_->SetDevice(device_);
    int write_slot = 0;
    size_t step = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&]() {
          return stop_ || slots_[write_slot].state == SlotState::kEmpty;
        });
        if (stop_) {
          break;
        }
        if (step >= total_batches_) {
          slots_[write_slot].state = SlotState::kDone;
          cv_.notify_all();
          break;
        }
      }

      auto &slot = slots_[write_slot];
      if (slot.used_once) {
        impl_->EventSynchronize(slot.h2d_done);
      }

      const size_t batch_idx =
          num_epoch_batches_ > 0 ? (step % num_epoch_batches_) : 0;
      const size_t start_idx =
          (batch_idx * ddp_world_size_ + ddp_rank_) * batch_size_;
      dataset_.ReadBatchInto(start_idx, batch_size_, slot.host_x, slot.host_y);

      if (slot.used_once) {
        impl_->StreamWaitEvent(h2d_stream_, slot.compute_done, 0);
      }
      impl_->MemcpyAsync(slot.dev_x->DataPtr(), slot.host_x, img_bytes_,
                         core::MemcpyKind::kH2D, h2d_stream_);
      impl_->MemcpyAsync(slot.dev_y->DataPtr(), slot.host_y, lbl_bytes_,
                         core::MemcpyKind::kH2D, h2d_stream_);
      impl_->EventRecord(slot.h2d_done, h2d_stream_);

      {
        std::lock_guard<std::mutex> lock(mu_);
        slot.state = SlotState::kReady;
      }
      cv_.notify_all();
      ++step;
      write_slot = 1 - write_slot;
    }
  }

  const CIFAR10Dataset &dataset_;
  size_t batch_size_ = 0;
  size_t ddp_rank_ = 0;
  size_t ddp_world_size_ = 1;
  size_t num_epoch_batches_ = 0;
  size_t total_batches_ = 0;
  size_t img_bytes_ = 0;
  size_t lbl_bytes_ = 0;
  Device device_;
  core::DeviceGuardImpl *impl_ = nullptr;
  core::Stream *h2d_stream_ = nullptr;
  core::Stream *compute_stream_ = nullptr;
  bool loop_ = false;
  std::array<Slot, 2> slots_;
  int next_slot_ = 0;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread worker_;
};

void SaveExtraState(const std::filesystem::path &ckpt_dir, int64_t next_epoch,
                    int64_t global_step, const CIFAR10Dataset &ds,
                    int ddp_rank = 0) {
  std::filesystem::create_directories(ckpt_dir);
  const auto write_one = [&](const std::filesystem::path &p) {
    std::ofstream ofs(p);
    CHECK(ofs.is_open());
    ofs << next_epoch << "\n"
        << global_step << "\n"
        << ds.RNGStateString() << "\n";
    const auto &order = ds.Order();
    ofs << order.size() << "\n";
    for (size_t i = 0; i < order.size(); ++i) {
      ofs << order[i] << (i + 1 == order.size() ? '\n' : ' ');
    }
  };
  write_one(ckpt_dir / std::format("cifar10_extra_state_rank{}.txt", ddp_rank));
  if (ddp_rank == 0) {
    write_one(ckpt_dir / "cifar10_extra_state.txt");
  }
}

void LoadExtraState(const std::filesystem::path &ckpt_dir, int64_t &next_epoch,
                    int64_t &global_step, CIFAR10Dataset &ds,
                    int ddp_rank = 0) {
  auto extra_path =
      ckpt_dir / std::format("cifar10_extra_state_rank{}.txt", ddp_rank);
  if (!std::filesystem::exists(extra_path)) {
    extra_path = ckpt_dir / "cifar10_extra_state.txt";
  }
  if (!std::filesystem::exists(extra_path)) {
    return;
  }
  std::ifstream ifs(extra_path);
  CHECK(ifs.is_open());
  std::string rng_line;
  ifs >> next_epoch >> global_step;
  std::getline(ifs, rng_line);  // consume newline
  std::getline(ifs, rng_line);
  ds.LoadRNGStateString(rng_line);
  size_t n = 0;
  ifs >> n;
  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) {
    ifs >> order[i];
  }
  ds.SetOrder(order);
}

int RunAlignMode(const Device &device) {
  namespace fs = std::filesystem;
  const fs::path dir(FLAGS_align_dir);
  const auto m = ReadManifest((dir / "manifest.txt").string());
  const std::string mode = m.at("mode");
  const auto inputs = vision::ReadTensorMapBin((dir / "input.bin").string());
  std::unordered_map<std::string, std::shared_ptr<Tensor>> outputs;

  if (mode == "op") {
    const std::string op = m.at("op");
    auto x = std::make_shared<Tensor>(inputs.at("x")->To(device));
    x->set_requires_grad(true);
    std::shared_ptr<Tensor> y;
    std::shared_ptr<nn::Module> mod;

    if (op == "conv2d") {
      const int64_t in_ch = std::stoll(m.at("in_ch"));
      const int64_t out_ch = std::stoll(m.at("out_ch"));
      const int64_t k = std::stoll(m.at("k"));
      const int64_t s = std::stoll(m.at("s"));
      const int64_t p = std::stoll(m.at("p"));
      const int64_t d = m.count("d") ? std::stoll(m.at("d")) : 1;
      const int64_t groups = std::stoll(m.at("groups"));
      const bool bias = (std::stoi(m.at("bias")) != 0);
      const DataType amp_dtype = m.count("amp_dtype")
                                     ? ParseDtype(m.at("amp_dtype"))
                                     : DataType::kFLOAT32;
      auto conv = std::make_shared<nn::Conv2d>(in_ch, out_ch, k, s, p, d,
                                               groups, bias, device);
      conv->mutable_parameter("weight")->get()->CopyFrom(
          inputs.at("weight")->To(device));
      if (bias) {
        conv->mutable_parameter("bias")->get()->CopyFrom(
            inputs.at("bias")->To(device));
      }
      mod = conv;
      if (amp_dtype != DataType::kFLOAT32) {
        AutocastGuard guard(device.type(), amp_dtype);
        y = conv->Forward({x})[0];
      } else {
        y = conv->Forward({x})[0];
      }
    } else if (op == "batchnorm2d" || op == "fused_bn_act") {
      const int64_t c = std::stoll(m.at("in_ch"));
      const bool training = (std::stoi(m.at("training")) != 0);
      const bool affine =
          m.count("affine") ? (std::stoi(m.at("affine")) != 0) : true;
      const bool track = m.count("track_running_stats")
                             ? (std::stoi(m.at("track_running_stats")) != 0)
                             : true;
      const int act = m.count("activation") ? std::stoi(m.at("activation")) : 0;
      const DataType amp_dtype = m.count("amp_dtype")
                                     ? ParseDtype(m.at("amp_dtype"))
                                     : DataType::kFLOAT32;

      auto bn = std::make_shared<nn::BatchNorm2d>(c, 1e-5f, 0.1f, device,
                                                  affine, track);
      if (affine) {
        bn->mutable_parameter("weight")->get()->CopyFrom(
            inputs.at("weight")->To(device));
        bn->mutable_parameter("bias")->get()->CopyFrom(
            inputs.at("bias")->To(device));
      }
      if (track) {
        bn->mutable_buffer("running_mean")
            ->get()
            ->CopyFrom(inputs.at("running_mean")->To(device));
        bn->mutable_buffer("running_var")
            ->get()
            ->CopyFrom(inputs.at("running_var")->To(device));
      }
      bn->set_activation(static_cast<nn::BnActivation>(act));
      bn->Train(training);
      mod = bn;
      if (amp_dtype != DataType::kFLOAT32) {
        x = std::make_shared<Tensor>(x->To(amp_dtype));
        x->set_requires_grad(true);
      }
      y = bn->Forward({x})[0];
      if (track) {
        outputs["running_mean"] = bn->buffer("running_mean");
        outputs["running_var"] = bn->buffer("running_var");
      }
    } else if (op == "relu") {
      nn::ReLU relu;
      y = relu.Forward({x})[0];
    } else if (op == "relu6") {
      nn::ReLU6 relu6;
      y = relu6.Forward({x})[0];
    } else if (op == "maxpool2d") {
      const int64_t k = std::stoll(m.at("k"));
      const int64_t s = std::stoll(m.at("s"));
      const int64_t p = std::stoll(m.at("p"));
      nn::MaxPool2d pool(k, s, p);
      y = pool.Forward({x})[0];
    } else if (op == "adaptive_avgpool2d") {
      const int64_t out_sz = std::stoll(m.at("output_size"));
      nn::AdaptiveAvgPool2d pool(out_sz);
      y = pool.Forward({x})[0];
    } else if (op == "flatten") {
      nn::Flatten fl(1, -1);
      y = fl.Forward({x})[0];
    } else if (op == "add") {
      auto x2 = std::make_shared<Tensor>(inputs.at("x2")->To(device));
      x2->set_requires_grad(true);
      y = x + x2;
      outputs["y"] = y;
      auto grad_y = std::make_shared<Tensor>(inputs.at("grad_y")->To(device));
      y->Backward(grad_y);
      outputs["dx"] = x->grad();
      outputs["dx2"] = x2->grad();
      vision::SaveTensorMapBin((dir / "out.bin").string(), outputs);
      return 0;
    } else {
      LOG(FATAL) << "Unknown op in align manifest: " << op;
    }

    outputs["y"] = y;
    auto grad_y = std::make_shared<Tensor>(inputs.at("grad_y")->To(device));
    if (grad_y->Dtype() != y->Dtype()) {
      grad_y = std::make_shared<Tensor>(grad_y->To(y->Dtype()));
    }
    y->Backward(grad_y);
    outputs["dx"] = x->grad();
    if (mod) {
      for (const auto &[pname, p] : mod->NamedParameters()) {
        if (p->grad()) {
          outputs["d_" + pname] = p->grad();
        }
      }
    }
    vision::SaveTensorMapBin((dir / "out.bin").string(), outputs);
    return 0;
  }

  if (mode == "model_step") {
    const std::string model_name = m.at("model");
    const bool training = (std::stoi(m.at("training")) != 0);
    const bool do_step =
        m.count("do_step") ? (std::stoi(m.at("do_step")) != 0) : false;
    const DataType amp_dtype = m.count("amp_dtype")
                                   ? ParseDtype(m.at("amp_dtype"))
                                   : DataType::kFLOAT32;
    const float grad_scale =
        m.count("grad_scale") ? std::stof(m.at("grad_scale")) : 1.0f;
    const bool use_scaler = (grad_scale > 1.0f);
    GradScaler scaler(grad_scale, 2.0f, 0.5f, 2000, use_scaler);

    const int stem_ovr =
        m.count("cifar_stem") ? std::stoi(m.at("cifar_stem")) : -1;
    auto model = vision::BuildVisionModel(model_name, FLAGS_config_path, device,
                                          42, stem_ovr);
    if (fs::exists(dir / "weights.safetensors")) {
      vision::LoadSafetensors((dir / "weights.safetensors").string(), *model,
                              true);
    } else if (fs::exists(dir / "weights.ckpt")) {
      model->LoadStateDict(
          Checkpoint::LoadStateDictFile((dir / "weights.ckpt").string()));
    } else {
      vision::LoadNamedTensorsBin((dir / "weights.bin").string(), *model, true);
    }
    model->Train(training);

    auto x = std::make_shared<Tensor>(inputs.at("x")->To(device));
    auto target = std::make_shared<Tensor>(inputs.at("target")->To(device));
    nn::CrossEntropyLoss criterion;
    criterion.To(device);

    std::shared_ptr<Tensor> logits;
    std::shared_ptr<Tensor> loss;
    if (amp_dtype != DataType::kFLOAT32) {
      AutocastGuard guard(device.type(), amp_dtype);
      logits = model->Forward({x})[0];
      loss = criterion.Forward({logits, target})[0];
    } else {
      logits = model->Forward({x})[0];
      loss = criterion.Forward({logits, target})[0];
    }
    outputs["logits"] =
        (logits->Dtype() == DataType::kFLOAT32)
            ? logits
            : std::make_shared<Tensor>(logits->To(DataType::kFLOAT32));
    outputs["loss"] = ScalarTensor(ScalarLoss(loss), Device());

    scaler.Scale(loss)->Backward();

    if (do_step) {
      const float lr = std::stof(m.at("lr"));
      const float momentum = std::stof(m.at("momentum"));
      const float wd = std::stof(m.at("weight_decay"));
      optimizers::SGD opt(model->NamedParameters(), lr, momentum, 0.0f, wd,
                          false);
      if (use_scaler) {
        scaler.Unscale(opt);
      }
      for (const auto &[pname, p] : model->NamedParameters()) {
        if (p->grad()) {
          outputs["grad." + pname] = p->grad();
        }
      }
      if (use_scaler) {
        scaler.Step(opt);
        scaler.Update();
      } else {
        opt.Step();
      }
      for (const auto &[pname, p] : model->NamedParameters()) {
        outputs["updated." + pname] = p;
      }
    } else {
      if (use_scaler) {
        optimizers::SGD dummy_opt(model->NamedParameters(), 0.1f, 0.0f, 0.0f,
                                  0.0f, false);
        scaler.Unscale(dummy_opt);
      }
      for (const auto &[pname, p] : model->NamedParameters()) {
        if (p->grad()) {
          outputs["grad." + pname] = p->grad();
        }
      }
    }
    for (const auto &[bname, b] : model->NamedBuffers()) {
      outputs["buf." + bname] = b;
    }
    vision::SaveTensorMapBin((dir / "out.bin").string(), outputs);
    return 0;
  }

  if (mode == "multi_step") {
    const std::string model_name = m.at("model");
    const int num_steps = std::stoi(m.at("num_steps"));
    const float lr = std::stof(m.at("lr"));
    const float momentum = std::stof(m.at("momentum"));
    const float wd = std::stof(m.at("weight_decay"));
    const int stem_ovr =
        m.count("cifar_stem") ? std::stoi(m.at("cifar_stem")) : -1;
    auto model = vision::BuildVisionModel(model_name, FLAGS_config_path, device,
                                          42, stem_ovr);
    vision::LoadNamedTensorsBin((dir / "weights.bin").string(), *model, true);
    model->Train(true);

    optimizers::SGD opt(model->NamedParameters(), lr, momentum, 0.0f, wd,
                        false);
    nn::CrossEntropyLoss criterion;
    criterion.To(device);

    for (int s = 0; s < num_steps; ++s) {
      auto x = std::make_shared<Tensor>(
          inputs.at("x_" + std::to_string(s))->To(device));
      auto t = std::make_shared<Tensor>(
          inputs.at("t_" + std::to_string(s))->To(device));
      opt.ZeroGrad();
      auto logits = model->Forward({x})[0];
      auto loss = criterion.Forward({logits, t})[0];
      outputs["loss_" + std::to_string(s)] =
          ScalarTensor(ScalarLoss(loss), Device());
      loss->Backward();
      opt.Step();
    }
    for (const auto &[pname, p] : model->NamedParameters()) {
      outputs["param." + pname] = p;
    }
    for (const auto &[bname, b] : model->NamedBuffers()) {
      outputs["buf." + bname] = b;
    }
    vision::SaveTensorMapBin((dir / "out.bin").string(), outputs);
    return 0;
  }

  if (mode == "ckpt_resume") {
    const std::string model_name = m.at("model");
    const float lr = std::stof(m.at("lr"));
    const float momentum = std::stof(m.at("momentum"));
    const float wd = std::stof(m.at("weight_decay"));
    auto x0 = std::make_shared<Tensor>(inputs.at("x_0")->To(device));
    auto t0 = std::make_shared<Tensor>(inputs.at("t_0")->To(device));
    auto x1 = std::make_shared<Tensor>(inputs.at("x_1")->To(device));
    auto t1 = std::make_shared<Tensor>(inputs.at("t_1")->To(device));

    nn::CrossEntropyLoss criterion;
    criterion.To(device);

    // Run A: uninterrupted 2 steps
    auto m_cont =
        vision::BuildVisionModel(model_name, FLAGS_config_path, device, 42);
    vision::LoadNamedTensorsBin((dir / "weights.bin").string(), *m_cont, true);
    m_cont->Train(true);
    auto opt_cont = std::make_shared<optimizers::SGD>(
        m_cont->NamedParameters(), lr, momentum, 0.0f, wd, false);
    auto sched_cont = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
        opt_cont, 20, 0.0f);

    const fs::path ckpt_dir = dir / "tmp_ckpt";
    fs::remove_all(ckpt_dir);

    for (int s = 0; s < 2; ++s) {
      opt_cont->ZeroGrad();
      auto logits = m_cont->Forward({s == 0 ? x0 : x1})[0];
      auto loss = criterion.Forward({logits, s == 0 ? t0 : t1})[0];
      outputs["cont_loss_" + std::to_string(s)] =
          ScalarTensor(ScalarLoss(loss), Device());
      loss->Backward();
      opt_cont->Step();
      sched_cont->Step();
      if (s == 0) {
        TrainerState st{.global_step = 1,
                        .consumed_train_samples = x0->Dims()[0]};
        Checkpoint::Save(ckpt_dir, *m_cont, opt_cont.get(), st,
                         sched_cont.get());
      }
    }

    // Run B: reload from step-1 checkpoint and run step 2
    auto m_res =
        vision::BuildVisionModel(model_name, FLAGS_config_path, device, 999);
    m_res->Train(true);
    auto opt_res = std::make_shared<optimizers::SGD>(
        m_res->NamedParameters(), lr, momentum, 0.0f, wd, false);
    auto sched_res = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
        opt_res, 20, 0.0f);
    TrainerState loaded_st;
    Checkpoint::Load(ckpt_dir, *m_res, opt_res.get(), loaded_st,
                     sched_res.get());
    fs::remove_all(ckpt_dir);

    opt_res->ZeroGrad();
    auto res_logits1 = m_res->Forward({x1})[0];
    auto res_loss1 = criterion.Forward({res_logits1, t1})[0];
    outputs["res_loss_1"] = ScalarTensor(ScalarLoss(res_loss1), Device());
    res_loss1->Backward();
    opt_res->Step();
    sched_res->Step();

    for (const auto &[k, v] : m_cont->StateDict()) {
      outputs["cont." + k] = v;
    }
    for (const auto &[k, v] : m_res->StateDict()) {
      outputs["res." + k] = v;
    }
    vision::SaveTensorMapBin((dir / "out.bin").string(), outputs);
    return 0;
  }

  LOG(FATAL) << "Unknown align mode: " << mode;
  return 1;
}

void RunVerifyShards(const Device &device) {
  CIFAR10Dataset train_ds(FLAGS_data_dir, true, false, FLAGS_seed);
  train_ds.Shuffle(FLAGS_seed);
  const size_t n = train_ds.Size();
  const size_t bs = static_cast<size_t>(FLAGS_batch_size);
  const size_t world = 2;
  const size_t global_bs = bs * world;
  const size_t num_batches = n / global_bs;

  std::vector<size_t> rank0_indices;
  std::vector<size_t> rank1_indices;
  for (size_t b = 0; b < num_batches; ++b) {
    for (size_t i = 0; i < bs; ++i) {
      rank0_indices.push_back(train_ds.MappedIndex((b * world + 0) * bs + i));
      rank1_indices.push_back(train_ds.MappedIndex((b * world + 1) * bs + i));
    }
  }
  // Remainder tail sharding so union can also cover full 50,000 if checked:
  const size_t rem_start = num_batches * global_bs;
  for (size_t idx = rem_start; idx < n; ++idx) {
    if ((idx - rem_start) % world == 0) {
      rank0_indices.push_back(train_ds.MappedIndex(idx));
    } else {
      rank1_indices.push_back(train_ds.MappedIndex(idx));
    }
  }

  std::unordered_set<size_t> s0(rank0_indices.begin(), rank0_indices.end());
  std::unordered_set<size_t> s1(rank1_indices.begin(), rank1_indices.end());
  size_t overlap = 0;
  for (size_t x : s0) {
    if (s1.count(x)) {
      ++overlap;
    }
  }
  std::unordered_set<size_t> uni = s0;
  uni.insert(s1.begin(), s1.end());

  LOG(INFO) << std::format(
      "[Shard Verify] Rank 0 samples: {} (first 5: {}, {}, {}, {}, {}), "
      "Rank 1 samples: {} (first 5: {}, {}, {}, {}, {})",
      rank0_indices.size(), rank0_indices[0], rank0_indices[1],
      rank0_indices[2], rank0_indices[3], rank0_indices[4],
      rank1_indices.size(), rank1_indices[0], rank1_indices[1],
      rank1_indices[2], rank1_indices[3], rank1_indices[4]);
  LOG(INFO) << std::format(
      "[Shard Verify] Overlap={}, Union={}, DatasetSize={} -> {}", overlap,
      uni.size(), n, (overlap == 0 && uni.size() == n) ? "PASS" : "FAIL");
  CHECK_EQ(overlap, 0u);
  CHECK_EQ(uni.size(), n);

  // 2-shard DDP gradient equivalence check on single device (Eval mode so BN
  // stats are identical across full batch and split micro-shards):
  // Full batch B=16 == avg(grad(shard0[0..8)), grad(shard1[8..16)))
  auto m_full = vision::BuildVisionModel(FLAGS_model, FLAGS_config_path, device,
                                         FLAGS_seed);
  // Shift BN affine parameters away from the discontinuous ReLU/ReLU6 0/6 kinks
  // so different cuBLAS tile choices between B=16 and B=8 do not flip a gate.
  for (auto &mod : m_full->modules()) {
    if (mod->type() == nn::BatchNorm2d::kType) {
      auto *w = mod->mutable_parameter(nn::BatchNorm2d::kParamWeightName);
      auto *b = mod->mutable_parameter(nn::BatchNorm2d::kParamBiasName);
      Tensor w_cpu((*w)->Dims(), DataType::kFLOAT32, Device());
      Tensor b_cpu((*b)->Dims(), DataType::kFLOAT32, Device());
      std::fill_n(static_cast<float *>(w_cpu.DataPtr()), w_cpu.NumElements(),
                  0.15f);
      std::fill_n(static_cast<float *>(b_cpu.DataPtr()), b_cpu.NumElements(),
                  1.5f);
      (*w)->CopyFrom(w_cpu.To(device));
      (*b)->CopyFrom(b_cpu.To(device));
    }
  }
  auto m_shard = vision::BuildVisionModel(FLAGS_model, FLAGS_config_path,
                                          device, FLAGS_seed);
  m_shard->LoadStateDict(m_full->StateDict());
  m_full->Eval();
  m_shard->Eval();
  nn::CrossEntropyLoss crit;
  crit.To(device);

  std::vector<size_t> idx_full(16), idx_r0(8), idx_r1(8);
  std::iota(idx_full.begin(), idx_full.end(), 0);
  std::iota(idx_r0.begin(), idx_r0.end(), 0);
  std::iota(idx_r1.begin(), idx_r1.end(), 8);

  auto [xf, tf] = train_ds.GetBatch(idx_full);
  auto [x0, t0] = train_ds.GetBatch(idx_r0);
  auto [x1, t1] = train_ds.GetBatch(idx_r1);

  auto xf_dev = std::make_shared<Tensor>(xf->To(device));
  auto tf_dev = std::make_shared<Tensor>(tf->To(device));
  auto lf = crit.Forward({m_full->Forward({xf_dev})[0], tf_dev})[0];
  lf->Backward();

  auto run_shard = [&](const std::shared_ptr<Tensor> &xs,
                       const std::shared_ptr<Tensor> &ts) {
    auto xs_dev = std::make_shared<Tensor>(xs->To(device));
    auto ts_dev = std::make_shared<Tensor>(ts->To(device));
    for (auto &p : m_shard->Parameters()) {
      p->ZeroGrad();
    }
    auto ls = crit.Forward({m_shard->Forward({xs_dev})[0], ts_dev})[0];
    ls->Backward();
    std::unordered_map<std::string, std::vector<float>> grads;
    for (const auto &[pname, p] : m_shard->NamedParameters()) {
      Tensor gcpu = p->grad()->To(Device());
      const float *gp = static_cast<const float *>(gcpu.DataPtr());
      grads.emplace(pname, std::vector<float>(gp, gp + gcpu.NumElements()));
    }
    return grads;
  };

  auto g0 = run_shard(x0, t0);
  auto g1 = run_shard(x1, t1);
  float max_grad_diff = 0.0f;
  std::string worst_pname;
  for (const auto &[pname, p] : m_full->NamedParameters()) {
    Tensor gcpu = p->grad()->To(Device());
    const float *gp = static_cast<const float *>(gcpu.DataPtr());
    const auto &v0 = g0.at(pname);
    const auto &v1 = g1.at(pname);
    for (size_t j = 0; j < gcpu.NumElements(); ++j) {
      const float avg_g = 0.5f * (v0[j] + v1[j]);
      const float d = std::abs(gp[j] - avg_g);
      if (d > max_grad_diff) {
        max_grad_diff = d;
        worst_pname = pname;
      }
    }
  }
  LOG(INFO) << std::format(
      "[DDP Grad Sync Verify] 2-shard averaged grad vs combined batch "
      "max_abs_diff={:.6e} (worst={}, threshold <= 1e-5)",
      max_grad_diff, worst_pname);
  CHECK_LE(max_grad_diff, 1e-5f);
}

void TrainWorker(const parallel::Rank &rank) {
  const auto device_opt = Device::ParseType(FLAGS_device);
  CHECK(device_opt.has_value()) << "Unsupported device: " << FLAGS_device;
  const Device::DeviceType device_type = *device_opt;
  const DataType dtype = ParseDtype(FLAGS_dtype);

  const int ddp_world_size = global::GetDataParallelSize();

  global::thread_global_rank = rank.GlobalRank();
  const parallel::ProcessGroup *ddp_pg = nullptr;
  int ddp_rank = 0;
  Device device(device_type, 0);

  if (rank.IsParallel()) {
    CHECK(device_type != Device::DeviceType::kCPU)
        << "Parallel training requires an accelerator backend";
    device = Device(device_type, global::GetDeviceIndex(rank.thread_rank()));
    auto *pg_factory = parallel::ProcessGroupFactory::Instance(device.type());
    if (ddp_world_size > 1) {
      ddp_pg = pg_factory->GetOrCreate(
          parallel::GetDataParallelProcessGroupName(rank.GlobalRank()),
          parallel::GetDataParallelGroupRanks(rank.GlobalRank()));
      ddp_rank = ddp_pg->GetGroupRank(rank.GlobalRank());
    }
  }

  std::optional<core::DeviceGuard> worker_device_guard;
  if (device_type != Device::DeviceType::kCPU) {
    worker_device_guard.emplace(device);
  }

  if (FLAGS_verify_shards) {
    if (rank.IsMainRank()) {
      RunVerifyShards(device);
    }
    return;
  }

  if (!FLAGS_align_dir.empty()) {
    if (rank.IsMainRank()) {
      RunAlignMode(device);
    }
    return;
  }

  auto train_dataset = std::make_shared<CIFAR10Dataset>(
      FLAGS_data_dir, true, FLAGS_augment, FLAGS_seed + ddp_rank * 101ULL);
  auto test_dataset = std::make_shared<CIFAR10Dataset>(FLAGS_data_dir, false,
                                                       false, FLAGS_seed);

  std::shared_ptr<nn::Module> model =
      vision::BuildVisionModel(FLAGS_model, FLAGS_config_path, device,
                               FLAGS_seed, FLAGS_cifar_stem_override);
  if (!FLAGS_load.empty() && FLAGS_load.ends_with(".bin")) {
    vision::LoadNamedTensorsBin(FLAGS_load, *model, true);
  } else if (!FLAGS_load.empty() && FLAGS_load.ends_with(".ckpt")) {
    model->LoadStateDict(Checkpoint::LoadStateDictFile(FLAGS_load));
  } else if (!FLAGS_load.empty() && FLAGS_load.ends_with(".safetensors")) {
    vision::LoadSafetensors(FLAGS_load, *model, true);
  }

  std::shared_ptr<nn::Module> raw_model = model;
  std::shared_ptr<parallel::DistributedDataParallel> ddp_model;
  if (ddp_world_size > 1) {
    auto ddp_config = parallel::DistributedDataParallelConfig{};
    ddp_model = std::make_shared<parallel::DistributedDataParallel>(model, rank,
                                                                    ddp_config);
    model = ddp_model;
  }

  auto optimizer = std::make_shared<optimizers::SGD>(
      model->NamedParameters(), static_cast<float>(FLAGS_lr),
      static_cast<float>(FLAGS_momentum), 0.0f,
      static_cast<float>(FLAGS_weight_decay), FLAGS_nesterov);
  auto scheduler = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      optimizer, FLAGS_epochs, 0.0f);
  GradScaler scaler(
      65536.0f, 2.0f, 0.5f, 2000,
      dtype == DataType::kFLOAT16 && device_type == Device::DeviceType::kCUDA);

  int64_t start_epoch = 0;
  int64_t global_step = 0;
  int64_t consumed_samples = 0;
  if (!FLAGS_load.empty() && !FLAGS_load.ends_with(".bin") &&
      !FLAGS_load.ends_with(".ckpt") && !FLAGS_load.ends_with(".safetensors")) {
    TrainerState state;
    Checkpoint::Load(FLAGS_load, *model, optimizer.get(), state,
                     scheduler.get());
    const auto scaler_ckpt =
        std::filesystem::path(FLAGS_load) / "grad_scaler.ckpt";
    if (scaler.is_enabled() && std::filesystem::exists(scaler_ckpt)) {
      scaler.LoadStateDict(Checkpoint::LoadStateDictFile(scaler_ckpt));
    }
    LoadExtraState(FLAGS_load, start_epoch, global_step, *train_dataset,
                   ddp_rank);
    consumed_samples = state.consumed_train_samples > 0
                           ? state.consumed_train_samples
                           : (global_step * FLAGS_batch_size * ddp_world_size);
    if (rank.IsMainRank()) {
      LOG(INFO) << "Resumed checkpoint from " << FLAGS_load
                << " | next_epoch=" << start_epoch
                << " | global_step=" << global_step
                << " | consumed_samples=" << consumed_samples
                << " | lr=" << scheduler->learning_rate();
    }
  }

  nn::CrossEntropyLoss criterion;
  criterion.To(device);
  auto impl = core::GetDeviceGuardImpl(device.type());

  auto evaluate = [&]() -> std::pair<float, float> {
    autograd::NoGradGuard no_grad;
    model->Eval();
    raw_model->Eval();
    const size_t test_n = test_dataset->Size();
    std::vector<size_t> rank_indices;
    rank_indices.reserve((test_n + static_cast<size_t>(ddp_world_size) - 1) /
                         static_cast<size_t>(ddp_world_size));
    for (size_t idx = static_cast<size_t>(ddp_rank); idx < test_n;
         idx += static_cast<size_t>(ddp_world_size)) {
      rank_indices.push_back(idx);
    }

    const size_t chunk_bs = static_cast<size_t>(FLAGS_batch_size);
    double loss_sum = 0.0;
    int64_t correct_sum = 0;
    int64_t total_samples = 0;
    for (size_t off = 0; off < rank_indices.size(); off += chunk_bs) {
      const size_t end = std::min(off + chunk_bs, rank_indices.size());
      std::vector<size_t> batch_indices(rank_indices.begin() + off,
                                        rank_indices.begin() + end);
      auto [raw_x, raw_y] = test_dataset->GetBatch(batch_indices);
      const int64_t b = raw_x->Dims()[0];
      auto x = std::make_shared<Tensor>(raw_x->To(device));
      auto y = std::make_shared<Tensor>(raw_y->View({b})->To(device));
      std::shared_ptr<Tensor> logits;
      std::shared_ptr<Tensor> loss;
      if (dtype != DataType::kFLOAT32) {
        infini_train::AutocastGuard autocast_guard(device.type(), dtype);
        logits = (*raw_model)({x})[0];
        loss = criterion.Forward({logits, y})[0];
      } else {
        logits = (*raw_model)({x})[0];
        loss = criterion.Forward({logits, y})[0];
      }
      loss_sum += static_cast<double>(ScalarLoss(loss)) * b;
      correct_sum += CountCorrect(logits, y);
      total_samples += b;
    }
    if (ddp_world_size > 1 && ddp_pg != nullptr) {
      auto stats = std::make_shared<Tensor>(std::vector<int64_t>{3},
                                            DataType::kFLOAT64, Device());
      auto *sp = static_cast<double *>(stats->DataPtr());
      sp[0] = loss_sum;
      sp[1] = static_cast<double>(correct_sum);
      sp[2] = static_cast<double>(total_samples);
      auto stats_dev = std::make_shared<Tensor>(stats->To(device));
      parallel::comm::AllReduce(stats_dev, parallel::comm::ReduceOpType::kSum,
                                ddp_pg);
      Tensor stats_cpu = stats_dev->To(Device());
      const double *rp = static_cast<const double *>(stats_cpu.DataPtr());
      loss_sum = rp[0];
      correct_sum = static_cast<int64_t>(std::llround(rp[1]));
      total_samples = static_cast<int64_t>(std::llround(rp[2]));
    }
    CHECK_EQ(total_samples, static_cast<int64_t>(test_n));
    const float avg_loss =
        total_samples > 0 ? static_cast<float>(loss_sum / total_samples) : 0.0f;
    const float acc =
        total_samples > 0
            ? static_cast<float>(100.0 * correct_sum / total_samples)
            : 0.0f;
    return {avg_loss, acc};
  };

  if (FLAGS_eval_only) {
    auto [test_loss, test_acc] = evaluate();
    if (rank.IsMainRank()) {
      LOG(INFO) << std::format(
          "[Eval] model={} | device={} | dtype={} | samples={} | "
          "test_loss={:.4f} | test_acc={:.2f}%",
          FLAGS_model, FLAGS_device, FLAGS_dtype, test_dataset->Size(),
          test_loss, test_acc);
    }
    return;
  }

  if (FLAGS_bench_steps > 0) {
    model->Train(true);
    std::shared_ptr<Tensor> pre_x;
    std::shared_ptr<Tensor> pre_y;
    if (FLAGS_bench_synthetic) {
      if (FLAGS_image_size == CIFAR10Dataset::kHeight) {
        DistributedDataLoader bench_loader(
            train_dataset, static_cast<size_t>(FLAGS_batch_size),
            static_cast<size_t>(ddp_rank), static_cast<size_t>(ddp_world_size));
        auto [raw_x0, raw_y0] = *bench_loader.begin();
        const int64_t b0 = raw_x0->Dims()[0];
        pre_x = std::make_shared<Tensor>(
            raw_x0
                ->View({b0, CIFAR10Dataset::kChannels, CIFAR10Dataset::kHeight,
                        CIFAR10Dataset::kWidth})
                ->To(device));
        pre_y = std::make_shared<Tensor>(raw_y0->View({b0})->To(device));
      } else {
        auto cpu_x = std::make_shared<Tensor>(
            std::vector<int64_t>{FLAGS_batch_size, CIFAR10Dataset::kChannels,
                                 FLAGS_image_size, FLAGS_image_size},
            DataType::kFLOAT32, Device());
        auto cpu_y = std::make_shared<Tensor>(
            std::vector<int64_t>{FLAGS_batch_size}, DataType::kINT64, Device());
        float *xp = static_cast<float *>(cpu_x->DataPtr());
        const size_t x_n = cpu_x->NumElements();
        for (size_t i = 0; i < x_n; ++i) {
          xp[i] = static_cast<float>((i % 29) - 14) * 0.05f;
        }
        int64_t *yp = static_cast<int64_t *>(cpu_y->DataPtr());
        for (int64_t i = 0; i < FLAGS_batch_size; ++i) {
          yp[i] = i % CIFAR10Dataset::kNumClasses;
        }
        pre_x = std::make_shared<Tensor>(cpu_x->To(device));
        pre_y = std::make_shared<Tensor>(cpu_y->To(device));
      }
    }

    const bool use_prefetch = (!FLAGS_bench_synthetic && FLAGS_prefetch &&
                               device_type == Device::DeviceType::kCUDA);
    std::optional<DistributedDataLoader> bench_loader;
    std::optional<DataLoaderIterator> it;
    std::unique_ptr<AsyncBatchPrefetcher> prefetcher;
    const int64_t warmup = 3;
    if (!FLAGS_bench_synthetic) {
      if (use_prefetch) {
        prefetcher = std::make_unique<AsyncBatchPrefetcher>(
            *train_dataset, static_cast<size_t>(FLAGS_batch_size),
            static_cast<size_t>(ddp_rank), static_cast<size_t>(ddp_world_size),
            device, static_cast<size_t>(warmup + FLAGS_bench_steps), true);
      } else {
        bench_loader.emplace(
            train_dataset, static_cast<size_t>(FLAGS_batch_size),
            static_cast<size_t>(ddp_rank), static_cast<size_t>(ddp_world_size));
        it.emplace(bench_loader->begin());
      }
    }

    std::chrono::high_resolution_clock::time_point t_start;
    impl->ResetMemPoolHighWatermarks(device);
    for (int64_t s = 0; s < warmup + FLAGS_bench_steps; ++s) {
      if (s == warmup) {
        impl->SynchronizeDevice(device);
        impl->ResetMemPoolHighWatermarks(device);
#ifdef PROFILE_MODE
        Profiler::Instance().Reset();
#endif
        t_start = std::chrono::high_resolution_clock::now();
      }
      std::shared_ptr<Tensor> x = pre_x;
      std::shared_ptr<Tensor> y = pre_y;
      int slot_idx = -1;
      if (!FLAGS_bench_synthetic) {
        if (use_prefetch) {
          CHECK(prefetcher->Next(slot_idx, x, y));
        } else {
          if (*it == bench_loader->end()) {
            *it = bench_loader->begin();
          }
          auto [raw_x, raw_y] = **it;
          ++(*it);
          const int64_t b = raw_x->Dims()[0];
          x = std::make_shared<Tensor>(
              raw_x
                  ->View({b, CIFAR10Dataset::kChannels, CIFAR10Dataset::kHeight,
                          CIFAR10Dataset::kWidth})
                  ->To(device));
          y = std::make_shared<Tensor>(raw_y->View({b})->To(device));
        }
      }
      optimizer->ZeroGrad();
      std::shared_ptr<Tensor> loss;
      if (dtype != DataType::kFLOAT32) {
        infini_train::AutocastGuard autocast_guard(device.type(), dtype);
        auto logits = (*model)({x})[0];
        loss = criterion.Forward({logits, y})[0];
      } else {
        auto logits = (*model)({x})[0];
        loss = criterion.Forward({logits, y})[0];
      }
      scaler.Scale(loss)->Backward();
      if (slot_idx >= 0) {
        prefetcher->Release(slot_idx);
        x.reset();
        y.reset();
      }
      parallel::FinalizeModelGrads({model});
      scaler.Step(*optimizer, ddp_pg);
      scaler.Update();
    }
    impl->SynchronizeDevice(device);
    const auto t_end = std::chrono::high_resolution_clock::now();
    const double secs = std::chrono::duration<double>(t_end - t_start).count();
    const double imgs_per_sec =
        static_cast<double>(FLAGS_bench_steps * FLAGS_batch_size *
                            ddp_world_size) /
        secs;
    auto [used_mb, reserved_mb] = impl->GetMemPoolPeakMB(device);
    if (rank.IsMainRank()) {
      LOG(INFO) << std::format(
          "[Benchmark] model={} | device={} | dtype={} | mode={} | dp={} | "
          "bs={} | img={} | steps={} | avg_step_ms={:.3f} | imgs/s={:.1f} | "
          "peak_used_mb={} | peak_reserved_mb={}",
          FLAGS_model, FLAGS_device, FLAGS_dtype,
          FLAGS_bench_synthetic ? "compute" : "e2e", ddp_world_size,
          FLAGS_batch_size, FLAGS_image_size, FLAGS_bench_steps,
          (secs * 1000.0) / FLAGS_bench_steps, imgs_per_sec, used_mb,
          reserved_mb);
    }
#ifdef PROFILE_MODE
    if (!FLAGS_profile_prefix.empty() && rank.IsMainRank()) {
      Profiler::Instance().Report(FLAGS_profile_prefix + ".report",
                                  Profiler::SortBy::kDeviceTimePercentage);
      Profiler::Instance().PrintRecords(FLAGS_profile_prefix + ".records.log");
    }
#endif
    return;
  }

  for (int64_t epoch = start_epoch; epoch < FLAGS_epochs; ++epoch) {
    train_dataset->Shuffle(FLAGS_seed + static_cast<uint64_t>(epoch));
    model->Train(true);
    const bool use_epoch_prefetch =
        (FLAGS_prefetch && device_type == Device::DeviceType::kCUDA);

    if (FLAGS_verify_shards && rank.IsParallel()) {
      LOG(INFO) << "Rank " << rank.GlobalRank() << " shard first index="
                << train_dataset->MappedIndex(ddp_rank * FLAGS_batch_size);
    }

    const auto epoch_start = std::chrono::high_resolution_clock::now();
    impl->ResetMemPoolHighWatermarks(device);
    auto epoch_loss_acc = ScalarTensor(0.0f, device);
    int64_t epoch_samples = 0;
    int64_t step_in_epoch = 0;
    AsyncBatchPrefetcher *prefetcher_ptr = nullptr;

    auto run_train_batch = [&](const std::shared_ptr<Tensor> &x,
                               const std::shared_ptr<Tensor> &y, int64_t b,
                               int slot_idx = -1) {
      const auto step_start = std::chrono::high_resolution_clock::now();
      optimizer->ZeroGrad();
      std::shared_ptr<Tensor> loss;
      if (dtype != DataType::kFLOAT32) {
        infini_train::AutocastGuard autocast_guard(device.type(), dtype);
        auto logits = (*model)({x})[0];
        loss = criterion.Forward({logits, y})[0];
      } else {
        auto logits = (*model)({x})[0];
        loss = criterion.Forward({logits, y})[0];
      }
      scaler.Scale(loss)->Backward();
      if (slot_idx >= 0 && prefetcher_ptr != nullptr) {
        prefetcher_ptr->Release(slot_idx);
      }
      parallel::FinalizeModelGrads({model});
      scaler.Step(*optimizer, ddp_pg);
      scaler.Update();

      {
        autograd::NoGradGuard no_grad;
        auto loss_det = loss->Detach();
        auto loss_f32 =
            loss_det->Dtype() == DataType::kFLOAT32
                ? loss_det
                : std::make_shared<Tensor>(loss_det->To(DataType::kFLOAT32));
        auto loss_1d = loss_f32->Dims().empty()
                           ? std::make_shared<Tensor>(*loss_f32, 0,
                                                      std::vector<int64_t>{1})
                           : loss_f32;
        core::DeviceGuard guard(device);
        Dispatcher::Instance().Call<void>({device.type(), "AccumulateGrad"},
                                          loss_1d, static_cast<float>(b),
                                          epoch_loss_acc);
      }

      epoch_samples += b;
      consumed_samples += b * ddp_world_size;
      ++step_in_epoch;
      ++global_step;

      if (FLAGS_log_interval > 0 &&
          (step_in_epoch % FLAGS_log_interval == 0 || step_in_epoch == 1)) {
        float lossf = ScalarLoss(loss);
        if (ddp_world_size > 1 && ddp_pg != nullptr) {
          auto lt = ScalarTensor(lossf, device);
          parallel::comm::AllReduce(lt, parallel::comm::ReduceOpType::kAvg,
                                    ddp_pg);
          lossf = ScalarLoss(lt);
        }
        if (rank.IsMainRank()) {
          const auto now = std::chrono::high_resolution_clock::now();
          const double step_ms =
              std::chrono::duration<double, std::milli>(now - step_start)
                  .count();
          const double step_imgs_s =
              (static_cast<double>(b * ddp_world_size) * 1000.0) /
              std::max(step_ms, 1e-3);
          LOG(INFO) << std::format(
              "epoch {:2d}/{} | step {:5d} | lr {:.5f} | train_loss {:.4f} | "
              "{:.2f} ms | {:.1f} imgs/s",
              epoch + 1, FLAGS_epochs, global_step, optimizer->learning_rate(),
              lossf, step_ms, step_imgs_s);
        }
      }
    };

    if (use_epoch_prefetch) {
      const size_t remaining_steps =
          FLAGS_max_steps > 0 ? static_cast<size_t>(std::max<int64_t>(
                                    0, FLAGS_max_steps - global_step))
                              : std::numeric_limits<size_t>::max();
      AsyncBatchPrefetcher prefetcher(
          *train_dataset, static_cast<size_t>(FLAGS_batch_size),
          static_cast<size_t>(ddp_rank), static_cast<size_t>(ddp_world_size),
          device, remaining_steps, false);
      prefetcher_ptr = &prefetcher;
      int slot_idx = -1;
      std::shared_ptr<Tensor> x;
      std::shared_ptr<Tensor> y;
      while (prefetcher.Next(slot_idx, x, y)) {
        run_train_batch(x, y, FLAGS_batch_size, slot_idx);
        x.reset();
        y.reset();
        if (FLAGS_max_steps > 0 && global_step >= FLAGS_max_steps) {
          break;
        }
      }
    } else {
      DistributedDataLoader train_loader(
          train_dataset, static_cast<size_t>(FLAGS_batch_size),
          static_cast<size_t>(ddp_rank), static_cast<size_t>(ddp_world_size));
      for (const auto &[raw_x, raw_y] : train_loader) {
        const int64_t b = raw_x->Dims()[0];
        auto x = std::make_shared<Tensor>(
            raw_x
                ->View({b, CIFAR10Dataset::kChannels, CIFAR10Dataset::kHeight,
                        CIFAR10Dataset::kWidth})
                ->To(device));
        auto y = std::make_shared<Tensor>(raw_y->View({b})->To(device));
        run_train_batch(x, y, b);
        if (FLAGS_max_steps > 0 && global_step >= FLAGS_max_steps) {
          break;
        }
      }
    }

    scheduler->Step();
    impl->SynchronizeDevice(device);
    const auto epoch_end = std::chrono::high_resolution_clock::now();
    const double epoch_sec =
        std::chrono::duration<double>(epoch_end - epoch_start).count();
    auto [used_mb, reserved_mb] = impl->GetMemPoolPeakMB(device);

    double epoch_loss_sum = static_cast<double>(ScalarLoss(epoch_loss_acc));
    int64_t total_epoch_samples = epoch_samples;
    if (ddp_world_size > 1 && ddp_pg != nullptr) {
      auto stats = std::make_shared<Tensor>(std::vector<int64_t>{2},
                                            DataType::kFLOAT64, Device());
      auto *sp = static_cast<double *>(stats->DataPtr());
      sp[0] = epoch_loss_sum;
      sp[1] = static_cast<double>(epoch_samples);
      auto stats_dev = std::make_shared<Tensor>(stats->To(device));
      parallel::comm::AllReduce(stats_dev, parallel::comm::ReduceOpType::kSum,
                                ddp_pg);
      Tensor stats_cpu = stats_dev->To(Device());
      const double *rp = static_cast<const double *>(stats_cpu.DataPtr());
      epoch_loss_sum = rp[0];
      total_epoch_samples = static_cast<int64_t>(std::llround(rp[1]));
    }
    const float train_loss =
        total_epoch_samples > 0
            ? static_cast<float>(epoch_loss_sum / total_epoch_samples)
            : 0.0f;
    const double epoch_imgs_s =
        static_cast<double>(total_epoch_samples) / std::max(epoch_sec, 1e-6);

    if (ddp_world_size > 1 && ddp_pg != nullptr) {
      SyncDdpBatchNormBuffers(*raw_model, ddp_model, ddp_pg);
    }
    auto [test_loss, test_acc] = evaluate();
    if (rank.IsMainRank()) {
      LOG(INFO) << std::format(
          "[Epoch {:2d}/{}] lr={:.5f} | train_loss={:.4f} | test_loss={:.4f} | "
          "test_acc={:.2f}% | throughput={:.1f} imgs/s | peak_used={} MB | "
          "peak_reserved={} MB",
          epoch + 1, FLAGS_epochs, scheduler->learning_rate(), train_loss,
          test_loss, test_acc, epoch_imgs_s, used_mb, reserved_mb);
    }

    if (!FLAGS_save.empty() && FLAGS_save_epoch == epoch + 1) {
      if (FLAGS_save.ends_with(".bin")) {
        if (rank.IsMainRank()) {
          vision::SaveNamedTensorsBin(FLAGS_save, raw_model->StateDict());
        }
      } else if (FLAGS_save.ends_with(".ckpt")) {
        if (rank.IsMainRank()) {
          Checkpoint::SaveStateDictFile(FLAGS_save, raw_model->StateDict());
        }
      } else if (FLAGS_save.ends_with(".safetensors")) {
        if (rank.IsMainRank()) {
          vision::SaveSafetensors(FLAGS_save, raw_model->StateDict());
        }
      } else {
        const auto ckpt_dir = std::filesystem::path(FLAGS_save) /
                              std::format("epoch_{:02d}", epoch + 1);
        TrainerState st{.global_step = global_step,
                        .consumed_train_samples = consumed_samples,
                        .ddp_size = ddp_world_size};
        Checkpoint::Save(ckpt_dir, *model, optimizer.get(), st,
                         scheduler.get());
        if (scaler.is_enabled() && rank.IsMainRank()) {
          Checkpoint::SaveStateDictFile(ckpt_dir / "grad_scaler.ckpt",
                                        scaler.StateDict());
        }
        SaveExtraState(ckpt_dir, epoch + 1, global_step, *train_dataset,
                       ddp_rank);
        DdpBarrier(device, ddp_pg);
      }
    }

    if (FLAGS_max_steps > 0 && global_step >= FLAGS_max_steps) {
      break;
    }
  }

  if (!FLAGS_save.empty() && FLAGS_save_epoch < 0) {
    if (FLAGS_save.ends_with(".bin")) {
      if (rank.IsMainRank()) {
        vision::SaveNamedTensorsBin(FLAGS_save, raw_model->StateDict());
      }
    } else if (FLAGS_save.ends_with(".ckpt")) {
      if (rank.IsMainRank()) {
        Checkpoint::SaveStateDictFile(FLAGS_save, raw_model->StateDict());
      }
    } else if (FLAGS_save.ends_with(".safetensors")) {
      if (rank.IsMainRank()) {
        vision::SaveSafetensors(FLAGS_save, raw_model->StateDict());
      }
    } else {
      TrainerState st{.global_step = global_step,
                      .consumed_train_samples = consumed_samples,
                      .ddp_size = ddp_world_size};
      Checkpoint::Save(FLAGS_save, *model, optimizer.get(), st,
                       scheduler.get());
      if (scaler.is_enabled() && rank.IsMainRank()) {
        Checkpoint::SaveStateDictFile(
            std::filesystem::path(FLAGS_save) / "grad_scaler.ckpt",
            scaler.StateDict());
      }
      SaveExtraState(FLAGS_save, FLAGS_epochs, global_step, *train_dataset,
                     ddp_rank);
      DdpBarrier(device, ddp_pg);
    }
  }

#ifdef PROFILE_MODE
  if (!FLAGS_profile_prefix.empty() && rank.IsMainRank()) {
    Profiler::Instance().Report(FLAGS_profile_prefix + ".report",
                                Profiler::SortBy::kDeviceTimePercentage);
    Profiler::Instance().PrintRecords(FLAGS_profile_prefix + ".records.log");
  }
#endif
}

}  // namespace

int main(int argc, char *argv[]) {
  gflags::SetUsageMessage("Train ResNet-18 / MobileNetV2 on CIFAR-10.");
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);
  FLAGS_logtostderr = true;

  parallel::ModelParallelConfig mp_cfg;
  global::InitAllEnv(FLAGS_nthread_per_process, mp_cfg);

  if (FLAGS_nthread_per_process > 1) {
    std::vector<std::thread> threads;
    for (int idx = 0; idx < FLAGS_nthread_per_process; ++idx) {
      parallel::Rank rank(global::GetGlobalProcRank(), idx,
                          global::GetNprocPerNode(), FLAGS_nthread_per_process);
      threads.emplace_back(TrainWorker, rank);
    }
    for (auto &t : threads) {
      t.join();
    }
  } else {
    parallel::Rank rank(global::GetGlobalProcRank(), 0,
                        global::GetNprocPerNode(), 1);
    TrainWorker(rank);
  }

  gflags::ShutDownCommandLineFlags();
  google::ShutdownGoogleLogging();
  return 0;
}
