#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/checkpoint/checkpoint.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/grad_scaler.h"
#include "infini_train/include/lr_scheduler.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/container.h"
#include "infini_train/include/nn/modules/conv.h"
#include "infini_train/include/nn/modules/flatten.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/pooling.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::nn {
class Module;
}  // namespace infini_train::nn

using namespace infini_train;

namespace {

std::shared_ptr<Tensor> MakeTensor(const std::vector<int64_t> &dims,
                                   const std::vector<float> &values,
                                   const Device &device,
                                   bool requires_grad = false) {
  auto cpu = std::make_shared<Tensor>(dims, DataType::kFLOAT32, Device());
  auto *ptr = static_cast<float *>(cpu->DataPtr());
  for (size_t i = 0; i < values.size(); ++i) {
    ptr[i] = values[i];
  }
  auto out = std::make_shared<Tensor>(cpu->To(device));
  out->set_requires_grad(requires_grad);
  return out;
}

void BackwardOnes(const std::shared_ptr<Tensor> &out) {
  auto grad = std::make_shared<Tensor>(out->Dims(), DataType::kFLOAT32,
                                       out->GetDevice());
  grad->Fill(1.0f);
  out->Backward(grad);
}

void BackwardWeighted(const std::shared_ptr<Tensor> &out,
                      const std::vector<float> &weights) {
  auto grad = MakeTensor(out->Dims(), weights, out->GetDevice(), false);
  out->Backward(grad);
}

}  // namespace

class VisionOpsTest : public test::InfiniTrainTest {};

TEST_P(VisionOpsTest, ReLUAndReLU6ForwardBackward) {
  const auto dev = GetDevice();
  auto x1 =
      MakeTensor({2, 3}, {-2.0f, 0.0f, 3.0f, 7.5f, -0.5f, 6.0f}, dev, true);
  nn::ReLU relu;
  auto y1 = relu.Forward({x1})[0];
  test::ExpectTensorFloatEqual(y1, {0.0f, 0.0f, 3.0f, 7.5f, 0.0f, 6.0f});
  BackwardWeighted(y1, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  test::ExpectTensorFloatEqual(x1->grad(),
                               {0.0f, 0.0f, 3.0f, 4.0f, 0.0f, 6.0f});

  auto x2 =
      MakeTensor({2, 3}, {-2.0f, 0.0f, 3.0f, 7.5f, 6.0f, 5.5f}, dev, true);
  nn::ReLU6 relu6;
  auto y2 = relu6.Forward({x2})[0];
  test::ExpectTensorFloatEqual(y2, {0.0f, 0.0f, 3.0f, 6.0f, 6.0f, 5.5f});
  BackwardWeighted(y2, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  test::ExpectTensorFloatEqual(x2->grad(),
                               {0.0f, 0.0f, 3.0f, 0.0f, 0.0f, 6.0f});
}

TEST_P(VisionOpsTest, FlattenAndEnsureContiguous) {
  const auto dev = GetDevice();
  auto x = MakeTensor({2, 2, 1, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
                      dev, true);
  nn::Flatten flatten(1, -1);
  auto y = flatten.Forward({x})[0];
  EXPECT_EQ(y->Dims(), (std::vector<int64_t>{2, 6}));
  BackwardWeighted(y, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  test::ExpectTensorFloatEqual(x->grad(),
                               {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});

  // Centralized EnsureContiguous preserves shape and contiguous layout
  auto mat = MakeTensor({2, 3}, {1, 2, 3, 4, 5, 6}, dev, false);
  auto trans = mat->Transpose(0, 1);
  auto contig = EnsureContiguous(trans);
  EXPECT_TRUE(contig->IsContiguous());
  test::ExpectTensorFloatEqual(contig, {1, 4, 2, 5, 3, 6});
}

TEST_P(VisionOpsTest, MaxPool2dForwardBackwardWithTiesAndOverlap) {
  const auto dev = GetDevice();
  // [1, 1, 3, 3] with k=2, s=1 -> out [1, 1, 2, 2] overlapping windows & tie
  auto x = MakeTensor({1, 1, 3, 3},
                      {1.0f, 3.0f, 3.0f, 2.0f, 3.0f, 1.0f, 0.0f, 4.0f, 2.0f},
                      dev, true);
  nn::MaxPool2d pool(2, 1, 0);
  auto y = pool.Forward({x})[0];
  EXPECT_EQ(y->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  // Windows:
  // (0,0): max(1,3,2,3)=3 first at index (0,1)=1
  // (0,1): max(3,3,3,1)=3 first at index (0,1)=1
  // (1,0): max(2,3,0,4)=4 at index (2,1)=7
  // (1,1): max(3,1,4,2)=4 at index (2,1)=7
  test::ExpectTensorFloatEqual(y, {3.0f, 3.0f, 4.0f, 4.0f});
  BackwardWeighted(y, {1.5f, 2.5f, 3.0f, 4.0f});
  test::ExpectTensorFloatEqual(
      x->grad(), {0.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 7.0f, 0.0f});
}

TEST_P(VisionOpsTest, AdaptiveAvgPool2dForwardBackward) {
  const auto dev = GetDevice();
  // Global avg pool (output_size=1) on [1, 2, 2, 2]
  auto x1 = MakeTensor({1, 2, 2, 2}, {1, 2, 3, 4, 10, 20, 30, 40}, dev, true);
  nn::AdaptiveAvgPool2d gap(1);
  auto y1 = gap.Forward({x1})[0];
  EXPECT_EQ(y1->Dims(), (std::vector<int64_t>{1, 2, 1, 1}));
  test::ExpectTensorNear(y1, {2.5f, 25.0f}, 1e-5f);
  BackwardWeighted(y1, {4.0f, 8.0f});
  test::ExpectTensorNear(
      x1->grad(), {1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 2.0f, 2.0f, 2.0f}, 1e-5f);

  // Adaptive avg pool (output_size=2) on [1, 1, 3, 3]
  auto x2 = MakeTensor({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9}, dev, true);
  nn::AdaptiveAvgPool2d aap(2);
  auto y2 = aap.Forward({x2})[0];
  EXPECT_EQ(y2->Dims(), (std::vector<int64_t>{1, 1, 2, 2}));
  // PyTorch AdaptiveAvgPool2d(2) on 3x3:
  // bin 0: [0..1] (indices 0,1), bin 1: [1..2] (indices 1,2)
  // (0,0): mean(1,2,4,5)=3; (0,1): mean(2,3,5,6)=4
  // (1,0): mean(4,5,7,8)=6; (1,1): mean(5,6,8,9)=7
  test::ExpectTensorNear(y2, {3.0f, 4.0f, 6.0f, 7.0f}, 1e-5f);
  BackwardOnes(y2);
  // Center element (1,1) belongs to all 4 bins -> grad = 4 * 0.25 = 1.0
  test::ExpectTensorNear(
      x2->grad(), {0.25f, 0.5f, 0.25f, 0.5f, 1.0f, 0.5f, 0.25f, 0.5f, 0.25f},
      1e-5f);
}

TEST_P(VisionOpsTest, Conv2dPointwiseStandardAndDepthwiseForwardBackward) {
  const auto dev = GetDevice();

  // 1) Standard 3x3 Conv2d with padding=1, stride=1, bias=true
  {
    nn::Conv2d conv(2, 2, 3, 1, 1, 1, 1, true, dev);
    // Set deterministic weights [2, 2, 3, 3] (all 0.5) & bias [0.1, -0.2]
    *conv.mutable_parameter("weight") =
        MakeTensor({2, 2, 3, 3}, std::vector<float>(36, 0.5f), dev, true);
    *conv.mutable_parameter("bias") = MakeTensor({2}, {0.1f, -0.2f}, dev, true);

    auto x = MakeTensor({1, 2, 2, 2}, {1, 2, 3, 4, 1, 1, 1, 1}, dev, true);
    auto y = conv.Forward({x})[0];
    EXPECT_EQ(y->Dims(), (std::vector<int64_t>{1, 2, 2, 2}));
    // All 4 pixels in a 2x2 input fall inside 3x3 pad=1 kernel ->
    // sum(x)=10+4=14 y_c0 = 14*0.5 + 0.1 = 7.1, y_c1 = 14*0.5 - 0.2 = 6.8
    test::ExpectTensorNear(y, {7.1f, 7.1f, 7.1f, 7.1f, 6.8f, 6.8f, 6.8f, 6.8f},
                           1e-4f);
    BackwardOnes(y);
    // Each input position contributes to all 4 output pixels in both out
    // channels dx_i = 4 * 2 * 0.5 = 4.0
    test::ExpectTensorNear(x->grad(), 4.0f, 1e-4f);
    // dbias = [4, 4]
    test::ExpectTensorNear(conv.parameter("bias")->grad(), {4.0f, 4.0f}, 1e-4f);
  }

  // 2) Depthwise Conv2d (in=2, out=2, k=2, s=1, p=0, groups=2, bias=false)
  {
    nn::Conv2d dw(2, 2, 2, 1, 0, 1, 2, false, dev);
    // Weight shape: [2, 1, 2, 2]
    *dw.mutable_parameter("weight") =
        MakeTensor({2, 1, 2, 2}, {1, 2, 3, 4, -1, -1, 2, 2}, dev, true);
    auto x = MakeTensor({1, 2, 2, 2}, {1, 1, 1, 1, 2, 2, 2, 2}, dev, true);
    auto y = dw.Forward({x})[0];
    EXPECT_EQ(y->Dims(), (std::vector<int64_t>{1, 2, 1, 1}));
    test::ExpectTensorNear(y, {10.0f, 4.0f}, 1e-4f);
    BackwardWeighted(y, {2.0f, 3.0f});
    test::ExpectTensorNear(
        x->grad(), {2.0f, 4.0f, 6.0f, 8.0f, -3.0f, -3.0f, 6.0f, 6.0f}, 1e-4f);
    test::ExpectTensorNear(dw.parameter("weight")->grad(),
                           {2.0f, 2.0f, 2.0f, 2.0f, 6.0f, 6.0f, 6.0f, 6.0f},
                           1e-4f);
  }

  // 3) Residual fan-out Add: y = x + conv1x1(x)
  {
    nn::Conv2d pw(2, 2, 1, 1, 0, 1, 1, false, dev);
    *pw.mutable_parameter("weight") =
        MakeTensor({2, 2, 1, 1}, {2, 0, 0, 3}, dev, true);
    auto x = MakeTensor({1, 2, 2, 2}, {1, 2, 3, 4, 1, 1, 1, 1}, dev, true);
    auto out = x + pw.Forward({x})[0];
    test::ExpectTensorNear(out, {3, 6, 9, 12, 4, 4, 4, 4}, 1e-4f);
    BackwardOnes(out);
    // dx = 1 + [2, 2, 2, 2, 3, 3, 3, 3] = [3, 3, 3, 3, 4, 4, 4, 4]
    test::ExpectTensorNear(x->grad(), {3, 3, 3, 3, 4, 4, 4, 4}, 1e-4f);
  }
}

TEST_P(VisionOpsTest, BatchNorm2dTrainEvalBuffersAndDeviceMove) {
  const auto dev = GetDevice();
  auto bn = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, Device());
  // Parameter vs buffer separation
  EXPECT_EQ(bn->Parameters().size(), 2u);
  EXPECT_EQ(bn->NamedBuffers().size(), 3u);

  // Wrap in Sequential to verify recursive Train()/Eval() and To(Device)
  auto seq = std::make_shared<nn::Sequential>(
      std::vector<std::shared_ptr<nn::Module>>{bn});
  seq->To(dev);
  EXPECT_EQ(bn->buffer("running_mean")->GetDevice(), dev);
  EXPECT_EQ(bn->buffer("running_var")->GetDevice(), dev);
  EXPECT_EQ(bn->buffer("num_batches_tracked")->GetDevice(), dev);

  // Train mode forward & backward
  seq->Train(true);
  EXPECT_TRUE(bn->is_training());
  // Input [1, 2, 2, 2]: ch0 = [1, 3, 1, 3] (mean=2, biased_var=1, unbiased=4/3)
  // ch1 = [2, 2, 4, 4] (mean=3, biased_var=1, unbiased=4/3)
  auto x = MakeTensor({1, 2, 2, 2}, {1, 3, 1, 3, 2, 2, 4, 4}, dev, true);
  auto y = seq->Forward({x})[0];
  const float inv_std = 1.0f / std::sqrt(1.0f + 1e-5f);
  test::ExpectTensorNear(y,
                         {-inv_std, inv_std, -inv_std, inv_std, -inv_std,
                          -inv_std, inv_std, inv_std},
                         1e-4f);

  // running_mean = 0.9*0 + 0.1*[2, 3] = [0.2, 0.3]
  test::ExpectTensorNear(bn->buffer("running_mean"), {0.2f, 0.3f}, 1e-5f);
  // running_var = 0.9*1 + 0.1*(4/3) = 0.9 + 0.1333333 = 1.0333333
  test::ExpectTensorNear(bn->buffer("running_var"), {1.0333333f, 1.0333333f},
                         1e-5f);
  auto nbt_cpu = bn->buffer("num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(nbt_cpu.DataPtr()), 1);

  BackwardWeighted(y, {1, 2, 3, 4, 0, 1, 0, 1});
  // Analytical grad check:
  // ch0: x_hat=[-1,1,-1,1], dy=[1,2,3,4], mean(dy)=2.5,
  // sum(dy*x_hat)=-1+2-3+4=2.0, mean(dy*x_hat)=0.5
  // dx_ch0 = inv_std * (dy - 2.5 - x_hat * 0.5) = inv_std * [-1, -1, 1, 1]
  // ch1: x_hat=[-1,-1,1,1], dy=[0,1,0,1], mean(dy)=0.5, mean(dy*x_hat)=0
  // dx_ch1 = inv_std * (dy - 0.5) = inv_std * [-0.5, 0.5, -0.5, 0.5]
  test::ExpectTensorNear(bn->parameter("bias")->grad(), {10.0f, 2.0f}, 1e-4f);
  test::ExpectTensorNear(bn->parameter("weight")->grad(),
                         {2.0f * inv_std, 0.0f}, 1e-4f);
  test::ExpectTensorNear(
      x->grad(),
      {-1.0f * inv_std, -1.0f * inv_std, 1.0f * inv_std, 1.0f * inv_std,
       -0.5f * inv_std, 0.5f * inv_std, -0.5f * inv_std, 0.5f * inv_std},
      1e-4f);

  // Eval mode forward & backward (frozen running stats!)
  seq->Eval();
  EXPECT_FALSE(bn->is_training());
  auto x_eval = MakeTensor({1, 2, 1, 1}, {1.2f, 1.3f}, dev, true);
  auto y_eval = seq->Forward({x_eval})[0];
  const float eval_rstd = 1.0f / std::sqrt(1.0333333f + 1e-5f);
  // ch0: (1.2 - 0.2) * eval_rstd = eval_rstd; ch1: (1.3 - 0.3) * eval_rstd =
  // eval_rstd
  test::ExpectTensorNear(y_eval, {eval_rstd, eval_rstd}, 1e-4f);
  // Running stats must NOT change in eval mode
  test::ExpectTensorNear(bn->buffer("running_mean"), {0.2f, 0.3f}, 1e-5f);
  BackwardWeighted(y_eval, {2.0f, 3.0f});
  test::ExpectTensorNear(x_eval->grad(), {2.0f * eval_rstd, 3.0f * eval_rstd},
                         1e-4f);
}

TEST_P(VisionOpsTest, SGDWithMomentumCosineSchedulerAndStateDictRoundTrip) {
  const auto dev = GetDevice();
  auto w1 = MakeTensor({2}, {1.0f, -2.0f}, dev, true);
  auto w2 = MakeTensor({2}, {1.0f, -2.0f}, dev, true);

  optimizers::SGD opt1(NamedParameterList{{"w", w1}}, 0.1f, 0.9f, 0.0f, 5e-4f,
                       false);
  auto sched1 = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      std::shared_ptr<Optimizer>(&opt1, [](Optimizer *) {}), 4, 0.0f);

  auto set_grad = [&](const std::shared_ptr<Tensor> &w, float g0, float g1) {
    auto g = MakeTensor({2}, {g0, g1}, dev, false);
    w->ZeroGrad();
    w->Backward(g);
  };

  set_grad(w1, 0.5f, -0.5f);
  opt1.Step();
  sched1->Step();

  // Save SGD state & LR scheduler state
  const auto opt_state = opt1.StateDict();
  const auto sched_state = sched1->StateDict();
  EXPECT_TRUE(opt_state.count("sgd.buf.w"));
  EXPECT_TRUE(opt_state.count("sgd.t"));

  // Save & load w1 via StateDictFile
  const auto tmp_path = std::filesystem::temp_directory_path() /
                        "infini_train_vision_state_test.safetensors";
  auto bn1 = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, dev);
  bn1->Train(true);
  auto bn_in = MakeTensor({1, 2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8}, dev, false);
  bn1->Forward({bn_in});
  Checkpoint::SaveStateDictFile(tmp_path, bn1->StateDict());

  auto bn2 = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, dev);
  bn2->LoadStateDict(Checkpoint::LoadStateDictFile(tmp_path));
  std::filesystem::remove(tmp_path);

  test::ExpectTensorFloatEqual(
      bn2->buffer("running_mean"),
      {static_cast<const float *>(
           bn1->buffer("running_mean")->To(Device()).DataPtr())[0],
       static_cast<const float *>(
           bn1->buffer("running_mean")->To(Device()).DataPtr())[1]});

  // Restore optimizer + scheduler and verify step 2 matches
  w2->CopyFrom(*w1);
  optimizers::SGD opt2(NamedParameterList{{"w", w2}}, 0.1f, 0.9f, 0.0f, 5e-4f,
                       false);
  auto sched2 = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      std::shared_ptr<Optimizer>(&opt2, [](Optimizer *) {}), 4, 0.0f);
  opt2.LoadStateDict(opt_state);
  sched2->LoadStateDict(sched_state);

  EXPECT_NEAR(sched1->learning_rate(), sched2->learning_rate(), 1e-7f);

  set_grad(w1, 0.25f, 0.75f);
  set_grad(w2, 0.25f, 0.75f);
  opt1.Step();
  opt2.Step();
  sched1->Step();
  sched2->Step();

  auto w1_cpu = w1->To(Device());
  const float *w1_ptr = static_cast<const float *>(w1_cpu.DataPtr());
  test::ExpectTensorNear(w2, {w1_ptr[0], w1_ptr[1]}, 1e-6f);
  EXPECT_NEAR(sched1->learning_rate(), sched2->learning_rate(), 1e-7f);

  // Full Checkpoint::Save / Checkpoint::Load round-trip with BatchNorm2d
  // buffers, SGD momentum state, CosineAnnealingLR, and TrainerState.
  const auto ckpt_dir = std::filesystem::temp_directory_path() /
                        (IsAccelerator() ? "infini_train_vision_ckpt_cuda"
                                         : "infini_train_vision_ckpt_cpu");
  std::filesystem::remove_all(ckpt_dir);

  auto ckpt_m1 = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, dev);
  ckpt_m1->Train(true);
  auto ckpt_x = MakeTensor({1, 2, 2, 2}, {1, 2, 3, 4, 2, 4, 6, 8}, dev, true);
  auto ckpt_y = ckpt_m1->Forward({ckpt_x})[0];
  BackwardOnes(ckpt_y);

  auto ckpt_opt1 = std::make_shared<optimizers::SGD>(
      ckpt_m1->NamedParameters(), 0.1f, 0.9f, 0.0f, 5e-4f, false);
  ckpt_opt1->Step();
  auto ckpt_sched1 = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      ckpt_opt1, 10, 0.0f);
  ckpt_sched1->Step();

  TrainerState saved_ts{.global_step = 7, .consumed_train_samples = 896};
  Checkpoint::Save(ckpt_dir, *ckpt_m1, ckpt_opt1.get(), saved_ts,
                   ckpt_sched1.get());

  auto ckpt_m2 = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, dev);
  auto ckpt_opt2 = std::make_shared<optimizers::SGD>(
      ckpt_m2->NamedParameters(), 0.1f, 0.9f, 0.0f, 5e-4f, false);
  auto ckpt_sched2 = LRScheduler::Create<lr_schedulers::CosineAnnealingLR>(
      ckpt_opt2, 10, 0.0f);
  TrainerState loaded_ts;
  Checkpoint::Load(ckpt_dir, *ckpt_m2, ckpt_opt2.get(), loaded_ts,
                   ckpt_sched2.get());
  std::filesystem::remove_all(ckpt_dir);

  EXPECT_EQ(loaded_ts.global_step, 7);
  EXPECT_EQ(loaded_ts.consumed_train_samples, 896);
  EXPECT_NEAR(ckpt_sched2->learning_rate(), ckpt_sched1->learning_rate(),
              1e-7f);

  auto rm1_cpu = ckpt_m1->buffer("running_mean")->To(Device());
  const float *rm1 = static_cast<const float *>(rm1_cpu.DataPtr());
  test::ExpectTensorFloatEqual(ckpt_m2->buffer("running_mean"),
                               {rm1[0], rm1[1]});

  auto rv1_cpu = ckpt_m1->buffer("running_var")->To(Device());
  const float *rv1 = static_cast<const float *>(rv1_cpu.DataPtr());
  test::ExpectTensorFloatEqual(ckpt_m2->buffer("running_var"),
                               {rv1[0], rv1[1]});

  auto nbt1 = ckpt_m1->buffer("num_batches_tracked")->To(Device());
  auto nbt2 = ckpt_m2->buffer("num_batches_tracked")->To(Device());
  EXPECT_EQ(*static_cast<const int64_t *>(nbt2.DataPtr()),
            *static_cast<const int64_t *>(nbt1.DataPtr()));
}

TEST_P(VisionOpsTest, SequentialDoesNotMutateInputVector) {
  const auto dev = GetDevice();
  auto x = MakeTensor({1, 2}, {1.0f, -2.0f}, dev, true);
  std::vector<std::shared_ptr<nn::Module>> layers;
  layers.push_back(std::make_shared<nn::ReLU>());
  auto seq = std::make_shared<nn::Sequential>(std::move(layers));

  std::vector<std::shared_ptr<Tensor>> inputs{x};
  auto out = seq->Forward(inputs);
  // Caller's inputs[0] must remain unchanged (x, not ReLU(x))
  EXPECT_EQ(inputs[0].get(), x.get());
  auto residual = inputs[0] + out[0];
  // ReLU({1, -2}) = {1, 0}; x + ReLU(x) = {2, -2}
  test::ExpectTensorFloatEqual(residual, {2.0f, -2.0f});
}

TEST_P(VisionOpsTest, Conv2dDilatedAndMultipliedDepthwiseForwardBackward) {
  const auto dev = GetDevice();

  // 1) Dilated 3x3 Conv2d (in=1, out=1, k=3, s=1, p=2, dilation=2, bias=false)
  {
    nn::Conv2d conv(1, 1, 3, 1, 2, 2, 1, false, dev);
    *conv.mutable_parameter("weight") =
        MakeTensor({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9}, dev, true);
    auto x = MakeTensor({1, 1, 3, 3}, std::vector<float>(9, 1.0f), dev, true);
    auto y = conv.Forward({x})[0];
    EXPECT_EQ(y->Dims(), (std::vector<int64_t>{1, 1, 3, 3}));
    test::ExpectTensorNear(y, {28, 13, 24, 11, 5, 9, 16, 7, 12}, 1e-4f);
    BackwardOnes(y);
    test::ExpectTensorNear(x->grad(), {12, 7, 16, 9, 5, 11, 24, 13, 28}, 1e-4f);
    test::ExpectTensorNear(conv.parameter("weight")->grad(),
                           {1, 3, 1, 3, 9, 3, 1, 3, 1}, 1e-4f);
  }

  // 2) Multiplied Depthwise Conv2d (in=2, out=4, k=2, s=1, p=0, groups=2,
  // channel_multiplier=2, bias=true)
  {
    nn::Conv2d dw(2, 4, 2, 1, 0, 1, 2, true, dev);
    *dw.mutable_parameter("weight") = MakeTensor(
        {4, 1, 2, 2}, {1, 1, 1, 1, 2, 0, 0, 2, 1, 2, 3, 4, -1, -1, -1, -1}, dev,
        true);
    *dw.mutable_parameter("bias") =
        MakeTensor({4}, {0.5f, -0.5f, 1.0f, 2.0f}, dev, true);
    auto x = MakeTensor({1, 2, 2, 2}, {1, 2, 3, 4, 2, 2, 2, 2}, dev, true);
    auto y = dw.Forward({x})[0];
    EXPECT_EQ(y->Dims(), (std::vector<int64_t>{1, 4, 1, 1}));
    test::ExpectTensorNear(y, {10.5f, 9.5f, 21.0f, -6.0f}, 1e-4f);
    BackwardOnes(y);
    test::ExpectTensorNear(x->grad(), {3, 1, 1, 3, 0, 1, 2, 3}, 1e-4f);
    test::ExpectTensorNear(dw.parameter("weight")->grad(),
                           {1, 2, 3, 4, 1, 2, 3, 4, 2, 2, 2, 2, 2, 2, 2, 2},
                           1e-4f);
    test::ExpectTensorNear(dw.parameter("bias")->grad(), {1, 1, 1, 1}, 1e-4f);
  }
}

TEST_P(VisionOpsTest, GradScalerUnscaleStepSkipBackoffAndStateDict) {
  const auto dev = GetDevice();
  auto w = MakeTensor({2}, {1.0f, -2.0f}, dev, true);
  optimizers::SGD opt(NamedParameterList{{"w", w}}, 0.5f, 0.0f, 0.0f, 0.0f,
                      false);
  GradScaler scaler(8.0f, 2.0f, 0.5f, 2, true);

  // Step 1: Scale(w * 1.0) scales grad {2, -1} by 8 -> {16, -8}, then Unscale
  // restores {2, -1} -> w = {0, -1.5}
  opt.ZeroGrad();
  scaler.Scale(w * 1.0f)->Backward(MakeTensor({2}, {2.0f, -1.0f}, dev, false));
  EXPECT_TRUE(scaler.Step(opt));
  scaler.Update();
  test::ExpectTensorNear(w, {0.0f, -1.5f}, 1e-5f);
  EXPECT_FLOAT_EQ(scaler.get_scale(), 8.0f);

  // Step 2: finite grad {1, 2} -> w = {-0.5, -2.5};
  // growth_tracker hits growth_interval=2 -> scale doubles to 16.0
  opt.ZeroGrad();
  scaler.Scale(w * 1.0f)->Backward(MakeTensor({2}, {1.0f, 2.0f}, dev, false));
  EXPECT_TRUE(scaler.Step(opt));
  scaler.Update();
  test::ExpectTensorNear(w, {-0.5f, -2.5f}, 1e-5f);
  EXPECT_FLOAT_EQ(scaler.get_scale(), 16.0f);

  // Step 3: Inf overflow -> optimizer step skipped, parameter unchanged,
  // scale backs off from 16.0 to 8.0
  opt.ZeroGrad();
  (w * 1.0f)->Backward(MakeTensor({2}, {INFINITY, 16.0f}, dev, false));
  EXPECT_FALSE(scaler.Step(opt));
  scaler.Update();
  test::ExpectTensorNear(w, {-0.5f, -2.5f}, 1e-5f);
  EXPECT_FLOAT_EQ(scaler.get_scale(), 8.0f);
  EXPECT_EQ(scaler.found_inf_steps(), 1);

  GradScaler restored(64.0f);
  restored.LoadStateDict(scaler.StateDict());
  EXPECT_FLOAT_EQ(restored.get_scale(), 8.0f);
}

TEST_P(VisionOpsTest, FusedBatchNormActivationAndOptions) {
  const auto dev = GetDevice();

  // 1) Fused BatchNorm2d + ReLU / ReLU6 matches unfused BN -> ReLU / ReLU6
  for (const auto act : {nn::BnActivation::kRelu, nn::BnActivation::kRelu6}) {
    for (const bool is_train : {true, false}) {
      auto bn_fused =
          std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, dev, true, true);
      auto bn_ref =
          std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, dev, true, true);
      bn_fused->set_activation(act);
      bn_ref->LoadStateDict(bn_fused->StateDict());

      auto w = MakeTensor({2}, {1.2f, 0.8f}, dev, true);
      auto b = MakeTensor({2}, {-0.5f, 2.5f}, dev, true);
      bn_fused->mutable_parameter("weight")->get()->CopyFrom(*w);
      bn_fused->mutable_parameter("bias")->get()->CopyFrom(*b);
      bn_ref->mutable_parameter("weight")->get()->CopyFrom(*w);
      bn_ref->mutable_parameter("bias")->get()->CopyFrom(*b);

      bn_fused->Train(is_train);
      bn_ref->Train(is_train);

      const std::vector<float> x_vals = {-2.0f, -0.5f, 0.2f,  1.5f, 3.0f, 5.0f,
                                         7.0f,  9.0f,  -1.0f, 0.0f, 1.0f, 2.0f,
                                         4.0f,  6.0f,  8.0f,  10.0f};
      const std::vector<float> gy_vals = {
          0.5f, -1.0f, 1.5f,  2.0f, -0.5f, 1.0f,   0.25f, -0.75f,
          1.0f, 2.0f,  -1.0f, 0.5f, 0.75f, -0.25f, 1.25f, 0.5f};

      auto x_f = MakeTensor({2, 2, 2, 2}, x_vals, dev, true);
      auto x_r = MakeTensor({2, 2, 2, 2}, x_vals, dev, true);

      auto y_f = bn_fused->Forward({x_f})[0];
      auto y_r = bn_ref->Forward({x_r})[0];
      if (act == nn::BnActivation::kRelu) {
        y_r = nn::ReLU().Forward({y_r})[0];
      } else {
        y_r = nn::ReLU6().Forward({y_r})[0];
      }

      auto yf_cpu = y_f->To(Device());
      const float *yfp = static_cast<const float *>(yf_cpu.DataPtr());
      test::ExpectTensorNear(
          y_r, std::vector<float>(yfp, yfp + yf_cpu.NumElements()), 1e-5f);

      BackwardWeighted(y_f, gy_vals);
      BackwardWeighted(y_r, gy_vals);

      auto dxf_cpu = x_f->grad()->To(Device());
      const float *dxfp = static_cast<const float *>(dxf_cpu.DataPtr());
      test::ExpectTensorNear(
          x_r->grad(), std::vector<float>(dxfp, dxfp + dxf_cpu.NumElements()),
          1e-4f);

      auto dwf_cpu = bn_fused->parameter("weight")->grad()->To(Device());
      const float *dwfp = static_cast<const float *>(dwf_cpu.DataPtr());
      test::ExpectTensorNear(bn_ref->parameter("weight")->grad(),
                             std::vector<float>(dwfp, dwfp + 2), 1e-4f);

      auto dbf_cpu = bn_fused->parameter("bias")->grad()->To(Device());
      const float *dbfp = static_cast<const float *>(dbf_cpu.DataPtr());
      test::ExpectTensorNear(bn_ref->parameter("bias")->grad(),
                             std::vector<float>(dbfp, dbfp + 2), 1e-4f);
    }
  }

  // 2) BatchNorm2d with affine=false and track_running_stats=false
  {
    auto bn_plain =
        std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, dev, false, false);
    EXPECT_TRUE(bn_plain->Parameters().empty());
    EXPECT_TRUE(bn_plain->Buffers().empty());
    EXPECT_FALSE(bn_plain->affine());
    EXPECT_FALSE(bn_plain->track_running_stats());
    bn_plain->Eval();  // track_running_stats=false still normalizes per-batch
    auto x = MakeTensor({1, 2, 2, 2}, {1, 3, 1, 3, 2, 2, 4, 4}, dev, true);
    auto y = bn_plain->Forward({x})[0];
    const float inv_std = 1.0f / std::sqrt(1.0f + 1e-5f);
    test::ExpectTensorNear(y,
                           {-inv_std, inv_std, -inv_std, inv_std, -inv_std,
                            -inv_std, inv_std, inv_std},
                           1e-4f);
    BackwardWeighted(y, {1, 2, 3, 4, 0, 1, 0, 1});
    test::ExpectTensorNear(
        x->grad(),
        {-1.0f * inv_std, -1.0f * inv_std, 1.0f * inv_std, 1.0f * inv_std,
         -0.5f * inv_std, 0.5f * inv_std, -0.5f * inv_std, 0.5f * inv_std},
        1e-4f);
  }
}

TEST_P(VisionOpsTest, LowPrecisionAutocastConvBnPoolAndSafetensors) {
  const auto dev = GetDevice();
  const DataType amp_dt =
      IsAccelerator() ? DataType::kFLOAT16 : DataType::kBFLOAT16;

  std::vector<std::shared_ptr<nn::Module>> layers;
  layers.push_back(
      std::make_shared<nn::Conv2d>(3, 8, 7, 2, 3, 1, 1, false, dev));
  auto bn = std::make_shared<nn::BatchNorm2d>(8, 1e-5f, 0.1f, dev);
  bn->set_activation(nn::BnActivation::kRelu);
  layers.push_back(bn);
  layers.push_back(std::make_shared<nn::MaxPool2d>(3, 2, 1));
  layers.push_back(std::make_shared<nn::AdaptiveAvgPool2d>(1));
  layers.push_back(std::make_shared<nn::Flatten>(1, -1));
  auto net = std::make_shared<nn::Sequential>(std::move(layers));

  auto x = MakeTensor({2, 3, 16, 16},
                      std::vector<float>(2 * 3 * 16 * 16, 0.25f), dev, true);
  {
    AutocastGuard guard(dev.type(), amp_dt);
    auto y = net->Forward({x})[0];
    EXPECT_EQ(y->Dims(), (std::vector<int64_t>{2, 8}));
    EXPECT_EQ(y->Dtype(), amp_dt);
    y = y + y;
    EXPECT_EQ(y->Dtype(), amp_dt);
    auto grad = std::make_shared<Tensor>(y->Dims(), y->Dtype(), dev);
    grad->Fill(1.0f);
    y->Backward(grad);
  }
  ASSERT_NE(x->grad(), nullptr);
  EXPECT_EQ(x->grad()->Dtype(), DataType::kFLOAT32);
  for (const auto &p : net->Parameters()) {
    ASSERT_NE(p->grad(), nullptr);
    EXPECT_EQ(p->grad()->Dtype(), DataType::kFLOAT32);
  }

  // Test Module::To(kBFLOAT16) + Forward + StateDictFile save/load without
  // bad_weak_ptr
  net->To(DataType::kBFLOAT16);
  auto x_bf16 = std::make_shared<Tensor>(x->To(DataType::kBFLOAT16));
  auto y_bf16 = net->Forward({x_bf16})[0];
  EXPECT_EQ(y_bf16->Dims(), (std::vector<int64_t>{2, 8}));
  const auto tmp_path = std::filesystem::temp_directory_path() /
                        (IsAccelerator() ? "infini_train_bf16_cuda.safetensors"
                                         : "infini_train_bf16_cpu.safetensors");
  Checkpoint::SaveStateDictFile(tmp_path, net->StateDict());
  auto loaded = Checkpoint::LoadStateDictFile(tmp_path);
  std::filesystem::remove(tmp_path);
  net->LoadStateDict(loaded);
}

TEST_P(VisionOpsTest, GradScalerUnscaleAndOverflowStep) {
  const auto dev = GetDevice();
  auto param = MakeTensor({2}, {1.0f, -2.0f}, dev, true);
  optimizers::SGD opt({param}, 0.1f);
  GradScaler scaler(65536.0f, 2.0f, 0.5f, 2000, true);

  param->set_grad(MakeTensor({2}, {65536.0f, -131072.0f}, dev));
  EXPECT_TRUE(scaler.Step(opt));
  scaler.Update();
  test::ExpectTensorNear(param->grad(), {1.0f, -2.0f}, 1e-6f);
  test::ExpectTensorNear(param, {0.9f, -1.8f}, 1e-6f);
  EXPECT_FLOAT_EQ(scaler.get_scale(), 65536.0f);

  param->set_grad(
      MakeTensor({2}, {std::numeric_limits<float>::infinity(), 1.0f}, dev));
  EXPECT_FALSE(scaler.Step(opt));
  scaler.Update();
  test::ExpectTensorNear(param, {0.9f, -1.8f}, 1e-6f);
  EXPECT_FLOAT_EQ(scaler.get_scale(), 32768.0f);
}

TEST_P(VisionOpsTest, FunctionalVisionOps) {
  const auto dev = GetDevice();
  auto to_f32_vec = [](const std::shared_ptr<Tensor> &t) {
    auto cpu = std::make_shared<Tensor>(t->To(Device()));
    auto cpu_f32 = cpu->To(DataType::kFLOAT32);
    const auto *ptr = static_cast<const float *>(cpu_f32.DataPtr());
    return std::vector<float>(ptr, ptr + cpu_f32.NumElements());
  };

  // 1. Conv2d functional vs nn::Conv2d module
  {
    nn::Conv2d conv_mod(2, 3, 3, 1, 1, 1, 1, true, dev);
    std::vector<float> x_vals(2 * 2 * 5 * 5);
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] = static_cast<float>((static_cast<int>(i) % 11) - 5) * 0.1f;
    }
    auto x_m = MakeTensor({2, 2, 5, 5}, x_vals, dev, true);
    auto x_f = MakeTensor({2, 2, 5, 5}, x_vals, dev, true);
    auto w_f = std::make_shared<Tensor>(*conv_mod.parameter("weight"));
    w_f->set_requires_grad(true);
    auto b_f = std::make_shared<Tensor>(*conv_mod.parameter("bias"));
    b_f->set_requires_grad(true);

    auto y_m = conv_mod.Forward({x_m})[0];
    auto y_f = nn::function::Conv2d(x_f, w_f, b_f, {1, 1}, {1, 1}, {1, 1}, 1);
    EXPECT_EQ(y_f->Dims(), y_m->Dims());
    test::ExpectTensorNear(y_f, to_f32_vec(y_m), 1e-5f);

    std::vector<float> gy_vals(y_m->NumElements(), 0.25f);
    BackwardWeighted(y_m, gy_vals);
    BackwardWeighted(y_f, gy_vals);
    test::ExpectTensorNear(x_f->grad(), to_f32_vec(x_m->grad()), 1e-4f);
    test::ExpectTensorNear(
        w_f->grad(), to_f32_vec(conv_mod.parameter("weight")->grad()), 1e-4f);
    test::ExpectTensorNear(
        b_f->grad(), to_f32_vec(conv_mod.parameter("bias")->grad()), 1e-4f);
  }

  // 2. BatchNorm2d functional vs nn::BatchNorm2d module
  {
    nn::BatchNorm2d bn_mod(2, 1e-5f, 0.1f, dev, true, true);
    bn_mod.Train(true);
    auto rm_f = std::make_shared<Tensor>(*bn_mod.buffer("running_mean"));
    auto rv_f = std::make_shared<Tensor>(*bn_mod.buffer("running_var"));
    auto nbt_f =
        std::make_shared<Tensor>(*bn_mod.buffer("num_batches_tracked"));
    auto w_f = std::make_shared<Tensor>(*bn_mod.parameter("weight"));
    w_f->set_requires_grad(true);
    auto b_f = std::make_shared<Tensor>(*bn_mod.parameter("bias"));
    b_f->set_requires_grad(true);

    const std::vector<float> x_vals = {-1.0f, 0.5f,  1.5f,   2.0f, -0.5f, 1.0f,
                                       2.5f,  3.0f,  0.25f,  0.5f, -1.5f, 2.0f,
                                       1.25f, -0.5f, -0.75f, 1.5f};
    auto x_m = MakeTensor({2, 2, 2, 2}, x_vals, dev, true);
    auto x_f = MakeTensor({2, 2, 2, 2}, x_vals, dev, true);

    auto y_m = bn_mod.Forward({x_m})[0];
    auto y_f = nn::function::BatchNorm2d(x_f, rm_f, rv_f, w_f, b_f, true, 0.1f,
                                         1e-5f, nbt_f);
    test::ExpectTensorNear(y_f, to_f32_vec(y_m), 1e-5f);
    test::ExpectTensorNear(rm_f, to_f32_vec(bn_mod.buffer("running_mean")),
                           1e-5f);
    test::ExpectTensorNear(rv_f, to_f32_vec(bn_mod.buffer("running_var")),
                           1e-5f);

    BackwardOnes(y_m);
    BackwardOnes(y_f);
    test::ExpectTensorNear(x_f->grad(), to_f32_vec(x_m->grad()), 1e-4f);
    test::ExpectTensorNear(
        w_f->grad(), to_f32_vec(bn_mod.parameter("weight")->grad()), 1e-4f);
    test::ExpectTensorNear(b_f->grad(),
                           to_f32_vec(bn_mod.parameter("bias")->grad()), 1e-4f);
  }

  // 3. MaxPool2d (default stride = kernel_size), AdaptiveAvgPool2d, Flatten
  {
    std::vector<float> x_vals(1 * 2 * 4 * 4);
    for (size_t i = 0; i < x_vals.size(); ++i) {
      x_vals[i] = static_cast<float>(i) * 0.25f - 2.0f;
    }
    auto x = MakeTensor({1, 2, 4, 4}, x_vals, dev, true);
    auto p1 = nn::function::MaxPool2d(x, {2, 2});
    EXPECT_EQ(p1->Dims(), (std::vector<int64_t>{1, 2, 2, 2}));
    auto p2 = nn::function::AdaptiveAvgPool2d(p1, {1, 1});
    EXPECT_EQ(p2->Dims(), (std::vector<int64_t>{1, 2, 1, 1}));
    auto f = nn::function::Flatten(p2, 1, -1);
    EXPECT_EQ(f->Dims(), (std::vector<int64_t>{1, 2}));

    nn::MaxPool2d mp_mod(2);
    nn::AdaptiveAvgPool2d ap_mod(1);
    nn::Flatten fl_mod(1, -1);
    auto x_ref = MakeTensor({1, 2, 4, 4}, x_vals, dev, true);
    auto ref = fl_mod.Forward(ap_mod.Forward(mp_mod.Forward({x_ref})))[0];
    test::ExpectTensorNear(f, to_f32_vec(ref), 1e-5f);

    BackwardOnes(f);
    BackwardOnes(ref);
    test::ExpectTensorNear(x->grad(), to_f32_vec(x_ref->grad()), 1e-5f);
  }
}

TEST_P(VisionOpsTest, LowPrecisionSgdMomentumNesterov) {
  const auto dev = GetDevice();
  constexpr float kLr = 0.1f;
  constexpr float kMomentum = 0.9f;
  constexpr float kWeightDecay = 5e-4f;

  for (const DataType dt : {DataType::kBFLOAT16, DataType::kFLOAT16}) {
    const float tol = (dt == DataType::kBFLOAT16) ? 3e-2f : 5e-3f;
    const std::vector<float> init_w = {1.5f, -2.0f, 0.25f, 4.0f};
    const std::vector<float> g_vals = {0.5f, -1.25f, 0.75f, 2.0f};

    for (const bool mixed_f32_grad : {false, true}) {
      auto w_f32 = MakeTensor({4}, init_w, dev, true);
      auto w = std::make_shared<Tensor>(w_f32->To(dt));
      w->set_requires_grad(true);

      optimizers::SGD opt({w}, kLr, kMomentum, 0.0f, kWeightDecay, true);
      auto direct_vel = std::make_shared<Tensor>(w->Dims(), dt, dev);
      direct_vel->Fill(0.0f);

      std::vector<float> ref_w = init_w;
      std::vector<float> ref_buf(4, 0.0f);
      for (int step = 0; step < 3; ++step) {
        auto grad_f32 = MakeTensor({4}, g_vals, dev, false);
        if (!mixed_f32_grad) {
          w->set_grad(std::make_shared<Tensor>(grad_f32->To(dt)));
          opt.Step();
        } else {
          auto kernel = Dispatcher::Instance().GetKernel(
              {dev.type(), "SGDAccumulateGrad"});
          kernel.Call<void>(grad_f32, w, direct_vel, kLr, kMomentum, 0.0f,
                            kWeightDecay, true, static_cast<int64_t>(step + 1));
        }

        for (size_t i = 0; i < 4; ++i) {
          const float g = g_vals[i] + kWeightDecay * ref_w[i];
          ref_buf[i] = (step == 0) ? g : (kMomentum * ref_buf[i] + g);
          const float d_p = g + kMomentum * ref_buf[i];
          ref_w[i] -= kLr * d_p;
        }
      }

      auto w_cpu = std::make_shared<Tensor>(w->To(Device()));
      auto out_cpu = w_cpu->To(DataType::kFLOAT32);
      const auto *out_ptr = static_cast<const float *>(out_cpu.DataPtr());
      for (size_t i = 0; i < 4; ++i) {
        EXPECT_TRUE(std::isfinite(out_ptr[i]));
        EXPECT_NEAR(out_ptr[i], ref_w[i], tol);
      }
    }
  }
}

TEST_P(VisionOpsTest, MultiChunkWinogradVsNaiveConv2d) {
  const auto dev = GetDevice();
  if (!IsAccelerator()) {
    GTEST_SKIP() << "Winograd CUDA kernel test runs on accelerator";
  }

  struct ScopedEnv {
    std::string key;
    std::string prev;
    bool had_prev = false;
    explicit ScopedEnv(const char *k, const char *val) : key(k) {
      if (const char *old = std::getenv(k)) {
        had_prev = true;
        prev = old;
      }
#ifdef _WIN32
      _putenv_s(k, val);
#else
      setenv(k, val, 1);
#endif
    }
    ~ScopedEnv() {
#ifdef _WIN32
      _putenv_s(key.c_str(), had_prev ? prev.c_str() : "");
#else
      if (had_prev) {
        setenv(key.c_str(), prev.c_str(), 1);
      } else {
        unsetenv(key.c_str());
      }
#endif
    }
  };

  constexpr int64_t N = 40;
  constexpr int64_t C_in = 16;
  constexpr int64_t C_out = 32;
  constexpr int64_t H = 32;
  constexpr int64_t W = 32;

  std::vector<float> x_vals(N * C_in * H * W);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = std::sin(static_cast<float>(i % 257) * 0.03f) * 0.5f;
  }
  std::vector<float> gy_vals(N * C_out * H * W);
  for (size_t i = 0; i < gy_vals.size(); ++i) {
    gy_vals[i] = std::cos(static_cast<float>(i % 199) * 0.04f) * 0.25f;
  }

  auto make_conv = [&]() {
    auto conv =
        std::make_shared<nn::Conv2d>(C_in, C_out, 3, 1, 1, 1, 1, true, dev);
    const int64_t nw = C_out * C_in * 9;
    std::vector<float> w_vals(nw);
    for (int64_t i = 0; i < nw; ++i) {
      w_vals[i] = std::sin(static_cast<float>(i % 97) * 0.05f) * 0.2f;
    }
    std::vector<float> b_vals(C_out);
    for (int64_t i = 0; i < C_out; ++i) {
      b_vals[i] = static_cast<float>(i) * 0.02f - 0.3f;
    }
    conv->mutable_parameter("weight")->get()->CopyFrom(
        *MakeTensor({C_out, C_in, 3, 3}, w_vals, dev, false));
    conv->mutable_parameter("bias")->get()->CopyFrom(
        *MakeTensor({C_out}, b_vals, dev, false));
    return conv;
  };

  auto run_algo = [&](const char *algo_name, DataType amp_dt) {
    ScopedEnv env("INFINITRAIN_CONV2D_ALGO", algo_name);
    auto conv = make_conv();
    auto x = MakeTensor({N, C_in, H, W}, x_vals, dev, true);
    std::shared_ptr<Tensor> y;
    {
      AutocastGuard guard(dev.type(), amp_dt);
      y = conv->Forward({x})[0];
    }
    auto gy_f32 = MakeTensor({N, C_out, H, W}, gy_vals, dev, false);
    auto gy = (amp_dt == DataType::kFLOAT32)
                  ? gy_f32
                  : std::make_shared<Tensor>(gy_f32->To(amp_dt));
    y->Backward(gy);
    auto to_vec = [](const std::shared_ptr<Tensor> &t) {
      auto cpu = std::make_shared<Tensor>(t->To(Device()));
      auto c = cpu->To(DataType::kFLOAT32);
      const auto *p = static_cast<const float *>(c.DataPtr());
      return std::vector<float>(p, p + c.NumElements());
    };
    return std::array<std::vector<float>, 4>{
        to_vec(y), to_vec(x->grad()), to_vec(conv->parameter("weight")->grad()),
        to_vec(conv->parameter("bias")->grad())};
  };

  for (const DataType amp_dt :
       {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
    const auto wino = run_algo("winograd", amp_dt);
    const auto naive = run_algo("naive", amp_dt);
    const float atol = (amp_dt == DataType::kFLOAT32)
                           ? 1e-4f
                           : (amp_dt == DataType::kFLOAT16 ? 2e-2f : 5e-2f);
    const float rtol = (amp_dt == DataType::kFLOAT32)
                           ? 1e-4f
                           : (amp_dt == DataType::kFLOAT16 ? 5e-3f : 1.5e-2f);
    for (int k = 0; k < 4; ++k) {
      ASSERT_EQ(wino[k].size(), naive[k].size());
      for (size_t i = 0; i < wino[k].size(); ++i) {
        const float tol = atol + rtol * std::abs(naive[k][i]);
        EXPECT_NEAR(wino[k][i], naive[k][i], tol)
            << "dt=" << static_cast<int>(amp_dt) << " tensor=" << k
            << " idx=" << i;
        if (testing::Test::HasFailure()) {
          break;
        }
      }
    }
  }
}

TEST_P(VisionOpsTest, BatchNorm2dHighOffsetWelfordStability) {
  const auto dev = GetDevice();
  constexpr int64_t N = 4;
  constexpr int64_t C = 2;
  constexpr int64_t H = 16;
  constexpr int64_t W = 16;
  constexpr int64_t M = N * H * W;
  constexpr float kOffset = 1000.0f;
  constexpr float kAmp = 0.01f;

  // Alternating +kAmp / -kAmp around kOffset: exact mean=kOffset, var=kAmp^2
  std::vector<float> x_vals(static_cast<size_t>(N * C * H * W));
  for (int64_t n = 0; n < N; ++n) {
    for (int64_t c = 0; c < C; ++c) {
      const float base = kOffset + static_cast<float>(c) * 200.0f;
      for (int64_t i = 0; i < H * W; ++i) {
        const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
        x_vals[static_cast<size_t>(((n * C + c) * H * W) + i)] =
            base + sign * kAmp;
      }
    }
  }

  auto bn = std::make_shared<nn::BatchNorm2d>(C, 1e-5f, 1.0f, dev, true, true);
  bn->Train(true);
  auto x = MakeTensor({N, C, H, W}, x_vals, dev, true);
  auto y = bn->Forward({x})[0];

  const float expected_var =
      kAmp * kAmp * static_cast<float>(M) / static_cast<float>(M - 1);
  test::ExpectTensorNear(bn->buffer("running_mean"),
                         {kOffset, kOffset + 200.0f}, 1e-2f);
  test::ExpectTensorNear(bn->buffer("running_var"),
                         {expected_var, expected_var}, 1e-6f);

  const float expected_y = kAmp / std::sqrt(kAmp * kAmp + 1e-5f);
  auto y_cpu = y->To(Device());
  const float *yp = static_cast<const float *>(y_cpu.DataPtr());
  for (size_t i = 0; i < y_cpu.NumElements(); ++i) {
    const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
    ASSERT_TRUE(std::isfinite(yp[i]));
    EXPECT_NEAR(yp[i], sign * expected_y, 1e-3f);
  }

  BackwardOnes(y);
  auto dx_cpu = x->grad()->To(Device());
  const float *dxp = static_cast<const float *>(dx_cpu.DataPtr());
  for (size_t i = 0; i < dx_cpu.NumElements(); ++i) {
    ASSERT_TRUE(std::isfinite(dxp[i]));
    EXPECT_NEAR(dxp[i], 0.0f, 1e-3f);
  }
}

TEST_P(VisionOpsTest, NaNPropagationInActivationsPoolingAndBatchNorm) {
  const auto dev = GetDevice();
  const float qnan = std::numeric_limits<float>::quiet_NaN();

  // 1) ReLU & ReLU6 NaN propagation (matching PyTorch ATen semantics)
  {
    auto x1 = MakeTensor({4}, {qnan, -1.0f, 2.0f, 7.0f}, dev, true);
    auto y1 = nn::ReLU().Forward({x1})[0];
    auto y1_cpu = y1->To(Device());
    const float *y1p = static_cast<const float *>(y1_cpu.DataPtr());
    EXPECT_TRUE(std::isnan(y1p[0]));
    EXPECT_FLOAT_EQ(y1p[1], 0.0f);
    EXPECT_FLOAT_EQ(y1p[2], 2.0f);
    EXPECT_FLOAT_EQ(y1p[3], 7.0f);
    BackwardOnes(y1);
    auto dx1_cpu = x1->grad()->To(Device());
    const float *dx1p = static_cast<const float *>(dx1_cpu.DataPtr());
    EXPECT_FLOAT_EQ(dx1p[0], 1.0f);
    EXPECT_FLOAT_EQ(dx1p[1], 0.0f);
    EXPECT_FLOAT_EQ(dx1p[2], 1.0f);
    EXPECT_FLOAT_EQ(dx1p[3], 1.0f);

    auto x2 = MakeTensor({4}, {qnan, -1.0f, 2.0f, 7.0f}, dev, true);
    auto y2 = nn::ReLU6().Forward({x2})[0];
    auto y2_cpu = y2->To(Device());
    const float *y2p = static_cast<const float *>(y2_cpu.DataPtr());
    EXPECT_TRUE(std::isnan(y2p[0]));
    EXPECT_FLOAT_EQ(y2p[1], 0.0f);
    EXPECT_FLOAT_EQ(y2p[2], 2.0f);
    EXPECT_FLOAT_EQ(y2p[3], 6.0f);
    BackwardOnes(y2);
    auto dx2_cpu = x2->grad()->To(Device());
    const float *dx2p = static_cast<const float *>(dx2_cpu.DataPtr());
    EXPECT_FLOAT_EQ(dx2p[0], 1.0f);
    EXPECT_FLOAT_EQ(dx2p[1], 0.0f);
    EXPECT_FLOAT_EQ(dx2p[2], 1.0f);
    EXPECT_FLOAT_EQ(dx2p[3], 0.0f);
  }

  // 2) MaxPool2d NaN propagation
  {
    auto x = MakeTensor({1, 1, 2, 2}, {1.0f, qnan, 3.0f, 2.0f}, dev, true);
    auto y = nn::MaxPool2d(2, 2, 0).Forward({x})[0];
    auto y_cpu = y->To(Device());
    const float *yp = static_cast<const float *>(y_cpu.DataPtr());
    EXPECT_TRUE(std::isnan(yp[0]));
    BackwardOnes(y);
    auto dx_cpu = x->grad()->To(Device());
    const float *dxp = static_cast<const float *>(dx_cpu.DataPtr());
    EXPECT_FLOAT_EQ(dxp[0], 0.0f);
    EXPECT_FLOAT_EQ(dxp[1], 1.0f);
    EXPECT_FLOAT_EQ(dxp[2], 0.0f);
    EXPECT_FLOAT_EQ(dxp[3], 0.0f);
  }

  // 3) Fused BatchNorm2d + ReLU / ReLU6 NaN propagation
  for (const auto act : {nn::BnActivation::kRelu, nn::BnActivation::kRelu6}) {
    auto bn =
        std::make_shared<nn::BatchNorm2d>(1, 1e-5f, 0.1f, dev, true, true);
    bn->set_activation(act);
    bn->Eval();
    auto x = MakeTensor({1, 1, 2, 2}, {qnan, -1.0f, 2.0f, 7.0f}, dev, true);
    auto y = bn->Forward({x})[0];
    auto y_cpu = y->To(Device());
    const float *yp = static_cast<const float *>(y_cpu.DataPtr());
    EXPECT_TRUE(std::isnan(yp[0]));
    BackwardOnes(y);
    auto dx_cpu = x->grad()->To(Device());
    const float *dxp = static_cast<const float *>(dx_cpu.DataPtr());
    EXPECT_TRUE(std::isfinite(dxp[0]) && dxp[0] > 0.0f);
  }
}

TEST_P(VisionOpsTest, WinogradFp16HighScaleGradNoOverflow) {
  const auto dev = GetDevice();
  if (!IsAccelerator()) {
    GTEST_SKIP() << "Winograd CUDA kernel test runs on accelerator";
  }

  struct ScopedEnv {
    std::string key;
    std::string prev;
    bool had_prev = false;
    explicit ScopedEnv(const char *k, const char *val) : key(k) {
      if (const char *old = std::getenv(k)) {
        had_prev = true;
        prev = old;
      }
#ifdef _WIN32
      _putenv_s(k, val);
#else
      setenv(k, val, 1);
#endif
    }
    ~ScopedEnv() {
#ifdef _WIN32
      _putenv_s(key.c_str(), had_prev ? prev.c_str() : "");
#else
      if (had_prev) {
        setenv(key.c_str(), prev.c_str(), 1);
      } else {
        unsetenv(key.c_str());
      }
#endif
    }
  };

  constexpr int64_t N = 4;
  constexpr int64_t C = 16;
  constexpr int64_t H = 8;
  constexpr int64_t W = 8;

  std::vector<float> x_vals(N * C * H * W);
  std::vector<float> w_vals(C * C * 9);
  std::vector<float> gy_vals(N * C * H * W);
  for (size_t i = 0; i < x_vals.size(); ++i) {
    x_vals[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.01f;
  }
  for (size_t i = 0; i < w_vals.size(); ++i) {
    w_vals[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.005f;
  }
  // 4 * 30000 = 120000 > 65504: overflows unscaled FP16 Winograd transforms.
  for (size_t i = 0; i < gy_vals.size(); ++i) {
    gy_vals[i] = (i % 2 == 0) ? 30000.0f : -30000.0f;
  }

  auto run_algo = [&](const char *algo_name) {
    ScopedEnv env("INFINITRAIN_CONV2D_ALGO", algo_name);
    auto conv = std::make_shared<nn::Conv2d>(C, C, 3, 1, 1, 1, 1, false, dev);
    conv->mutable_parameter("weight")->get()->CopyFrom(
        *MakeTensor({C, C, 3, 3}, w_vals, dev, false));
    auto x = MakeTensor({N, C, H, W}, x_vals, dev, true);
    std::shared_ptr<Tensor> y;
    {
      AutocastGuard guard(dev.type(), DataType::kFLOAT16);
      y = conv->Forward({x})[0];
    }
    auto gy_f16 = std::make_shared<Tensor>(
        MakeTensor({N, C, H, W}, gy_vals, dev, false)->To(DataType::kFLOAT16));
    y->Backward(gy_f16);
    auto to_vec = [](const std::shared_ptr<Tensor> &t) {
      auto cpu = std::make_shared<Tensor>(t->To(Device()));
      auto c = cpu->To(DataType::kFLOAT32);
      const auto *p = static_cast<const float *>(c.DataPtr());
      return std::vector<float>(p, p + c.NumElements());
    };
    return std::pair<std::vector<float>, std::vector<float>>{
        to_vec(x->grad()), to_vec(conv->parameter("weight")->grad())};
  };

  const auto [wino_dx, wino_dw] = run_algo("winograd");
  const auto [naive_dx, naive_dw] = run_algo("naive");
  for (size_t i = 0; i < wino_dx.size(); ++i) {
    ASSERT_TRUE(std::isfinite(wino_dx[i])) << "dx overflow at " << i;
    EXPECT_NEAR(wino_dx[i], naive_dx[i], 1.0f + 2e-2f * std::abs(naive_dx[i]));
  }
  // Bound cancellation noise relative to operand magnitude (N*H*W * max|x| *
  // max|gy|).
  const float dw_scale = static_cast<float>(N * H * W) * 0.03f * 30000.0f;
  for (size_t i = 0; i < wino_dw.size(); ++i) {
    ASSERT_TRUE(std::isfinite(wino_dw[i])) << "dw overflow at " << i;
    EXPECT_NEAR(wino_dw[i], naive_dw[i],
                2e-4f * dw_scale + 2e-2f * std::abs(naive_dw[i]));
  }
}

TEST_P(VisionOpsTest, GradScalerDedupFp16ScaleAndModuleToDevice) {
  const auto dev = GetDevice();

  // 1) Shared/tied parameter deduplication in GradScaler::Unscale
  {
    auto w = MakeTensor({2}, {1.0f, -2.0f}, dev, true);
    w->set_grad(MakeTensor({2}, {16.0f, -32.0f}, dev, false));
    optimizers::SGD opt(NamedParameterList{{"w1", w}, {"w2", w}}, 0.5f);
    GradScaler scaler(8.0f, 2.0f, 0.5f, 10, true);
    scaler.Unscale(opt);
    test::ExpectTensorNear(w->grad(), {2.0f, -4.0f}, 1e-5f);
  }

  // 2) FP16 scalar loss scaling promotes to FP32 without overflow (2.5 * 32768
  // = 81920 > 65504)
  {
    auto w_f32 = MakeTensor({1}, {2.5f}, dev, true);
    auto w_f16 = std::make_shared<Tensor>(w_f32->To(DataType::kFLOAT16));
    w_f16->set_requires_grad(true);
    GradScaler scaler(32768.0f, 2.0f, 0.5f, 10, true);
    auto scaled = scaler.Scale(w_f16);
    EXPECT_EQ(scaled->Dtype(), DataType::kFLOAT32);
    auto scaled_cpu = scaled->To(Device());
    EXPECT_FLOAT_EQ(*static_cast<const float *>(scaled_cpu.DataPtr()),
                    81920.0f);
    auto seed = MakeTensor({1}, {1.0f}, dev, false);
    scaled->Backward(seed);
    ASSERT_NE(w_f16->grad(), nullptr);
    auto g_cpu = std::make_shared<Tensor>(w_f16->grad()->To(Device()));
    auto g_f32 = g_cpu->To(DataType::kFLOAT32);
    EXPECT_FLOAT_EQ(*static_cast<const float *>(g_f32.DataPtr()), 32768.0f);
  }

  // 3) Module::To(Device) migrates child submodule added on CPU even if parent
  // already targets dev
  {
    auto child = std::make_shared<nn::BatchNorm2d>(2, 1e-5f, 0.1f, Device());
    auto seq = std::make_shared<nn::Sequential>(
        std::vector<std::shared_ptr<nn::Module>>{child});
    seq->To(dev);
    EXPECT_EQ(child->parameter("weight")->GetDevice(), dev);
    EXPECT_EQ(child->buffer("running_mean")->GetDevice(), dev);
  }

  // 4) Empty 0-batch guards across vision ops
  {
    auto x0 = std::make_shared<Tensor>(std::vector<int64_t>{0, 2, 4, 4},
                                       DataType::kFLOAT32, dev, true);
    nn::Conv2d conv(2, 3, 3, 1, 1, 1, 1, true, dev);
    auto c0 = conv.Forward({x0})[0];
    EXPECT_EQ(c0->Dims(), (std::vector<int64_t>{0, 3, 4, 4}));
    nn::BatchNorm2d bn(3, 1e-5f, 0.1f, dev, true, true);
    auto b0 = bn.Forward({c0})[0];
    EXPECT_EQ(b0->Dims(), (std::vector<int64_t>{0, 3, 4, 4}));
    auto r0 = nn::ReLU().Forward({b0})[0];
    EXPECT_EQ(r0->Dims(), (std::vector<int64_t>{0, 3, 4, 4}));
    auto p0 = nn::MaxPool2d(2, 2, 0).Forward({r0})[0];
    EXPECT_EQ(p0->Dims(), (std::vector<int64_t>{0, 3, 2, 2}));
    auto g0 = nn::AdaptiveAvgPool2d(1).Forward({p0})[0];
    EXPECT_EQ(g0->Dims(), (std::vector<int64_t>{0, 3, 1, 1}));
  }
}

TEST_P(VisionOpsTest, MultiTensorGradScalerAndSgdParity) {
  const auto dev = GetDevice();
  constexpr int kNumParams = 140;  // spans 3 x 64 multi-tensor packs
  constexpr float kLr = 0.05f;
  constexpr float kMomentum = 0.9f;
  constexpr float kWeightDecay = 5e-4f;
  constexpr float kInitScale = 1024.0f;

  const std::array<int64_t, 6> shapes = {1, 3, 16, 65, 256, 513};
  std::vector<std::shared_ptr<Tensor>> params;
  std::vector<std::vector<float>> ref_w;
  std::vector<std::vector<float>> ref_v;
  std::vector<std::vector<float>> raw_g;
  NamedParameterList named_params;
  params.reserve(kNumParams);
  ref_w.reserve(kNumParams);
  ref_v.reserve(kNumParams);
  raw_g.reserve(kNumParams);
  named_params.reserve(kNumParams + 1);

  for (int i = 0; i < kNumParams; ++i) {
    const int64_t len = shapes[static_cast<size_t>(i) % shapes.size()];
    std::vector<float> w_init(static_cast<size_t>(len));
    std::vector<float> g_init(static_cast<size_t>(len));
    for (int64_t j = 0; j < len; ++j) {
      w_init[static_cast<size_t>(j)] =
          static_cast<float>(((i * 7 + j * 13) % 23) - 11) * 0.1f;
      g_init[static_cast<size_t>(j)] =
          static_cast<float>(((i * 5 + j * 3) % 17) - 8) * 0.05f;
    }
    auto p = MakeTensor({len}, w_init, dev, true);
    params.push_back(p);
    named_params.emplace_back("p_" + std::to_string(i), p);
    ref_w.push_back(std::move(w_init));
    ref_v.emplace_back(static_cast<size_t>(len), 0.0f);
    raw_g.push_back(std::move(g_init));
  }
  // Tie one extra entry to parameter #10 in a separate optimizer to verify
  // GradScaler::Unscale deduplicates shared gradients across packs.
  {
    auto w_tied = MakeTensor({4}, {1.0f, -2.0f, 0.5f, 3.0f}, dev, true);
    w_tied->set_grad(
        MakeTensor({4}, {1024.0f, -2048.0f, 512.0f, 3072.0f}, dev, false));
    optimizers::SGD tied_opt(NamedParameterList{{"t1", w_tied}, {"t2", w_tied}},
                             kLr);
    GradScaler tied_scaler(kInitScale, 2.0f, 0.5f, 100, true);
    tied_scaler.Unscale(tied_opt);
    test::ExpectTensorNear(w_tied->grad(), {1.0f, -2.0f, 0.5f, 3.0f}, 1e-5f);
  }

  optimizers::SGD opt(named_params, kLr, kMomentum, 0.0f, kWeightDecay, true);
  GradScaler scaler(kInitScale, 2.0f, 0.5f, 100, true);

  for (int step = 0; step < 3; ++step) {
    opt.ZeroGrad();
    for (int i = 0; i < kNumParams; ++i) {
      const int64_t len = static_cast<int64_t>(raw_g[i].size());
      std::vector<float> scaled_g(static_cast<size_t>(len));
      for (int64_t j = 0; j < len; ++j) {
        scaled_g[static_cast<size_t>(j)] = raw_g[i][j] * kInitScale;
      }
      params[i]->set_grad(MakeTensor({len}, scaled_g, dev, false));
    }
    EXPECT_TRUE(scaler.Step(opt));
    scaler.Update();

    for (int i = 0; i < kNumParams; ++i) {
      for (size_t j = 0; j < ref_w[i].size(); ++j) {
        const float g = raw_g[i][j] + kWeightDecay * ref_w[i][j];
        ref_v[i][j] = (step == 0) ? g : (kMomentum * ref_v[i][j] + g);
        const float d_p = g + kMomentum * ref_v[i][j];
        ref_w[i][j] -= kLr * d_p;
      }
    }
  }

  for (int i = 0; i < kNumParams; ++i) {
    test::ExpectTensorNear(params[i], ref_w[i], 1e-5f);
  }

  // Step 4: inject Inf into pack #3 (param #135) -> zero mutation anywhere.
  opt.ZeroGrad();
  for (int i = 0; i < kNumParams; ++i) {
    const int64_t len = static_cast<int64_t>(raw_g[i].size());
    std::vector<float> scaled_g(static_cast<size_t>(len));
    for (int64_t j = 0; j < len; ++j) {
      scaled_g[static_cast<size_t>(j)] = raw_g[i][j] * kInitScale;
    }
    if (i == 135) {
      scaled_g[0] = std::numeric_limits<float>::infinity();
    }
    params[i]->set_grad(MakeTensor({len}, scaled_g, dev, false));
  }
  EXPECT_FALSE(scaler.Step(opt));
  scaler.Update();
  EXPECT_FLOAT_EQ(scaler.get_scale(), kInitScale * 0.5f);
  for (int i = 0; i < kNumParams; ++i) {
    test::ExpectTensorNear(params[i], ref_w[i], 1e-5f);
  }

  // Mixed FP32 + BF16 parameter dtypes in a single SGD instance.
  {
    auto w_f32 = MakeTensor({5}, {1.0f, -1.0f, 0.5f, 2.0f, -0.5f}, dev, true);
    w_f32->set_grad(
        MakeTensor({5}, {0.2f, -0.4f, 0.1f, 0.3f, -0.2f}, dev, false));
    auto w_bf16 = std::make_shared<Tensor>(
        MakeTensor({5}, {1.0f, -2.0f, 0.25f, 4.0f, -0.5f}, dev, true)
            ->To(DataType::kBFLOAT16));
    w_bf16->set_requires_grad(true);
    w_bf16->set_grad(std::make_shared<Tensor>(
        MakeTensor({5}, {0.5f, -1.0f, 0.25f, 1.0f, -0.5f}, dev, false)
            ->To(DataType::kBFLOAT16)));
    optimizers::SGD mixed_opt({w_f32, w_bf16}, 0.1f, 0.9f, 0.0f, 5e-4f, false);
    mixed_opt.Step();
    test::ExpectTensorNear(w_f32,
                           {1.0f - 0.1f * (0.2f + 5e-4f * 1.0f),
                            -1.0f - 0.1f * (-0.4f - 5e-4f * 1.0f),
                            0.5f - 0.1f * (0.1f + 5e-4f * 0.5f),
                            2.0f - 0.1f * (0.3f + 5e-4f * 2.0f),
                            -0.5f - 0.1f * (-0.2f - 5e-4f * 0.5f)},
                           1e-5f);
    auto wb_cpu = std::make_shared<Tensor>(w_bf16->To(Device()));
    auto wb_f32 = wb_cpu->To(DataType::kFLOAT32);
    const auto *wbp = static_cast<const float *>(wb_f32.DataPtr());
    EXPECT_NEAR(wbp[0], 0.95f, 2e-2f);
    EXPECT_NEAR(wbp[1], -1.90f, 2e-2f);
    EXPECT_NEAR(wbp[2], 0.225f, 2e-2f);
    EXPECT_NEAR(wbp[3], 3.90f, 2e-2f);
    EXPECT_NEAR(wbp[4], -0.45f, 2e-2f);
  }
}

INFINI_TRAIN_REGISTER_TEST(VisionOpsTest);
