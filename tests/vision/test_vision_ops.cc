#include <cmath>
#include <cstddef>
#include <cstdint>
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
#include "infini_train/include/grad_scaler.h"
#include "infini_train/include/lr_scheduler.h"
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

INFINI_TRAIN_REGISTER_TEST(VisionOpsTest);
