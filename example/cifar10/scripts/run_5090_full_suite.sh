#!/usr/bin/env bash
# Turnkey full-suite build, test, alignment, benchmark, profiling, DDP, and
# 20-epoch convergence runner for 2 x RTX 5090 (or any CUDA_ARCH machine).
#
# Usage (from InfiniTrain repo root):
#   bash example/cifar10/scripts/run_5090_full_suite.sh
# Optional env overrides:
#   CUDA_ARCH=120 OUT_DIR=results_5090 EPOCHS=20 SKIP_BUILD=0 \
#     bash example/cifar10/scripts/run_5090_full_suite.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

CUDA_ARCH="${CUDA_ARCH:-120}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results_5090}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/cifar10}"
CFG="${CFG:-${REPO_ROOT}/example/cifar10/model_config.json}"
EPOCHS="${EPOCHS:-20}"
SKIP_BUILD="${SKIP_BUILD:-0}"

mkdir -p "${OUT_DIR}"

if ! command -v nvcc >/dev/null 2>&1; then
  for cand_cuda in /usr/local/cuda-12.8 /usr/local/cuda; do
    if [ -x "${cand_cuda}/bin/nvcc" ]; then
      export CUDA_HOME="${cand_cuda}"
      export PATH="${CUDA_HOME}/bin:${PATH}"
      export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
      export CUDACXX="${CUDA_HOME}/bin/nvcc"
      break
    fi
  done
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

PY_NCCL_LIB=$(python3 -c "import nvidia.nccl, os; print(os.path.join(list(nvidia.nccl.__path__)[0], 'lib'))" 2>/dev/null || true)
if [ -n "${PY_NCCL_LIB}" ] && [ -f "${PY_NCCL_LIB}/libnccl.so.2" ]; then
  export LD_LIBRARY_PATH="${PY_NCCL_LIB}:${LD_LIBRARY_PATH:-}"
fi

echo "=== Host GPU Info ===" | tee "${OUT_DIR}/env_info.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | tee -a "${OUT_DIR}/env_info.txt" || true
NUM_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l || echo 1)
echo "Detected GPUs: ${NUM_GPUS}, CUDA_ARCH=${CUDA_ARCH}, EPOCHS=${EPOCHS}" | tee -a "${OUT_DIR}/env_info.txt"

if [ ! -f "${DATA_DIR}/cifar-10-batches-bin/data_batch_1.bin" ]; then
  echo "=== Downloading CIFAR-10 binary dataset into ${DATA_DIR} ==="
  mkdir -p "${DATA_DIR}"
  curl -L https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz -o "${DATA_DIR}/cifar-10-binary.tar.gz"
  tar -xzf "${DATA_DIR}/cifar-10-binary.tar.gz" -C "${DATA_DIR}"
fi

CMAKE_EXTRA_FLAGS=()
if [ -n "${CONDA_PREFIX:-}" ]; then
  CMAKE_EXTRA_FLAGS+=(
    "-DCMAKE_PREFIX_PATH=${CONDA_PREFIX}"
    "-DCMAKE_EXE_LINKER_FLAGS=-L${CONDA_PREFIX}/lib -Wl,-rpath,${CONDA_PREFIX}/lib"
  )
fi

if [ "${SKIP_BUILD}" != "1" ]; then
  echo "=== Phase A: Building CPU, CUDA+NCCL, and PROFILE_MODE=ON ==="
  cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBUILD_TEST=ON -DUSE_CUDA=OFF -DUSE_NCCL=OFF \
    "${CMAKE_EXTRA_FLAGS[@]}"
  cmake --build build/cpu -j 16

  cmake -S . -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBUILD_TEST=ON -DUSE_CUDA=ON -DUSE_NCCL=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    "${CMAKE_EXTRA_FLAGS[@]}"
  cmake --build build/cuda -j 16

  cmake -S . -B build/cuda_prof -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBUILD_TEST=OFF -DUSE_CUDA=ON -DUSE_NCCL=ON \
    -DPROFILE_MODE=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
    "${CMAKE_EXTRA_FLAGS[@]}"
  cmake --build build/cuda_prof -j 16 --target cifar10
fi

CPU_BIN="${REPO_ROOT}/build/cpu/cifar10"
CUDA_BIN="${REPO_ROOT}/build/cuda/cifar10"
PROF_BIN="${REPO_ROOT}/build/cuda_prof/cifar10"

echo "=== Phase B: CTest & Full PyTorch Alignment ==="
ctest --test-dir build/cpu -j 8 --timeout 120 --output-on-failure | tee "${OUT_DIR}/ctest_cpu.log"
ctest --test-dir build/cuda -j 1 --timeout 120 --output-on-failure | tee "${OUT_DIR}/ctest_cuda.log"
./build/cpu/tests/vision/test_vision_cpu | tee "${OUT_DIR}/test_vision_cpu.log"
./build/cuda/tests/vision/test_vision_cuda | tee "${OUT_DIR}/test_vision_cuda.log"
./build/cuda/tests/checkpoint/test_checkpoint_cuda | tee "${OUT_DIR}/test_checkpoint_cuda.log"
python3 example/cifar10/scripts/export_and_align.py \
  --cpu_bin "${CPU_BIN}" --cuda_bin "${CUDA_BIN}" --config "${CFG}" \
  --align --devices cuda cpu --out_json "${OUT_DIR}/align_5090.json" \
  2>&1 | tee "${OUT_DIR}/align_5090.log"

echo "=== Phase C: PyTorch & InfiniTrain Benchmarks (32x32 and 224x224) ==="
python3 example/cifar10/scripts/export_and_align.py \
  --config "${CFG}" --benchmark --compare_cudnn_benchmark --bench_steps=30 \
  --out_json "${OUT_DIR}/pt_bench_32.json" | tee "${OUT_DIR}/pt_bench_32.log"
python3 example/cifar10/scripts/export_and_align.py \
  --config "${CFG}" --benchmark --compare_cudnn_benchmark --bench_steps=20 --image_size=224 --cifar_stem=0 \
  --bench_batch_sizes 32 64 \
  --out_json "${OUT_DIR}/pt_bench_224.json" | tee "${OUT_DIR}/pt_bench_224.log"

: > "${OUT_DIR}/it_bench_32.log"
for model in resnet18 mobilenet_v2; do
  for dt in float32 bfloat16 float16; do
    for bs in 32 64 128 256; do
      for synth in true false; do
        echo "--- ${model} ${dt} bs=${bs} synthetic=${synth} ---" >> "${OUT_DIR}/it_bench_32.log"
        "${CUDA_BIN}" --model="${model}" --device=cuda --dtype="${dt}" \
          --batch_size="${bs}" --bench_steps=30 --bench_synthetic="${synth}" \
          --prefetch=true --config_path="${CFG}" --data_dir="${DATA_DIR}" \
          2>&1 | grep -E "\[Benchmark\]" | tee -a "${OUT_DIR}/it_bench_32.log"
      done
    done
  done
done

: > "${OUT_DIR}/it_bench_224.log"
for model in resnet18 mobilenet_v2; do
  for dt in float32 bfloat16 float16; do
    for bs in 32 64; do
      echo "--- ${model} ${dt} bs=${bs} img=224 ---" >> "${OUT_DIR}/it_bench_224.log"
      "${CUDA_BIN}" --model="${model}" --device=cuda --dtype="${dt}" \
        --batch_size="${bs}" --image_size=224 --cifar_stem_override=0 \
        --bench_steps=20 --bench_synthetic=true \
        --config_path="${CFG}" --data_dir="${DATA_DIR}" \
        2>&1 | grep -E "\[Benchmark\]" | tee -a "${OUT_DIR}/it_bench_224.log"
    done
  done
done

"${CPU_BIN}" --model=resnet18 --device=cpu --dtype=float32 --batch_size=32 \
  --bench_steps=5 --bench_synthetic=true --config_path="${CFG}" --data_dir="${DATA_DIR}" \
  2>&1 | tee "${OUT_DIR}/cpu_omp_bench.log"

echo "=== Phase D: Waterfall Optimization Ablation (bs=128) ==="
: > "${OUT_DIR}/waterfall_ablation.log"
run_wf_stage() {
  local stage_name="$1"
  local algo="$2"
  local fuse="$3"
  local prefetch="$4"
  local dt="$5"
  local steps="$6"
  for model in resnet18 mobilenet_v2; do
    for synth in true false; do
      echo -n "STAGE=${stage_name} ALGO=${algo} FUSE=${fuse} PREFETCH=${prefetch} DTYPE=${dt} MODEL=${model} SYNTH=${synth} | " \
        | tee -a "${OUT_DIR}/waterfall_ablation.log"
      INFINITRAIN_CONV2D_ALGO="${algo}" INFINITRAIN_FUSE_BN_ACT="${fuse}" \
        "${CUDA_BIN}" --model="${model}" --device=cuda --dtype="${dt}" \
        --batch_size=128 --bench_steps="${steps}" --bench_synthetic="${synth}" \
        --prefetch="${prefetch}" --config_path="${CFG}" --data_dir="${DATA_DIR}" \
        2>&1 | grep -E "\[Benchmark\]" | tee -a "${OUT_DIR}/waterfall_ablation.log"
    done
  done
}
run_wf_stage "1_naive"                   "naive"        "0" "false" "float32"  "5"
run_wf_stage "2_strided_gemm"            "strided_gemm" "0" "false" "float32"  "30"
run_wf_stage "3_gemm"                    "gemm"         "0" "false" "float32"  "30"
run_wf_stage "4_winograd_unfused_nopref" "auto"         "0" "false" "float32"  "30"
run_wf_stage "5_winograd_fused_nopref"   "auto"         "1" "false" "float32"  "30"
run_wf_stage "6_winograd_fused_pref"     "auto"         "1" "true"  "float32"  "30"
run_wf_stage "7_amp_bf16"                "auto"         "1" "true"  "bfloat16" "30"
run_wf_stage "8_amp_fp16_scaler"         "auto"         "1" "true"  "float16"  "30"

echo "=== Phase E: Pure-Training Steady-State Profiling (zero eval) ==="
"${PROF_BIN}" --model=resnet18 --device=cuda --dtype=float32 --batch_size=128 \
  --bench_steps=50 --bench_synthetic=true --config_path="${CFG}" --data_dir="${DATA_DIR}" \
  --profile_prefix="${OUT_DIR}/prof_rn18_fp32" 2>&1 | tee "${OUT_DIR}/prof_rn18_fp32.stdout.log"
"${PROF_BIN}" --model=resnet18 --device=cuda --dtype=float16 --batch_size=128 \
  --bench_steps=50 --bench_synthetic=true --config_path="${CFG}" --data_dir="${DATA_DIR}" \
  --profile_prefix="${OUT_DIR}/prof_rn18_fp16" 2>&1 | tee "${OUT_DIR}/prof_rn18_fp16.stdout.log"
INFINITRAIN_FUSE_BN_ACT=0 "${PROF_BIN}" --model=mobilenet_v2 --device=cuda --dtype=float32 --batch_size=128 \
  --bench_steps=50 --bench_synthetic=true --config_path="${CFG}" --data_dir="${DATA_DIR}" \
  --profile_prefix="${OUT_DIR}/prof_mv2_fp32_unfused" 2>&1 | tee "${OUT_DIR}/prof_mv2_fp32_unfused.stdout.log"
INFINITRAIN_FUSE_BN_ACT=1 "${PROF_BIN}" --model=mobilenet_v2 --device=cuda --dtype=float32 --batch_size=128 \
  --bench_steps=50 --bench_synthetic=true --config_path="${CFG}" --data_dir="${DATA_DIR}" \
  --profile_prefix="${OUT_DIR}/prof_mv2_fp32_fused" 2>&1 | tee "${OUT_DIR}/prof_mv2_fp32_fused.stdout.log"
INFINITRAIN_FUSE_BN_ACT=1 "${PROF_BIN}" --model=mobilenet_v2 --device=cuda --dtype=float16 --batch_size=128 \
  --bench_steps=50 --bench_synthetic=true --config_path="${CFG}" --data_dir="${DATA_DIR}" \
  --profile_prefix="${OUT_DIR}/prof_mv2_fp16_fused" 2>&1 | tee "${OUT_DIR}/prof_mv2_fp16_fused.stdout.log"

if [ "${NUM_GPUS}" -ge 2 ]; then
  nccl_probe_ok=0
  for probe_mode in "default" "direct_disable" "p2p_disable"; do
    case "${probe_mode}" in
      default)
        probe_env=()
        ;;
      direct_disable)
        probe_env=(env NCCL_P2P_DIRECT_DISABLE=1 NCCL_IB_DISABLE=1)
        ;;
      p2p_disable)
        probe_env=(env NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1)
        ;;
    esac
    if timeout 25 "${probe_env[@]}" "${CUDA_BIN}" --model=resnet18 --device=cuda \
      --nthread_per_process=2 --batch_size=32 --bench_steps=1 \
      --bench_synthetic=true --config_path="${CFG}" --data_dir="${DATA_DIR}" \
      >/dev/null 2>&1; then
      nccl_probe_ok=1
      if [ "${probe_mode}" = "direct_disable" ]; then
        echo "NCCL probe passed with NCCL_P2P_DIRECT_DISABLE=1 NCCL_IB_DISABLE=1" | tee -a "${OUT_DIR}/env_info.txt"
        export NCCL_P2P_DIRECT_DISABLE=1
        export NCCL_IB_DISABLE=1
      elif [ "${probe_mode}" = "p2p_disable" ]; then
        echo "NCCL probe passed with NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1" | tee -a "${OUT_DIR}/env_info.txt"
        export NCCL_P2P_DISABLE=1
        export NCCL_IB_DISABLE=1
      fi
      break
    fi
  done
  if [ "${nccl_probe_ok}" -eq 0 ]; then
    echo "WARNING: 2-GPU NCCL probe did not succeed in all 3 modes; falling back to NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1" | tee -a "${OUT_DIR}/env_info.txt"
    export NCCL_P2P_DISABLE=1
    export NCCL_IB_DISABLE=1
  fi
  echo "=== Phase F: 2-GPU DDP Scaling & Shard Verification ==="
  : > "${OUT_DIR}/ddp_bench_32.log"
  for model in resnet18 mobilenet_v2; do
    for dt in float32 bfloat16 float16; do
      for bs in 64 128 256; do
        for synth in true false; do
          echo "--- dp=2 ${model} ${dt} per_rank_bs=${bs} synthetic=${synth} ---" >> "${OUT_DIR}/ddp_bench_32.log"
          "${CUDA_BIN}" --model="${model}" --device=cuda --dtype="${dt}" \
            --nthread_per_process=2 --batch_size="${bs}" --bench_steps=30 \
            --bench_synthetic="${synth}" --prefetch=true \
            --config_path="${CFG}" --data_dir="${DATA_DIR}" \
            2>&1 | grep -E "\[Benchmark\]" | tee -a "${OUT_DIR}/ddp_bench_32.log"
        done
      done
    done
  done

  : > "${OUT_DIR}/ddp_verify_shards.log"
  for model in resnet18 mobilenet_v2; do
    "${CUDA_BIN}" --model="${model}" --device=cuda --dtype=float32 \
      --nthread_per_process=2 --batch_size=128 --epochs=1 --max_steps=5 \
      --verify_shards=true --config_path="${CFG}" --data_dir="${DATA_DIR}" \
      2>&1 | tee -a "${OUT_DIR}/ddp_verify_shards.log"
  done
else
  echo "Skipping Phase F (fewer than 2 GPUs detected)."
fi

echo "=== Phase G: ${EPOCHS}-Epoch End-to-End Convergence Suite ==="
for model in resnet18 mobilenet_v2; do
  for dt in float32 bfloat16 float16; do
    extra_args=()
    if [ "${model}" = "mobilenet_v2" ] && [ "${dt}" = "float16" ] && [ "${EPOCHS}" -ge 12 ]; then
      extra_args+=(--save="${OUT_DIR}/ckpt_mv2_fp16" --save_epoch=10)
    fi
    "${CUDA_BIN}" --model="${model}" --device=cuda --dtype="${dt}" \
      --batch_size=128 --epochs="${EPOCHS}" --lr=0.1 --momentum=0.9 \
      --weight_decay=5e-4 --seed=42 --prefetch=true \
      --config_path="${CFG}" --data_dir="${DATA_DIR}" \
      "${extra_args[@]}" \
      2>&1 | tee "${OUT_DIR}/train_1gpu_${model}_${dt}.log"
  done
done

if [ -d "${OUT_DIR}/ckpt_mv2_fp16/epoch_10" ] && [ "${EPOCHS}" -ge 12 ]; then
  "${CUDA_BIN}" --model=mobilenet_v2 --device=cuda --dtype=float16 \
    --batch_size=128 --epochs="${EPOCHS}" --max_steps=4680 --lr=0.1 --momentum=0.9 \
    --weight_decay=5e-4 --seed=42 --prefetch=true \
    --load="${OUT_DIR}/ckpt_mv2_fp16/epoch_10" \
    --config_path="${CFG}" --data_dir="${DATA_DIR}" \
    2>&1 | tee "${OUT_DIR}/train_1gpu_mv2_fp16_resume10_12.log"
fi

if [ "${NUM_GPUS}" -ge 2 ]; then
  for model in resnet18 mobilenet_v2; do
    for dt in float32 float16; do
      extra_2gpu_args=()
      if [ "${model}" = "resnet18" ] && [ "${dt}" = "float16" ] && [ "${EPOCHS}" -ge 12 ]; then
        extra_2gpu_args+=(--save="${OUT_DIR}/ckpt_2gpu_rn18_fp16" --save_epoch=10)
      fi
      "${CUDA_BIN}" --model="${model}" --device=cuda --dtype="${dt}" \
        --nthread_per_process=2 --batch_size=64 --epochs="${EPOCHS}" \
        --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --seed=42 --prefetch=true \
        --config_path="${CFG}" --data_dir="${DATA_DIR}" \
        "${extra_2gpu_args[@]}" \
        2>&1 | tee "${OUT_DIR}/train_2gpu_${model}_${dt}.log"
    done
  done
  if [ -d "${OUT_DIR}/ckpt_2gpu_rn18_fp16/epoch_10" ] && [ "${EPOCHS}" -ge 12 ]; then
    "${CUDA_BIN}" --model=resnet18 --device=cuda --dtype=float16 \
      --nthread_per_process=2 --batch_size=64 --epochs="${EPOCHS}" --max_steps=4680 \
      --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --seed=42 --prefetch=true \
      --load="${OUT_DIR}/ckpt_2gpu_rn18_fp16/epoch_10" \
      --config_path="${CFG}" --data_dir="${DATA_DIR}" \
      2>&1 | tee "${OUT_DIR}/train_2gpu_rn18_fp16_resume10_12.log"
  fi
fi

for model in resnet18 mobilenet_v2; do
  for dt in float32 float16; do
    python3 example/cifar10/scripts/export_and_align.py \
      --config "${CFG}" --data_dir "${DATA_DIR}" --train_pytorch \
      --model="${model}" --dtype="${dt}" --epochs="${EPOCHS}" \
      --batch_size=128 --lr=0.1 --momentum=0.9 --weight_decay=5e-4 --seed=42 \
      --num_workers=4 \
      --out_json "${OUT_DIR}/pt_train_${model}_${dt}.json" \
      2>&1 | tee "${OUT_DIR}/pt_train_${model}_${dt}.log"
  done
done

echo "=== Phase H: Generating Summary Markdown ==="
python3 example/cifar10/scripts/summarize_5090_results.py \
  --results_dir "${OUT_DIR}" \
  --out_md "${OUT_DIR}/summary_5090.md"

echo "ALL DONE! Summary saved to ${OUT_DIR}/summary_5090.md"
