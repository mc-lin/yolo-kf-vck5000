#!/usr/bin/env bash
# GPU baseline testbench: accuracy vs the FP32 golden outputs, then speed per batch size.
# Run on the HOST (not in the Vitis-AI container). Activates the (gpu) environment itself if needed.
#
#   bash test/run_gpu.sh              accuracy (dog + 40 frames, FP32 and FP16) + speed (batch 1..32)
#   bash test/run_gpu.sh --quick      same, with 20 timed batches per size instead of 100 (demo)
#   bash test/run_gpu.sh --no-bench   accuracy only
#
# Full output of each detection run: results/gpu_logs/*.log
set -uo pipefail
cd "$(dirname "$0")/.."

ITERS=100; BENCH=1
for arg in "$@"; do
  case "$arg" in
    --quick) ITERS=20 ;;
    --no-bench) BENCH=0 ;;
    *) echo "unknown option: $arg"; exit 2 ;;
  esac
done

fail=0
step()  { echo; echo "================ $* ================"; }
check() { if "$@"; then echo "  -> stage OK"; else echo "  -> stage FAILED"; fail=1; fi; }

LOGS=results/gpu_logs
mkdir -p "$LOGS"
# detection run: full output to a log, only the summary lines on screen
detect() {
  local log=$1; shift
  python src/detect_gpu.py "$@" > "$LOGS/$log" 2>&1
  local rc=$?
  grep -E "^(Saved|GPU)" "$LOGS/$log"
  [ $rc -eq 0 ] || tail -n 15 "$LOGS/$log"
  return $rc
}

# ---- environment: CUDA PyTorch must be importable ----
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
  source setup/gpu_env.sh || { echo "GPU environment not ready (see above)"; exit 2; }
fi
[ -d data/mot17_subset ] || { echo "data/mot17_subset missing: run ./data/download_mot17.sh"; exit 2; }

# ---- accuracy: GPU vs committed golden (FP32 on the CPU) ----
step "GPU FP32 on dog.jpg vs golden (expected: identical, IoU 1.000, PASS)"
check detect gpu_fp32_dog.log data/test_images/dog.jpg --out results/gpu_fp32_dog.json
check python test/compare.py --golden golden/float_dog.json --test results/gpu_fp32_dog.json \
      --report results/compare_gpu_fp32_dog.json

step "GPU FP32 on 40 MOT17-09 frames, person, vs golden (expected: identical, IoU 1.000, PASS)"
check detect gpu_fp32_subset.log data/mot17_subset/*.jpg --out results/gpu_fp32_subset.json
check python test/compare.py --quiet --classes person \
      --golden golden/float_mot17_09_subset.json --test results/gpu_fp32_subset.json \
      --report results/compare_gpu_fp32.json

step "GPU FP16 on 40 MOT17-09 frames, person, vs golden (expected: IoU ~0.99, recall ~0.99, PASS)"
check detect gpu_fp16_subset.log data/mot17_subset/*.jpg --fp16 --out results/gpu_fp16_subset.json
check python test/compare.py --quiet --classes person \
      --golden golden/float_mot17_09_subset.json --test results/gpu_fp16_subset.json \
      --report results/compare_gpu_fp16.json

# ---- speed: time per stage and throughput per batch size ----
if [ "$BENCH" = 1 ]; then
  step "GPU speed, FP32, batch 1..32 ($ITERS timed batches per size)"
  check python src/bench_gpu.py data/mot17_subset/*.jpg --iters "$ITERS"
  step "GPU speed, FP16, batch 1..32 ($ITERS timed batches per size)"
  check python src/bench_gpu.py data/mot17_subset/*.jpg --fp16 --iters "$ITERS"
fi

echo
if [ "$fail" = 0 ]; then echo "ALL GPU STAGES PASSED"; else echo "SOME GPU STAGES FAILED (see above)"; fi
exit "$fail"
