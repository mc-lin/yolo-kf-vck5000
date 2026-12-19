# YOLOX-nano Detection + Kalman Filter Tracking on AMD VCK5000


YOLOX-nano (INT8) runs on the VCK5000's DPU to detect people in each video frame.
A Kalman Filter tracker on the host CPU follows each person across frames. The DPU output is validated
against the FP32 model on the CPU, tracking is evaluated against MOT17 ground truth, and the DPU is
compared with two baselines: FP32 on the host CPU and FP32/FP16 on an NVIDIA V100 GPU.

This README explains **how to run the code**. Results, metrics, and discussion are in the
report: [`doc/report_update2.md`](doc/report_update2.md).


## 1. Tools and settings

| Item | Value |
|---|---|
| Testbed | Open Cloud Testbed (CloudLab), profile `oct-vck5000`; measurements below on node pc178 |
| Target device | AMD VCK5000 (Versal), shell `xilinx_vck5000_gen4x8_qdma_base_2` |
| DPU | `DPUCVDX8H`, configuration 4PE (`DPUCVDX8H_4pe_miscdwc`), 350 MHz, batch of 4 images |
| Vitis-AI | repo and Model Zoo tag `v3.0`; Docker image `xilinx/vitis-ai-pytorch-cpu:latest` |
| GPU baseline | NVIDIA Tesla V100-PCIE-32GB, driver 535.247.01 (server), PyTorch 1.13.1+cu117 (same PyTorch version as the container's CPU build) |
| Model | YOLOX-nano, COCO, 416×416 input; FP32 (`yolox_nano.pth`) on CPU and GPU, INT8 (`yolox_nano_pt.xmodel`, 4PE) on DPU |
| Detection thresholds | confidence 0.3, NMS 0.65 (from `yolox_nano_pt.prototxt`), all pipelines |
| Tracker defaults | greedy IoU matching, `iou_thr 0.3`, `max_misses 15`, `min_hits 3` |
| Input data | `data/test_images/dog.jpg`; MOT17-09 (525 frames, 1920×1080, 30 FPS); 40-frame subset for validation |


## 2. Repository contents

| Path | Purpose |
|---|---|
| `src/detect_float.py` | FP32 YOLOX-nano on the CPU → detections JSON (golden reference) |
| `src/detect_dpu.py` | INT8 YOLOX-nano on the DPU → detections JSON (same format); `--model-dir` selects the compiled model |
| `src/detect_gpu.py` | FP32 or FP16 YOLOX-nano on the GPU → detections JSON (same format) |
| `src/bench_gpu.py` | GPU speed: time per stage (pre-processing, model, post-processing) and throughput per batch size |
| `src/detect_wq.py` | CPU simulation of INT8/INT4 weight quantization (per-tensor or per-channel) |
| `src/tracker/kalman.py`, `src/tracker/tracker.py` | Constant-velocity Kalman Filter; multi-object tracker (greedy or Hungarian matching) |
| `src/run_tracker.py` | Runs the tracker over a sequence of DPU detections |
| `test/compare.py` | Compares any detections JSON with a golden JSON (IoU, recall, precision, mAP, PASS/FAIL) |
| `test/eval_tracking.py` | Tracking vs MOT17 ground truth (MOTA, IDF1, ID switches, …) |
| `test/run_testbench.sh` | **One command** (container): DPU detection, validation, tracking, tracking evaluation |
| `test/run_perf.sh` | **One command** (container): CPU FP32 vs DPU INT8 timing |
| `test/run_gpu.sh` | **One command** (host): GPU accuracy vs golden, then GPU speed per batch size |
| `golden/float_dog.json`, `golden/float_mot17_09_subset.json` | **Golden outputs** (FP32 detections on the CPU) |
| `data/test_images/dog.jpg` | Smoke-test input |
| `data/download_mot17.sh` | Downloads MOT17, keeps MOT17-09, builds the 40-frame validation subset |
| `model/download_model.sh` | Downloads the FP32 and VCK5000 4PE models from the Model Zoo (MD5-checked) |
| `setup/start_container.sh` | Host: checks the host, starts the Vitis-AI container with a ready shell |
| `setup/container_env.sh` | Container: conda env, DPU overlay, project folder, Python packages (run by `start_container.sh`) |
| `setup/install_float_deps.sh` | Container: installs AMD's YOLOX code and `motmetrics` (run by `container_env.sh` when missing) |
| `setup/gpu_env.sh` | Host: checks the NVIDIA driver, creates/activates the GPU Python environment |
| `setup/gpu_stub/` | Stand-in for AMD's `pytorch_nndct` (only `Add` and `Cat` are used), so AMD's model code runs outside the container |
| `setup/docker_run_mount.patch` | Lets the Vitis-AI container see the project drive |
| `doc/report_update2.md` | Project Update 2 report |


## 3. One-time setup (host)

### 3.1 Project, Vitis-AI, data, model

```bash
# Docker access. If `groups` does not list docker, run this, then log out and back in.
sudo usermod -aG docker $USER

cd /proj/octfpga-PG0/<user>/
git clone https://github.com/mc-lin/yolo-kf-vck5000.git
git clone --depth 1 --branch v3.0 https://github.com/Xilinx/Vitis-AI.git

# Make the project drive visible inside the container.
# The patch mounts /proj/octfpga-PG0/lin_ming: change that path in the patch to your own folder first.
cd Vitis-AI && git apply ../yolo-kf-vck5000/setup/docker_run_mount.patch

cd ../yolo-kf-vck5000
./model/download_model.sh      # FP32 package + 4PE xmodel, checksums verified
./data/download_mot17.sh       # MOT17-09, 40-frame subset for validation
```

AMD's DPU sample programs must be compiled once inside the container (they are not in the Vitis-AI
repository): `cd /workspace/examples/vai_library/samples/yolovx && bash build.sh`.

### 3.2 GPU (only for the GPU baseline)

The NVIDIA driver is not installed on the OCT VCK5000 nodes by default:

```bash
sudo apt update && sudo apt install -y nvidia-driver-535-server python3.8-venv
sudo rmmod nouveau                      # 'modprobe -r nouveau' does nothing once the driver package is installed
sudo modprobe nvidia-drm && sudo modprobe nvidia-uvm
nvidia-smi                              # should list Tesla V100-PCIE-32GB
```

If `lsmod | grep nvidia` keeps changing (the driver loads and unloads in a loop), disable the
package's unload rules, then load the driver again:

```bash
sudo sed '/ACTION=="remove"/d' /lib/udev/rules.d/71-nvidia.rules | sudo tee /etc/udev/rules.d/71-nvidia.rules >/dev/null
sudo udevadm control --reload && sudo modprobe nvidia-drm && sudo modprobe nvidia-uvm
```

A reboot also loads the driver cleanly. The Python environment is created automatically the first
time `setup/gpu_env.sh` runs (section 4.2); it lives in `/proj/octfpga-PG0/<user>/venvs/gpu`.


## 4. Every session

### 4.1 Container (CPU and DPU)

```bash
cd /proj/octfpga-PG0/<user>/yolo-kf-vck5000
bash setup/start_container.sh            # 4PE by default; or 6pe_dwc | 6pe_misc | 8pe
```

The script checks the host (card visible, docker group, mount patch), starts the container and opens a
shell in the project folder with the `vitis-ai-pytorch` conda environment active, the DPU overlay
selected (`XLNX_VART_FIRMWARE`), and the Python packages installed. Manual equivalent:

```bash
# host
source /opt/xilinx/xrt/setup.sh && xbutil examine
cd /proj/octfpga-PG0/<user>/Vitis-AI
./docker_run.sh xilinx/vitis-ai-pytorch-cpu:latest    # must be started from inside Vitis-AI/
# container
source /workspace/board_setup/vck5000/setup.sh DPUCVDX8H_4pe_miscdwc
conda activate vitis-ai-pytorch
cd /proj/octfpga-PG0/<user>/yolo-kf-vck5000
bash setup/install_float_deps.sh
```

### 4.2 Host (GPU)

```bash
cd /proj/octfpga-PG0/<user>/yolo-kf-vck5000
source setup/gpu_env.sh                  # source, not bash: it activates the (gpu) environment
```

The script checks the driver (and prints the fix if it does not answer), creates the environment on
first use, activates it, and checks that PyTorch sees the GPU. Leave it with `deactivate`.
`test/run_gpu.sh` sources it automatically.


## 5. Demo

### 5.1 Everything, one command per environment

| Where | Command | What it shows | Final line |
|---|---|---|---|
| Container | `bash test/run_testbench.sh` | Correctness: DPU vs FP32 golden, tracking vs MOT17 labels | `ALL STAGES PASSED` |
| Container | `bash test/run_perf.sh` | Speed: CPU FP32 vs DPU INT8 (1 and 4 threads, 30 s each) | DPU `FPS` lines |
| Host | `bash test/run_gpu.sh --quick` | GPU accuracy vs FP32 golden (FP32 and FP16), then GPU speed for batch 1–32 | `ALL GPU STAGES PASSED` |

Options: `run_testbench.sh --offline` (no DPU; re-checks the outputs of an earlier run in `results/`),
`run_testbench.sh --regen-golden` (also rebuilds the golden files on the CPU),
`run_gpu.sh` without `--quick` (100 instead of 20 timed batches per size: numbers for the report),
`run_gpu.sh --no-bench` (accuracy only). Run speed tests one at a time: the CPU and DPU timings and the
GPU's pre-processing all use the host CPU, so parallel runs disturb each other.

**Expected, `run_testbench.sh`:**

| Stage | Expected |
|---|---|
| `dog.jpg`, DPU vs golden | 1 match, IoU 0.952, **PASS** |
| 40 MOT17-09 frames, `person`, DPU vs golden | mean IoU 0.838, recall 0.756, precision 0.809, mAP@0.5 0.733, **PASS** |
| Tracking on all 525 frames | 133 confirmed tracks, 538 gap recoveries |
| Tracking vs MOT17-09 ground truth | MOTA 40.2%, IDF1 38.7%, 265 ID switches |

The tracking-evaluation stage reports metrics; it fails only if something breaks, not on a score threshold.

**Expected, `run_perf.sh`** (pc178, 3 runs; values vary between runs and nodes):

| Platform | Output |
|---|---|
| CPU FP32 (16 threads) | 18.3–21.4 ms/image |
| DPU INT8, 1 thread | `FPS` 344–376, `E2E_MEAN` 10,600–11,600 (µs per batch of 4 images) |
| DPU INT8, 4 threads | `FPS` 1,353–1,369 (AMD's tool prints no latency for more than 1 thread) |

**Expected, `run_gpu.sh`:**

| Stage | Expected |
|---|---|
| `dog.jpg`, GPU FP32 vs golden | IoU 1.000, score 0.891 → 0.891, **PASS** |
| 40 frames, GPU FP32 vs golden | 352/352 matched, IoU 1.0000, recall 1.0000, **PASS** (identical to the CPU) |
| 40 frames, GPU FP16 vs golden | IoU 0.992, recall 0.994, precision 0.997, **PASS** |
| Speed, batch 1 | about 5.9 ms/image (FP32), 6.3–6.7 ms (FP16) |
| Speed, batch 8 (best) | about 540–590 images/s; larger batches are limited by CPU pre-processing and vary between runs |

### 5.2 Stage by stage (without the scripts)

Each command below is one stage of the scripts above. Run them from the project folder.
Detection outputs are written to `results/` (the committed `golden/` files are only rewritten
on purpose, with `--regen-golden`).

**Layer 1, detection: FP32 on the CPU vs INT8 on the DPU (container)**

```bash
# FP32 golden reference on the CPU (prints the boxes and the CPU time)
python src/detect_float.py data/test_images/dog.jpg --out results/float_dog.json

# INT8 on the DPU, then compare with the golden file
python src/detect_dpu.py data/test_images/dog.jpg --out results/dpu_dog.json
python test/compare.py --golden golden/float_dog.json --test results/dpu_dog.json \
       --report results/compare_report_dog.json

# The validation: 40 MOT17-09 frames, person class
python src/detect_dpu.py data/mot17_subset/*.jpg --out results/dpu_mot17_09_subset.json
python test/compare.py --quiet --classes person \
       --golden golden/float_mot17_09_subset.json --test results/dpu_mot17_09_subset.json \
       --report results/compare_report_person.json
```

**Layer 2, tracking (container)**

```bash
# DPU detections for all 525 frames (the tracker's input)
python src/detect_dpu.py data/MOT17/train/MOT17-09-FRCNN/img1/*.jpg --out results/dpu_mot17_09_full.json

# Kalman Filter tracker (draws every 25th frame into results/track_vis/), then score vs ground truth
python src/run_tracker.py --vis-every 25
python test/eval_tracking.py

# Tracker variants: one setting at a time (each run overwrites the tracks file)
python src/run_tracker.py --match hungarian --vis-every 0 && python test/eval_tracking.py
python src/run_tracker.py --iou-thr 0.2 --max-misses 30 --min-hits 1 --vis-every 0 && python test/eval_tracking.py
```

**Speed, CPU and DPU (container)**

```bash
# CPU FP32: the last line is the average ms/image
python src/detect_float.py data/mot17_subset/*.jpg --out /tmp/float_perf.json | tail -1

# DPU INT8 with AMD's benchmark tool (it finds the model through the yolox_nano_pt link)
mkdir -p results/dpu_vis
ln -sfn "$PWD/model/downloads/yolox_nano_pt" results/dpu_vis/yolox_nano_pt
ls "$PWD"/data/mot17_subset/*.jpg > /tmp/mot17_subset_list.txt
cd results/dpu_vis
/workspace/examples/vai_library/samples/yolovx/test_performance_yolovx yolox_nano_pt /tmp/mot17_subset_list.txt -t 1 -s 30
/workspace/examples/vai_library/samples/yolovx/test_performance_yolovx yolox_nano_pt /tmp/mot17_subset_list.txt -t 4 -s 30
cd ../..
```

`FPS` is images per second. `E2E_MEAN` is microseconds per batch of 4 images (1 thread only).

**Layer 3 GPU baseline (host, after `source setup/gpu_env.sh`)**

```bash
# FP32 on the GPU, then compare with the same golden files as the DPU
python src/detect_gpu.py data/test_images/dog.jpg --out results/gpu_fp32_dog.json
python test/compare.py --golden golden/float_dog.json --test results/gpu_fp32_dog.json \
       --report results/compare_gpu_fp32_dog.json

python src/detect_gpu.py data/mot17_subset/*.jpg --out results/gpu_fp32_subset.json
python test/compare.py --quiet --classes person \
       --golden golden/float_mot17_09_subset.json --test results/gpu_fp32_subset.json \
       --report results/compare_gpu_fp32.json

# FP16
python src/detect_gpu.py data/mot17_subset/*.jpg --fp16 --out results/gpu_fp16_subset.json
python test/compare.py --quiet --classes person \
       --golden golden/float_mot17_09_subset.json --test results/gpu_fp16_subset.json \
       --report results/compare_gpu_fp16.json

# Speed: time per stage and throughput for batch 1, 4, 8, 16, 32
python src/bench_gpu.py data/mot17_subset/*.jpg
python src/bench_gpu.py data/mot17_subset/*.jpg --fp16
python src/bench_gpu.py data/mot17_subset/*.jpg --batches 8 --iters 200     # one batch size, more batches
```

`bench_gpu.py` columns: `pre ms` = CPU resize and pad for the whole batch + copy to the GPU;
`model ms` = the network on the GPU; `post ms` = box decoding and NMS; `total ms` = latency of one
batch; `images/s` = batch size ÷ total.

**Extra studies (container)**

```bash
# INT8 / INT4 weights, simulated on the CPU (INT4 per-channel is expected to FAIL: that is the finding)
python src/detect_wq.py data/mot17_subset/*.jpg --bits 8 --per-channel --out results/wq8pc_subset.json
python test/compare.py --quiet --classes person --golden golden/float_mot17_09_subset.json \
       --test results/wq8pc_subset.json --report results/compare_wq8pc.json
python src/detect_wq.py data/mot17_subset/*.jpg --bits 4 --per-channel --out results/wq4pc_subset.json
python test/compare.py --quiet --classes person --golden golden/float_mot17_09_subset.json \
       --test results/wq4pc_subset.json --report results/compare_wq4pc.json

# A self-compiled model for another DPU configuration: start the container with the matching
# configuration (bash setup/start_container.sh 8pe), copy yolox_nano_pt.prototxt into the model folder, then
python src/detect_dpu.py data/mot17_subset/*.jpg --model-dir model/compiled/VCK50008PE --out results/dpu_subset_8pe.json
```


## 6. Code not written by me

| Code | Source | Used by |
|---|---|---|
| YOLOX preprocessing, inference, postprocessing (`Predictor` in `tools/demo.py`, `ValTransform`, `postprocess`) | AMD Vitis-AI Model Zoo package `pt_yolox-nano_coco_416_416_1G_3.0` (based on YOLOX, Megvii) | `src/detect_float.py`, `src/detect_gpu.py`, `src/bench_gpu.py` |
| `test_jpeg_yolovx`, `test_performance_yolovx` | AMD Vitis-AI Library samples (`examples/vai_library/samples/yolovx`) | `src/detect_dpu.py`, `test/run_perf.sh` |
| `docker_run.sh`, board setup scripts | AMD Vitis-AI repository | setup |
| `motmetrics` | py-motmetrics (open-source library) | `test/eval_tracking.py` |
| Tracker design | follows SORT (Bewley et al., 2016); no code copied | `src/tracker/` |

My scripts in `src/`, `test/`, `model/`, `data/`, and `setup/` were written with help from
Claude.
