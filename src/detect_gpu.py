#!/usr/bin/env python3
"""
GPU baseline: AMD Model Zoo YOLOX-nano (float) on an NVIDIA GPU, FP32 or FP16.

Same model, pre-processing and post-processing as src/detect_float.py (AMD's tools/demo.py
Predictor), so its output can be compared with golden/*.json. Uses setup/gpu_stub/ in place
of AMD's pytorch_nndct, which only exists in the Vitis-AI container.

Usage (host, in the (gpu) virtual environment, not the container):
  python src/detect_gpu.py data/mot17_subset/*.jpg --out results/gpu_fp32_subset.json
  python src/detect_gpu.py data/mot17_subset/*.jpg --fp16 --out results/gpu_fp16_subset.json
"""
import argparse, json, os, sys, time
import torch
import cv2

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG  = os.path.join(REPO, "model", "downloads", "pt_yolox-nano_coco_416_416_1G_3.0")
CODE = os.path.join(PKG, "code")
STUB = os.path.join(REPO, "setup", "gpu_stub")
sys.path.insert(0, STUB)
sys.path.insert(0, CODE)

from yolox.exp import get_exp
from yolox.data.datasets import COCO_CLASSES
from tools.demo import Predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "gpu_detections.json"))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--nms", type=float, default=0.65)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--fp16", action="store_true", help="run the model in FP16 instead of FP32")

    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA not available: activate the (gpu) environment and check nvidia-smi")
    exp = get_exp(os.path.join(CODE, "exps/example/custom/yolox_nano_deploy_relu.py"), None)
    exp.test_conf, exp.nmsthre, exp.test_size = a.conf, a.nms, (416, 416)

    model = exp.get_model().eval()
    ckpt = torch.load(os.path.join(PKG, "float", "yolox_nano.pth"), map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model=model.cuda()
    if a.fp16:
        model = model.half()
    pred = Predictor(model, exp, COCO_CLASSES, None, None, "gpu", a.fp16, False)

    # Warm-up so one-time costs don't distort the timing
    for _ in range(a.warmup):
        pred.inference(a.images[0])

    results, times = {}, []
    for path in a.images:
        img = cv2.imread(path)                 # load outside the timer (matches with the DPU tool)
        t0 = time.perf_counter()
        outputs, info = pred.inference(img)
        torch.cuda.synchronize()

        times.append(time.perf_counter() - t0)

        dets, r = [], info["ratio"]
        if outputs[0] is not None:
            for x1, y1, x2, y2, obj, cls_conf, cls in outputs[0].cpu().numpy():
                dets.append({
                    "class": int(cls),
                    "name": COCO_CLASSES[int(cls)],
                    "score": float(obj * cls_conf),
                    "box": [float(x1 / r), float(y1 / r), float(x2 / r), float(y2 / r)],
                })
        results[os.path.basename(path)] = dets
        for d in dets:
            print(f"{os.path.basename(path)}  {d['class']:3d} {d['name']:<12} "
                  f"{d['score']:.3f}  " + " ".join(f"{v:7.2f}" for v in d["box"]))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)

    avg_ms = 1000 * sum(times) / len(times)
    print(f"\nSaved {a.out}")
    prec = "FP16" if a.fp16 else "FP32"
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    print(f"GPU {prec}: {len(times)} images, avg {avg_ms:.2f} ms/image "
        f"(end-to-end incl. pre/post and host-to-GPU copy, after {a.warmup} warm-up runs)")

if __name__ == "__main__":
    main()
