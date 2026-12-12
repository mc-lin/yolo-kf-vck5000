#!/usr/bin/env python3
"""
Weight-only quantization, simulated on CPU: AMD Model Zoo YOLOX-nano (FP32) with
BatchNorm folded into the convs, then every conv weight rounded to --bits levels
(one scale per layer, or per output channel with --per-channel).
Activations stay FP32, so this measures what low-bit WEIGHTS alone cost. The INT8-only
DPU cannot run it, and its CPU timing says nothing about real INT4 hardware.

Same preprocessing/postprocessing (AMD's tools/demo.py Predictor), thresholds
(conf 0.3, NMS 0.65) and JSON output as src/detect_float.py, so test/compare.py works as is.

Usage (container, conda env vitis-ai-pytorch):
  python src/detect_wq.py data/mot17_subset/*.jpg --bits 4 --per-channel --out results/wq4pc_subset.json
"""
import argparse, json, os, sys, time
import torch
import cv2
import torch.nn as nn
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG  = os.path.join(REPO, "model", "downloads", "pt_yolox-nano_coco_416_416_1G_3.0")
CODE = os.path.join(PKG, "code")
sys.path.insert(0, CODE)

from yolox.exp import get_exp
from yolox.data.datasets import COCO_CLASSES
from tools.demo import Predictor
from yolox.utils import fuse_model

def quantize_weights(model, bits, per_channel=False):
    qmax = 2 ** (bits-1) -1 #INT4:7
    qmin = -( 2 ** (bits-1))#INT4:-8
    n_layers = n_weights = 0
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m,nn.Conv2d):
                w= m.weight
                if per_channel:
                    scale = w.abs().amax(dim=(1,2,3), keepdim=True) / qmax # shape [out_ch, 1,1,1]
                else:    
                    scale = w.abs().max() / qmax
                q=torch.clamp(torch.round(w/scale), qmin, qmax)
                w.copy_(q*scale)
                n_layers+=1
                n_weights+=w.numel()
    return n_layers, n_weights

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "wq_detections.json"))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--nms", type=float, default=0.65)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--bits", type=int, default=4, help="weight bit width (e.g. 8 or 4)")
    ap.add_argument("--per-channel", action = "store_true", help="one scale per output channel")
    a = ap.parse_args()
    mode = "per-channel" if a.per_channel else "per-tensor"

    exp = get_exp(os.path.join(CODE, "exps/example/custom/yolox_nano_deploy_relu.py"), None)
    exp.test_conf, exp.nmsthre, exp.test_size = a.conf, a.nms, (416, 416)

    model = exp.get_model().eval()
    ckpt = torch.load(os.path.join(PKG, "float", "yolox_nano.pth"), map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model = fuse_model(model)
    n_layers, n_weights = quantize_weights(model, a.bits, a.per_channel)
    print(f"Quantized {n_layers} conv layers, { n_weights:,} weights to INT{a.bits} ({mode})")

    pred = Predictor(model, exp, COCO_CLASSES, None, None, "cpu", False, False)

    # Warm-up so one-time costs don't distort the timing
    for _ in range(a.warmup):
        pred.inference(a.images[0])

    results, times = {}, []
    for path in a.images:
        img = cv2.imread(path)                 # load outside the timer (matches with the DPU tool)
        t0 = time.perf_counter()
        outputs, info = pred.inference(img)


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
    print(f"torch CPU threads: {torch.get_num_threads()}")
    print(f"CPU, INT{a.bits} weights {mode} (simulated): {len(times)} images, avg {avg_ms:.2f} ms/image "
          f"(end-to-end incl. pre/post, after {a.warmup} warm-up runs)")


if __name__ == "__main__":
    main()
