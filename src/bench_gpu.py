#!/usr/bin/env python3
"""
GPU speed benchmark for YOLOX-nano: time per stage (pre-processing, model, post-processing)
and throughput for several batch sizes. No detections are saved; use detect_gpu.py for accuracy.

Usage (host, (gpu) virtual environment):
  python src/bench_gpu.py data/mot17_subset/*.jpg
  python src/bench_gpu.py data/mot17_subset/*.jpg --fp16
"""
import argparse, os, sys, time
import numpy as np
import torch
import cv2

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG  = os.path.join(REPO, "model", "downloads", "pt_yolox-nano_coco_416_416_1G_3.0")
CODE = os.path.join(PKG, "code")
STUB = os.path.join(REPO, "setup", "gpu_stub")
sys.path.insert(0, STUB)
sys.path.insert(0, CODE)

from yolox.exp import get_exp
from yolox.data.data_augment import ValTransform    # resize + pad, as in Predictor
from yolox.utils import postprocess                  # box decoding + NMS, as in Predictor


def batch_at(imgs, k, B):
    """the k-th batch: B images from imgs, wrapping around after the last one"""
    return [imgs[(k * B + j) % len(imgs)] for j in range(B)]


def run_batch(batch, model, pre, fp16, num_classes, conf, nms):
    """run one batch through pre-processing, the model and post-processing; return the time of each stage (s)"""
    torch.cuda.synchronize(); t0 = time.perf_counter()
    x = np.stack([pre(im, None, (416, 416))[0] for im in batch])   # CPU: resize + pad each image
    x = torch.from_numpy(x).float().cuda()                        # copy to the GPU
    if fp16:
        x = x.half()
    torch.cuda.synchronize(); t1 = time.perf_counter()
    with torch.no_grad():
        out = model(x)                                            # GPU: the network
    torch.cuda.synchronize(); t2 = time.perf_counter()
    postprocess(out, num_classes, conf, nms, class_agnostic=True)  # decode + NMS
    torch.cuda.synchronize(); t3 = time.perf_counter()
    return t1 - t0, t2 - t1, t3 - t2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--batches", default="1,4,8,16,32", help="comma-separated batch sizes")
    ap.add_argument("--iters", type=int, default=100, help="timed batches per batch size")
    ap.add_argument("--warmup", type=int, default=5, help="untimed batches per batch size")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--nms", type=float, default=0.65)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA not available: activate the (gpu) environment and check nvidia-smi")

    exp = get_exp(os.path.join(CODE, "exps/example/custom/yolox_nano_deploy_relu.py"), None)
    exp.test_conf, exp.nmsthre, exp.test_size = a.conf, a.nms, (416, 416)

    model = exp.get_model().eval()
    ckpt = torch.load(os.path.join(PKG, "float", "yolox_nano.pth"), map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model = model.cuda()
    if a.fp16:
        model = model.half()

    imgs = [cv2.imread(p) for p in a.images]         # read once, outside every timer
    if any(im is None for im in imgs):
        sys.exit("could not read one of the images")
    pre = ValTransform(legacy=False)

    prec = "FP16" if a.fp16 else "FP32"
    print(f"GPU: {torch.cuda.get_device_name(0)}, {prec}, {len(imgs)} images cycled, "
          f"{a.iters} timed batches per size")
    print(f"{'batch':>5} {'pre ms':>8} {'model ms':>9} {'post ms':>8} {'total ms':>9} "
          f"{'ms/image':>9} {'images/s':>9}")
    def one(k, B):
        return run_batch(batch_at(imgs, k, B), model, pre, a.fp16, exp.num_classes, a.conf, a.nms)

    for B in [int(b) for b in a.batches.split(",")]:
        for k in range(a.warmup):
            one(k, B)                                    # untimed: cuDNN picks algorithms for this shape
        t = np.array([one(k, B) for k in range(a.iters)]) * 1000   # (iters, 3) in ms
        p, m, q = t.mean(axis=0)
        total = p + m + q
        print(f"{B:5d} {p:8.2f} {m:9.2f} {q:8.2f} {total:9.2f} {total / B:9.2f} {B / total * 1000:9.1f}")


if __name__ == "__main__":
    main()