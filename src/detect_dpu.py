#!/usr/bin/env python3
"""
DPU INT8 inference: YOLOX-nano on VCK5000 (DPUCVDX8H 4PE).

Runs AMD's Vitis-AI Library yolovx sample (test_jpeg_yolovx), which applies AMD's
own preprocessing and postprocessing (thresholds from yolox_nano_pt.prototxt:
conf 0.3, NMS 0.65), and parses its RESULT lines into the SAME JSON format as
src/detect_float.py, so test/compare.py can compare them directly.

NOTE: test_jpeg_yolovx processes only ONE DPU batch (4 images on the 4PE DPU)
per invocation and silently ignores the rest, so images are sent in chunks of 4.

Prereq (inside container, every session):
  source /workspace/board_setup/vck5000/setup.sh DPUCVDX8H_4pe_miscdwc
Usage:
  python src/detect_dpu.py data/test_images/*.jpg --out results/dpu_detections.json
  python src/detect_dpu.py ... --model-dir model/compiled/VCK50004PE   # another xmodel
  (the DPU config passed to setup.sh must match the xmodel in --model-dir)
"""
import argparse, importlib.util, json, os, re, subprocess, sys

REPO      = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(REPO, "model", "downloads", "yolox_nano_pt")
DEMO      = "/workspace/examples/vai_library/samples/yolovx/test_jpeg_yolovx"
BATCH     = 4   # DPUCVDX8H 4PE batch size
CLASSES_PY = os.path.join(REPO, "model", "downloads", "pt_yolox-nano_coco_416_416_1G_3.0",
                          "code", "yolox", "data", "datasets", "coco_classes.py")


def load_coco_classes():
    """Load the 80 COCO names straight from YOLOX's coco_classes.py (a plain list, no imports).
    Importing yolox.data.datasets instead also needs pycocotools, which is lost whenever the
    container restarts. The old silent fallback then wrote names like "0", and
    compare.py --classes person (which filters by name) dropped every box. So fail loudly."""
    if not os.path.isfile(CLASSES_PY):
        sys.exit(f"ERROR: {CLASSES_PY} not found. Run ./model/download_model.sh first.")
    spec = importlib.util.spec_from_file_location("coco_classes", CLASSES_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.COCO_CLASSES


COCO_CLASSES = load_coco_classes()

IMG_RE = re.compile(r"image:\s*(\S+)")
RES_RE = re.compile(r"RESULT:\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)")


def parse(log, results):
    """Add detections from one demo run to results. The demo pads short batches by
    repeating images, so keep only the FIRST block seen for each image name."""
    current, collecting = None, False
    for line in log.splitlines():
        m = IMG_RE.search(line)
        if m:
            current = m.group(1)
            collecting = current not in results
            if collecting:
                results[current] = []
            continue
        m = RES_RE.search(line)
        if m and current and collecting:
            cls = int(m.group(1))
            x1, y1, x2, y2, score = map(float, m.groups()[1:])
            results[current].append({
                "class": cls,
                "name": COCO_CLASSES[cls],
                "score": score,
                "box": [x1, y1, x2, y2],
            })
 

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "dpu_detections.json"))
    ap.add_argument("--model-dir", default=MODEL_DIR, help="folder with yolox_nano_pt.xmodel + .prototxt")
    a = ap.parse_args()

    images = [os.path.abspath(p) for p in a.images]
    names = [os.path.basename(p) for p in images]
    if len(set(names)) != len(names):
        sys.exit("Image file names must be unique (results are keyed by file name).")

    # The demo looks up the model by name in its working directory and writes
    # annotated images there, so run it in results/dpu_vis with a link to the model.
    model_dir = os.path.abspath(a.model_dir)
    for f in ("yolox_nano_pt.xmodel", "yolox_nano_pt.prototxt"):
        if not os.path.isfile(os.path.join(model_dir, f)):
            sys.exit(f"ERROR: {model_dir} has no {f}. The sample needs both files; the .prototxt "
                     "can be copied from model/downloads/yolox_nano_pt/.")
    workdir = os.path.join(REPO, "results", "dpu_vis")
    os.makedirs(workdir, exist_ok=True)
    link = os.path.join(workdir, "yolox_nano_pt")
    # This link decides which xmodel actually runs, so re-point it on every call.
    # (The old code kept any existing link, so --model-dir silently ran the Model Zoo xmodel.)
    if os.path.islink(link):
        os.remove(link)
    elif os.path.exists(link):
        sys.exit(f"ERROR: {link} is a real file or folder, not a link. Move it away and re-run.")
    os.symlink(model_dir, link)
    print(f"Model: {model_dir}\nDPU firmware (XLNX_VART_FIRMWARE): "
          f"{os.environ.get('XLNX_VART_FIRMWARE', 'NOT SET')}")

    results, logs = {}, []
    for i in range(0, len(images), BATCH):
        chunk = images[i:i + BATCH]
        proc = subprocess.run([DEMO, "yolox_nano_pt", *chunk], cwd=workdir,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        logs.append(proc.stdout)
        if proc.returncode != 0:
            print(proc.stdout[-3000:])
            sys.exit(f"test_jpeg_yolovx failed on chunk {i // BATCH} (exit {proc.returncode}). "
                     "Did you source setup.sh?")
        parse(proc.stdout, results)
        print(f"  DPU chunk {i // BATCH + 1}/{(len(images) + BATCH - 1) // BATCH} done", end="\r")
    print()

    with open(os.path.join(REPO, "results", "dpu_raw_log.txt"), "w") as f:
        f.write("\n".join(logs))

    missing = [n for n in names if n not in results]
    if missing:
        sys.exit(f"ERROR: no DPU output for {len(missing)} image(s), e.g. {missing[:5]}. "
                 "Refusing to write results (missing images would look like missed detections).")
    results = {n: results[n] for n in names}

    for n, dets in results.items():
        for d in dets:
            print(f"{n}  {d['class']:3d} {d['name']:<12} {d['score']:.3f}  "
                  + " ".join(f"{v:7.2f}" for v in d["box"]))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    total = sum(len(v) for v in results.values())
    print(f"\nSaved {a.out}: {len(results)} images, {total} boxes "
          f"(raw log: results/dpu_raw_log.txt, images: results/dpu_vis/)")


if __name__ == "__main__":
    main()
