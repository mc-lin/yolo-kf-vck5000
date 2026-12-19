# GPU environment for yolo-kf-vck5000.  SOURCE it on the HOST (not in the Vitis-AI container):
#
#     source setup/gpu_env.sh
#
# 1. checks that the NVIDIA driver answers (prints the fix if it does not)
# 2. creates the Python virtual environment on first use: CUDA PyTorch 1.13.1, the same PyTorch
#    version as the container's CPU build, plus what AMD's YOLOX code imports
# 3. activates it and changes to the project folder
# 4. checks that PyTorch sees the GPU and that AMD's code imports with setup/gpu_stub
#
# Env override: GPU_VENV (default: <folder above this repo>/venvs/gpu). Leave with: deactivate

_yg_proj="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_yg_venv="${GPU_VENV:-$(dirname "$_yg_proj")/venvs/gpu}"
_yg_code="$_yg_proj/model/downloads/pt_yolox-nano_coco_416_416_1G_3.0/code"

if [[ -f /.dockerenv ]]; then
    echo "[gpu] ERROR: this is a container; source setup/gpu_env.sh on the host"
    return 1
fi

# ---- 1. driver -------------------------------------------------------------------------------
if ! nvidia-smi -L >/dev/null 2>&1; then
    _yg_drv="$(lspci -k -d 10de: 2>/dev/null | awk -F': ' '/Kernel driver in use/{print $2}')"
    echo "[gpu] ERROR: nvidia-smi cannot reach the NVIDIA driver (GPU driver in use: ${_yg_drv:-none})."
    if ! dpkg -s nvidia-driver-535-server >/dev/null 2>&1; then
        echo "[gpu] Driver not installed. Install it:"
        echo "        sudo apt update && sudo apt install -y nvidia-driver-535-server"
    elif [[ "$_yg_drv" == "nouveau" ]]; then
        echo "[gpu] nouveau still owns the GPU. Unload it with rmmod ('modprobe -r' is a no-op here):"
        echo "        sudo rmmod nouveau && sudo modprobe nvidia-drm && sudo modprobe nvidia-uvm"
    else
        echo "[gpu] If 'lsmod | grep nvidia' keeps changing, the driver is in a udev load/unload loop:"
        echo "        sudo sed '/ACTION==\"remove\"/d' /lib/udev/rules.d/71-nvidia.rules | sudo tee /etc/udev/rules.d/71-nvidia.rules >/dev/null"
        echo "        sudo udevadm control --reload && sudo modprobe nvidia-drm && sudo modprobe nvidia-uvm"
    fi
    echo "[gpu] If that does not help, a reboot loads the driver cleanly (nouveau stays blacklisted)."
    unset _yg_drv _yg_proj _yg_venv _yg_code
    return 1
fi

# ---- 2. virtual environment (first use only) ---------------------------------------------------
if [[ ! -x "$_yg_venv/bin/python" ]] || ! "$_yg_venv/bin/python" -m pip --version >/dev/null 2>&1; then
    echo "[gpu] Creating the virtual environment at $_yg_venv ..."
    rm -rf "$_yg_venv"
    if ! python3 -m venv "$_yg_venv" || ! "$_yg_venv/bin/python" -m pip --version >/dev/null 2>&1; then
        echo "[gpu] ERROR: could not create a virtual environment with pip. Install the venv module first:"
        echo "        sudo apt install -y python3.8-venv"
        rm -rf "$_yg_venv"
        unset _yg_proj _yg_venv _yg_code
        return 1
    fi
fi

if ! "$_yg_venv/bin/python" -c "import torch, torchvision, cv2, loguru, tabulate, thop, pycocotools, tqdm" >/dev/null 2>&1; then
    echo "[gpu] Installing packages (about 4 GB; --no-cache-dir keeps it off the small root disk) ..."
    "$_yg_venv/bin/python" -m pip install --no-cache-dir --upgrade pip &&
    "$_yg_venv/bin/python" -m pip install --no-cache-dir torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
        --extra-index-url https://download.pytorch.org/whl/cu117 &&
    "$_yg_venv/bin/python" -m pip install --no-cache-dir numpy==1.23.5 opencv-python-headless==5.1.0.95 \
        loguru==0.8.0 tabulate==0.9.0 thop==0.1.1.post2209072238 pycocotools==2.0.7 tqdm==4.70.1
    if [[ $? -ne 0 ]]; then
        echo "[gpu] ERROR: package installation failed (see the pip output above)"
        unset _yg_proj _yg_venv _yg_code
        return 1
    fi
fi

# ---- 3. activate + project folder --------------------------------------------------------------
source "$_yg_venv/bin/activate"
cd "$_yg_proj" || return 1

# ---- 4. checks ---------------------------------------------------------------------------------
if [[ ! -d "$_yg_code" ]]; then
    echo "[gpu] WARNING: AMD model package missing; run ./model/download_model.sh"
elif ! python - "$_yg_proj/setup/gpu_stub" "$_yg_code" <<'EOF'
import sys
sys.path[0:0] = sys.argv[1:3]
import torch
if not torch.cuda.is_available():
    sys.exit("[gpu] ERROR: PyTorch cannot use the GPU (CUDA not available)")
from yolox.exp import get_exp
from tools.demo import Predictor
EOF
then
    echo "[gpu] ERROR: check failed (see above)"
    unset _yg_proj _yg_venv _yg_code
    return 1
fi

echo "[gpu] ------------------------------------------------------------"
echo "[gpu] GPU       : $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
echo "[gpu] PyTorch   : $(python -c 'import torch; print(torch.__version__, "CUDA", torch.version.cuda)')"
echo "[gpu] venv      : $_yg_venv (leave with: deactivate)"
echo "[gpu] project   : $PWD"
if [[ "$(nvidia-smi --query-gpu=persistence_mode --format=csv,noheader)" != "Enabled" ]]; then
    echo "[gpu] tip       : sudo nvidia-smi -pm 1   (persistence mode: steadier timings)"
fi
echo "[gpu] accuracy  : python src/detect_gpu.py data/mot17_subset/*.jpg [--fp16] --out results/gpu_fp32_subset.json"
echo "[gpu] speed     : python src/bench_gpu.py data/mot17_subset/*.jpg [--fp16]"
echo "[gpu] ------------------------------------------------------------"
unset _yg_proj _yg_venv _yg_code
