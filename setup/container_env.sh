# Container-side environment for yolo-kf-vck5000.  SOURCE it, do not execute it.
#
#   Automatic: setup/start_container.sh opens the container shell with this file as its rcfile.
#   By hand (inside an already-running container, any directory):
#       source /proj/octfpga-PG0/lin_ming/yolo-kf-vck5000/setup/container_env.sh [CONFIG]
#   Re-source with another CONFIG to switch the DPU overlay in the same shell.
#
#   CONFIG: 4pe (default) | 6pe_dwc | 6pe_misc | 8pe   (full names like DPUCVDX8H_8pe_normal also work)
#   The xmodel you run must be compiled for the same CONFIG.
#
# Steps: shell startup files -> conda env vitis-ai-pytorch -> board setup.sh (DPU overlay)
#        -> cd to project -> install float/eval deps if missing (pip --user is lost on exit).

_yk_proj="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 1. As an rcfile, bash skips /etc/bash.bashrc and ~/.bashrc; they set up conda, XRT paths, prompt.
if [[ "$(type -t conda)" != "function" ]]; then
    [[ -f /etc/bash.bashrc ]] && source /etc/bash.bashrc
    [[ -f ~/.bashrc ]] && source ~/.bashrc
fi

if [[ ! -f /workspace/board_setup/vck5000/setup.sh ]]; then
    echo "[yk] ERROR: /workspace/board_setup/vck5000/setup.sh not found. Are you inside the Vitis-AI container?"
    return 1
fi

# 2. DPU configuration name -> setup.sh argument, and the matching self-compiled model dir.
case "${1:-4pe}" in
    4pe|DPUCVDX8H_4pe_miscdwc)    _yk_cfg=DPUCVDX8H_4pe_miscdwc; _yk_model="model/downloads/yolox_nano_pt (Model Zoo), model/compiled/VCK50004PE, model/compiled/VCK50004PE_QAT" ;;
    6pe_dwc|DPUCVDX8H_6pe_dwc)    _yk_cfg=DPUCVDX8H_6pe_dwc;     _yk_model="model/compiled/VCK50006PEDWC" ;;
    6pe_misc|DPUCVDX8H_6pe_misc)  _yk_cfg=DPUCVDX8H_6pe_misc;    _yk_model="model/compiled/VCK50006PEMISC" ;;
    8pe|DPUCVDX8H_8pe_normal)     _yk_cfg=DPUCVDX8H_8pe_normal;  _yk_model="model/compiled/VCK50008PE" ;;
    *) echo "[yk] ERROR: unknown DPU config '$1'. Use one of: 4pe 6pe_dwc 6pe_misc 8pe"; return 1 ;;
esac

# 3. Conda env first: setup.sh warns when the base env is active.
conda activate vitis-ai-pytorch || { echo "[yk] ERROR: conda activate vitis-ai-pytorch failed"; return 1; }

# 4. Board setup (selects the overlay; the runtime loads it on first DPU use). Verbose -> log.
_yk_log=/tmp/yk_board_setup.log
source /workspace/board_setup/vck5000/setup.sh "$_yk_cfg" > "$_yk_log" 2>&1
if [[ -z "${XLNX_VART_FIRMWARE:-}" ]]; then
    echo "[yk] ERROR: board setup did not set XLNX_VART_FIRMWARE (card not visible?). Log:"
    cat "$_yk_log"
    return 1
fi
export YK_DPU_CONFIG="$_yk_cfg"

# 5. Project dir + deps. Skip the (slow) install when the packages are already importable.
cd "$_yk_proj" || return 1
if python -c "import yolox, motmetrics, loguru, thop" >/dev/null 2>&1; then
    echo "[yk] Python deps already installed."
elif [[ ! -d model/downloads/pt_yolox-nano_coco_416_416_1G_3.0 ]]; then
    echo "[yk] WARNING: model package missing; run ./model/download_model.sh, then: bash setup/install_float_deps.sh"
else
    _yk_dlog=/tmp/yk_install_deps.log
    echo "[yk] Installing Python deps (log: $_yk_dlog) ..."
    if bash setup/install_float_deps.sh > "$_yk_dlog" 2>&1; then
        echo "[yk] Python deps installed."
    else
        echo "[yk] ERROR: setup/install_float_deps.sh failed. Last lines:"; tail -20 "$_yk_dlog"
    fi
fi

echo "[yk] ------------------------------------------------------------"
echo "[yk] conda env : $CONDA_DEFAULT_ENV"
echo "[yk] DPU config: $YK_DPU_CONFIG"
echo "[yk] overlay   : $XLNX_VART_FIRMWARE"
echo "[yk] xmodels for this config: $_yk_model"
echo "[yk] project   : $PWD"
echo "[yk] next      : xdputil query   |   bash test/run_testbench.sh"
echo "[yk] ------------------------------------------------------------"
unset _yk_proj _yk_cfg _yk_model _yk_log _yk_dlog
