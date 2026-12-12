#!/usr/bin/env bash
# Host side: check the host, start the Vitis-AI container, and drop into a shell that is already
# set up (conda env, DPU overlay, project dir, deps) via setup/container_env.sh.
#
#   bash setup/start_container.sh [CONFIG]      CONFIG: 4pe (default) | 6pe_dwc | 6pe_misc | 8pe
#
# Env overrides: VITIS_AI_DIR (default ../Vitis-AI next to this repo),
#                IMAGE (default xilinx/vitis-ai-pytorch-cpu:latest)
set -euo pipefail

PROJ="$(cd "$(dirname "$0")/.." && pwd -P)"
VAI="${VITIS_AI_DIR:-$(dirname "$PROJ")/Vitis-AI}"
IMAGE="${IMAGE:-xilinx/vitis-ai-pytorch-cpu:latest}"
CFG="${1:-4pe}"

die() { echo "[yk] ERROR: $*" >&2; exit 1; }

case "$CFG" in
    4pe|6pe_dwc|6pe_misc|8pe|DPUCVDX8H_4pe_miscdwc|DPUCVDX8H_6pe_dwc|DPUCVDX8H_6pe_misc|DPUCVDX8H_8pe_normal) ;;
    *) die "unknown DPU config '$CFG'. Use one of: 4pe 6pe_dwc 6pe_misc 8pe" ;;
esac

# docker_run.sh word-splits the container command, so the rcfile path must not contain spaces.
[[ "$PROJ" != *" "* ]] || die "project path contains spaces: $PROJ"

id -nG | grep -qw docker || die "user not in docker group: sudo usermod -aG docker \$USER, then log out/in"
[[ -x "$VAI/docker_run.sh" ]] || die "Vitis-AI not found at $VAI (set VITIS_AI_DIR)"
grep -qF -- "-v $(dirname "$PROJ"):" "$VAI/docker_run.sh" \
    || die "docker_run.sh does not mount $(dirname "$PROJ"). In $VAI run: git apply $PROJ/setup/docker_run_mount.patch"

# XRT on the host + is the card visible? (setup.sh in the container needs the same.)
[[ -f /opt/xilinx/xrt/setup.sh ]] || die "XRT not installed on host (/opt/xilinx/xrt/setup.sh missing)"
set +u; source /opt/xilinx/xrt/setup.sh >/dev/null; set -u
xbutil examine 2>/dev/null | grep -q vck5000 || die "no VCK5000 card found by 'xbutil examine'"
echo "[yk] host OK: VCK5000 visible, docker group OK, mount patch applied."
echo "[yk] starting $IMAGE with DPU config '$CFG' ..."

# The image's /etc/bash.bashrc switches root -> vitis-ai-user via 'exec gosu vitis-ai-user "$@"'.
# 'bash -i -s <cmd...>' makes <cmd...> its "$@", so the user's shell is:
#     bash --rcfile container_env.sh -i -s CFG     (CFG reaches the rcfile as $1)
cd "$VAI"   # docker_run.sh must run from Vitis-AI/ (mounted as /workspace)
exec ./docker_run.sh "$IMAGE" bash -i -s bash --rcfile "$PROJ/setup/container_env.sh" -i -s "$CFG"
