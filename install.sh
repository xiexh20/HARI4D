#!/usr/bin/env bash
# Installs everything HARI4D needs except the FoundationPose weights and the SMPL-X body model files (README.md): one
# conda environment, SAM 3D Body, SAM 3D Objects, MHR and HOI-DETR under third_party/ (with our patches), FoundationPose's
# C++ extension, our checkpoints and the pretrained front-end models.
#
#   bash install.sh                  # all steps in order: code env torch packages pymomentum mycpp models check
#   bash install.sh models check     # only the steps given
#
# Needs conda, git, wget, ffmpeg (with libx264), an NVIDIA driver for CUDA 12.8, a CUDA 12 toolkit (nvcc: 12.8 or 12.6),
# gcc / g++, cmake >= 3.15, Boost, Eigen3, OpenMP and the X11 libraries Blender's Python module links (Ubuntu:
# sudo apt install build-essential cmake ffmpeg libboost-system-dev libboost-program-options-dev libeigen3-dev
# libx11-6 libxi6 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6).
# SAM 3D Body and SAM 3D Objects are gated: request access at https://huggingface.co/facebook/sam-3d-body-dinov3 and
# https://huggingface.co/facebook/sam-3d-objects and log in to Hugging Face (huggingface-cli login, or set HF_TOKEN) before
# the 'models' step.
# Settings: ENV_NAME [hari4d], ENV_PREFIX [$(conda info --base)/envs/$ENV_NAME], CUDA_HOME [/usr/local/cuda-12.8],
# MAX_JOBS [16], TORCH_CUDA_ARCH_LIST [GPU 0's compute capability, e.g. 12.0 on an RTX 50xx; set it to build
# without a GPU].
# 'code' and 'models' skip what exists and 'env' refuses an existing environment: after a failure, run only the
# remaining steps.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV_NAME=${ENV_NAME:-hari4d}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
export PYTHONNOUSERSITE=1  # never pick up packages from ~/.local
PREFIX=${ENV_PREFIX:-$(conda info --base)/envs/$ENV_NAME}
PY="$PREFIX/bin/python"
# as `conda activate` would: torch's extension builds need the env's ninja
export PATH="$PREFIX/bin:$CUDA_HOME/bin:$PATH"
MYCPP="$ROOT/third_party/foundationpose/mycpp"

hub_clone() {   # hub_dir name commit: facebookresearch/<name> at that commit, where torch.hub looks for it
    local dir="$1/facebookresearch_$2_main"
    if [ -d "$dir" ]; then echo "$dir exists"; return; fi
    rm -rf "$dir.part"
    git clone "https://github.com/facebookresearch/$2" "$dir.part"
    git -C "$dir.part" checkout -q "$3"
    mv "$dir.part" "$dir"
}

clone() {   # url folder commit [patch]
    local dir="$ROOT/third_party/$2"
    if [ -d "$dir/.git" ]; then echo "$dir exists"; return; fi
    git clone "$1" "$dir"
    git -C "$dir" checkout -q "$3"
    if [ -n "${4:-}" ]; then git -C "$dir" apply "$ROOT/patches/$4"; fi
}

step_code() {       # SAM 3D Body, SAM 3D Objects, MHR and HOI-DETR at the tested commits
    clone https://github.com/facebookresearch/sam-3d-body sam-3d-body b5c765a sam3d_body_hand_validity.patch
    clone https://github.com/facebookresearch/sam-3d-objects sam-3d-objects 81a8237 sam3d_objects_utils3d.patch
    clone https://github.com/facebookresearch/MHR MHR 5deda6a mhr_lazy_solver.patch
    clone https://github.com/AhmadDarKhalil/HOI-DETR HOI-DETR 1b36729
}

step_env() {
    if [ -e "$PREFIX" ]; then echo "environment $PREFIX exists; remove it first (conda env remove -p $PREFIX)" >&2; exit 1; fi
    conda create -p "$PREFIX" python=3.11.15 -y
}

step_torch() {
    "$PY" -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
}

step_packages() {   # every other pip package at its tested version, without dependency resolution
    # the builds need setuptools 80.9.0 (nvdiffrast and MoGe read pyproject metadata; mmcv 1.7.2 imports
    # pkg_resources, gone in setuptools >= 81); requirements.txt then puts back setuptools 60.2.0
    if [ ! -x "$CUDA_HOME/bin/nvcc" ]; then echo "no nvcc in CUDA_HOME=$CUDA_HOME: set CUDA_HOME to your CUDA 12 toolkit (12.8, or 12.6)" >&2; exit 1; fi
    "$PY" -m pip install setuptools==80.9.0 wheel==0.46.3 ninja==1.11.1.1
    if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
        TORCH_CUDA_ARCH_LIST=$("$PY" -c "import torch; print('%d.%d' % torch.cuda.get_device_capability(0))") || {
            echo "no GPU visible: set TORCH_CUDA_ARCH_LIST (e.g. 12.0, 8.9 or \"8.9;12.0\")" >&2; exit 1; }
    fi
    echo "building CUDA extensions for TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
    TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-16} \
        "$PY" -m pip install --no-deps --no-build-isolation -r "$ROOT/requirements.txt"
}

step_pymomentum() { # pymomentum-core (no torch) for the MHR -> SMPL-X fit and the C++ libraries it links, without
    # dependencies (resolving them would replace python, numpy and torch)
    conda install -p "$PREFIX" -y --no-deps --override-channels -c conda-forge \
        "pymomentum-core=0.1.115=core_py311_h7faab89_4" "ezc3d=1.7.2=np2py311h88c5c98_1" "dispenso=1.6.2=hee9eb32_0" \
        "libre2-11=2025.11.05=h02ca46f_4" "libabseil=20260817.0=cxx17_hbb87c76_2" "urdfdom=6.0.2=hf2e7533_1" \
        "tinyxml2=11.0.0=hee9eb32_1" "console_bridge=1.0.2=h4dbf13b_2" "libdeflate=1.27=h3e2fecd_0"
}

step_mycpp() {      # FoundationPose's C++ extension
    rm -rf "$MYCPP/build/CMakeFiles" "$MYCPP/build/CMakeCache.txt"
    mkdir -p "$MYCPP/build"
    (cd "$MYCPP/build" && cmake .. -DPYTHON_EXECUTABLE="$PY" -Dpybind11_DIR="$("$PY" -m pybind11 --cmakedir)" && make -j"${MAX_JOBS:-16}")
}

step_models() {     # our checkpoints (weights/) and the pretrained front-end models (the run loads them from the local caches)
    "$PREFIX/bin/huggingface-cli" download simonkim117/HARI4D --revision aa9ec5b9b262d557c61ee613b9b839f883b06aa0 \
        --include "*.pt" "*.pth" --local-dir "$ROOT/weights"
    local ckpt="$ROOT/third_party/HOI-DETR/checkpoints/epoch_5.pth"
    if [ -f "$ckpt" ]; then echo "$ckpt exists"; else
        mkdir -p "$(dirname "$ckpt")"
        wget --progress=dot:giga -O "$ckpt.part" https://huggingface.co/ahmaddarkhalil/hoi-detr/resolve/main/epoch_5.pth
        mv "$ckpt.part" "$ckpt"; fi
    if [ -f "$ROOT/third_party/MHR/assets/compact_v6_1.model" ]; then echo "MHR assets exist"; else
        (cd "$ROOT/third_party/MHR" && "$PY" -m mhr.download_assets --release v1.0.1); fi
    # the commits pinned in hari4d/config.py (MOGE3, MOGE1, SAM3D_BODY, SAM3D_OBJECTS)
    "$PREFIX/bin/huggingface-cli" download Ruicheng/moge-3-vitg --revision 6ef26c5a4b4148dab5ccaacdb08b72dc66380475
    "$PREFIX/bin/huggingface-cli" download Ruicheng/moge-vitl --revision ad326bfb61facd6c52b5a825bc1e34d7c97d9672
    "$PREFIX/bin/huggingface-cli" download facebook/sam-3d-body-dinov3 --revision 11aaa346c7204874a1cbafe3d39a979080b2c55a || {
        echo "SAM 3D Body is gated: request access at https://huggingface.co/facebook/sam-3d-body-dinov3, log in with" \
             "'$PREFIX/bin/huggingface-cli login' (or set HF_TOKEN), then: bash install.sh models check" >&2; exit 1; }
    local s3o="$ROOT/third_party/sam-3d-objects/checkpoints"   # SAM 3D Objects reads its weights from checkpoints/hf
    if [ -f "$s3o/hf/pipeline.yaml" ]; then echo "$s3o/hf exists"; else
        "$PREFIX/bin/huggingface-cli" download facebook/sam-3d-objects --revision 2e73555018d2741ccd486e56c24fac41155a1dc6 \
            --include "checkpoints/*" --local-dir "$s3o/hf-download" || {
            echo "SAM 3D Objects is gated: request access at https://huggingface.co/facebook/sam-3d-objects, log in with" \
                 "'$PREFIX/bin/huggingface-cli login' (or set HF_TOKEN), then: bash install.sh models check" >&2; exit 1; }
        mv "$s3o/hf-download/checkpoints" "$s3o/hf" && rm -rf "$s3o/hf-download"; fi
    local hub  # the DINOv3 code SAM 3D Body and the DINOv2 code and weights SAM 3D Objects load through torch.hub
    hub="$("$PY" -c 'import torch; print(torch.hub.get_dir())')"
    hub_clone "$hub" dinov3 31703e4
    hub_clone "$hub" dinov2 7764ea0
    local dino="$hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth"
    if [ -f "$dino" ]; then echo "$dino exists"; else
        mkdir -p "$hub/checkpoints"
        wget --progress=dot:giga -O "$dino.part" https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth
        mv "$dino.part" "$dino"; fi
}

step_check() {      # the environment imports what every phase needs
    # expected complaints: triton 3.8.0 (torch declares 3.3.0), numpy 1.26.4 (opencv-python and moge declare >= 2)
    # and declared dependencies that the code never loads: of moge / utils3d-moge (gradio, moderngl, ...), of the
    # SAM 3D Objects packages (kaolin's notebook widgets, jaxtyping, rich, ...) and of bpy (cython, zstandard; its
    # wheel's metadata names Python 3.9, hence 'bpy 4.5.17 is not supported on this platform')
    "$PY" -m pip check || true
    "$PY" - <<'EOF'
import cv2, numpy, torch, triton
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available(), '| numpy', numpy.__version__,
      '| cv2', cv2.__version__, '| triton', triton.__version__)
import nvdiffrast.torch, pytorch3d.renderer, kornia, warp, open3d, trimesh, smplx, ruamel.yaml, threadpoolctl   # object, human
import moge.model.v3, utils3d_moge, flex_gemm                                                                  # MoGe-3
import mmcv, mmcv.ops, fairscale, terminaltables                                                               # HOI-DETR
import braceexpand, roma, yacs, einops, omegaconf, pytorch_lightning                                           # SAM 3D Body
import pymomentum.geometry, pymomentum.torch.character                                                         # MHR
import bpy                                                                                                     # render.py
import hydra, spconv.pytorch, kaolin, gsplat, skimage.measure, fast_simplification, utils3d                    # SAM 3D Objects
print('imports ok | Blender', bpy.app.version_string)
EOF
    LIDRA_SKIP_INIT=true XFORMERS_DISABLED=1 "$PY" -c "import sys; sys.path.insert(0, '$ROOT/third_party/sam-3d-objects')
import sam3d_objects.model.backbone.tdfy_dit.modules.attention, sam3d_objects.model.backbone.tdfy_dit.modules.sparse
import sam3d_objects.pipeline.inference_pipeline_pointmap; print('SAM 3D Objects imports ok')"
    [[ "$(ffmpeg -hide_banner -encoders 2>/dev/null)" == *libx264* ]] || {
        echo "ffmpeg has no libx264 encoder (render.py)" >&2; exit 1; }
}

STEPS=(code env torch packages pymomentum mycpp models check)
if [ $# -gt 0 ]; then STEPS=("$@"); fi
for s in "${STEPS[@]}"; do
    echo "=== $s ($(date '+%Y-%m-%d %H:%M:%S'))"
    "step_$s"
done
echo "install.sh: done (${STEPS[*]}). Next: the FoundationPose weights and the SMPL-X files (README.md)."
