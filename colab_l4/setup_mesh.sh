#!/usr/bin/env bash
# Run in a Colab GPU runtime with uv, a compatible system PyTorch and nvcc.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${TRELLIS_ENV_DIR:-/content/trellis2_uv_env}"
EXT_DIR="${TRELLIS_EXT_DIR:-/content/TRELLIS2_AB_EXT}"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS="${MAX_JOBS:-4}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
uv venv --allow-existing --system-site-packages --python "$(command -v python)" "$ENV_DIR"
uv pip install --python "$ENV_DIR/bin/python" pip
P="$ENV_DIR/bin/python"
export PATH="$ENV_DIR/bin:$PATH"
"$P" -m pip install --no-cache-dir setuptools wheel ninja packaging easydict imageio imageio-ffmpeg trimesh kornia timm safetensors huggingface_hub lpips zstandard 'transformers>=4.56,<5' git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
mkdir -p "$EXT_DIR"
for repo in CuMesh FlexGEMM; do
    if [ ! -d "$EXT_DIR/$repo/.git" ]; then
        git clone --depth 1 --recursive "https://github.com/JeffreyXiang/$repo.git" "$EXT_DIR/$repo"
    fi
    sed -i s/-std=c++17/-std=c++20/g "$EXT_DIR/$repo/setup.py"
    "$P" -m pip -v install --no-build-isolation --no-deps "$EXT_DIR/$repo"
done
git -C "$ROOT" submodule update --init --recursive
sed -i s/-std=c++17/-std=c++20/g "$ROOT/o-voxel/setup.py"
"$P" -m pip -v install --no-build-isolation --no-deps "$ROOT/o-voxel"
ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa PYTHONPATH="$ROOT" "$P" -c 'import torch, cumesh, flex_gemm, o_voxel; from trellis2.pipelines import Trellis2ImageTo3DPipeline; print("IMPORT_OK", torch.__version__)'
