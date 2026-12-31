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
    case "$repo" in
        CuMesh) ref=12289e1062f0603f2f0d0771b02e1395d247f26f ;;
        FlexGEMM) ref=6dd94a859c26ee8246888502eada3dd8ad85532e ;;
    esac
    if [ ! -d "$EXT_DIR/$repo/.git" ]; then
        git clone --no-checkout "https://github.com/JeffreyXiang/$repo.git" "$EXT_DIR/$repo"
        git -C "$EXT_DIR/$repo" checkout --detach "$ref"
        git -C "$EXT_DIR/$repo" submodule update --init --recursive
    fi
    test "$(git -C "$EXT_DIR/$repo" rev-parse HEAD)" = "$ref" || { echo "Extension revision mismatch: $repo"; exit 1; }
    sed -i s/-std=c++17/-std=c++20/g "$EXT_DIR/$repo/setup.py"
    "$P" -m pip -v install --no-build-isolation --no-deps "$EXT_DIR/$repo"
done
git -C "$ROOT" submodule update --init --recursive
sed -i s/-std=c++17/-std=c++20/g "$ROOT/o-voxel/setup.py"
"$P" -m pip -v install --no-build-isolation --no-deps "$ROOT/o-voxel"
# O-voxel imports postprocess unconditionally, even for geometry-only inference.
"$P" -m pip -v install --no-build-isolation --no-deps git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae
"$P" -m pip -v install --no-build-isolation --no-deps git+https://github.com/JeffreyXiang/nvdiffrec.git@b296927cc7fd01c2ac1087c8065c4d7248f72da4
ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa PYTHONPATH="$ROOT" "$P" -c 'import torch, cumesh, flex_gemm, o_voxel; from trellis2.pipelines import Trellis2ImageTo3DPipeline; print("IMPORT_OK", torch.__version__)'
