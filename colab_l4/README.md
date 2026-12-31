# Colab L4 mesh-only experiment (WIP)

Target runtime observed 2026-12-31: NVIDIA L4 (SM89), Python 3.13.18,
Torch 2.14.1+cu130, CUDA 13.0.88. Upstream commit 75fbf0183001ed9876c8dbb35de6b68552ee08bd.

Confirmed setup failure: Colab Python ensurepip failed; isolated uv environment
resolved this. CuMesh explicitly compiles C++17, whereas Colab Torch headers
require C++20. The build script changes extension build flags, not CUDA kernels.
An opt-in packed SDPA path avoids reliance on a matching flash-attn binary.
No changes to default upstream backends. No mesh or material assets in this fork.

This is an experimental checkpoint, **not yet a verified working Colab release**.
Official DINOv3 access is required for geometry; anonymous request returned HTTP 401.
Request access on the official Hugging Face repo and authenticate in Colab.
Do not use unauthorized mirrors or put tokens in notebooks or the repository.

Run from the repository root in a Colab L4 runtime:

    bash colab_l4/setup_mesh.sh
    /content/trellis2_uv_env/bin/python colab_l4/test_sdpa.py
    PYTHONPATH="$PWD" /content/trellis2_uv_env/bin/python colab_l4/mesh_only.py input.png output.glb

Clean foreground references recommended. Texture weights and the optional BRIA
background-removal model are deliberately omitted.

## Verified checkpoint (Colab L4, 2026-12-31)

- `bash -n colab_l4/setup_mesh.sh`: passed on Colab.
- Packed SDPA smoke test: CPU float32 and CUDA float16 both passed (exit 0).
- C++20 CuMesh build advanced past the previous C++17 errors, linked both core
  and BVH extensions, and progressed to FlexGEMM.
- Full CUDA import, complete image-to-mesh inference, and output geometry
  quality remain unverified. Official DINOv3 authorization still required.

The optional prefetch script caches only official public geometry checkpoints
while compilation is ongoing:

    /content/trellis2_uv_env/bin/python colab_l4/prefetch_geometry.py

## Verified complete CUDA build (17:31 WIB)

All CUDA extensions built successfully in the isolated Colab runtime:
CuMesh 0.0.1, FlexGEMM 1.0.0, o-voxel 0.0.1, nvdiffrast 0.4.0,
nvdiffrec-render 0.0.0. Core pipeline import exited 0 with Torch 2.14.1+cu130
and sparse SDPA active. The rasterizer dependencies are required even without
texture generation because o-voxel imports postprocess at package import.
Exact tested extension revisions are now pinned in the setup script.

Official DINOv3 authorized access returned HTTP 200 using the notebook secret.
All eight geometry checkpoint files and the 1,212,559,808-byte encoder
safetensors file were cached. Actual 512-resolution image-to-mesh process
launched; output GLB remains pending. No tokens or user assets are included here.

For a Colab session with an existing HF_TOKEN secret, retrieve it at runtime
without printing its value:

    from google.colab import userdata
    import os
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
