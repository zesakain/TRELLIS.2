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
