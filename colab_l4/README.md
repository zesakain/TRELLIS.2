# TRELLIS.2 on Colab L4 — verified mesh-only pipeline

**End-to-end image-to-GLB verified on NVIDIA L4 on 2026-12-31.**
This experimental fork targets the observed Colab runtime, not a guaranteed
general-purpose release. The consolidated setup script records the successfully
tested build steps; it has not yet been timed from a second fresh runtime.

## Verified environment

- GPU: NVIDIA L4, SM89, 23,034 MiB reported by nvidia-smi.
- Python 3.13.18; PyTorch 2.14.1+cu130; CUDA 13.0.88.
- Upstream TRELLIS.2 commit: 75fbf0183001ed9876c8dbb35de6b68552ee08bd.
- Isolated uv environment preserves the Colab system packages.
- CuMesh 0.0.1, FlexGEMM 1.0.0, o-voxel 0.0.1, nvdiffrast 0.4.0,
  nvdiffrec-render 0.0.0. Full CUDA build and pipeline import exited 0.
- Packed sparse SDPA smoke test passed on CPU float32 and CUDA float16.
- CUDA extension builds use C++20 because PyTorch headers require it.
  The extension source revisions are pinned in the setup script.
- Rasterizer dependencies are needed at import time even for geometry-only
  because o-voxel imports its postprocess module unconditionally.

## Setup and inference

Run from the repository root in a Colab L4 runtime:

    bash colab_l4/setup_mesh.sh
    /content/trellis2_uv_env/bin/python colab_l4/test_sdpa.py

Use the notebook secret HF_TOKEN with legitimate access to the official DINOv3
repository. The anonymous access initially returned HTTP 401; authenticated
access returned HTTP 200. Do not use unauthorized mirrors or put tokens in
notebooks, logs, or the repository.

In a Colab Python cell:

    from google.colab import userdata
    import os
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")

Optional public checkpoint cache (geometry only):

    /content/trellis2_uv_env/bin/python colab_l4/prefetch_geometry.py

Generate the raw geometry from a clean foreground reference, preferably PNG:

    PYTHONPATH="$PWD" /content/trellis2_uv_env/bin/python colab_l4/mesh_only.py input.png output.glb

This loads only the four geometry checkpoints, not texture weights. The optional
background-removal model is disabled. The 512³ generation uses opt-in PyTorch
dense and packed sparse SDPA; upstream default backends remain unchanged.

## End-to-end evidence

Real image input, seed 42, resolution 512:

| Check | Observed result |
| --- | --- |
| Sparse structure sampling | 12/12 (~7 seconds) |
| Shape SLat sampling | 12/12 (~4 seconds) |
| Mesh decode and GLB export | PASS |
| Inference process exit code | 0 |
| Model load + generation + decode + export | 127.13 seconds |
| Vertices | 863,437 |
| Triangles | 1,697,664 |
| Output GLB size | 30,733,992 bytes |
| Independent Trimesh reload, finite vertices, nonempty faces | PASS |
| Three clay preview views | PASS |

The output is an untextured raw mesh, not a production-optimized modular asset.
The timing includes first-run model load and decode; a warm benchmark is not yet
measured. No private reference images, GLBs, or tokens are included in this fork.
