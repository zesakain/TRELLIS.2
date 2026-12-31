"""Raw 512 geometry-only output; no texture model or background removal weights."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")

import torch
import trimesh
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, help="Clean foreground reference, preferably alpha PNG")
    parser.add_argument("output", type=Path, help="Output untextured GLB")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    # Fail before downloading large geometry weights if official gated encoder is unavailable.
    hf_hub_download("facebook/dinov3-vitl16-pretrain-lvd1689m", "config.json")
    from trellis2.pipelines import Trellis2ImageTo3DPipeline, rembg
    repo = "microsoft/TRELLIS.2-4B"
    config = json.loads(Path(hf_hub_download(repo, "pipeline.json")).read_text())["args"]

    class DisabledBackgroundRemoval:
        def __init__(self, **kwargs): pass
        def to(self, device): return self
        def __call__(self, *args, **kwargs):
            raise RuntimeError("Provide a clean reference; optional background removal is disabled.")

    setattr(rembg, config["rembg_model"]["name"], DisabledBackgroundRemoval)
    Trellis2ImageTo3DPipeline.model_names_to_load = [
        "sparse_structure_flow_model", "sparse_structure_decoder",
        "shape_slat_flow_model_512", "shape_slat_decoder",
    ]
    t0 = time.monotonic()
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(repo)
    pipe.low_vram = True
    pipe.cuda()
    im = Image.open(args.image).convert("RGBA")
    canvas = Image.new("RGBA", im.size, (0, 0, 0, 255))
    canvas.alpha_composite(im)
    im = ImageOps.pad(canvas.convert("RGB"), (512, 512), color=(0, 0, 0))
    with torch.inference_mode():
        torch.manual_seed(args.seed)
        cond = pipe.get_cond([im], 512)
        coords = pipe.sample_sparse_structure(cond, 32, 1, {})
        latent = pipe.sample_shape_slat(cond, pipe.models["shape_slat_flow_model_512"], coords, {})
        meshes, _ = pipe.decode_shape_slat(latent, 512)
        m = meshes[0]
        mesh = trimesh.Trimesh(vertices=m.vertices.cpu().numpy(), faces=m.faces.cpu().numpy(), process=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(args.output)
    print("MESH_OK", len(mesh.vertices), "vertices", len(mesh.faces), "triangles",
          round(time.monotonic() - t0, 2), "seconds", flush=True)


if __name__ == "__main__":
    main()
