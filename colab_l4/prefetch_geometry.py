"""Cache only public, official geometry model checkpoints. No material weights."""
from huggingface_hub import hf_hub_download

GEOMETRY = {
    "microsoft/TRELLIS.2-4B": [
        "ckpts/ss_flow_img_dit_1_3B_64_bf16",
        "ckpts/slat_flow_img2shape_dit_1_3B_512_bf16",
        "ckpts/shape_dec_next_dc_f16c32_fp16",
    ],
    "microsoft/TRELLIS-image-large": ["ckpts/ss_dec_conv3d_16l8_fp16"],
}


def main():
    for repo, checkpoints in GEOMETRY.items():
        for stem in checkpoints:
            for suffix in (".json", ".safetensors"):
                hf_hub_download(repo, stem + suffix, token=False)
                print("CACHED", repo, stem + suffix, flush=True)
    print("GEOMETRY_CACHE_OK", flush=True)


if __name__ == "__main__":
    main()
