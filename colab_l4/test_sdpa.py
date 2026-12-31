"""Independent packed-SDPA check; runnable before loading any model weights."""
import importlib.util
from pathlib import Path
import torch
from torch.nn.functional import scaled_dot_product_attention

path = Path(__file__).resolve().parents[1] / "trellis2/modules/sparse/attention/sdpa.py"
spec = importlib.util.spec_from_file_location("packed_sdpa_test", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
for device, dtype in [("cpu", torch.float32)] + ([("cuda", torch.float16)] if torch.cuda.is_available() else []):
    torch.manual_seed(42)
    q, k, v = [torch.randn(n, 4, 32, device=device, dtype=dtype) for n in (11, 13, 13)]
    actual = module.packed_sdpa(q, k, v, [3, 8], [7, 6])
    expected = torch.cat([
        scaled_dot_product_attention(q[:3].transpose(0, 1)[None], k[:7].transpose(0, 1)[None], v[:7].transpose(0, 1)[None])[0].transpose(0, 1),
        scaled_dot_product_attention(q[3:].transpose(0, 1)[None], k[7:].transpose(0, 1)[None], v[7:].transpose(0, 1)[None])[0].transpose(0, 1),
    ], 0)
    torch.testing.assert_close(actual, expected, atol=0.003, rtol=0.003)
    print(f"PACKED_SDPA_OK {device} {dtype}")
