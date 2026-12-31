"""Opt-in packed attention using PyTorch SDPA without third-party flash-attn."""
import torch
from torch.nn.functional import scaled_dot_product_attention


def packed_sdpa(q, k, v, q_lengths, kv_lengths):
    """Apply attention independently to each packed sequence; preserve order."""
    q_lengths = q_lengths.tolist() if torch.is_tensor(q_lengths) else list(q_lengths)
    kv_lengths = kv_lengths.tolist() if torch.is_tensor(kv_lengths) else list(kv_lengths)
    if len(q_lengths) != len(kv_lengths):
        raise ValueError("Mismatched packed attention batch lengths")
    if sum(q_lengths) != len(q) or sum(kv_lengths) != len(k) or len(k) != len(v):
        raise ValueError("Packed sequence lengths do not match tensor sizes")
    parts = []
    qi = ki = 0
    for nq, nk in zip(q_lengths, kv_lengths):
        if nq and not nk:
            raise ValueError("Nonempty queries require keys")
        if nq:
            result = scaled_dot_product_attention(
                q[qi:qi+nq].transpose(0, 1).unsqueeze(0),
                k[ki:ki+nk].transpose(0, 1).unsqueeze(0),
                v[ki:ki+nk].transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
            )
            parts.append(result.squeeze(0).transpose(0, 1))
        qi += nq
        ki += nk
    return torch.cat(parts, dim=0) if parts else q.new_empty((0, q.shape[1], v.shape[-1]))
