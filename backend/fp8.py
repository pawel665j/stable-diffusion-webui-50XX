"""Native FP8 GEMM for Blackwell (sm_120) via torch._scaled_mm.

Linear layers computed in FP8 on Tensor Cores; attention stays BF16.
Activations quantized per-tensor, weights already FP8 in storage.
Only activates when weights are on GPU (CPU swap mode → skip).
Fallback to BF16 if unsupported or LoRA active.
"""
import os
import torch

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448.0

_enabled = os.environ.get("FORGE_FP8_GEMM", "1") != "0"
_use_weight_scale = os.environ.get("FORGE_FP8_WEIGHT_SCALE", "1") != "0"
_capable: dict[int, bool] = {}
_warned = False


def fp8_supported(device: torch.device) -> bool:
    """Check if device supports FP8 GEMM."""
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _capable:
        major, minor = torch.cuda.get_device_capability(idx)
        _capable[idx] = (major >= 9) and hasattr(torch, "_scaled_mm")
    return _capable[idx] and _enabled


def quantize_fp8(x: torch.Tensor):
    """Per-tensor quantize activations. Returns (fp8_tensor, scale_scalar)."""
    mn, mx = x.aminmax()
    s = (torch.maximum(mx, -mn).float() / FP8_MAX).clamp(min=1e-12)
    x8 = (x * (1.0 / s).to(x.dtype)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return x8, s


def _weight_scale(layer, device):
    """Get weight scale as a scalar tensor."""
    if _use_weight_scale:
        sw = getattr(layer, "scale_weight", None)
        if sw is not None:
            return sw.detach().to(device=device, dtype=torch.float32).mean()
    return torch.tensor(1.0, device=device, dtype=torch.float32)


def fp8_linear(layer, x: torch.Tensor):
    """FP8 GEMM. Handles N-D tensors (e.g. [batch, seq_len, features]).
    Returns None → caller does BF16 fallback.

    IMPORTANT: Only runs when weight is on GPU.
    In CPU swap mode, copying weight to GPU per-layer is slower than BF16.
    """
    global _warned
    w = layer.weight
    if w is None or w.dtype != torch.float8_e4m3fn:
        return None

    # Skip if weight is not on GPU — PCIe copy overhead > FP8 speedup
    if w.device.type != "cuda" or w.device != x.device:
        return None

    # Check alignment for Tensor Cores (K must be multiple of 16)
    in_features = x.shape[-1]
    if in_features % 16 != 0 or w.shape[1] % 16 != 0:
        return None

    # Skip if LoRA merge is needed — merge happens in BF16 domain
    if getattr(layer, "forge_online_loras", None):
        return None

    try:
        # Flatten N-D to 2D for _scaled_mm: [batch*seq, features]
        original_shape = x.shape
        x2d = x.reshape(-1, in_features)

        x8, sx = quantize_fp8(x2d)
        sw = _weight_scale(layer, x.device)

        # Column-major weight — contiguous for Tensor Cores (already on correct device)
        w_t = w.t()
        if not w_t.is_contiguous():
            w_t = w_t.contiguous()

        # torch._scaled_mm returns (output, overflow_info) on some PyTorch versions
        raw = torch._scaled_mm(
            x8, w_t,
            scale_a=sx, scale_b=sw,
            out_dtype=x.dtype,
        )
        out = raw[0] if isinstance(raw, tuple) else raw

        # Add bias if present (bias is always BF16)
        bias = getattr(layer, "bias", None)
        if bias is not None:
            out = out + bias.to(dtype=x.dtype, device=x.device)

        # Reshape back to N-D
        out = out.reshape(*original_shape[:-1], w.shape[0])
        return out

    except Exception as e:
        if not _warned:
            print(f"[FP8] scaled_mm fallback → BF16: {e}")
            _warned = True
        return None
