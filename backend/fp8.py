"""Native FP8 GEMM для Blackwell (sm_120) через torch._scaled_mm."""
import os
import torch

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
_enabled = os.environ.get("FORGE_FP8_GEMM", "1") != "0"
_use_weight_scale = os.environ.get("FORGE_FP8_WEIGHT_SCALE", "1") != "0"
_capable = {}
_warned = False


def fp8_supported(device):
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _capable:
        major, minor = torch.cuda.get_device_capability(idx)
        _capable[idx] = (major, minor) >= (8, 9) and hasattr(torch, "_scaled_mm")
    return _capable[idx]


def quantize_fp8(x):
    """Per-tensor квантование активаций в bf16 (без fp32-копии)."""
    mn, mx = x.aminmax()
    s = (torch.maximum(mx, -mn).float() / FP8_MAX).clamp(min=1e-12)
    x8 = (x * (1.0 / s).to(x.dtype)).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return x8, s


def _weight_scale(layer, device):
    if _use_weight_scale:
        sw = getattr(layer, "scale_weight", None)
        if sw is not None:
            return sw.detach().to(device=device, dtype=torch.float32).reshape(())
    return torch.ones((), device=device, dtype=torch.float32)


def fp8_linear(layer, x):
    """FP8 GEMM. None → вызывающий делает BF16 fallback."""
    global _warned
    w = layer.weight
    if w is None or w.dtype != torch.float8_e4m3fn:
        return None
    if x.dtype not in (torch.bfloat16, torch.float16):
        return None
    if getattr(layer, "forge_online_loras", None):
        return None
    if w.device != x.device or w.device.type != "cuda":
        return None

    in_shape = x.shape
    x2 = x.reshape(-1, in_shape[-1])
    if x2.shape[1] % 16 != 0 or w.shape[1] % 16 != 0:
        return None

    try:
        x8, sx = quantize_fp8(x2)
        sw = _weight_scale(layer, x.device)
        bias = layer.bias
        if bias is not None:
            bias = bias.to(dtype=x.dtype, device=x.device)
        out = torch._scaled_mm(
            x8, w.t(),
            scale_a=sx, scale_b=sw,
            bias=bias, out_dtype=x.dtype,
        )
        return out.reshape(*in_shape[:-1], w.shape[0])
    except Exception as e:
        if not _warned:
            print(f"[FP8] scaled_mm fallback → BF16: {e}")
            _warned = True
        return None
