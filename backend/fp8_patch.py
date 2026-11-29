"""Patch torch.nn.functional.linear for FP8 GEMM on Blackwell (sm_120).

Intercepts all F.linear() calls during inference.
If weight is FP8 and on GPU → uses torch._scaled_mm.
Otherwise → original F.linear (no quality loss).
"""
import os
import torch
import torch.nn.functional as F

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
_enabled = os.environ.get("FORGE_FP8_GEMM", "1") != "0"
_capable = {}
_warned = False
_fp8_count = 0
_bf16_count = 0


def _fp8_supported(device_idx):
    if device_idx not in _capable:
        major, minor = torch.cuda.get_device_capability(device_idx)
        _capable[device_idx] = (major >= 9) and hasattr(torch, "_scaled_mm")
    return _capable[device_idx]


def _fp8_linear_orig(input, weight, bias=None):
    """Original F.linear — saved before patching."""
    return F._original_linear(input, weight, bias)


def _fp8_linear_impl(input, weight, bias=None):
    """FP8-accelerated linear. Falls back to BF16 if conditions not met."""
    global _warned, _fp8_count, _bf16_count

    if not _enabled:
        _bf16_count += 1
        return _fp8_linear_orig(input, weight, bias)

    # Must be BF16/FP16 computation
    if input.dtype not in (torch.bfloat16, torch.float16):
        _bf16_count += 1
        return _fp8_linear_orig(input, weight, bias)

    # Weight must be FP8 in storage
    if weight.dtype != torch.float8_e4m3fn:
        _bf16_count += 1
        return _fp8_linear_orig(input, weight, bias)

    # Weight must be on GPU
    if weight.device.type != "cuda":
        _bf16_count += 1
        return _fp8_linear_orig(input, weight, bias)

    input_device = input.device.index if input.device.type == "cuda" else 0
    if not _fp8_supported(input_device):
        _bf16_count += 1
        return _fp8_linear_orig(input, weight, bias)

    # Must be 2D or 3D: [*, features] → [*, out_features]
    if input.dim() < 2:
        _bf16_count += 1
        return _fp8_linear_orig(input, weight, bias)

    # K must be multiple of 16 for Tensor Cores
    in_features = input.shape[-1]
    if in_features % 16 != 0 or weight.shape[1] % 16 != 0:
        _bf16_count += 1
        return _fp8_linear_orig(input, weight, bias)

    _fp8_count += 1
    try:
        # Flatten to 2D
        original_shape = input.shape
        x2d = input.reshape(-1, in_features)

        # Per-tensor quantization (fused aminmax, no fp32 copy)
        mn, mx = x2d.aminmax()
        sx = (torch.maximum(mx, -mn).float() / FP8_MAX).clamp(min=1e-12)
        x8 = (x2d * (1.0 / sx).to(x2d.dtype)).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)

        # Weight scale from stored scale_weight or compute from weight
        sw = getattr(weight, 'scale_weight', None)
        if sw is not None:
            sw_val = sw.detach().to(device=weight.device, dtype=torch.float32).reshape(())
        else:
            wmn, wmx = weight.aminmax()
            sw_val = (torch.maximum(wmx, -wmn).float() / FP8_MAX).clamp(min=1e-12)

        # Column-major weight — contiguous for Tensor Cores
        w_t = weight.t()
        if not w_t.is_contiguous():
            w_t = w_t.contiguous()

        # FP8 GEMM
        raw = torch._scaled_mm(
            x8, w_t,
            scale_a=sx, scale_b=sw_val,
            out_dtype=input.dtype,
        )
        out = raw[0] if isinstance(raw, tuple) else raw

        # Add bias
        if bias is not None:
            out = out + bias

        # Reshape back
        out = out.reshape(*original_shape[:-1], weight.shape[0])
        return out

    except Exception as e:
        if not _warned:
            print(f"[FP8] scaled_mm fallback → BF16: {e}")
            _warned = True
        _bf16_count += 1
        return _fp8_linear_orig(input, weight, bias)


# Apply patch
if hasattr(F, '_original_linear'):
    # Already patched
    pass
else:
    F._original_linear = F.linear
    F.linear = _fp8_linear_impl
    print("[FP8] torch.nn.functional.linear patched for FP8 GEMM")


def fp8_stats():
    """Print FP8 statistics. Call after first inference."""
    total = _fp8_count + _bf16_count
    print(f"[FP8] Stats: {total} total F.linear calls")
    print(f"[FP8]   FP8 GEMM: {_fp8_count} ({_fp8_count/total*100:.1f}%)")
    print(f"[FP8]   BF16 fallback: {_bf16_count} ({_bf16_count/total*100:.1f}%)")
    if _bf16_count > 0:
        print("[FP8]   → Most calls fell back to BF16, check why FP8 not used")

    # Must be BF16/FP16 computation
    if input.dtype not in (torch.bfloat16, torch.float16):
        return _fp8_linear_orig(input, weight, bias)

    # Weight must be FP8 in storage
    if weight.dtype != torch.float8_e4m3fn:
        return _fp8_linear_orig(input, weight, bias)

    # Weight must be on GPU
    if weight.device.type != "cuda":
        return _fp8_linear_orig(input, weight, bias)

    input_device = input.device.index if input.device.type == "cuda" else 0
    if not _fp8_supported(input_device):
        return _fp8_linear_orig(input, weight, bias)

    # Must be 2D or 3D: [*, features] → [*, out_features]
    if input.dim() < 2:
        return _fp8_linear_orig(input, weight, bias)

    # K must be multiple of 16 for Tensor Cores
    in_features = input.shape[-1]
    if in_features % 16 != 0 or weight.shape[1] % 16 != 0:
        return _fp8_linear_orig(input, weight, bias)

    try:
        # Flatten to 2D
        original_shape = input.shape
        x2d = input.reshape(-1, in_features)

        # Per-tensor quantization (fused aminmax, no fp32 copy)
        mn, mx = x2d.aminmax()
        sx = (torch.maximum(mx, -mn).float() / FP8_MAX).clamp(min=1e-12)
        x8 = (x2d * (1.0 / sx).to(x2d.dtype)).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)

        # Weight scale from stored scale_weight or compute from weight
        sw = getattr(weight, 'scale_weight', None)
        if sw is not None:
            sw_val = sw.detach().to(device=weight.device, dtype=torch.float32).reshape(())
        else:
            wmn, wmx = weight.aminmax()
            sw_val = (torch.maximum(wmx, -wmn).float() / FP8_MAX).clamp(min=1e-12)

        # Column-major weight — contiguous for Tensor Cores
        w_t = weight.t()
        if not w_t.is_contiguous():
            w_t = w_t.contiguous()

        # FP8 GEMM
        raw = torch._scaled_mm(
            x8, w_t,
            scale_a=sx, scale_b=sw_val,
            out_dtype=input.dtype,
        )
        out = raw[0] if isinstance(raw, tuple) else raw

        # Add bias
        if bias is not None:
            out = out + bias

        # Reshape back
        out = out.reshape(*original_shape[:-1], weight.shape[0])
        return out

    except Exception as e:
        if not _warned:
            print(f"[FP8] F.linear fallback → BF16: {e}")
            _warned = True
        return _fp8_linear_orig(input, weight, bias)


# Apply patch
if hasattr(F, '_original_linear'):
    # Already patched
    pass
else:
    F._original_linear = F.linear
    F.linear = _fp8_linear_impl
    print("[FP8] torch.nn.functional.linear patched for FP8 GEMM")
