"""Единая точка FP8 GEMM для Forge (sm_89+ / sm_120).

Вызывается из backend/operations.py ДО cast_bias_weight.
Ничего глобально не патчит. Возвращает None -> вызывающий делает BF16 fallback.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path

import torch

FP8_E4M3 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8_E4M3).max  # 448.0

# Путь относительно файла, а не CWD — конфиг находится при любом способе запуска.
_CONFIG_PATH = Path(__file__).with_name("fp8_config.json")


@dataclass(frozen=True)
class FP8Policy:
    enabled: bool = True
    use_weight_scale: bool = True
    fast_accum: bool = False      # на sm_120 эффект может быть нулевым — измерь
    min_rows: int = 1             # порог по числу строк активаций
    stats: bool = False


def _load_policy() -> FP8Policy:
    data: dict = {}
    if _CONFIG_PATH.is_file():
        try:
            data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[FP8] bad {_CONFIG_PATH.name}: {exc}; using defaults")
    if (env := os.environ.get("FORGE_FP8_GEMM")) is not None:
        data["enabled"] = env != "0"          # env важнее JSON для быстрых A/B
    known = {f.name for f in fields(FP8Policy)}
    return FP8Policy(**{k: v for k, v in data.items() if k in known})


POLICY = _load_policy()

_capable: dict[int, bool] = {}
_failures: dict[int, int] = {}
_ones: dict[int, torch.Tensor] = {}
_warned = False
_fp8_calls = 0
_fallback_calls = 0


def fp8_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _capable:
        _capable[idx] = (
            torch.cuda.get_device_capability(idx) >= (8, 9)
            and hasattr(torch, "_scaled_mm")
        )
    return _capable[idx]


def _weight_scale(layer: torch.nn.Module, device: torch.device) -> torch.Tensor | None:
    """Масштаб берём ТОЛЬКО из модуля. Никогда не считаем aminmax по весам."""
    sw = getattr(layer, "scale_weight", None) if POLICY.use_weight_scale else None
    if sw is None:
        idx = device.index
        if idx not in _ones:
            _ones[idx] = torch.ones((), device=device, dtype=torch.float32)
        return _ones[idx]
    if sw.numel() != 1:
        return None                      # per-channel пока не поддерживаем
    return sw.detach().to(device=device, dtype=torch.float32).reshape(())


def quantize_activations(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mn, mx = x.aminmax()                 # один проход, без fp32-копии
    s = (torch.maximum(mx, -mn).float() / FP8_MAX).clamp(min=1e-12)
    x8 = (x * s.reciprocal().to(x.dtype)).clamp_(-FP8_MAX, FP8_MAX).to(FP8_E4M3)
    return x8, s


def fp8_linear(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """FP8 GEMM. None -> вызывающий делает BF16 fallback."""
    global _warned, _fp8_calls, _fallback_calls

    if not POLICY.enabled:
        return None

    w = getattr(layer, "weight", None)
    if w is None or w.dtype is not FP8_E4M3 or w.dim() != 2:
        return None
    if x.dtype not in (torch.bfloat16, torch.float16) or not x.is_cuda:
        return None
    if w.device != x.device or not fp8_supported(x.device):
        return None
    if getattr(layer, "forge_online_loras", None):
        return None                      # LoRA важнее скорости

    n, k = w.shape
    # w.t() обязан быть column-major БЕЗ копии => w должен быть row-major contiguous.
    if w.stride() != (k, 1) or k % 16 or n % 16:
        return None

    shape = x.shape
    x2 = x.reshape(-1, k)
    if x2.shape[0] < POLICY.min_rows:
        return None

    try:
        x8, sx = quantize_activations(x2)
        sw = _weight_scale(layer, x.device)
        if sw is None:
            return None
        bias = layer.bias
        if bias is not None:
            bias = bias.to(device=x.device, dtype=x.dtype)

        out = torch._scaled_mm(
            x8, w.t(),
            scale_a=sx, scale_b=sw,
            bias=bias,                   # bias внутри GEMM, без лишнего ядра
            out_dtype=x.dtype,
            use_fast_accum=POLICY.fast_accum,
        )
        # unwrap tuple — _scaled_mm может вернуть (result, extra) на старых PyTorch
        if isinstance(out, tuple):
            out = out[0]
        if POLICY.stats:
            _fp8_calls += 1
        return out.reshape(*shape[:-1], n)

    except Exception as exc:
        idx = x.device.index
        _failures[idx] = _failures.get(idx, 0) + 1
        if not _warned:
            print(f"[FP8] scaled_mm fallback -> BF16: {exc}")
            _warned = True
        if _failures[idx] >= 3:
            _capable[idx] = False        # не платим исключениями на каждом вызове
        if POLICY.stats:
            _fallback_calls += 1
        return None


def fp8_stats() -> None:
    total = _fp8_calls + _fallback_calls
    if not total:
        print("[FP8] no calls recorded (stats выключены или inference не было)")
        return
    print(f"[FP8] {total} calls: FP8={_fp8_calls} ({_fp8_calls / total * 100:.1f}%), "
          f"fallback={_fallback_calls}")
