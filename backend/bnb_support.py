"""Работоспособность bitsandbytes определяется тестовым forward'ом, а не версией GPU.

Никаких хардкодов sm_120: новая сборка bnb с нужными ядрами включится сама.
Probe проверяет не только isfinite, но и соответствие результату bf16-эталона.
"""

from __future__ import annotations

import torch

_QUANT_TYPE = {"nf4": "nf4", "fp4": "fp4"}
_cache: dict[tuple[int, str], bool] = {}
_reason: dict[tuple[int, str], str] = {}


def bnb_available(device: torch.device, quant: str) -> bool:
    """Проверяет, работает ли bitsandbytes для данного квантования на устройстве.

    Результат кэшируется на сессию. Новая версия bnb с нужными ядрами
    включится автоматически — без правки кода.
    """
    if quant not in _QUANT_TYPE or device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, quant)
    if key not in _cache:
        _cache[key] = _probe(torch.device("cuda", idx), _QUANT_TYPE[quant], key)
    return _cache[key]


def bnb_reason(device: torch.device, quant: str) -> str:
    """Возвращает причину недоступности bnb (пустая строка если доступен)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _reason.get((idx, quant), "")


def _probe(device: torch.device, quant_type: str, key: tuple[int, str]) -> bool:
    """Probe bnb с эталоном bf16 — ловит ядра, которые возвращают нули/мусор."""
    try:
        import bitsandbytes as bnb

        # Создаём эталонный результат в bf16
        g = torch.Generator().manual_seed(0)
        w = torch.randn(1024, 1024, generator=g, dtype=torch.bfloat16) * 0.02
        x = torch.randn(64, 1024, device=device, dtype=torch.bfloat16)
        ref = torch.nn.functional.linear(x.float(), w.to(device).float())

        # Создаём bnb-слой и квантуем
        layer = bnb.nn.Linear4bit(
            1024, 1024, bias=False, quant_type=quant_type,
            compute_dtype=torch.bfloat16
        )
        layer.weight = bnb.nn.Params4bit(w, requires_grad=False, quant_type=quant_type)
        layer = layer.to(device)

        with torch.inference_mode():
            y = layer(x)
        torch.cuda.synchronize(device)

        # Проверяем конечность
        if not torch.isfinite(y).all():
            raise RuntimeError('non-finite output')

        # Проверяем соответствие эталону — нули/мусор дают rel≈1.0
        rel = ((y.float() - ref).norm() / ref.norm().clamp(min=1e-6)).item()
        if rel > 0.5:
            raise RuntimeError(f'output mismatch vs bf16: rel={rel:.3f}')

        del layer, w, x, y, ref
        return True
    except Exception as exc:
        _reason[key] = f'{type(exc).__name__}: {exc}'
        return False
