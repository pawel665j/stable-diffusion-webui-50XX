"""Подготовка state_dict: восстановление форм, деквантование bnb, мост в FP8.

Заменяет старую dequantize_bnb_state_dict из loader.py.
Все мутаторы — drop-in совместимы: мутируют словарь на месте и возвращают его.
Это позволяет вызывать их без присваивания и безопасно присваивать, если нужно.
"""

from __future__ import annotations

import torch

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max
_FLOATS = (torch.float16, torch.bfloat16, torch.float32)


def restore_shapes(state_dict: dict, model) -> dict:
    """Восстанавливает формы тензоров из модели, а не угадывает по списку hidden_size.

    Для flattened T5-весов [N, 1] — восстанавливает [M, d] из model.state_dict().
    Не трогает bnb-хранилища (quant_state).
    Мутация на месте + возвращает state_dict.
    """
    if model is None:
        return state_dict
    target = model.state_dict()
    fixed = 0
    for k, v in list(state_dict.items()):
        p = target.get(k)
        if p is None or not isinstance(v, torch.Tensor):
            continue
        # Не трогаем bnb-квантованные хранилища — форму не меняем
        if hasattr(p, "quant_state") or hasattr(v, "quant_state"):
            continue
        if v.shape != p.shape and v.numel() == p.numel():
            state_dict[k] = v.reshape(p.shape)
            fixed += 1
    if fixed:
        print(f'[quant] restored {fixed} tensor shapes from model')
    return state_dict


def dequantize_bnb(state_dict: dict) -> dict:
    """Деквантует bnb-тензоры (NF4/FP4) в обычные PyTorch-тензоры.

    Мутация на месте + возвращает state_dict.
    """
    count = 0
    for k in list(state_dict.keys()):
        v = state_dict[k]
        if not isinstance(v, torch.Tensor) or not getattr(v, "_quantized", False):
            continue
        try:
            state_dict[k] = v.dequantize_as_pytorch_parameter()
        except Exception as exc:
            print(f"[quant] cannot dequantize {k}: {exc}")
            continue
        # Удаляем метаданные BNB
        for suffix in (".quant_state", ".quant_state_dict", ".bias_quant", ".weight_quant"):
            state_dict.pop(k + suffix, None)
        count += 1
    if count:
        print(f'[quant] dequantized {count} bnb tensors')
    return state_dict


def normalize_keys(state_dict: dict, model) -> dict:
    """Снимает bnb-обёртки в ключах, если модель ждёт имя без них.

    Например: 'transformer.text_model.embeddings.token_embedding.wrapped.weight'
    -> 'transformer.text_model.embeddings.token_embedding.weight'.
    Мутация на месте + возвращает state_dict.
    """
    if model is None:
        return state_dict
    target = set(model.state_dict().keys())
    renamed = 0
    for k in list(state_dict.keys()):
        if k in target:
            continue
        alt = k.replace('.wrapped.', '.')
        if alt != k and alt in target:
            state_dict[alt] = state_dict.pop(k)
            renamed += 1
    if renamed:
        print(f'[quant] normalized {renamed} wrapped keys')
    return state_dict


def requantize_to_fp8(state_dict: dict, model, min_numel: int = 4096) -> dict[str, torch.Tensor]:
    """ВНИМАНИЕ: возвращает scales, НЕ state_dict.

    Переводит bf16/fp16 веса в fp8_e4m3fn per-tensor.
    Возвращает {module_name: scale} для применения через apply_weight_scales.
    Пропускает слои < 4096 параметров (шум от квантования).
    Требует n % 16 и k % 16 для _scaled_mm.
    """
    if model is None:
        return {}
    modules = dict(model.named_modules())
    scales: dict[str, torch.Tensor] = {}
    for k, v in list(state_dict.items()):
        if not isinstance(v, torch.Tensor) or not k.endswith(".weight"):
            continue
        if v.dim() != 2 or v.numel() < min_numel or v.dtype not in _FLOATS:
            continue
        module = modules.get(k[: -len(".weight")])
        if module is None or getattr(module, "weight", None) is None:
            continue
        n, k_in = v.shape
        if n % 16 or k_in % 16:
            continue
        mn, mx = v.detach().aminmax()
        s = (torch.maximum(mx, -mn).float() / FP8_MAX).clamp(min=1e-12)
        state_dict[k] = (
            (v.detach() * s.reciprocal().to(v.dtype)).clamp_(-FP8_MAX, FP8_MAX).to(FP8)
        )
        scales[k[: -len(".weight")]] = s.reshape(()).cpu()
    return scales


def apply_weight_scales(model, scales: dict[str, torch.Tensor]) -> int:
    """Применяет scale_weight как buffer к модулям.

    Buffer — не атрибут: переезжает вместе с .to() при оффлоаде.
    Если scale_weight уже существует как buffer — перезаписывает.
    """
    modules = dict(model.named_modules())
    applied = 0
    for name, s in scales.items():
        m = modules.get(name)
        if m is None:
            continue
        if "scale_weight" in getattr(m, "_buffers", {}):
            m.scale_weight = s
        else:
            m.register_buffer("scale_weight", s, persistent=False)
        applied += 1
    return applied
