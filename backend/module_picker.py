from __future__ import annotations
import os
from functools import lru_cache
from safetensors import safe_open
from backend.utils import load_torch_file

# ── classification cache (path → (mtime, kind)) ──────────────────────────
_cache: dict[str, tuple[float, str]] = {}

# ── encoder load cache (path, mtime) → state_dict  ──────────────────────
@lru_cache(maxsize=4)
def _load_enc_cached(path: str, mtime: float):
    return load_torch_file(path)


# ── single-file classifier ───────────────────────────────────────────────
def _classify(path: str) -> str:
    """Return one of: clip_l / clip_h / clip_g / t5 / vae4 / vae16 / unknown."""
    try:
        mtime = os.path.getmtime(path)
        hit = _cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]

        kind = 'unknown'
        with safe_open(path, framework='pt') as f:
            keys = set(f.keys())
            if len(keys) <= 16:
                _cache[path] = (mtime, kind)
                return kind

            # 1) CLIP — look for token_embedding and read vocab dim
            for k in ('text_model.embeddings.token_embedding.weight',
                      'transformer.text_model.embeddings.token_embedding.weight'):
                if k in keys:
                    h = int(f.get_slice(k).get_shape()[1])
                    kind = {768: 'clip_l', 1024: 'clip_h', 1280: 'clip_g'}.get(h, 'unknown')
                    break

            # 2) T5 — check for SelfAttention keys (only if not already CLIP)
            if kind == 'unknown':
                for k in ('encoder.block.0.layer.0.SelfAttention.k.weight',
                          'transformer.encoder.block.0.layer.0.SelfAttention.k.weight'):
                    if k in keys:
                        kind = 't5'
                        break

            # 3) VAE — check conv_in channels (only if not already CLIP/T5)
            if kind == 'unknown':
                for k in ('decoder.conv_in.weight',
                          'first_stage_model.decoder.conv_in.weight'):
                    if k in keys:
                        c = int(f.get_slice(k).get_shape()[1])
                        kind = {4: 'vae4', 16: 'vae16'}.get(c, 'unknown')
                        break

        _cache[path] = (mtime, kind)
        return kind
    except Exception as exc:
        print(f'[picker] skip {os.path.basename(path)}: {exc}')
        return 'unknown'


# ── public pick() ────────────────────────────────────────────────────────
def pick(folder: str, kind: str, prefer: str = '') -> str | None:
    """Return best matching file path in *folder* for *kind*.

    *kind* — one of 'clip_l', 'clip_h', 'clip_g', 't5', 'vae4', 'vae16'.
    *prefer* — stem (lowercase) to boost scoring.
    """
    if not os.path.isdir(folder):
        return None

    best = None
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith('.safetensors'):
            continue
        path = os.path.join(folder, fname)
        if _classify(path) != kind:
            continue
        stem = os.path.splitext(fname)[0].lower()
        score = 3 if prefer and stem == prefer else (1 if prefer and prefer in stem else 0)
        # On 16 GB VRAM fp8-T5 is preferable
        if kind == 't5' and 'fp8' in stem:
            score += 1
        if best is None or score > best[0]:
            best = (score, path)

    # ── T5-GGUF fallback: .safetensors не нашлось → ищем .gguf ──────────
    if best is None and kind == 't5':
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith('.gguf'):
                continue
            if 't5' not in fname.lower():
                continue
            path = os.path.join(folder, fname)
            return path

    return best[1] if best else None


# ── ensure_component() — drop-in replacement for old inline blocks ───────
def ensure_component(state_dict, folder: str, kind: str, label: str,
                     prefer: str = ''):
    """Return state_dict if already populated, else load from *folder*.

    Falls back to auto-download (FORGE_ALLOW_DOWNLOAD=1) when nothing found.
    Uses lru_cache for CLIP/T5 to avoid re-reading on model switch.
    """
    if isinstance(state_dict, dict) and len(state_dict) > 16:
        return state_dict

    path = pick(folder, kind, prefer)
    if path:
        mtime = os.path.getmtime(path)
        if kind in ('t5', 'clip_l', 'clip_h', 'clip_g'):
            sd = _load_enc_cached(path, mtime)
        else:
            sd = load_torch_file(path)
        print(f'Loading {label} from: {path}')
        return sd

    # ── nothing on disk → try auto-download ──────────────────────────────
    if os.environ.get('FORGE_ALLOW_DOWNLOAD', '0') == '0':
        raise FileNotFoundError(
            f'{label} ({kind}) not found in {folder}. '
            'Set FORGE_ALLOW_DOWNLOAD=1 to enable auto-download.'
        )

    from backend.auto_download import auto_download_missing_components
    print(f'[AUTO] {label} not found. Attempting auto-download…')
    ok, _ = auto_download_missing_components(
        state_dict_keys=[], additional_modules=[], interactive=False
    )
    if ok:
        path = pick(folder, kind, prefer)
        if path:
            sd = load_torch_file(path)
            print(f'Loading {label} from: {path}')
            return sd

    raise FileNotFoundError(
        f'{label} ({kind}) not found even after auto-download.'
    )
