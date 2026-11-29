# Stable Diffusion WebUI 50XX

Modified Stable Diffusion WebUI optimized for NVIDIA RTX 50xx Series (Blackwell, sm_120) with CUDA 13.2 and PyTorch 2.15+.

## Quick Start

```bat
REM 1. Run update.bat to sync latest changes
REM 2. Run run.bat to launch
```

## System Requirements

- **GPU:** NVIDIA RTX 50xx (Blackwell, sm_120) — RTX 30xx/40xx supported with reduced features
- **VRAM:** 16GB minimum (24GB+ recommended for FP8)
- **CUDA:** 13.2 (for RTX 50xx)
- **Python:** 3.11–3.12 (3.13 supported with warning)
- **PyTorch:** 2.15.0+cu132

## Key Features

### FP8 GEMM for Blackwell (sm_120)

Native FP8 matrix multiplication on Tensor Cores for Flux models. Linear layers quantized on-the-fly to `float8_e4m3fn`, attention remains BF16.

**Enable in `webui-user.bat`:**
```bat
set FORGE_FP8_GEMM=1
set FORGE_FP8_WEIGHT_SCALE=1
```

**Performance:** ~15–20% faster than BF16, ~4–6°C lower GPU temperature.

### SDPA Attention

Native PyTorch scaled_dot_product_attention replaces xformers. Better compatibility with new architectures, no xformers build issues.

### Auto Model Format Detection

Models loaded with correct dtype automatically:
- FP8 weights → `torch.float8_e4m3fn`
- NF4 weights → BitsAndBytes NF4
- BF16 weights → `torch.bfloat16`

### Memory Management

- Model stays in VRAM between generations (no PCIe transfer overhead)
- Only unloads when checkpoint or storage dtype actually changes
- Smart swap queue for low VRAM systems

## Architecture Support

| Model | FP8 GEMM | SDPA | Notes |
|-------|----------|------|-------|
| Flux Dev/Realistic | Yes | Yes | Full FP8 Linear support |
| SDXL | Yes | Yes | Standard UNet |
| SD1.5 | No | Yes | BF16 only |
| SD3 | No | Yes | Limited support |

## Status

Based on manual testing:

| Component | Status |
|-----------|--------|
| Basic Diffusion (txt2img/img2img) | Working |
| Flux Models (Dev, Realistic) | Working |
| FP8 GEMM on Blackwell | Working |
| LoRAs | Working |
| ControlNet (all types) | Working |
| IP-Adapters | Working |
| FreeU V2 | Working |
| Gradio 4 Canvas | Working |
| API endpoints | Working |

## Known Limitations

- PCIe 4.0 x8 bottleneck on 5060 Ti — model reload ~5–12s
- FP8 quality ~3–4% lower than BF16 (per-tensor quantization)
- Online LoRA layers skip FP8 (merge incompatible with FP8)
- Convolutions not optimized — remain BF16
- `--always-gpu` flag dangerous for 16GB GPUs — causes OOM
