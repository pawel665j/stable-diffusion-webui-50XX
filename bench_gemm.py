"""Пол по GEMM + attention для Flux dev на конкретной карте.

Запуск: python bench_gemm.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

FP8 = torch.float8_e4m3fn
FMAX = torch.finfo(FP8).max


def bench(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--img", type=int, default=4368)
    p.add_argument("--txt", type=int, default=512)
    p.add_argument("--hidden", type=int, default=3072)
    p.add_argument("--heads", type=int, default=24)
    p.add_argument("--depth", type=int, default=19)
    p.add_argument("--depth-single", type=int, default=38)
    p.add_argument("--measured-ms", type=float, default=1538.0)
    p.add_argument("--out", default="bench_gemm.json")
    a = p.parse_args()

    dev = torch.device(a.device)
    H, MLP = a.hidden, a.hidden * 4
    IMG, TXT, J = a.img, a.txt, a.img + a.txt
    D, S = a.depth, a.depth_single

    shapes = [
        (IMG, H, 3 * H, D, "dbl img qkv"),
        (IMG, H, H, D, "dbl img proj"),
        (IMG, H, MLP, D, "dbl img mlp0"),
        (IMG, MLP, H, D, "dbl img mlp2"),
        (TXT, H, 3 * H, D, "dbl txt qkv"),
        (TXT, H, H, D, "dbl txt proj"),
        (TXT, H, MLP, D, "dbl txt mlp0"),
        (TXT, MLP, H, D, "dbl txt mlp2"),
        (J, H, 3 * H + MLP, S, "sgl linear1"),
        (J, H + MLP, H, S, "sgl linear2"),
        (IMG, 64, H, 1, "img_in"),
        (IMG, H, 64, 1, "final"),
    ]

    rows, tot_bf, tot_f8 = [], 0.0, 0.0
    for M, K, N, cnt, label in shapes:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
        b = torch.randn(N, device=dev, dtype=torch.bfloat16)
        w8 = w.to(FP8)
        sw = torch.ones((), device=dev, dtype=torch.float32)

        def fp8():
            mn, mx = x.aminmax()
            s = (torch.maximum(mx, -mn).float() / FMAX).clamp(min=1e-12)
            x8 = (x * s.reciprocal().to(x.dtype)).clamp_(-FMAX, FMAX).to(FP8)
            o = torch._scaled_mm(x8, w8.t(), scale_a=s, scale_b=sw,
                                 bias=b, out_dtype=x.dtype)
            return o[0] if isinstance(o, tuple) else o

        t_bf = bench(lambda: F.linear(x, w, b))
        t_f8 = bench(fp8)
        tot_bf += t_bf * cnt
        tot_f8 += t_f8 * cnt
        rows.append({"layer": label, "count": cnt, "M": M, "K": K, "N": N,
                     "bf16_ms": round(t_bf * 1e3, 3), "fp8_ms": round(t_f8 * 1e3, 3),
                     "speedup": round(t_bf / t_f8, 2)})
        print(f"{label:14s} x{cnt:2d} M{M:5d} K{K:5d} N{N:5d} | "
              f"bf16 {t_bf*1e3:6.2f} | fp8 {t_f8*1e3:6.2f} ms | x{t_bf/t_f8:.2f}", flush=True)
        del x, w, b, w8

    hd = H // a.heads
    q, k, v = (torch.randn(1, a.heads, J, hd, device=dev, dtype=torch.bfloat16) for _ in range(3))
    t_at = bench(lambda: F.scaled_dot_product_attention(q, k, v))
    attn_total = t_at * (D + S)

    gemm_bf, gemm_f8 = tot_bf * 1e3, tot_f8 * 1e3
    floor = gemm_f8 + attn_total * 1e3
    print(f"\nGEMM bf16 {gemm_bf:7.1f} ms | GEMM fp8 {gemm_f8:7.1f} ms | "
          f"attention {attn_total*1e3:7.1f} ms")
    print(f"floor (fp8+attn) {floor:.1f} ms | measured {a.measured_ms:.1f} ms | "
          f"остаток {a.measured_ms - floor:.1f} ms")

    Path(a.out).write_text(json.dumps({
        "layers": rows, "attention_ms": round(attn_total * 1e3, 2),
        "gemm_bf16_ms": round(gemm_bf, 2), "gemm_fp8_ms": round(gemm_f8, 2),
        "floor_ms": round(floor, 2), "measured_ms": a.measured_ms,
    }, indent=2), encoding="utf-8")
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()