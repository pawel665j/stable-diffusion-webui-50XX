"""FP8 GEMM parity & benchmark for Blackwell (sm_120).

Часть 1: паритет — проверяем что FP8 GEMM семантически корректна.
Часть 2: бенчмарк — сравниваем BF16 vs FP8 vs cast-overhead.
Часть 3: SDPA baseline — attention остаётся BF16, считаем его стоимость.
"""
import torch
import time

FP8 = torch.float8_e4m3fn
fmax = torch.finfo(FP8).max
dev = torch.device("cuda")


# ── Часть 1: Паритет ──────────────────────────────────────────────
def test_parity():
    """Проверяем семантику scale и корректность _scaled_mm."""
    torch.manual_seed(0)
    out_f, in_f = 3072, 3072

    real_w = torch.randn(out_f, in_f, device=dev, dtype=torch.bfloat16) * 0.02
    sw = (real_w.float().abs().amax() / fmax).clamp(min=1e-12)
    w8 = (real_w.float() / sw).clamp(-fmax, fmax).to(FP8)

    x = torch.randn(4096, in_f, device=dev, dtype=torch.bfloat16)
    ref = torch.nn.functional.linear(x, real_w)

    x_f = x.float()
    sx = (x_f.abs().amax() / fmax).clamp(min=1e-12)
    x8 = (x_f / sx).clamp(-fmax, fmax).to(FP8)

    got = torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)
    got = got[0] if isinstance(got, tuple) else got

    rel = (got.float() - ref.float()).norm() / ref.float().norm()
    print(f"[Parity] relative L2 error: {rel:.4f}")

    if rel < 0.03:
        print("[Parity]  PASS — quality drop acceptable (< 3%)")
    elif rel < 0.07:
        print("[Parity]  WARN — quality drop noticeable (3-7%), per-tensor scale limitation")
    else:
        print("[Parity]  FAIL — quality drop too high (> 7%), need per-row scaling")

    return rel


# ── Часть 2: Бенчмарк ─────────────────────────────────────────────
def bench(fn, n=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def benchmark():
    M, K, N = 4096, 3072, 3072

    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.02

    # FP8 подготовка
    sw = (w.float().abs().amax() / fmax).clamp(min=1e-12)
    w8 = (w.float() / sw).clamp(-fmax, fmax).to(FP8)
    sx = (x.float().abs().amax() / fmax).clamp(min=1e-12)
    x8 = (x.float() / sx).clamp(-fmax, fmax).to(FP8)

    t_bf16 = bench(lambda: torch.nn.functional.linear(x, w))
    t_cast = bench(lambda: w8.to(torch.bfloat16))
    t_fp8 = bench(lambda: torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16))
    t_quant = bench(lambda: (x.float() / sx).clamp(-fmax, fmax).to(FP8))

    print(f"\n[Benchmark] M={M} K={K} N={N}")
    print(f"  BF16 linear        : {t_bf16:.3f} ms")
    print(f"  FP8 scaled_mm      : {t_fp8:.3f} ms")
    print(f"  cast w8->bf16      : {t_cast:.3f} ms")
    print(f"  quant x->fp8       : {t_quant:.3f} ms")
    print(f"  GEMM чистый выигрыш: {t_bf16 / t_fp8:.2f}x")
    print(f"  GEMM с квантованием: {t_bf16 / (t_fp8 + t_quant):.2f}x")
    print(f"  Против cast+BF16   : {(t_cast + t_bf16) / (t_fp8 + t_quant):.2f}x")

    # Итоговый verdict
    net_gain = (t_cast + t_bf16) / (t_fp8 + t_quant)
    if net_gain > 1.3:
        print(f"  [Verdict]  FP8 WINS — {net_gain:.2f}x faster even with quant overhead")
    elif net_gain > 1.0:
        print(f"  [Verdict]  FP8 marginally better — {net_gain:.2f}x, depends on layer count")
    else:
        print(f"  [Verdict]  FP8 slower — quant overhead dominates ({net_gain:.2f}x)")


# ── Часть 3: SDPA baseline ────────────────────────────────────────
def benchmark_sdpa():
    """Attention остаётся BF16 — считаем его стоимость для сравнения."""
    q = torch.randn(1, 24, 4544, 128, device=dev, dtype=torch.bfloat16)
    t_attn = bench(lambda: torch.nn.functional.scaled_dot_product_attention(q, q, q), n=20)
    print(f"\n[SDPA] 1 блок attention: {t_attn:.3f} ms (BF16, остаётся без изменений)")
    print(f"  FP8 GEMM ускоряет только Linear-матмулы, attention — нет.")


# ── Запуск ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Capability: {torch.cuda.get_device_capability(0)}")
    print(f"PyTorch: {torch.__version__}\n")

    test_parity()
    benchmark()
    benchmark_sdpa()
