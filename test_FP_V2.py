import torch, time
dev='cuda'; FP8=torch.float8_e4m3fn; fmax=torch.finfo(FP8).max

def bench(fn, n=50):
    for _ in range(5): fn()
    torch.cuda.synchronize(); t=time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter()-t)/n*1000

M,K,N=4096,3072,3072
x=torch.randn(M,K,device=dev,dtype=torch.bfloat16)
w=torch.randn(N,K,device=dev,dtype=torch.bfloat16)*0.02
ref=torch.nn.functional.linear(x,w)

def q_tensor(x):
    mn, mx = x.aminmax()                       # fused, без abs-копии
    s = (torch.maximum(mx, -mn).float() / fmax).clamp(min=1e-12)
    return (x * (1.0 / s).to(x.dtype)).clamp_(-fmax, fmax).to(FP8), s

wmn, wmx = w.aminmax()
sw = (torch.maximum(wmx, -wmn).float() / fmax).clamp(min=1e-12)
w8 = (w * (1.0 / sw).to(w.dtype)).clamp_(-fmax, fmax).to(FP8)

t_q = bench(lambda: q_tensor(x))
x8, sx = q_tensor(x)
mm = lambda: torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16)
t_mm = bench(mm)
t_bf16 = bench(lambda: torch.nn.functional.linear(x, w))
rel = (mm().float() - ref.float()).norm() / ref.float().norm()

print(f"quant tensorwise bf16: {t_q:.3f} ms")
print(f"scaled_mm tensorwise : {t_mm:.3f} ms")
print(f"L2 tensorwise        : {rel:.4f}")
print(f"FP8 path             : {t_q + t_mm:.3f} ms -> {t_bf16/(t_q+t_mm):.2f}x")
print(f"vs cast+BF16         : {(0.090+t_bf16)/(t_q+t_mm):.2f}x")

# можно ли выкинуть clamp (экономия ещё одного прохода)?
inv = (1.0 / sx).to(x.dtype)
y = (x * inv).to(FP8)
print(f"без clamp есть NaN   : {torch.isnan(y.float()).any().item()}")