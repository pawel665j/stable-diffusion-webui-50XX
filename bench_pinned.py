"""Цена pinned-памяти: аллокация и полоса по мере роста объёма.

Запуск: python bench_pinned.py --device cuda:0 --steps 24 --chunk-mb 512
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--chunk-mb", type=int, default=512)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--iters", type=int, default=4)
    p.add_argument("--out", default="bench_pinned.json")
    args = p.parse_args()

    dev = torch.device(args.device)
    n = args.chunk_mb * 1024 * 1024 // 4
    nbytes = n * 4
    gpu = torch.empty(n, device=dev, dtype=torch.float32)

    rows: list[dict] = []
    keep: list[torch.Tensor] = []

    for i in range(args.steps):
        t = time.perf_counter()
        buf = torch.empty(n, dtype=torch.float32, pin_memory=True)
        alloc_s = time.perf_counter() - t
        buf.fill_(1.0)                                   # first touch

        torch.cuda.synchronize(dev)
        t = time.perf_counter()
        for _ in range(args.iters):
            gpu.copy_(buf, non_blocking=True)
        torch.cuda.synchronize(dev)
        h2d = nbytes * args.iters / (time.perf_counter() - t) / 1e9

        torch.cuda.synchronize(dev)
        t = time.perf_counter()
        for _ in range(args.iters):
            buf.copy_(gpu, non_blocking=True)
        torch.cuda.synchronize(dev)
        d2h = nbytes * args.iters / (time.perf_counter() - t) / 1e9

        keep.append(buf)
        total_gb = (i + 1) * nbytes / 1e9
        rows.append({
            "pinned_gb": round(total_gb, 2),
            "alloc_s": round(alloc_s, 3),
            "h2d_gbs": round(h2d, 2),
            "d2h_gbs": round(d2h, 2),
        })
        print(f"{total_gb:5.1f} GB | alloc {alloc_s:6.2f}s | "
              f"H2D {h2d:5.2f} | D2H {d2h:5.2f} GB/s", flush=True)

    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()