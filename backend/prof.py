"""Профиль CUDA-ядер по флагу FORGE_PROFILE=1."""

import os
from contextlib import contextmanager


@contextmanager
def cuda_profile(name: str = "forge", rows: int = 25):
    if os.environ.get("FORGE_PROFILE") != "1":
        yield
        return
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        yield
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=rows), flush=True)
    prof.export_chrome_trace(f"{name}_trace.json")