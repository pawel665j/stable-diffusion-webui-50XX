"""
Performance logging for 50XX.

Tracks:
- Generation speed (ms/step, px/sec)
- GPU temperature
- VRAM usage
- FP8 statistics

Logs saved to .gigacode/.logs/ directory (not tracked by git).
"""
import os
import time
import torch
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), '.gigacode', '.logs')
os.makedirs(LOG_DIR, exist_ok=True)


def _log_file():
    """Get today's log file."""
    return os.path.join(LOG_DIR, f'perf_{datetime.now().strftime("%Y-%m-%d")}.csv')


def _write_header():
    """Write CSV header if file doesn't exist."""
    path = _log_file()
    if not os.path.isfile(path):
        with open(path, 'w') as f:
            f.write('timestamp,model,steps,steps_per_sec,ms_per_step,px_per_sec,width,height,total_px,temperature,vram_used_mb,vram_total_mb,fp8_count,bf16_count\n')


def log_generation(model_name, steps, steps_per_sec, ms_per_step, px_per_sec, width, height, temperature=None, vram_used=None, vram_total=None, fp8_count=None, bf16_count=None):
    """Log a generation run."""
    _write_header()
    path = _log_file()
    
    total_px = width * height
    
    with open(path, 'a') as f:
        f.write(f'{datetime.now().isoformat()},')
        f.write(f'{model_name},')
        f.write(f'{steps},')
        f.write(f'{steps_per_sec:.2f},')
        f.write(f'{ms_per_step:.1f},')
        f.write(f'{px_per_sec:.0f},')
        f.write(f'{width},{height},{total_px},')
        f.write(f'{temperature if temperature else ""},')
        f.write(f'{vram_used if vram_used else ""},')
        f.write(f'{vram_total if vram_total else ""},')
        f.write(f'{fp8_count if fp8_count else ""},')
        f.write(f'{bf16_count if bf16_count else ""}\n')


def get_gpu_stats():
    """Get current GPU temperature and VRAM."""
    stats = {'temperature': None, 'vram_used': None, 'vram_total': None}
    
    try:
        stats['vram_used'] = torch.cuda.memory_allocated() / 1024 / 1024
        stats['vram_total'] = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
    except:
        pass
    
    # Temperature requires nvidia-smi
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True, timeout=5)
        temps = result.stdout.strip().split('\n')
        if temps:
            stats['temperature'] = int(temps[0].strip())
    except:
        pass
    
    return stats


def print_summary():
    """Print last 10 generations from log."""
    path = _log_file()
    if not os.path.isfile(path):
        print('[Log] No log file found.')
        return
    
    with open(path, 'r') as f:
        lines = f.readlines()
    
    if len(lines) <= 1:
        print('[Log] No data yet.')
        return
    
    print()
    print('=' * 80)
    print('  Last 10 Generations')
    print('=' * 80)
    print(f'  {"Time":<20} {"Model":<30} {"Steps":>5} {"ms/step":>8} {"px/sec":>10} {"Temp":>6}')
    print('-' * 80)
    
    for line in lines[-10:]:
        parts = line.strip().split(',')
        if len(parts) < 10:
            continue
        ts = parts[0][:19]
        model = parts[1][:28]
        steps = parts[2]
        ms = parts[4]
        px = parts[5]
        temp = parts[9] if len(parts) > 9 and parts[9] else '-'
        print(f'  {ts:<20} {model:<30} {steps:>5} {ms:>8} {px:>10} {temp:>6}')
    
    print('=' * 80)


def fp8_stats_from_patch():
    """Get FP8 stats from fp8_patch module."""
    try:
        import backend.fp8_patch
        return {
            'fp8_count': backend.fp8_patch._fp8_count,
            'bf16_count': backend.fp8_patch._bf16_count,
        }
    except:
        return {}


if __name__ == '__main__':
    print('50XX Performance Logger')
    print('=' * 40)
    
    stats = get_gpu_stats()
    print(f'Temperature: {stats["temperature"]}°C' if stats['temperature'] else 'Temperature: N/A')
    print(f'VRAM used: {stats["vram_used"]:.0f} MB / {stats["vram_total"]:.0f} MB' if stats['vram_used'] else 'VRAM: N/A')
    
    fp8 = fp8_stats_from_patch()
    if fp8.get('fp8_count', 0) > 0:
        total = fp8['fp8_count'] + fp8['bf16_count']
        print(f'FP8 GEMM: {fp8["fp8_count"]} ({fp8["fp8_count"]/total*100:.1f}%)')
        print(f'BF16 fallback: {fp8["bf16_count"]} ({fp8["bf16_count"]/total*100:.1f}%)')
    
    print_summary()
