"""
Model Analyzer for 50XX — comprehensive scan of all models in models/ directory.

Scans:
- Checkpoints (Stable-diffusion/)
- VAEs (VAE/)
- LoRAs (Lora/)
- ControlNets (ControlNet/)
- CLIP (CLIP/)
- Text Encoders (text_encoder/)

Outputs:
- CSV report with model characteristics
- JSON manifest with detailed info
- Summary statistics

Logs saved to .gigacode/.logs/model_scan_YYYY-MM-DD.csv
"""
import os
import sys
import json
import time
import torch
from datetime import datetime
from pathlib import Path

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, 'models')
LOG_DIR = os.path.join(SCRIPT_DIR, '.gigacode', '.logs')
os.makedirs(LOG_DIR, exist_ok=True)

# Supported extensions
CHECKPOINT_EXTS = ['.safetensors', '.ckpt', '.pt', '.bin']
LORA_EXTS = ['.safetensors', '.pt']
VAE_EXTS = ['.safetensors', '.pt']
CONTROLNET_EXTS = ['.safetensors', '.pt']
CLIP_EXTS = ['.safetensors', '.pt']


def get_file_size_mb(filepath):
    """Get file size in MB."""
    try:
        return os.path.getsize(filepath) / 1024 / 1024
    except:
        return 0


def get_safetensors_info(filepath):
    """Get safetensors file info without loading weights."""
    try:
        import safetensors.torch as st
        with st.safe_open(filepath, framework='pt', device='cpu') as f:
            metadata = f.metadata()
            keys = list(f.keys())
            # Get dtypes and shapes
            dtypes = {}
            shapes = {}
            for k in keys[:100]:  # sample first 100 keys
                dtype = f.get_tensor(k).dtype
                dtypes[str(dtype)] = dtypes.get(str(dtype), 0) + 1
                shapes[str(dtype)] = shapes.get(str(dtype), 0) + 1
            
            # Check for common prefixes to identify model type
            prefixes = {}
            for k in keys[:200]:  # sample first 200 keys
                parts = k.split('.')
                if len(parts) >= 2:
                    prefix = '.'.join(parts[:2])
                    prefixes[prefix] = prefixes.get(prefix, 0) + 1
            
            # Identify model type by prefixes
            model_type = 'unknown'
            if any(p.startswith('double_blocks') or p.startswith('single_blocks') for p in prefixes):
                model_type = 'Flux'
            elif any(p.startswith('model.diffusion_model') for p in prefixes):
                model_type = 'SD'
            elif any(p.startswith('input_blocks') or p.startswith('output_blocks') for p in prefixes):
                model_type = 'SD'
            elif any(p.startswith('transformer') for p in prefixes):
                model_type = 'HuggingFace'
            
            # Check for FP8 weights
            has_fp8 = any('float8' in str(d) for d in dtypes.keys())
            
            # Check for NF4
            has_nf4 = any('nf4' in str(d).lower() for d in dtypes.keys())
            
            return {
                'keys': len(keys),
                'dtypes': dtypes,
                'has_fp8': has_fp8,
                'has_nf4': has_nf4,
                'model_type': model_type,
                'sample_prefixes': dict(list(prefixes.items())[:10]),
                'metadata': metadata
            }
    except Exception as e:
        return {'error': str(e)}


def scan_checkpoint(filepath):
    """Scan a checkpoint model file."""
    info = {
        'path': filepath,
        'filename': os.path.basename(filepath),
        'size_mb': get_file_size_mb(filepath),
        'ext': os.path.splitext(filepath)[1],
        'type': 'checkpoint',
    }
    
    if filepath.lower().endswith('.safetensors'):
        st_info = get_safetensors_info(filepath)
        info.update(st_info)
    elif filepath.lower().endswith(('.ckpt', '.pt')):
        try:
            state_dict = torch.load(filepath, map_location='cpu', weights_only=False)
            info['keys'] = len(state_dict)
            info['has_fp8'] = any(str(v.dtype) == 'torch.float8_e4m3fn' for v in state_dict.values() if isinstance(v, torch.Tensor))
            info['dtypes'] = {}
            for v in state_dict.values():
                if isinstance(v, torch.Tensor):
                    dt = str(v.dtype)
                    info['dtypes'][dt] = info['dtypes'].get(dt, 0) + 1
        except Exception as e:
            info['error'] = str(e)
    
    return info


def scan_lora(filepath):
    """Scan a LoRA file."""
    info = {
        'path': filepath,
        'filename': os.path.basename(filepath),
        'size_mb': get_file_size_mb(filepath),
        'ext': os.path.splitext(filepath)[1],
        'type': 'lora',
    }
    
    if filepath.lower().endswith('.safetensors'):
        st_info = get_safetensors_info(filepath)
        info.update(st_info)
    elif filepath.lower().endswith('.pt'):
        try:
            state_dict = torch.load(filepath, map_location='cpu', weights_only=False)
            info['keys'] = len(state_dict)
        except Exception as e:
            info['error'] = str(e)
    
    return info


def scan_vae(filepath):
    """Scan a VAE file."""
    info = {
        'path': filepath,
        'filename': os.path.basename(filepath),
        'size_mb': get_file_size_mb(filepath),
        'ext': os.path.splitext(filepath)[1],
        'type': 'vae',
    }
    
    if filepath.lower().endswith('.safetensors'):
        st_info = get_safetensors_info(filepath)
        info.update(st_info)
    
    return info


def scan_clip(filepath):
    """Scan a CLIP file."""
    info = {
        'path': filepath,
        'filename': os.path.basename(filepath),
        'size_mb': get_file_size_mb(filepath),
        'ext': os.path.splitext(filepath)[1],
        'type': 'clip',
    }
    
    if filepath.lower().endswith('.safetensors'):
        st_info = get_safetensors_info(filepath)
        info.update(st_info)
    
    return info


def scan_controlnet(filepath):
    """Scan a ControlNet file."""
    info = {
        'path': filepath,
        'filename': os.path.basename(filepath),
        'size_mb': get_file_size_mb(filepath),
        'ext': os.path.splitext(filepath)[1],
        'type': 'controlnet',
    }
    
    if filepath.lower().endswith('.safetensors'):
        st_info = get_safetensors_info(filepath)
        info.update(st_info)
    
    return info


def scan_directory(directory, extensions, scan_func):
    """Scan all files in a directory with given extensions."""
    results = []
    if not os.path.isdir(directory):
        return results
    
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        if os.path.isfile(filepath) and any(filename.lower().endswith(ext) for ext in extensions):
            try:
                result = scan_func(filepath)
                results.append(result)
            except Exception as e:
                results.append({
                    'path': filepath,
                    'filename': filename,
                    'error': str(e),
                    'type': scan_func.__name__.replace('scan_', '')
                })
    
    return results


def generate_report(all_models):
    """Generate CSV and JSON reports."""
    timestamp = datetime.now().strftime('%Y-%m-%d')
    
    # CSV report
    csv_path = os.path.join(LOG_DIR, f'model_scan_{timestamp}.csv')
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('filename,type,size_mb,keys,has_fp8,has_nf4,model_type,dtypes,path\n')
        for model in all_models:
            dtypes_str = json.dumps(model.get('dtypes', {}))
            f.write(f'"{model["filename"]}","{model["type"]}","{model["size_mb"]:.1f}",')
            f.write(f'"{model.get("keys", 0)}","{model.get("has_fp8", False)}","{model.get("has_nf4", False)}",')
            f.write(f'"{model.get("model_type", "unknown")}","{dtypes_str}","{model["path"]}"\n')
    
    # JSON manifest
    json_path = os.path.join(LOG_DIR, f'model_manifest_{timestamp}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'scan_date': datetime.now().isoformat(),
            'total_models': len(all_models),
            'by_type': {},
            'models': all_models
        }, f, indent=2, ensure_ascii=False)
    
    return csv_path, json_path


def print_summary(all_models, csv_path=None, json_path=None):
    """Print summary statistics."""
    print()
    print('=' * 80)
    print('  Model Scan Summary')
    print('=' * 80)
    
    # By type
    by_type = {}
    for m in all_models:
        t = m.get('type', 'unknown')
        by_type[t] = by_type.get(t, 0) + 1
    
    print(f'\n  Total models: {len(all_models)}')
    print(f'\n  By type:')
    for t, count in sorted(by_type.items()):
        print(f'    {t:<15} {count:>4}')
    
    # By model type (Flux, SD, etc.)
    by_model_type = {}
    for m in all_models:
        mt = m.get('model_type', 'unknown')
        by_model_type[mt] = by_model_type.get(mt, 0) + 1
    
    if any(by_model_type):
        print(f'\n  By model type:')
        for mt, count in sorted(by_model_type.items()):
            print(f'    {mt:<15} {count:>4}')
    
    # FP8 models
    fp8_models = [m for m in all_models if m.get('has_fp8')]
    if fp8_models:
        print(f'\n  FP8 models ({len(fp8_models)}):')
        for m in fp8_models:
            print(f'    {m["filename"]:<50} {m["size_mb"]:.1f} MB')
    
    # Largest models
    sorted_by_size = sorted(all_models, key=lambda x: x.get('size_mb', 0), reverse=True)
    if sorted_by_size:
        print(f'\n  Largest models:')
        for m in sorted_by_size[:5]:
            print(f'    {m["filename"]:<50} {m["size_mb"]:.1f} MB')
    
    print('=' * 80)
    if csv_path:
        print(f'\n  Reports saved to:')
        print(f'    CSV: {csv_path}')
        print(f'    JSON: {json_path}')
    print()


def main():
    """Main scanner."""
    print('50XX Model Analyzer')
    print('=' * 40)
    print(f'Scanning: {MODELS_DIR}')
    print()
    
    all_models = []
    scan_start = time.time()
    
    # Scan directories
    dirs = [
        ('Stable-diffusion', CHECKPOINT_EXTS, scan_checkpoint, 'checkpoint'),
        ('Lora', LORA_EXTS, scan_lora, 'lora'),
        ('VAE', VAE_EXTS, scan_vae, 'vae'),
        ('ControlNet', CONTROLNET_EXTS, scan_controlnet, 'controlnet'),
        ('CLIP', CLIP_EXTS, scan_clip, 'clip'),
        ('text_encoder', CLIP_EXTS, scan_clip, 'text_encoder'),
    ]
    
    for dir_name, extensions, scan_func, type_name in dirs:
        dir_path = os.path.join(MODELS_DIR, dir_name)
        if os.path.isdir(dir_path):
            print(f'Scanning {dir_name}/...')
            models = scan_directory(dir_path, extensions, scan_func)
            all_models.extend(models)
            print(f'  Found {len(models)} {type_name}(s)')
    
    scan_time = time.time() - scan_start
    
    # Generate reports
    csv_path, json_path = generate_report(all_models)
    
    # Print summary
    print_summary(all_models, csv_path, json_path)
    
    print(f'Scan completed in {scan_time:.1f}s')
    print(f'Total models found: {len(all_models)}')


if __name__ == '__main__':
    main()
