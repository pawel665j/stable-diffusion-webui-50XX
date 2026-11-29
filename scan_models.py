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
            for k in keys[:500]:  # sample more keys for better detection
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
            
            # Detect base_model (SD1.5 / SDXL / Flux) from key patterns
            base_model = detect_base_model(keys, prefixes)
            
            # Detect resolution from key patterns (use all keys)
            resolution = detect_resolution(keys)
            
            return {
                'keys': len(keys),
                'dtypes': dtypes,
                'has_fp8': has_fp8,
                'has_nf4': has_nf4,
                'model_type': model_type,
                'base_model': base_model,
                'resolution': resolution,
                'sample_prefixes': dict(list(prefixes.items())[:20]),
                'metadata': metadata
            }
    except Exception as e:
        return {'error': str(e)}


def detect_base_model(keys, prefixes):
    """Detect base model type (SD1.5, SDXL, Flux) from key patterns."""
    # Flux — already detected by double_blocks/single_blocks
    if any(p.startswith('double_blocks') or p.startswith('single_blocks') for p in prefixes):
        return 'Flux'
    
    # SDXL patterns:
    # - has 'add_embedding' or 'add_time_embed' with large dims (768+ for SDXL)
    # - has 'label_emb' for ADM
    # - input_blocks has 12 levels (SDXL) vs 10 (SD1.5)
    # - output_blocks has 12 levels (SDXL) vs 10 (SD1.5)
    # - has 'down_blocks' with 3 resolutions (SDXL) vs 2 (SD1.5)
    # - num_heads > 1 (SDXL uses 20 heads, SD1.5 uses 1)
    
    # Check for SDXL-specific patterns
    has_sdxl_patterns = False
    
    # Pattern 1: add_embedding (SDXL uses CrossAttentionContextEmbedder)
    if any('add_embedding' in k or 'add_time_embed' in k for k in keys):
        has_sdxl_patterns = True
    
    # Pattern 2: label_emb (SDXL uses ADM)
    if any('label_emb' in k for k in keys):
        has_sdxl_patterns = True
    
    # Pattern 3: down_blocks with 3 levels (SDXL) vs 2 (SD1.5)
    down_block_count = sum(1 for k in keys if k.startswith('down_blocks'))
    if down_block_count >= 3:
        has_sdxl_patterns = True
    
    # Pattern 4: input_blocks with 12 levels (SDXL) vs 10 (SD1.5)
    input_block_count = sum(1 for k in keys if k.startswith('input_blocks'))
    if input_block_count >= 12:
        has_sdxl_patterns = True
    
    # Pattern 5: checkpointing with transformer blocks (SDXL has more)
    transformer_block_count = sum(1 for k in keys if 'transformer_blocks' in k)
    if transformer_block_count > 30:  # SDXL has ~30 blocks, SD1.5 has ~12
        has_sdxl_patterns = True
    
    # Pattern 6: key naming — SDXL uses 'middle_block' with specific structure
    if any(k.startswith('middle_block') for k in keys):
        # Count middle_block layers
        middle_layers = sum(1 for k in keys if k.startswith('middle_block'))
        if middle_layers >= 6:  # SDXL has more layers
            has_sdxl_patterns = True
    
    if has_sdxl_patterns:
        return 'SDXL'
    
    # Default to SD1.5
    return 'SD1.5'


def detect_resolution(keys):
    """Detect typical resolution from key patterns."""
    # SD1.5: 512x512
    # SDXL: 1024x1024
    # Flux: 1024x1024 (but flexible)
    
    # Check for down_blocks — SDXL has 3 resolutions (1/4, 1/8, 1/16)
    # SD1.5 has 2 resolutions (1/4, 1/8)
    down_block_count = sum(1 for k in keys if k.startswith('down_blocks'))
    if down_block_count >= 3:
        return '1024'
    
    # Check for input_blocks — SDXL has 12 levels
    input_block_count = sum(1 for k in keys if k.startswith('input_blocks'))
    if input_block_count >= 12:
        return '1024'
    
    # Check for middle_block layers — SDXL has more
    middle_layers = sum(1 for k in keys if k.startswith('middle_block'))
    if middle_layers >= 6:
        return '1024'
    
    # Check transformer blocks count — SDXL has ~30, SD1.5 has ~12
    transformer_block_count = sum(1 for k in keys if 'transformer_blocks' in k)
    if transformer_block_count > 30:
        return '1024'
    
    # Check for add_embedding (SDXL uses CrossAttentionContextEmbedder)
    if any('add_embedding' in k or 'add_time_embed' in k for k in keys):
        return '1024'
    
    # Check for label_emb (SDXL uses ADM)
    if any('label_emb' in k for k in keys):
        return '1024'
    
    # Default to SD1.5 resolution
    return '512'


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
    
    # CSV report — extended fields
    csv_path = os.path.join(LOG_DIR, f'model_scan_{timestamp}.csv')
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('filename,type,size_mb,keys,has_fp8,has_nf4,model_type,base_model,resolution,dtypes,trigger_words,author,source,compatible_samplers,tags,tested_ms_per_step,tested_px_per_sec,tested_quality,tested_temperature,path\n')
        for model in all_models:
            dtypes_str = json.dumps(model.get('dtypes', {}))
            # Fill placeholder fields for manual editing
            trigger_words = model.get('trigger_words', '')
            author = model.get('author', '')
            source = model.get('source', '')
            compatible_samplers = model.get('compatible_samplers', '')
            tags = model.get('tags', '')
            tested_ms = model.get('tested_ms_per_step', '')
            tested_px = model.get('tested_px_per_sec', '')
            tested_quality = model.get('tested_quality', '')
            tested_temp = model.get('tested_temperature', '')
            
            f.write(f'"{model["filename"]}","{model["type"]}","{model["size_mb"]:.1f}",')
            f.write(f'"{model.get("keys", 0)}","{model.get("has_fp8", False)}","{model.get("has_nf4", False)}",')
            f.write(f'"{model.get("model_type", "unknown")}","{model.get("base_model", "unknown")}","{model.get("resolution", "?")}",')
            f.write(f'"{dtypes_str}","{trigger_words}","{author}","{source}","{compatible_samplers}","{tags}",')
            f.write(f'"{tested_ms}","{tested_px}","{tested_quality}","{tested_temp}","{model["path"]}"\n')
    
    # JSON manifest
    json_path = os.path.join(LOG_DIR, f'model_manifest_{timestamp}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'scan_date': datetime.now().isoformat(),
            'total_models': len(all_models),
            'by_type': {},
            'by_base_model': {},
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
    
    # By base_model (SD1.5, SDXL, Flux)
    by_base_model = {}
    for m in all_models:
        bm = m.get('base_model', 'unknown')
        by_base_model[bm] = by_base_model.get(bm, 0) + 1
    
    if any(by_base_model):
        print(f'\n  By base model:')
        for bm, count in sorted(by_base_model.items()):
            print(f'    {bm:<15} {count:>4}')
    
    # By resolution
    by_resolution = {}
    for m in all_models:
        res = m.get('resolution', '?')
        by_resolution[res] = by_resolution.get(res, 0) + 1
    
    if any(by_resolution):
        print(f'\n  By resolution:')
        for res, count in sorted(by_resolution.items()):
            print(f'    {res}x{res:<13} {count:>4}')
    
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
