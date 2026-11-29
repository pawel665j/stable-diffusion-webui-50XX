"""
Automatic downloader for Flux model components (CLIP, T5, VAE).

When a UNet-only model is loaded (without CLIP/T5/VAE), this module
automatically downloads the missing components from trusted sources.

Sources:
- CLIP-L: comfyanonymous/flux_text_encoders (public)
- T5-XXL FP8: comfyanonymous/flux_text_encoders (public)
- VAE: black-forest-labs/FLUX.1-dev (gated - requires HuggingFace account)
"""
import os
import sys
import time
import torch

# Try multiple download methods
try:
    from huggingface_hub import hf_hub_download
    _HAS_HF_HUB = True
except ImportError:
    _HAS_HF_HUB = False

try:
    import requests
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False


# =============================================================================
# Download configuration
# =============================================================================

# Flux model paths
FLUX_BASE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    'models'
)

CLIP_DIR = os.path.join(FLUX_BASE_DIR, 'CLIP')
VAE_DIR = os.path.join(FLUX_BASE_DIR, 'VAE')
TEXT_ENCODER_DIR = os.path.join(FLUX_BASE_DIR, 'text_encoder')

# HuggingFace sources (public)
HF_SOURCES = {
    'clip_l': {
        'repo_id': 'comfyanonymous/flux_text_encoders',
        'filename': 'clip_l.safetensors',
        'min_size_mb': 200,
        'description': 'CLIP-L (text encoder 1)',
    },
    't5xxl_fp8': {
        'repo_id': 'comfyanonymous/flux_text_encoders',
        'filename': 't5xxl_fp8_e4m3fn.safetensors',
        'min_size_mb': 4000,
        'description': 'T5-XXL FP8 (text encoder 2)',
    },
    't5xxl_fp16': {
        'repo_id': 'comfyanonymous/flux_text_encoders',
        'filename': 't5xxl_fp16.safetensors',
        'min_size_mb': 9500,
        'description': 'T5-XXL FP16 (text encoder 2, higher quality)',
    },
}

# HuggingFace sources (gated - may require auth)
HF_GATED_SOURCES = {
    'vae': {
        'repo_id': 'black-forest-labs/FLUX.1-dev',
        'filename': 'ae/diffusion_pytorch_model.safetensors',
        'min_size_mb': 150,
        'description': 'Flux VAE (autoencoder)',
        'huggingface_repo_url': 'https://huggingface.co/black-forest-labs/FLUX.1-dev',
    },
}

# Direct download URLs as fallback
DIRECT_URLS = {
    'clip_l': 'https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors',
    't5xxl_fp8': 'https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn.safetensors',
}


# =============================================================================
# Utility functions
# =============================================================================

def _ensure_dir(path):
    """Create directory if it doesn't exist."""
    os.makedirs(path, exist_ok=True)


def _is_file_valid(filepath, min_size_mb=1):
    """Check if a file exists and has reasonable size."""
    if not os.path.isfile(filepath):
        return False
    size_mb = os.path.getsize(filepath) / 1024 / 1024
    return size_mb >= min_size_mb


def _print_progress(current, total, prefix='Downloading'):
    """Print download progress bar."""
    if total <= 0:
        percent = 100
    else:
        percent = min(100, int(current / total * 100))
    bar_len = 30
    filled = int(bar_len * percent / 100)
    bar = '█' * filled + '░' * (bar_len - filled)
    size_mb = current / 1024 / 1024
    print(f'\r{prefix}: [{bar}] {percent}% ({size_mb:.1f} MB)', end='', flush=True)
    if percent >= 100:
        print()  # Newline when done


# =============================================================================
# Download functions
# =============================================================================

def _download_from_hf_hub(repo_id, filename, dest_path, description):
    """Download using huggingface_hub library."""
    if not _HAS_HF_HUB:
        return False, "huggingface_hub not installed. Run: pip install huggingface_hub"
    
    try:
        print(f'  Downloading {description} from HuggingFace...')
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            resume_download=True,
        )
        # Copy to destination
        import shutil
        shutil.copy2(path, dest_path)
        return True, None
    except Exception as e:
        error_msg = str(e)
        if '401' in error_msg or 'Unauthorized' in error_msg or 'gated' in error_msg.lower():
            return False, 'gated'
        return False, error_msg


def _download_from_url(url, dest_path, description):
    """Download using requests library."""
    if not _HAS_REQUESTS:
        return False, "requests not installed. Run: pip install requests"
    
    try:
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        
        total = int(response.headers.get('content-length', 0))
        _ensure_dir(os.path.dirname(dest_path))
        
        with open(dest_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    _print_progress(len(chunk), total, description)
        
        return True, None
    except Exception as e:
        return False, str(e)


def _download_file(component_key, dest_path, description):
    """
    Try multiple methods to download a file.
    
    Returns:
        (success: bool, error_message: str or None)
    """
    errors = []
    
    # Method 1: huggingface_hub (for public repos)
    if component_key in HF_SOURCES:
        source = HF_SOURCES[component_key]
        success, error = _download_from_hf_hub(
            source['repo_id'],
            source['filename'],
            dest_path,
            description
        )
        if success:
            return True, None
        if error == 'gated':
            errors.append(f'HuggingFace gated repo (requires auth): {source["repo_id"]}')
        else:
            errors.append(f'hf_hub failed: {error}')
    
    # Method 2: Direct URL download
    if component_key in DIRECT_URLS:
        url = DIRECT_URLS[component_key]
        success, error = _download_from_url(url, dest_path, description)
        if success:
            return True, None
        errors.append(f'Direct download failed: {error}')
    
    return False, '; '.join(errors) if errors else 'Unknown error'


# =============================================================================
# Component detection
# =============================================================================

def detect_missing_components(state_dict_keys, additional_modules=None):
    """
    Detect which Flux components are missing from a model.
    
    Args:
        state_dict_keys: List of keys in the model's state dict
        additional_modules: List of additional module paths (from UI)
    
    Returns:
        dict with missing components and their expected paths
    """
    missing = {}
    
    # Check for CLIP-L (text_encoder)
    has_clip = any('text_model' in k for k in state_dict_keys)
    if not has_clip:
        clip_path = os.path.join(CLIP_DIR, 'clip_l.safetensors')
        if not _is_file_valid(clip_path, min_size_mb=200):
            missing['clip_l'] = clip_path
    
    # Check for T5-XXL (text_encoder_2)
    has_t5 = any('t5' in k.lower() or 'encoder.block' in k.lower() for k in state_dict_keys)
    if not has_t5:
        t5_path = os.path.join(CLIP_DIR, 't5xxl_fp8_e4m3fn.safetensors')
        if not _is_file_valid(t5_path, min_size_mb=4000):
            # Try fp16 version
            t5_fp16_path = os.path.join(CLIP_DIR, 't5xxl_fp16.safetensors')
            if _is_file_valid(t5_fp16_path, min_size_mb=9500):
                missing['t5xxl'] = t5_fp16_path
            else:
                missing['t5xxl_fp8'] = t5_path
    
    # Check for VAE
    has_vae = any('decoder' in k and 'latents' in k for k in state_dict_keys)
    if not has_vae:
        vae_path = os.path.join(VAE_DIR, 'ae.safetensors')
        if not _is_file_valid(vae_path, min_size_mb=150):
            missing['vae'] = vae_path
    
    return missing


# =============================================================================
# Auto-download
# =============================================================================

def auto_download_missing_components(state_dict_keys, additional_modules=None, interactive=False):
    """
    Automatically download missing Flux components.
    
    Args:
        state_dict_keys: List of keys in the model's state dict
        additional_modules: List of additional module paths (from UI)
        interactive: If True, ask for confirmation before downloading
    
    Returns:
        (success: bool, message: str)
    """
    missing = detect_missing_components(state_dict_keys, additional_modules)
    
    if not missing:
        return True, 'All components present'
    
    print()
    print('=' * 60)
    print('  Missing Flux Components')
    print('=' * 60)
    
    for key, path in missing.items():
        source = HF_SOURCES.get(key, {})
        desc = source.get('description', key)
        size = source.get('min_size_mb', 0)
        print(f'  - {desc}: {os.path.basename(path)} ({size} MB)')
    
    print()
    
    # Check if already downloaded by user
    print('[INFO] Checking if components were already downloaded...')
    already_downloaded = 0
    still_missing = {}
    
    for key, path in missing.items():
        if _is_file_valid(path, HF_SOURCES.get(key, {}).get('min_size_mb', 1)):
            print(f'  [OK] {os.path.basename(path)} already exists')
            already_downloaded += 1
        else:
            still_missing[key] = path
    
    if not still_missing:
        print('[OK] All components found!')
        return True, 'All components found'
    
    if already_downloaded > 0:
        print(f'[INFO] {already_downloaded} component(s) already downloaded')
    
    print()
    print(f'[AUTO] Attempting to download {len(still_missing)} missing component(s)...')
    
    # Try to download
    download_results = {}
    for key, path in still_missing.items():
        source = HF_SOURCES.get(key, {})
        desc = source.get('description', key)
        success, error = _download_file(key, path, desc)
        download_results[key] = (success, error)
        
        if success:
            print(f'  [OK] Downloaded {desc}')
        else:
            print(f'  [FAIL] {desc}: {error[:100]}')
    
    # Check results
    all_success = all(v[0] for v in download_results.values())
    
    if all_success:
        print()
        print('[OK] All components downloaded successfully!')
        print('[INFO] Refresh the UI and try loading the model again.')
        return True, 'Components downloaded'
    
    # Some failed - provide helpful error message
    print()
    print('=' * 60)
    print('  Download Failed - Manual Download Required')
    print('=' * 60)
    print()
    
    for key, (success, error) in download_results.items():
        if not success:
            source = HF_SOURCES.get(key, {})
            desc = source.get('description', key)
            path = still_missing[key]
            min_size = source.get('min_size_mb', 0)
            
            print(f'  {desc}:')
            print(f'    Required: {os.path.basename(path)} ({min_size} MB)')
            print(f'    Error: {error[:80]}')
            
            # Provide download instructions
            if key == 'vae':
                print(f'    Download from:')
                print(f'    1. Go to: {HF_GATED_SOURCES.get("vae", {}).get("huggingface_repo_url", "N/A")}')
                print(f'    2. Click "Access repository" → "Accept request"')
                print(f'    3. Download: ae/diffusion_pytorch_model.safetensors')
                print(f'    4. Save to: {os.path.dirname(path)}\\ae.safetensors')
            elif key == 'clip_l':
                print(f'    Download from: https://huggingface.co/comfyanonymous/flux_text_encoders')
                print(f'    Save to: {os.path.dirname(path)}\\clip_l.safetensors')
            elif key.startswith('t5'):
                print(f'    Download from: https://huggingface.co/comfyanonymous/flux_text_encoders')
                print(f'    Save to: {os.path.dirname(path)}\\t5xxl_fp8_e4m3fn.safetensors')
            print()
    
    print('=' * 60)
    return False, 'Some components failed to download'


# =============================================================================
# CLI interface
# =============================================================================

def main():
    """CLI interface for downloading Flux components."""
    print('Flux Component Downloader')
    print('=' * 40)
    
    # Ensure directories exist
    _ensure_dir(CLIP_DIR)
    _ensure_dir(VAE_DIR)
    _ensure_dir(TEXT_ENCODER_DIR)
    
    # Try to download all components
    success, message = auto_download_missing_components([], interactive=True)
    
    if success:
        print()
        print('Done!')
    else:
        print()
        print('Please download the missing components manually.')
        print('See the instructions above.')
        sys.exit(1)


if __name__ == '__main__':
    main()
