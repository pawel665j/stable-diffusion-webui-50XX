import os
import sys
from modules.paths_internal import models_path, script_path, data_path, extensions_dir, extensions_builtin_dir, cwd  # noqa: F401


sys.path.insert(0, script_path)

sd_path = os.path.dirname(__file__)

path_dirs = [
    (os.path.join(sd_path, '../repositories/BLIP'), 'models/blip.py', 'BLIP', []),
    (os.path.join(sd_path, '../packages_3rdparty'), 'gguf/quants.py', 'packages_3rdparty', ['atstart']),
    # (os.path.join(sd_path, '../repositories/k-diffusion'), 'k_diffusion/sampling.py', 'k_diffusion', ["atstart"]),
    (os.path.join(sd_path, '../repositories/huggingface_guess'), 'huggingface_guess/detection.py', 'huggingface_guess', []),
]

paths = {}

def _ensure_packages_3rdparty():
    """Ensure packages_3rdparty is at the front of sys.path for gguf and other vendored packages.
    This prevents PyPI packages from shadowing the custom versions.
    """
    packages_3rdparty_path = os.path.abspath(os.path.join(sd_path, '../packages_3rdparty'))
    
    # Check if already at the front of sys.path
    if sys.path and sys.path[0] == packages_3rdparty_path:
        return  # Already correctly positioned
    
    # Remove any existing references to packages_3rdparty (avoid duplicates)
    sys.path = [p for p in sys.path if os.path.abspath(p) != packages_3rdparty_path]
    
    # Insert at the front to ensure vendored packages shadow PyPI
    sys.path.insert(0, packages_3rdparty_path)
    print(f"[GGUF] packages_3rdparty registered at front of sys.path: {packages_3rdparty_path}")

for d, must_exist, what, options in path_dirs:
    must_exist_path = os.path.abspath(os.path.join(script_path, d, must_exist))
    if not os.path.exists(must_exist_path):
        print(f"Warning: {what} not found at path {must_exist_path}", file=sys.stderr)
    else:
        d = os.path.abspath(d)
        if "atstart" in options:
            sys.path.insert(0, d)
        else:
            sys.path.append(d)
        paths[what] = d

# Final verification for GGUF
_gguf_quants_path = os.path.join(sd_path, '../packages_3rdparty/gguf/quants.py')
if os.path.exists(_gguf_quants_path):
    # Verify we can import the custom gguf (not PyPI version)
    try:
        import gguf
        gguf_init_file = os.path.abspath(gguf.__file__)
        expected_gguf_path = os.path.abspath(os.path.join(sd_path, '../packages_3rdparty/gguf'))
        if not gguf_init_file.startswith(expected_gguf_path):
            print(f"[WARNING] gguf imported from {gguf_init_file} (expected {expected_gguf_path})", file=sys.stderr)
            print("[WARNING] PyPI gguf may shadow the custom version!", file=sys.stderr)
        elif not hasattr(gguf.Q4_K, 'bake'):
            print("[WARNING] Custom gguf package missing 'bake' method — may be incompatible version", file=sys.stderr)
    except ImportError as e:
        print(f"[ERROR] Failed to import custom gguf from packages_3rdparty: {e}", file=sys.stderr)
else:
    print(f"[ERROR] Custom gguf package not found at {_gguf_quants_path}", file=sys.stderr)
    print("[ERROR] GGUF model loading will be broken!", file=sys.stderr)
