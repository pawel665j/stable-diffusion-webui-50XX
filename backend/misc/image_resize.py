import torch
import numpy as np
from torchvision.transforms import functional as F
from torchvision.transforms import InterpolationMode


def _slerp(b1: torch.Tensor, b2: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """
    Spherically interpolates batches b1, b2 according to ratio r.
    Batches should be flat e.g., (N, C).
    """
    c = b1.shape[-1]
    
    b1_norms = torch.norm(b1, dim=-1, keepdim=True)
    b2_norms = torch.norm(b2, dim=-1, keepdim=True)
    
    b1_normalized = b1 / b1_norms.clamp(min=1e-8)
    b2_normalized = b2 / b2_norms.clamp(min=1e-8)
    
    b1_normalized[b1_norms.squeeze(-1) == 0.0] = 0.0
    b2_normalized[b2_norms.squeeze(-1) == 0.0] = 0.0
    
    dot = (b1_normalized * b2_normalized).sum(1)
    omega = torch.acos(dot.clamp(-1.0, 1.0))
    so = torch.sin(omega)
    
    r_1d = r.squeeze(-1)
    so_safe = so.clone()
    so_safe[so == 0] = 1.0
    
    res = (torch.sin((1.0 - r_1d) * omega) / so_safe).unsqueeze(1) * b1_normalized + \
          (torch.sin(r_1d * omega) / so_safe).unsqueeze(1) * b2_normalized
          
    res *= (b1_norms * (1.0 - r) + b2_norms * r)
    
    res[dot > 1 - 1e-5] = b1[dot > 1 - 1e-5]
    res[dot < 1e-5 - 1] = (b1 * (1.0 - r) + b2 * r)[dot < 1e-5 - 1]
    
    return res


def _generate_bilinear_data(length_old: int, length_new: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generates coordinate and ratio tensors for bilinear interpolation."""
    coords_1 = torch.arange(length_old, dtype=torch.float32, device=device).reshape(1, 1, 1, -1)
    coords_1 = torch.nn.functional.interpolate(coords_1, size=(1, length_new), mode="bilinear")
    ratios = coords_1 - coords_1.floor()
    coords_1 = coords_1.to(torch.int64)
    
    coords_2 = torch.arange(length_old, dtype=torch.float32, device=device).reshape(1, 1, 1, -1) + 1
    coords_2[:, :, :, -1] -= 1
    coords_2 = torch.nn.functional.interpolate(coords_2, size=(1, length_new), mode="bilinear")
    coords_2 = coords_2.to(torch.int64)
    
    return ratios, coords_1, coords_2


def bislerp(samples: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Resizes latent samples using spherical linear interpolation."""
    orig_dtype = samples.dtype
    samples = samples.float()
    n, c, h, w = samples.shape
    h_new, w_new = height, width
    
    ratios, coords_1, coords_2 = _generate_bilinear_data(w, w_new, samples.device)
    coords_1 = coords_1.expand(n, c, h, -1)
    coords_2 = coords_2.expand(n, c, h, -1)
    ratios = ratios.expand(n, 1, h, -1)
    
    pass_1 = samples.gather(-1, coords_1).movedim(1, -1).reshape(-1, c)
    pass_2 = samples.gather(-1, coords_2).movedim(1, -1).reshape(-1, c)
    ratios = ratios.movedim(1, -1).reshape(-1, 1)
    
    result = _slerp(pass_1, pass_2, ratios)
    result = result.reshape(n, h, w_new, c).movedim(-1, 1)
    
    ratios, coords_1, coords_2 = _generate_bilinear_data(h, h_new, samples.device)
    coords_1 = coords_1.reshape(1, 1, -1, 1).expand(n, c, -1, w_new)
    coords_2 = coords_2.reshape(1, 1, -1, 1).expand(n, c, -1, w_new)
    ratios = ratios.reshape(1, 1, -1, 1).expand(n, 1, -1, w_new)
    
    pass_1 = result.gather(-2, coords_1).movedim(1, -1).reshape(-1, c)
    pass_2 = result.gather(-2, coords_2).movedim(1, -1).reshape(-1, c)
    ratios = ratios.movedim(1, -1).reshape(-1, 1)
    
    result = _slerp(pass_1, pass_2, ratios)
    result = result.reshape(n, h_new, w_new, c).movedim(-1, 1)
    
    return result.to(orig_dtype)


def lanczos(samples: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """
    Resizes samples using Lanczos interpolation.
    Optimized: Uses torchvision to keep the tensor on GPU, avoiding slow CPU/PIL roundtrips.
    """
    return F.resize(samples, [height, width], interpolation=InterpolationMode.LANCZOS)


def adaptive_resize(
    samples: torch.Tensor, 
    width: int, 
    height: int, 
    upscale_method: str = "bilinear", 
    crop: str | None = None
) -> torch.Tensor:
    """Adaptively resizes samples, optionally applying a center crop first."""
    if crop == "center":
        old_width, old_height = samples.shape[3], samples.shape[2]
        old_aspect = old_width / old_height
        new_aspect = width / height
        
        x, y = 0, 0
        if old_aspect > new_aspect:
            x = round((old_width - old_width * (new_aspect / old_aspect)) / 2)
        elif old_aspect < new_aspect:
            y = round((old_height - old_height * (old_aspect / new_aspect)) / 2)
        
        samples = samples[:, :, y:old_height - y, x:old_width - x]

    if upscale_method == "bislerp":
        return bislerp(samples, width, height)
    elif upscale_method == "lanczos":
        return lanczos(samples, width, height)
    else:
        return torch.nn.functional.interpolate(
            samples, size=(height, width), mode=upscale_method
        )


def resize_reference(samples: torch.Tensor, multiple: int = 8, width: int | None = None, height: int | None = None) -> torch.Tensor:
    """Resize image tensor so dimensions are divisible by `multiple`."""
    if samples.ndim == 4:
        b, c, h, w = samples.shape
    elif samples.ndim == 5:
        b, c, h, w = samples.shape[0], samples.shape[1], samples.shape[2], samples.shape[3]
    else:
        raise ValueError(f"Expected 4D or 5D tensor, got {samples.ndim}D")

    if width is not None and height is not None:
        new_w, new_h = width, height
    elif width is not None:
        aspect = h / w
        new_w = width
        new_h = max(int(round(new_w * aspect)), multiple)
    elif height is not None:
        aspect = w / h
        new_h = height
        new_w = max(int(round(new_h * aspect)), multiple)
    else:
        new_h = h - (h % multiple)
        new_w = w - (w % multiple)
        if new_h == 0:
            new_h = multiple
        if new_w == 0:
            new_w = multiple

    samples = torch.nn.functional.interpolate(samples, size=(new_h, new_w), mode="bilinear", align_corners=False)
    return samples
