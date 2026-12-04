"""FLUX.1 Fill / Depth / Canny helper utilities.

These functions deal with the extra input channels that FLUX.1 Fill (80 channels)
and FLUX.1 Depth/Canny (16 channels) add to the base UNet.
"""

import torch


# Number of extra channels for Fill (8 latent channels for masked image + 8 for mask folded)
FILL_CHANNELS = 80
DEPTH_CANNY_CHANNELS = 16


def extra_channels(unet):
    """Return the number of extra input channels the UNet transformer accepts.

    Returns 0 for base FLUX.1, 16 for Depth/Canny, 80 for Fill.
    """
    # The first input block's first conv layer has shape [in_channels, …]
    # Base FLUX: 4 (latent channels)
    # Depth/Canny: 4 + 12 = 16  (or 4 + 4 + 8 depending on variant)
    # Fill: 4 + 76 = 80
    try:
        first_block = unet.model.input_blocks[0][0]
        in_ch = first_block.in_channels
    except (AttributeError, IndexError, TypeError):
        return 0

    # Subtract the base latent channels (4 for FLUX)
    base = 4
    return max(0, in_ch - base)


def fill_conditioning(encode_fn, source, mask, latent):
    """Encode the masked image for FLUX.1 Fill inpainting.

    Args:
        encode_fn: function that encodes a pixel-space image to latents.
        source: (B, C, H, W) pixel-space source image (masked).
        mask: (B, 1, H, W) binary mask or None.
        latent: (B, 4, H', W') initial noise latent.

    Returns:
        Concatenated conditioning latent (B, 80, H', W') for Fill, or
        (B, 4, H', W') unchanged for base FLUX.
    """
    if mask is None:
        return latent

    # Encode the masked source image
    masked_latent = encode_fn(source)

    # Fold the mask: resize to latent space and unfold into 8 channels
    # (8 x 8-folded mask channels, matching Fill's 80-channel input)
    _, _, h_lat, w_lat = latent.shape
    mask = torch.nn.functional.interpolate(mask.float(), size=(h_lat, w_lat), mode="nearest")
    mask = mask.repeat(1, 8, 1, 1)  # (B, 8, h, w)

    # Concatenate: masked latent (B, 4, h, w) + mask (B, 8, h, w) = (B, 12, h, w)
    # But Fill expects 80 channels total — the rest are zero-padded
    concat = torch.cat([masked_latent, mask], dim=1)  # (B, 12, h, w)

    # Pad to 80 channels (Fill's full input)
    if concat.shape[1] < FILL_CHANNELS:
        pad = torch.zeros(concat.shape[0], FILL_CHANNELS - concat.shape[1], h_lat, w_lat,
                          dtype=concat.dtype, device=concat.device)
        concat = torch.cat([concat, pad], dim=1)

    return concat


def fit_condition(image_cond, x, channels, default_condition_fn):
    """Fit image conditioning to the expected spatial size and channel count.

    Args:
        image_cond: provided conditioning (may be None or have wrong size).
        x: target tensor to match spatial dimensions against.
        channels: expected number of extra channels (16 or 80).
        default_condition_fn: callable returning a default condition tensor.

    Returns:
        (cond, is_default) — the fitted condition and whether it was defaulted.
    """
    if image_cond is None:
        return default_condition_fn(), True

    _, _, h_lat, w_lat = x.shape

    # Match spatial dimensions
    if image_cond.shape[-2:] != (h_lat, w_lat):
        image_cond = torch.nn.functional.interpolate(
            image_cond.float(), size=(h_lat, w_lat), mode="bilinear", align_corners=False
        )

    # Match channel count — pad or truncate
    current_ch = image_cond.shape[1]
    if current_ch < channels:
        pad = torch.zeros(image_cond.shape[0], channels - current_ch, h_lat, w_lat,
                          dtype=image_cond.dtype, device=image_cond.device)
        image_cond = torch.cat([image_cond, pad], dim=1)
    elif current_ch > channels:
        image_cond = image_cond[:, :channels]

    return image_cond, False


def default_condition(x, channels, process_in=None):
    """Create a zero-filled default condition tensor.

    Args:
        x: reference tensor for device, dtype, and spatial size.
        channels: number of extra channels.
        process_in: optional VAE process_in value (unused here).

    Returns:
        Zero tensor (B, channels, H, W).
    """
    _, _, h, w = x.shape
    return torch.zeros(x.shape[0], channels, h, w, dtype=x.dtype, device=x.device)
