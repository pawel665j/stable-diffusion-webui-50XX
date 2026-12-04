"""Stable Diffusion 3 / 3.5 constants and utilities."""

from __future__ import annotations

# Default shift value for rectified flow scheduling in SD3 models
SD3_SHIFT = 3.0

# Display labels for SD3 variants
SD3_LABELS: dict[str, str] = {
    "sd3-medium": "SD3 Medium",
    "sd3-large": "SD3 Large",
    "sd3.5-large": "SD3.5 Large",
    "sd3.5-large-turbo": "SD3.5 Large Turbo",
    "sd3.5-medium": "SD3.5 Medium",
}

# Recommended sampling parameters per SD3 variant
SD3_SAMPLING: dict[str, dict] = {
    "sd3-medium": {
        "default_cfg": 4.5,
        "default_steps": 28,
        "recommended_samplers": ["euler", "euler_ancestral"],
    },
    "sd3-large": {
        "default_cfg": 7.0,
        "default_steps": 28,
        "recommended_samplers": ["euler", "euler_ancestral"],
    },
    "sd3.5-large": {
        "default_cfg": 7.0,
        "default_steps": 28,
        "recommended_samplers": ["euler", "euler_ancestral"],
    },
    "sd3.5-large-turbo": {
        "default_cfg": 1.0,
        "default_steps": 4,
        "recommended_samplers": ["euler"],
    },
    "sd3.5-medium": {
        "default_cfg": 4.5,
        "default_steps": 20,
        "recommended_samplers": ["euler", "euler_ancestral"],
    },
}
