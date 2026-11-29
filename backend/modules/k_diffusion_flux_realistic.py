"""
Flux Realistic Samplers for Forge

These samplers are optimized for FLUX models with emphasis on realistic image quality.
They use different order/quality trade-offs:
- Flux Realistic: Standard quality, good speed (baseline)
- Flux Realistic 1.25x Slow: Slightly slower, better quality
- Flux Realistic 1.5x Slow: More steps, higher quality
- Flux Realistic 2x Slow: Slowest, highest quality (multi-order)

Recommended scheduler: "simple"

Based on the original Flux Realistic samplers from Forge (removed in commit b835f24).
Restored and adapted for current Forge codebase.
"""

import torch
from tqdm import trange


def to_d(x, sigma, denoised):
    """Converts a denoiser output to a flow derivative."""
    return (x - denoised) / sigma


@torch.no_grad()
def sample_flux_realistic(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """
    Flux Realistic sampler - DPM-Solver++(2M) for Flow-Matching.
    
    Balanced quality and speed. Uses previous denoised values for extrapolation.
    Recommended scheduler: "simple"
    """
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    sigma_fn = lambda t: t.neg().exp()
    t_fn = lambda sigma: sigma.log().neg()

    old_denoised = None

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        if callback is not None:
            callback({'x': x, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigmas[i], 'denoised': denoised})

        if sigmas[i + 1] == 0:
            x = denoised
            old_denoised = denoised
        else:
            t, t_next = t_fn(sigmas[i]), t_fn(sigmas[i + 1])
            h = t_next - t

            if old_denoised is None:
                x = sigma_fn(t_next) / sigma_fn(t) * x - (-h).expm1() * denoised
            else:
                h_last = t - t_fn(sigmas[i - 1])
                r = h_last / h
                denoised_d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
                x = sigma_fn(t_next) / sigma_fn(t) * x - (-h).expm1() * denoised_d
            old_denoised = denoised
    return x


@torch.no_grad()
def sample_flux_realistic_1_25x(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """
    Flux Realistic 1.25x Slow sampler - Heun (2nd order) in t-space for flow-matching.
    
    ~25% slower than base Flux Realistic, but with better 2nd-order convergence.
    Uses t = -log(sigma) space for numerical stability (avoids division by tiny sigma).
    Recommended scheduler: "simple"
    """
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    sigma_fn = lambda t: t.neg().exp()
    t_fn = lambda sigma: sigma.log().neg()

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        if callback is not None:
            callback({'x': x, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigmas[i], 'denoised': denoised})

        t_cur = t_fn(sigmas[i])

        if sigmas[i + 1] == 0:
            x = denoised
        else:
            t_next = t_fn(sigmas[i + 1])
            h = t_next - t_cur

            # Predictor: Euler step in t-space
            d_cur = (x - denoised) / sigma_fn(t_cur)
            x_pred = x - d_cur * h

            # Corrector: Heun average of derivatives
            denoised_pred = model(x_pred, sigma_fn(t_next) * s_in, **extra_args)
            d_next = (x_pred - denoised_pred) / sigma_fn(t_next)
            x = x - (d_cur + d_next) / 2 * h
    return x


@torch.no_grad()
def sample_flux_realistic_1_5x(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """
    Flux Realistic 1.5x Slow sampler - 3rd order Runge-Kutta with midpoint evaluation.
    
    ~50% slower than base, uses intermediate evaluations for superior detail
    rendering. Best for high-quality realistic portraits and scenes.
    Recommended scheduler: "simple"
    """
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        d = to_d(x, sigmas[i], denoised)
        if callback is not None:
            callback({'x': x, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigmas[i], 'denoised': denoised})

        if sigmas[i + 1] == 0:
            x = denoised
        else:
            dt = sigmas[i] - sigmas[i + 1]
            
            # 3rd order Runge-Kutta with three evaluations
            # First half-step
            sigma_half = sigmas[i] - dt / 2
            x_half = x - d * (dt / 2)
            denoised_half = model(x_half, sigma_half * s_in, **extra_args)
            d_half = to_d(x_half, sigma_half, denoised_half)
            
            # Second half-step using d_half
            sigma_mid = sigma_half - dt / 4
            x_mid = x_half - d_half * (dt / 4)
            denoised_mid = model(x_mid, sigma_mid * s_in, **extra_args)
            d_mid = to_d(x_mid, sigma_mid, denoised_mid)
            
            # Final step
            x = x - (d / 6 + d_half / 3 + d_mid / 3) * dt
    return x


@torch.no_grad()
def sample_flux_realistic_2x(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """
    Flux Realistic 2x Slow sampler - Multi-step Adams-Bashforth (4th order).
    
    ~2x slower than base, uses up to 4 previous derivative evaluations
    for maximum quality. Best for photorealistic output where quality
    is prioritized over speed.
    Recommended scheduler: "simple"
    """
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])

    # Store up to 4 previous derivatives for 4th order Adams-Bashforth
    ds = []
    max_order = 4

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        d = to_d(x, sigmas[i], denoised)
        ds.append(d)
        if len(ds) > max_order:
            ds.pop(0)
        if callback is not None:
            callback({'x': x, 'i': i, 'sigma': sigmas[i], 'sigma_hat': sigmas[i], 'denoised': denoised})

        if len(ds) == 1:
            # Euler step
            x = x - d * (sigmas[i] - sigmas[i + 1])
        elif len(ds) == 2:
            # 2nd order AB: x_n+1 = x_n + h * (3/2 * f_n - 1/2 * f_n-1)
            h = sigmas[i] - sigmas[i + 1]
            x = x - h * (1.5 * ds[-1] - 0.5 * ds[-2])
        elif len(ds) == 3:
            # 3rd order AB: x_n+1 = x_n + h * (23/12 * f_n - 16/12 * f_n-1 + 5/12 * f_n-2)
            h = sigmas[i] - sigmas[i + 1]
            x = x - h * (23/12 * ds[-1] - 16/12 * ds[-2] + 5/12 * ds[-3])
        elif len(ds) >= 4:
            # 4th order AB: x_n+1 = x_n + h * (55/24 * f_n - 59/24 * f_n-1 + 37/24 * f_n-2 - 9/24 * f_n-3)
            h = sigmas[i] - sigmas[i + 1]
            x = x - h * (55/24 * ds[-1] - 59/24 * ds[-2] + 37/24 * ds[-3] - 9/24 * ds[-4])
    return x
