"""Richardson–Lucy deconvolution — DC pool tool."""
from __future__ import annotations

import numpy as np
from skimage.restoration import richardson_lucy

_PSF_SIGMA = 1.25
_N_ITER = 5


def gaussian_psf(sigma: float, size: int = 15) -> np.ndarray:
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return (g / g.sum()).astype(np.float32)


def rl_deconv(x: np.ndarray) -> np.ndarray:
    """RL deconvolution with a fixed Gaussian PSF (σ=1.25, 5 iters)."""
    if x.ndim != 2:
        raise ValueError(f"rl_deconv expects 2-D image, got shape {x.shape}")
    psf = gaussian_psf(_PSF_SIGMA)
    out = richardson_lucy(x.clip(1e-6, 1.0), psf, num_iter=_N_ITER, clip=True)
    return out.clip(0, 1).astype(np.float32)
