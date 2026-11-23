"""Non-Local Means denoiser — DN pool tool."""
from __future__ import annotations

import numpy as np
from skimage.restoration import denoise_nl_means, estimate_sigma


def nlm_denoise(x: np.ndarray, fast_mode: bool = True) -> np.ndarray:
    """NLM denoising on a single-channel image in [0, 1]."""
    if x.ndim != 2:
        raise ValueError(f"nlm_denoise expects 2-D image, got shape {x.shape}")

    x64 = x.astype(np.float64)
    sigma_est = float(estimate_sigma(x64))
    h = 0.8 * sigma_est
    y = denoise_nl_means(
        x64,
        h=h,
        sigma=sigma_est,
        fast_mode=fast_mode,
        patch_size=5,
        patch_distance=3 if fast_mode else 6,
        preserve_range=True,
    )
    return np.clip(y, 0.0, 1.0).astype(np.float32)
