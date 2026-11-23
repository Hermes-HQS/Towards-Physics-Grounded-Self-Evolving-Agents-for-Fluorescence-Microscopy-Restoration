"""BM3D denoiser — DN pool tool."""
from __future__ import annotations

import numpy as np
import bm3d as _bm3d

from prism.perception.noise_estimator import estimate_noise_params, NoiseParameters


def bm3d_denoise(
    x: np.ndarray,
    noise_params: NoiseParameters | None = None,
    sigma_override: float | None = None,
) -> np.ndarray:
    """BM3D on a single-channel image in [0, 1].

    ``noise_params`` / ``sigma_override`` set the noise std; otherwise σ is
    estimated with the shared Poisson–Gaussian estimator.
    """
    if x.ndim != 2:
        raise ValueError(f"bm3d_denoise expects 2-D image, got shape {x.shape}")

    if sigma_override is not None:
        sigma = float(sigma_override)
    else:
        nps = noise_params if noise_params is not None else estimate_noise_params(x)
        sigma = float(nps.sigma_mean)

    if sigma < 1e-6:
        return x.astype(np.float32).copy()

    y = _bm3d.bm3d(
        x.astype(np.float64),
        sigma_psd=sigma,
        stage_arg=_bm3d.BM3DStages.ALL_STAGES,
    )
    return np.clip(y, 0.0, 1.0).astype(np.float32)
