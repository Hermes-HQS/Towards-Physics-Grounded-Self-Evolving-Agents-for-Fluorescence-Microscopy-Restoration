"""Wiener deconvolution — DC pool tool."""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import wiener as _wiener


def wiener_deconv(
    x: np.ndarray,
    psf_sigma: float = 1.5,
    noise_var: float | None = None,
) -> np.ndarray:
    """Local-adaptive Wiener filter (scipy.signal.wiener).

    ``psf_sigma`` sets the window size ``2 * ceil(3σ) + 1`` (default 1.5 → 11).
    More conservative than Richardson–Lucy.
    """
    if x.ndim != 2:
        raise ValueError(f"wiener_deconv expects 2-D image, got shape {x.shape}")

    win = 2 * int(math.ceil(3.0 * float(psf_sigma))) + 1
    y = _wiener(
        x.astype(np.float64),
        mysize=(win, win),
        noise=noise_var if noise_var is not None else None,
    )
    y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(y, 0.0, 1.0).astype(np.float32)
