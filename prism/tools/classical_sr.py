"""Classical SR tools — SR pool: bicubic, tv_upsample (+ lanczos for ablations)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom

_DS_FACTOR = 2


def bicubic_upsample(x: np.ndarray, ds_factor: int = _DS_FACTOR) -> np.ndarray:
    """Bicubic down→up round-trip (same spatial size as input)."""
    if x.ndim != 2:
        raise ValueError(f"bicubic_upsample expects 2-D image, got shape {x.shape}")

    H, W = x.shape
    lo = zoom(x.astype(np.float64), 1.0 / ds_factor, order=3, prefilter=True)
    hi = zoom(lo, ds_factor, order=3, prefilter=True)
    hi = hi[:H, :W]
    if hi.shape != (H, W):
        out = np.zeros((H, W), dtype=np.float64)
        out[: hi.shape[0], : hi.shape[1]] = hi
        hi = out
    return np.clip(hi, 0.0, 1.0).astype(np.float32)


def tv_upsample(
    x: np.ndarray,
    ds_factor: int = _DS_FACTOR,
    weight: float = 0.05,
) -> np.ndarray:
    """Bicubic upsample + light TV denoise to reduce ringing."""
    if x.ndim != 2:
        raise ValueError(f"tv_upsample expects 2-D image, got shape {x.shape}")

    from skimage.restoration import denoise_tv_chambolle

    y = bicubic_upsample(x, ds_factor=ds_factor).astype(np.float64)
    y = denoise_tv_chambolle(y, weight=weight, channel_axis=None)
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def lanczos_upsample(x: np.ndarray, ds_factor: int = _DS_FACTOR) -> np.ndarray:
    """Lanczos-3 down→up round-trip (used by fancy/specialist ablations)."""
    if x.ndim != 2:
        raise ValueError(f"lanczos_upsample expects 2-D image, got shape {x.shape}")
    from PIL import Image

    H, W = x.shape
    u8 = (np.clip(x, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    im = Image.fromarray(u8, mode="L")
    lo = im.resize(
        (max(W // ds_factor, 1), max(H // ds_factor, 1)),
        resample=Image.Resampling.LANCZOS,
    )
    hi = lo.resize((W, H), resample=Image.Resampling.LANCZOS)
    return (np.asarray(hi).astype(np.float32) / 255.0).clip(0, 1)
