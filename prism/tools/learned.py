"""Learned experts in the default 9-tool pool: swinir_dn, usrnet, edsr.

Checkpoints are not shipped with this package.  Each entry falls back to its
classical counterpart so the closed loop runs out of the box:

    swinir_dn → nlm
    usrnet    → wiener
    edsr      → bicubic

Replace the callables (or set ``PRISM_LEARNED=1`` and provide weights via your
own loader) to restore the exact paper configuration.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from prism.tools.classical_sr import bicubic_upsample
from prism.tools.nlm_denoiser import nlm_denoise
from prism.tools.wiener_deconv import wiener_deconv

ToolFn = Callable[..., np.ndarray]


def swinir_dn(x: np.ndarray, **kwargs) -> np.ndarray:
    """Neural DN (fallback: NLM)."""
    return nlm_denoise(x)


def usrnet(x: np.ndarray, **kwargs) -> np.ndarray:
    """USRNet DC (fallback: Wiener)."""
    return wiener_deconv(x, psf_sigma=float(kwargs.get("psf_sigma", 1.5)))


def edsr(x: np.ndarray, **kwargs) -> np.ndarray:
    """EDSR ×2 SR (fallback: bicubic)."""
    return bicubic_upsample(x)


def learned_tool_map() -> dict[str, ToolFn]:
    return {
        "swinir_dn": swinir_dn,
        "usrnet": usrnet,
        "edsr": edsr,
    }
