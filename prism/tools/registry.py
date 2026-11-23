"""Default 9-tool registry matching paper / ``types.py`` pools.

    DN  bm3d, nlm, swinir_dn
    DC  wiener, rl, usrnet
    SR  bicubic, tv_upsample, edsr

Ablation pool names (fancy / mutex / specialist) are also registered with
classical fallbacks so ``EXPERT_POOL=...`` still constructs a runnable loop.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from prism.perception.noise_estimator import estimate_noise_params
from prism.tools.bm3d_denoiser import bm3d_denoise
from prism.tools.classical_sr import bicubic_upsample, tv_upsample, lanczos_upsample
from prism.tools.deconv import rl_deconv
from prism.tools.learned import edsr, swinir_dn, usrnet
from prism.tools.nlm_denoiser import nlm_denoise
from prism.tools.wiener_deconv import wiener_deconv

ToolFn = Callable[..., np.ndarray]


def build_default_tool_registry() -> dict[str, ToolFn]:
    """Name → callable for the default 9-tool pool (+ ablation aliases)."""

    def _bm3d(x, noise_params=None, **_):
        nps = noise_params if noise_params is not None else estimate_noise_params(x)
        return bm3d_denoise(x, noise_params=nps)

    def _nlm(x, **_):
        return nlm_denoise(x)

    def _wiener(x, **kw):
        return wiener_deconv(x, **{k: v for k, v in kw.items() if k in ("psf_sigma", "noise_var")})

    def _bicubic(x, **_):
        return bicubic_upsample(x)

    return {
        # default 9
        "bm3d": _bm3d,
        "nlm": _nlm,
        "swinir_dn": swinir_dn,
        "wiener": _wiener,
        "rl": rl_deconv,
        "usrnet": usrnet,
        "bicubic": _bicubic,
        "tv_upsample": tv_upsample,
        "edsr": edsr,
        # ablation aliases → classical fallbacks
        "lanczos": lanczos_upsample,
        "ffdnet": _nlm,
        "dncnn": _nlm,
        "swinir_graydn": _nlm,
        "dpir": _wiener,
        "swinir_srx2": _bicubic,
    }
