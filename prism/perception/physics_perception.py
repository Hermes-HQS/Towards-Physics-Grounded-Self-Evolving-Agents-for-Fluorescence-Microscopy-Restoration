"""Physics-driven perception: the 11-D descriptor phi(x_t) (paper Table 2).

Four physical channels aggregated into one reference-free vector:

    noise    (2-D)   Poisson-Gaussian noise parameters  (paper Table 2, phi1-2)
    optical  (3-D)   Radial power-spectrum descriptors  (phi3-5)
    FRC      (4-D)   Fourier ring correlation summaries (phi6-9)
    sharp    (2-D)   Gradient / Laplacian energy        (phi10-11)

The order of ``FEATURE_NAMES`` is exactly the order of phi1..phi11 in the paper;
``physics_features_vec`` returns them as one float vector and is the only entry
point used by the planner and the verifier.

Sub-vector sources: ``prism.perception.{noise_estimator, optical_features,
frc_features, utility_scorer}``.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prism.perception.frc_features    import _frc_curve, _first_below, _hf_slope, _mid_energy  # noqa: E402
from prism.perception.optical_features import optical_features                                 # noqa: E402
from prism.perception.utility_scorer   import gradient_sharpness, laplacian_energy             # noqa: E402
from prism.perception.noise_estimator  import estimate_noise_params                            # noqa: E402

# Engineering default: 100 bootstrap resamples of flat patches (Efron-style).
DEFAULT_N_BOOTSTRAP = 100


FEATURE_NAMES: List[str] = [
    # noise sub-vector (2) — dropped noise_b (was dim 1): b ≡ 0 after dataset
    # preprocessing (clips/rescales kill read-noise variance).
    "noise_a", "noise_sigma_mean",
    # optical sub-vector (3)
    "nyquist_energy_ratio", "radial_spectrum_slope", "spectral_centroid",
    # FRC sub-vector (4) — dropped frc_cutoff_bit (was dim 8): v1 probe
    # (out/phi_sensitivity.md) effect→0 across DN/DC/DS, dead.
    "frc_auc", "frc_cutoff_half",
    "frc_hf_slope", "frc_mid_energy",
    # sharpness (2)
    "gradient_sharp", "laplacian_e",
    # (previously dim 13 noise_ab_stability dropped: bootstrap stability of (a, b)
    # degenerates to constant when b ≡ 0, confirmed weak by ablation.)
]

SUB_VECTOR_NAMES = {
    "noise":   FEATURE_NAMES[0:2],
    "optical": FEATURE_NAMES[2:5],
    "frc":     FEATURE_NAMES[5:9],
    "sharp":   FEATURE_NAMES[9:11],
}


def physics_features(
    image: np.ndarray,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    bootstrap_seed: int = 0,
    include_bootstrap_extras: bool = True,
) -> Dict[str, float]:
    """Return the physics-informed perception features as a dict.

    The returned dict contains the 11 live `FEATURE_NAMES` keys; the 11-D
    `physics_features_vec()` returns the same quantities in paper order.

    Parameters
    ----------
    image : (H, W) float array in [0, 1].
    n_bootstrap : int
        Flat-patch bootstrap replicates for (a, b) stability (0 disables).
    bootstrap_seed : int
        RNG seed for reproducible resampling.
    include_bootstrap_extras : bool
        If True, also attach CI / std keys (not part of the vector).

    Returns
    -------
    dict with the 11 `FEATURE_NAMES` keys, all Python floats, plus optional
    bootstrap interval extras.
    """
    # noise (Poisson-Gaussian fit + optional bootstrap distribution)
    try:
        nps = estimate_noise_params(
            image, n_bootstrap=n_bootstrap, seed=bootstrap_seed
        )
        noise = {
            "noise_a": float(nps.a),
            "noise_b": float(nps.b),
            "noise_sigma_mean": float(nps.sigma_mean),
        }
        if nps.bootstrap_stability is not None:
            stability = float(nps.bootstrap_stability)
        else:
            # Bootstrap disabled → neutral stability (does not dominate router)
            stability = 1.0
        confid = {"noise_ab_stability": stability}
        extras: Dict[str, float] = {}
        if include_bootstrap_extras and nps.n_bootstrap > 0 and nps.a_ci is not None:
            extras.update({
                "noise_a_std": float(nps.a_std),
                "noise_b_std": float(nps.b_std),
                "noise_a_ci_lo": float(nps.a_ci[0]),
                "noise_a_ci_hi": float(nps.a_ci[1]),
                "noise_b_ci_lo": float(nps.b_ci[0]),
                "noise_b_ci_hi": float(nps.b_ci[1]),
                "noise_ab_instability": float(nps.bootstrap_instability),
                "noise_n_bootstrap": float(nps.n_bootstrap),
            })
    except Exception:                                       # degenerate images
        noise = {"noise_a": 0.0, "noise_b": 0.0, "noise_sigma_mean": 0.0}
        confid = {"noise_ab_stability": 0.0}
        extras = {}

    # optical (radial PSD summaries)
    opt = optical_features(image)

    # FRC (5 sub-features — reuse frc_features internals to skip decorr_sigma)
    f, y = _frc_curve(image)
    if len(y) == 0:
        frc = {"frc_auc": 0.0, "frc_cutoff_half": 0.0, "frc_cutoff_bit": 0.0,
               "frc_hf_slope": 0.0, "frc_mid_energy": 0.0}
    else:
        y_pos = np.clip(y, 0.0, None)
        auc = float(np.trapz(y_pos, f)) if len(f) > 1 else float(y_pos[0])
        frc = {
            "frc_auc":         auc,
            "frc_cutoff_half": _first_below(f, y, 0.5),
            "frc_cutoff_bit":  _first_below(f, y, 0.14),
            "frc_hf_slope":    _hf_slope(f, y_pos),
            "frc_mid_energy":  _mid_energy(f, y),
        }

    # sharpness (2)
    sharp = {
        "gradient_sharp": gradient_sharpness(image),
        "laplacian_e":    laplacian_energy(image),
    }

    out = {**noise, **opt, **frc, **sharp, **confid, **extras}
    return out


def physics_features_vec(
    image: np.ndarray,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    bootstrap_seed: int = 0,
) -> np.ndarray:
    """Same as physics_features but returns a (11,) float64 array in FEATURE_NAMES order."""
    d = physics_features(
        image, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed
    )
    return np.asarray([d[k] for k in FEATURE_NAMES], dtype=np.float64)


# ── smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from prism.perception.degradation_synth import synthesize_4class

    result = synthesize_4class(1, 0)
    if result is None:
        raise SystemExit("Cell 1 frame 0 not found")

    # print by sub-vector for readability
    for sub_name, sub_feats in SUB_VECTOR_NAMES.items():
        print(f"\n── {sub_name.upper()} ──")
        print(f"{'class':<10s} | " + " | ".join(f"{n[:18]:>18s}" for n in sub_feats))
        print("-" * (10 + 3 + 21 * len(sub_feats)))
        for name, img in result.items():
            feats = physics_features(img)
            print(f"{name:<10s} | " +
                  " | ".join(f"{feats[n]:>18.5f}" for n in sub_feats))
