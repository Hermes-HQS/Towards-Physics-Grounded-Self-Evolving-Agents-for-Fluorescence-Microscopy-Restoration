"""8-D reference-free structural feature vector for degradation classification.

Fork of `compute_frc_score` (phaseB/frc_validation.py) that computes the same
even/odd-row de-interlaced radial FRC curve but exposes multiple summary
statistics of it, plus a lightweight decorrelation-resolution proxy, plus two
classical sharpness metrics reused from phaseB/utility_scorer.

The 8 features
--------------
FRC-derived (5):
    frc_auc         area under FRC curve (positive lobes only)  — the phaseA scalar
    frc_cutoff_half first freq. where FRC drops below 0.5   (→ 0.5 if never)
    frc_cutoff_bit  first freq. where FRC drops below 0.14  (1-bit threshold)
    frc_hf_slope    linear slope of the top-40 % frequency bins  (how fast the tail collapses)
    frc_mid_energy  ∫FRC over the middle third of the frequency range

Decorrelation proxy (1):
    decorr_sigma    smallest σ_lp s.t.  corr(img, blur(img, σ_lp)) < 0.9
                    (a lightweight substitute for Descloux 2019; measures the LP
                     scale at which the image loses 10 % of its own structure)

Classical sharpness (2, reused unchanged):
    gradient_sharp  utility_scorer.gradient_sharpness  — mean squared gradient
    laplacian_e     utility_scorer.laplacian_energy    — mean squared Laplacian

Design notes
------------
* Uses the same pre-smooth (σ=0.5) as compute_frc_score so the FRC branch is
  strictly a superset of what the phaseA scalar sees — comparability with the
  stress-test result is preserved.
* Decorr sweep uses a coarse σ grid; we linearly interpolate the crossing so
  the feature is continuous, not stepped.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# reuse the two classical sharpness measures verbatim
from prism.perception.utility_scorer import gradient_sharpness, laplacian_energy   # noqa: E402

FEATURE_NAMES: List[str] = [
    "frc_auc",
    "frc_cutoff_half",
    "frc_cutoff_bit",
    "frc_hf_slope",
    "frc_mid_energy",
    "decorr_sigma",
    "gradient_sharp",
    "laplacian_e",
]

# defaults kept in sync with compute_frc_score for comparability
PRE_SMOOTH_SIGMA: float = 0.5

# decorrelation sweep — coarse but covers 0.3 → 6 px well
DECORR_SIGMAS: Sequence[float] = (0.3, 0.5, 0.8, 1.2, 1.8, 2.6, 3.6, 5.0, 7.0)
DECORR_TARGET: float = 0.9


# ── FRC curve extraction (identical maths to compute_frc_score) ───────────────

def _frc_curve(image: np.ndarray, pre_smooth: float = PRE_SMOOTH_SIGMA
              ) -> tuple[np.ndarray, np.ndarray]:
    """Return (freq_centres, FRC values) with NaN for empty rings."""
    img = image.astype(np.float64)
    if pre_smooth > 0:
        img = gaussian_filter(img, sigma=pre_smooth)

    H, W = img.shape
    xa = np.zeros((H, W), dtype=np.float64)
    xb = np.zeros((H, W), dtype=np.float64)
    xa[0::2, :] = img[0::2, :]
    xb[1::2, :] = img[1::2, :]

    Xa = np.fft.fftshift(np.fft.fft2(xa))
    Xb = np.fft.fftshift(np.fft.fft2(xb))

    fy = np.fft.fftshift(np.fft.fftfreq(H))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(W))[None, :]
    r  = np.sqrt(fx**2 + fy**2)

    n_bins = min(H, W) // 2
    edges  = np.linspace(0.0, 0.5, n_bins + 1)
    r_flat = r.ravel()
    Xa_f, Xb_f = Xa.ravel(), Xb.ravel()

    f_centres = np.full(n_bins, np.nan)
    frc_curve = np.full(n_bins, np.nan)
    for b in range(n_bins):
        mask = (r_flat >= edges[b]) & (r_flat < edges[b + 1])
        if mask.sum() < 3:
            continue
        Fa, Fb = Xa_f[mask], Xb_f[mask]
        num = np.real(np.sum(Fa * np.conj(Fb)))
        den = np.sqrt(np.sum(np.abs(Fa) ** 2) * np.sum(np.abs(Fb) ** 2)) + 1e-30
        f_centres[b] = 0.5 * (edges[b] + edges[b + 1])
        frc_curve[b] = num / den

    valid = ~np.isnan(frc_curve)
    return f_centres[valid], frc_curve[valid]


# ── individual summaries of the FRC curve ─────────────────────────────────────

def _first_below(f: np.ndarray, y: np.ndarray, threshold: float) -> float:
    """Interpolated frequency at which y first drops below `threshold`.

    Returns Nyquist (0.5) if the curve never crosses.  Linear interpolation
    between the last-above and first-below bin so the feature is continuous.
    """
    for i in range(len(y)):
        if y[i] < threshold:
            if i == 0:
                return float(f[0])
            y0, y1 = y[i - 1], y[i]
            f0, f1 = f[i - 1], f[i]
            if y0 == y1:
                return float(f0)
            t = (threshold - y0) / (y1 - y0)
            return float(f0 + t * (f1 - f0))
    return 0.5


def _hf_slope(f: np.ndarray, y: np.ndarray, top_frac: float = 0.4) -> float:
    """Linear regression slope of log(max(y, ε)) vs f over the top `top_frac` bins."""
    n = len(f)
    if n < 4:
        return 0.0
    k = max(2, int(round(n * top_frac)))
    ff = f[-k:]
    yy = np.log(np.clip(y[-k:], 1e-6, None))
    a = np.vstack([ff, np.ones_like(ff)]).T
    slope, _ = np.linalg.lstsq(a, yy, rcond=None)[0]
    return float(slope)


def _mid_energy(f: np.ndarray, y: np.ndarray) -> float:
    """Integrate positive-lobe FRC over the middle third of the frequency range."""
    n = len(f)
    if n < 3:
        return 0.0
    lo, hi = n // 3, (2 * n) // 3
    if hi - lo < 2:
        return 0.0
    return float(np.trapz(np.clip(y[lo:hi], 0.0, None), f[lo:hi]))


# ── decorrelation-resolution proxy ────────────────────────────────────────────

def _decorr_sigma(image: np.ndarray,
                  sigmas: Sequence[float] = DECORR_SIGMAS,
                  target: float = DECORR_TARGET) -> float:
    """Smallest σ_lp such that pearson(img, blur(img, σ_lp)) < `target`.

    Lightweight proxy for Descloux 2019 image decorrelation analysis:
    a sharp image loses self-similarity quickly under low-pass filtering,
    so the σ_lp at which correlation drops below 0.9 is a good structural
    resolution estimate.  Returned as a linearly-interpolated crossing.
    """
    a = image.astype(np.float64)
    a = a - a.mean()
    denom_a = np.sqrt(np.sum(a * a)) + 1e-30
    corrs = []
    for s in sigmas:
        b = gaussian_filter(image.astype(np.float64), sigma=s)
        b = b - b.mean()
        denom_b = np.sqrt(np.sum(b * b)) + 1e-30
        corrs.append(float(np.sum(a * b) / (denom_a * denom_b)))
    corrs = np.asarray(corrs, dtype=np.float64)
    ss    = np.asarray(sigmas, dtype=np.float64)

    for i in range(len(corrs)):
        if corrs[i] < target:
            if i == 0:
                return float(ss[0])
            c0, c1 = corrs[i - 1], corrs[i]
            s0, s1 = ss[i - 1],    ss[i]
            if c0 == c1:
                return float(s0)
            t = (target - c0) / (c1 - c0)
            return float(s0 + t * (s1 - s0))
    return float(ss[-1])                                  # never crossed → max σ


# ── public API ────────────────────────────────────────────────────────────────

def frc_features(image: np.ndarray) -> Dict[str, float]:
    """Return the 8-D reference-free feature vector as a dict.

    Parameters
    ----------
    image : (H, W) float array in [0, 1].

    Returns
    -------
    dict with keys FEATURE_NAMES (all Python floats, safe for CSV/JSON).
    """
    f, y = _frc_curve(image)
    if len(y) == 0:
        # degenerate image → zero everything
        return {name: 0.0 for name in FEATURE_NAMES}

    y_pos = np.clip(y, 0.0, None)
    auc   = float(np.trapz(y_pos, f)) if len(f) > 1 else float(y_pos[0])

    return {
        "frc_auc":         auc,
        "frc_cutoff_half": _first_below(f, y, 0.5),
        "frc_cutoff_bit":  _first_below(f, y, 0.14),
        "frc_hf_slope":    _hf_slope(f, y_pos),
        "frc_mid_energy":  _mid_energy(f, y),
        "decorr_sigma":    _decorr_sigma(image),
        "gradient_sharp":  gradient_sharpness(image),
        "laplacian_e":     laplacian_energy(image),
    }


def frc_features_vec(image: np.ndarray) -> np.ndarray:
    """Same as frc_features but returns an (8,) float64 array in FEATURE_NAMES order."""
    d = frc_features(image)
    return np.asarray([d[k] for k in FEATURE_NAMES], dtype=np.float64)


# ── smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from prism.perception.degradation_synth import synthesize_4class

    result = synthesize_4class(1, 0)
    if result is None:
        raise SystemExit("Cell 1 frame 0 not found")

    print(f"{'class':<10s} | " + " | ".join(f"{n:>14s}" for n in FEATURE_NAMES))
    print("-" * (10 + 3 + 17 * len(FEATURE_NAMES)))
    for name, img in result.items():
        feats = frc_features(img)
        print(f"{name:<10s} | " +
              " | ".join(f"{feats[n]:>14.6f}" for n in FEATURE_NAMES))
