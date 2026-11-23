"""3-D optical / sampling features from the 2-D power spectrum of a single image.

All three features are computed from the radial power spectral density (PSD)
of the image, obtained by radially binning |FFT(x)|² after DC removal.  They
target the physical channels a fluorescence microscope's DN vs DC vs identity
degradations act on:

    nyquist_energy_ratio
        Fraction of total spectral energy in the upper 25 % frequency band
        (0.375 – 0.5 cycles/pixel).  Poisson-Gaussian noise raises this ratio;
        Gaussian PSF blur suppresses it — a direct "how noisy vs how blurry"
        indicator.

    radial_spectrum_slope
        Slope of log₁₀(PSD(f)) vs log₁₀(f) fit over the mid-band
        (10 %–90 % of Nyquist).  Natural images have slope ≈ −2; sharper
        content flattens the slope, noise flattens it further, blur steepens
        it.  Together with the Nyquist ratio this disambiguates DN vs DC.

    spectral_centroid
        Energy-weighted mean frequency ∫f·PSD(f) df / ∫PSD(f) df,
        normalized to [0, 1] of Nyquist.  A robust "where is the spectral
        centre of mass" summary — clean images ~0.15–0.25, blurred ~0.05–0.10,
        noisy ~0.35–0.50.  Correlates with the effective PSF cutoff without
        the arbitrary threshold that a bin-crossing feature carries.

Design notes
------------
* Reference-free — takes only the degraded image, ~30 ms per 502×502 CPU.
* Uses the same FFT layout as `phaseB/frc_features.py` (fftshift-centred,
  radial binning) so the features are directly comparable to the FRC family.
* Pre-smooth is *not* applied here — we want to see the raw high-frequency
  content, unlike FRC which uses σ=0.5 pre-smooth for correlation stability.
"""
from __future__ import annotations
from typing import Dict, List

import numpy as np


FEATURE_NAMES: List[str] = [
    "nyquist_energy_ratio",
    "radial_spectrum_slope",
    "spectral_centroid",
]

# Upper band boundaries used by nyquist_energy_ratio (as fraction of Nyquist).
HF_BAND_LO: float = 0.75
# Mid-band used by radial_spectrum_slope (skip DC and the highest bins).
MID_BAND: tuple = (0.10, 0.90)


def _radial_psd(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (freq_centres, radial mean PSD) with DC removed.

    Frequencies are in cycles/pixel ∈ [0, 0.5].  PSD is |FFT|² / N.
    Empty rings are dropped rather than NaN-filled (small-image safety).
    """
    img = image.astype(np.float64)
    img = img - img.mean()                          # kill DC — dominates otherwise

    H, W = img.shape
    F = np.fft.fftshift(np.fft.fft2(img))
    psd = (F.real ** 2 + F.imag ** 2) / (H * W)

    fy = np.fft.fftshift(np.fft.fftfreq(H))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(W))[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)

    n_bins = min(H, W) // 2
    edges = np.linspace(0.0, 0.5, n_bins + 1)
    r_flat = r.ravel()
    psd_flat = psd.ravel()

    f_centres = np.full(n_bins, np.nan, dtype=np.float64)
    psd_rad = np.full(n_bins, np.nan, dtype=np.float64)
    for b in range(n_bins):
        mask = (r_flat >= edges[b]) & (r_flat < edges[b + 1])
        if mask.sum() < 3:
            continue
        f_centres[b] = 0.5 * (edges[b] + edges[b + 1])
        psd_rad[b] = float(psd_flat[mask].mean())

    valid = ~np.isnan(psd_rad)
    return f_centres[valid], psd_rad[valid]


def _nyquist_energy_ratio(f: np.ndarray, psd: np.ndarray,
                          band_lo: float = HF_BAND_LO) -> float:
    """Fraction of ∫PSD(f) df above `band_lo`·Nyquist (Nyquist = 0.5)."""
    if len(f) < 2:
        return 0.0
    thresh = band_lo * 0.5
    total = float(np.trapz(psd, f)) + 1e-30
    mask = f >= thresh
    if mask.sum() < 2:
        # not enough high-band bins — fall back to zero rather than NaN
        return 0.0
    hf = float(np.trapz(psd[mask], f[mask]))
    return hf / total


def _radial_slope(f: np.ndarray, psd: np.ndarray,
                  mid_band: tuple = MID_BAND) -> float:
    """log-log linear-regression slope of PSD over the mid band."""
    if len(f) < 6:
        return 0.0
    lo_frac, hi_frac = mid_band
    lo = max(1, int(lo_frac * len(f)))              # skip DC bin
    hi = min(len(f) - 1, int(hi_frac * len(f)))
    if hi - lo < 4:
        return 0.0
    xx = np.log10(np.clip(f[lo:hi], 1e-6, None))
    yy = np.log10(np.clip(psd[lo:hi], 1e-30, None))
    A = np.vstack([xx, np.ones_like(xx)]).T
    slope, _ = np.linalg.lstsq(A, yy, rcond=None)[0]
    return float(slope)


def _spectral_centroid(f: np.ndarray, psd: np.ndarray) -> float:
    """Energy-weighted mean frequency, normalized to [0, 1] of Nyquist.

    Robust replacement for a threshold-crossing "cutoff" feature — every bin
    contributes proportionally, so radial noise does not force the value
    onto an arbitrary bin.
    """
    n = len(psd)
    if n < 4:
        return 0.0
    # Skip DC bin — it's dominant and already removed via mean-subtraction upstream,
    # but the very first ring can still be large.
    psd_c = psd[1:]
    f_c = f[1:]
    denom = float(psd_c.sum()) + 1e-30
    centroid = float((f_c * psd_c).sum() / denom)
    return centroid / 0.5                              # normalize to [0, 1] of Nyquist


# ── public API ────────────────────────────────────────────────────────────────

def optical_features(image: np.ndarray) -> Dict[str, float]:
    """Return the 3-D optical/sampling feature vector as a dict.

    Parameters
    ----------
    image : (H, W) float array in [0, 1].

    Returns
    -------
    dict with keys FEATURE_NAMES (all Python floats).
    """
    f, psd = _radial_psd(image)
    if len(psd) == 0:
        return {n: 0.0 for n in FEATURE_NAMES}
    return {
        "nyquist_energy_ratio": _nyquist_energy_ratio(f, psd),
        "radial_spectrum_slope": _radial_slope(f, psd),
        "spectral_centroid":    _spectral_centroid(f, psd),
    }


def optical_features_vec(image: np.ndarray) -> np.ndarray:
    """Same as optical_features but returns a (3,) float64 array in FEATURE_NAMES order."""
    d = optical_features(image)
    return np.asarray([d[k] for k in FEATURE_NAMES], dtype=np.float64)


# ── smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from prism.perception.degradation_synth import synthesize_4class

    result = synthesize_4class(1, 0)
    if result is None:
        raise SystemExit("Cell 1 frame 0 not found")

    print(f"{'class':<10s} | " + " | ".join(f"{n:>22s}" for n in FEATURE_NAMES))
    print("-" * (10 + 3 + 25 * len(FEATURE_NAMES)))
    for name, img in result.items():
        feats = optical_features(img)
        print(f"{name:<10s} | " +
              " | ".join(f"{feats[n]:>22.6f}" for n in FEATURE_NAMES))
