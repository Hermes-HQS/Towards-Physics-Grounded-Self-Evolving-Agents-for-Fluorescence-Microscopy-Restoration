"""Reference-free utility scoring for restored microscopy images.

Two-level design per 20260831.md:
  Level 1 — Scientific image metrics (no GT needed at runtime):
      gradient_sharpness, snr_estimate, frc_score,
      intensity_conservation, laplacian_energy, cnr_estimate
  Level 2 — Downstream task proxies (optional, task-specific):
      filament_continuity  (ER / microtubule)
      spot_stability       (smFISH / puncta, requires two augmented views)

All functions accept numpy float32 arrays in [0, 1] OR torch tensors
(B, 1, H, W).  Internal routing normalises the input automatically.

Composite scorer
----------------
UtilityScorer.score(img, ref=None) → float (higher = better)

Weights are chosen to be reasonable for BioSR ER (filamentous structures);
pass custom weights to tune for other biological contexts.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional


# ── helpers ──────────────────────────────────────────────────────────────────

def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().float()
        if x.ndim == 4:          # (B,1,H,W)  → use first image
            x = x[0, 0]
        elif x.ndim == 3:        # (1,H,W)
            x = x[0]
        return x.numpy()
    return np.asarray(x, dtype=np.float32)


# ── Level-1 metrics ───────────────────────────────────────────────────────────

def gradient_sharpness(img) -> float:
    """Mean squared gradient magnitude — higher means sharper / better resolved.

    Proxy for spatial frequency content; correlates well with FRC resolution
    in fluorescence microscopy (Sage et al. 2019).
    """
    a = _to_numpy(img)
    dy = np.diff(a, axis=0)
    dx = np.diff(a, axis=1)
    return float(np.mean(dy ** 2) + np.mean(dx ** 2))


def laplacian_energy(img) -> float:
    """Paper Table 2 φ11: E[(∇² x)²] — mean squared discrete Laplacian.

    Complementary to gradient_sharpness; sensitive to fine-scale ring
    artefacts from aggressive deconvolution.
    """
    a = _to_numpy(img)
    # 3×3 discrete Laplacian
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    from scipy.ndimage import convolve
    lap = convolve(a, k, mode='reflect')
    return float(np.mean(lap ** 2))


def snr_estimate(img, percentile_signal: float = 95.0,
                 percentile_noise: float = 5.0) -> float:
    """Ratio of bright-region mean to dark-region std (a CNR proxy).

    Uses percentile thresholds so it is robust to the bimodal intensity
    distribution typical of fluorescence images (bright structures on a
    dark background).
    """
    a = _to_numpy(img)
    hi = np.percentile(a, percentile_signal)
    lo = np.percentile(a, percentile_noise)
    mask_signal = a >= hi
    mask_noise  = a <= lo
    if mask_signal.sum() == 0 or mask_noise.sum() == 0:
        return 0.0
    sig_mean  = float(a[mask_signal].mean())
    noise_std = float(a[mask_noise].std()) + 1e-6
    return sig_mean / noise_std


def cnr_estimate(img) -> float:
    """Contrast-to-noise ratio: (mean_fg - mean_bg) / std_bg.

    fg = top-10% brightest pixels, bg = bottom-30%.
    """
    a = _to_numpy(img)
    fg_thresh = np.percentile(a, 90)
    bg_thresh = np.percentile(a, 30)
    fg = a[a >= fg_thresh]
    bg = a[a <= bg_thresh]
    if len(fg) == 0 or len(bg) == 0:
        return 0.0
    return float((fg.mean() - bg.mean()) / (bg.std() + 1e-6))


def frc_score(img, n_rings: int = 20) -> float:
    """Simplified Fourier Ring Correlation score (no GT).

    Splits the image into two independent half-images (odd/even rows), then
    computes FRC between them.  Returns the mean correlation over the inner
    half of spatial frequencies — a proxy for information content / resolution.

    True FRC (Nieuwenhuizen 2013) requires two independent acquisitions;
    this split-image version underestimates true FRC but is stable and
    reference-free.  Normalise to [0, 1]: 1 = perfectly correlated (sharp),
    0 = uncorrelated (noise).
    """
    a = _to_numpy(img)
    h1 = a[0::2, :]    # even rows
    h2 = a[1::2, :]    # odd rows
    # pad to same shape
    min_h = min(h1.shape[0], h2.shape[0])
    h1, h2 = h1[:min_h, :], h2[:min_h, :]
    F1 = np.fft.fftshift(np.fft.fft2(h1))
    F2 = np.fft.fftshift(np.fft.fft2(h2))
    H, W = F1.shape
    cy, cx = H // 2, W // 2
    max_r = min(cy, cx)
    ring_step = max_r // n_rings
    if ring_step == 0:
        return 0.0
    correlations = []
    for i in range(1, n_rings + 1):
        r0 = (i - 1) * ring_step
        r1 = i * ring_step
        ys, xs = np.ogrid[-cy:H - cy, -cx:W - cx]
        r = np.sqrt(ys**2 + xs**2)
        mask = (r >= r0) & (r < r1)
        if mask.sum() == 0:
            continue
        f1 = F1[mask]; f2 = F2[mask]
        num = np.abs(np.sum(f1 * np.conj(f2)))
        den = np.sqrt(np.sum(np.abs(f1)**2) * np.sum(np.abs(f2)**2)) + 1e-10
        correlations.append(float(num / den))
    # use inner half (low-to-mid frequencies) — exclude the outermost rings
    # where noise dominates
    inner = correlations[:len(correlations) // 2]
    return float(np.mean(inner)) if inner else 0.0


def intensity_conservation(img, ref) -> float:
    """Penalty for large mean-intensity shift relative to the input.

    Returns a score in [0, 1]: 1 = perfectly conserved, 0 = total mismatch.
    Penalises aggressive brightening / darkening artefacts.
    """
    a = _to_numpy(img)
    b = _to_numpy(ref)
    rel_shift = abs(a.mean() - b.mean()) / (b.mean() + 1e-6)
    return float(np.exp(-5.0 * rel_shift))   # soft penalty, ~0 at rel_shift ≥ 0.6


# ── Level-2 downstream proxies ────────────────────────────────────────────────

def filament_continuity(img, threshold_percentile: float = 80.0) -> float:
    """Proxy for ER / microtubule network continuity (no GT).

    Thresholds the image at the given percentile, skeletonises, then measures
    the fraction of skeleton pixels that belong to the largest connected
    component.  A well-restored ER network has high continuity (large
    connected skeletons); over-smoothed or noisy images fragment.

    Requires: scikit-image.
    """
    try:
        from skimage.morphology import skeletonize, label
    except ImportError:
        return 0.5   # neutral fallback if skimage unavailable

    a = _to_numpy(img)
    thresh = np.percentile(a, threshold_percentile)
    binary = (a >= thresh).astype(np.uint8)
    skel = skeletonize(binary)
    if skel.sum() == 0:
        return 0.0
    labeled = label(skel)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0   # ignore background
    largest = int(counts.max())
    return float(largest / skel.sum())


def spot_stability(img_a, img_b,
                   min_distance: int = 3,
                   threshold_percentile: float = 95.0) -> float:
    """Spot-detection consistency between two augmented views.

    Pass two independently augmented versions of the same restored image;
    returns IoU between detected spot sets.  Higher = more stable detections.

    Useful for smFISH / puncta detection downstream tasks.
    Requires: scipy.
    """
    try:
        from scipy.ndimage import label as nd_label, maximum_filter
    except ImportError:
        return 0.5

    def detect_spots(arr):
        thresh = np.percentile(arr, threshold_percentile)
        local_max = maximum_filter(arr, size=min_distance * 2 + 1)
        return set(zip(*np.where((arr == local_max) & (arr >= thresh))))

    a, b = _to_numpy(img_a), _to_numpy(img_b)
    sa, sb = detect_spots(a), detect_spots(b)
    if len(sa) == 0 and len(sb) == 0:
        return 1.0
    intersection = len(sa & sb)
    union = len(sa | sb)
    return float(intersection / union) if union > 0 else 0.0


# ── Composite scorer ──────────────────────────────────────────────────────────

_DEFAULT_WEIGHTS = {
    "gradient_sharpness":     0.35,
    "cnr_estimate":           0.25,
    "frc_score":              0.20,
    "intensity_conservation": 0.10,
    "laplacian_penalty":      0.10,   # negative weight applied inside
}


class UtilityScorer:
    """Composite reference-free utility scorer for restored microscopy images.

    Usage
    -----
    scorer = UtilityScorer()
    score  = scorer.score(restored_img, ref=degraded_input)  # float, ↑ better

    score_all(imgs: dict[name → img], ref) → dict[name → float]
        For comparing a menu of candidate policies.

    Weights
    -------
    Default weights are tuned for BioSR ER (filamentous structures).
    Pass custom weights dict to override individual terms.

    Optional downstream terms
    -------------------------
    set use_filament_continuity=True for ER / microtubule datasets.
    set use_spot_stability=True      for smFISH / puncta datasets.
    """

    def __init__(self,
                 weights: Optional[dict] = None,
                 use_filament_continuity: bool = False,
                 use_spot_stability: bool = False,
                 filament_threshold_pct: float = 80.0,
                 ):
        self.w = {**_DEFAULT_WEIGHTS, **(weights or {})}
        self.use_filament = use_filament_continuity
        self.use_spot = use_spot_stability
        self.fil_thresh = filament_threshold_pct

    def score(self, img, ref=None) -> float:
        """Compute composite utility score.  `ref` = the degraded input (for
        intensity_conservation); if None, that term is skipped."""
        s = 0.0
        total_w = 0.0

        # sharpness terms
        gs = gradient_sharpness(img)
        # normalise to a ~[0,1] range empirically (typical values 1e-5 → 5e-3)
        gs_norm = float(np.clip(gs / 5e-3, 0, 1))
        s       += self.w["gradient_sharpness"] * gs_norm
        total_w += self.w["gradient_sharpness"]

        cnr = cnr_estimate(img)
        cnr_norm = float(np.clip(cnr / 20.0, 0, 1))  # typical max ~20 in fluorescence
        s       += self.w["cnr_estimate"] * cnr_norm
        total_w += self.w["cnr_estimate"]

        frc = frc_score(img)
        s       += self.w["frc_score"] * float(np.clip(frc, 0, 1))
        total_w += self.w["frc_score"]

        # Laplacian penalty: high Laplacian energy → ringing → subtract
        lap = laplacian_energy(img)
        lap_norm = float(np.clip(lap / 1e-3, 0, 1))
        s       += self.w["laplacian_penalty"] * (1.0 - lap_norm)
        total_w += self.w["laplacian_penalty"]

        if ref is not None:
            ic = intensity_conservation(img, ref)
            s       += self.w["intensity_conservation"] * ic
            total_w += self.w["intensity_conservation"]

        # optional downstream terms (unweighted additions, normalised to ≤0.2 each)
        if self.use_filament:
            fc = filament_continuity(img, self.fil_thresh)
            s       += 0.20 * fc
            total_w += 0.20

        return float(s / total_w) if total_w > 0 else 0.0

    def score_all(self, imgs: dict, ref=None) -> dict:
        """Score a menu of candidate outputs.

        Args:
            imgs:  {pipeline_name: restored_image}
            ref:   degraded input (shared reference for all candidates)
        Returns:
            {pipeline_name: score}   — sorted descending by score
        """
        scores = {name: self.score(img, ref) for name, img in imgs.items()}
        return dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True))


# ── quick smoke test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    clean  = rng.random((256, 256), dtype=np.float32)
    noisy  = np.clip(clean + rng.normal(0, 0.1, clean.shape), 0, 1).astype(np.float32)

    scorer = UtilityScorer(use_filament_continuity=True)
    print("clean :", scorer.score(clean,  ref=noisy))
    print("noisy :", scorer.score(noisy,  ref=noisy))
    print("zeros :", scorer.score(np.zeros_like(clean), ref=noisy))

    imgs = {"clean": clean, "noisy": noisy, "zeros": np.zeros_like(clean)}
    ranked = scorer.score_all(imgs, ref=noisy)
    print("\nRanked:", ranked)
