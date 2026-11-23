"""Degradation synthesis — dataset- and task-agnostic.

A clean frame plus a set of degradation operators produces a controlled,
paired benchmark: every class is generated from the *same* clean base, so the
classes differ only by the operator applied.  Nothing here is tied to a
particular dataset or to one task; the BioSR helpers at the bottom are a thin
adapter used by this bundle's self-tests.

Operators
---------
    blur(sigma)          Gaussian PSF   → defocus / aberration (DC)
    poisson_gaussian()   photon shot + read noise → sensor noise (DN)
    downsample(factor)   reduced spatial bandwidth, original grid restored (SR)
    identity             untouched clean frame → STOP / negative class

Task classes are ordinary compositions of those operators, so all four branches
of the action space (DN, DC, SR, DN+DC) are representable:

    identity   =  identity
    DN         =  poisson_gaussian(clean)
    DC         =  blur(clean, σ)
    SR         =  downsample(clean, f)
    DN+DC      =  poisson_gaussian(blur(clean, σ))
    DN+DC+SR   =  downsample(poisson_gaussian(blur(clean, σ)), f)

The physical order is blur → noise → downsample: the PSF blurs the signal, the
sensor adds noise, and the acquisition grid samples what the optics passed.
Synthesis defaults (σ=1.5, λ=50 photons/px, σ_read=3 counts, f=4) are the values
used when producing the validation split of this bundle; pass your own to
`degradation_operators()` for a different regime.

Poisson noise is genuinely Poisson (np.random.poisson), not a Gaussian
approximation — the perception-side features are meant to pick up the shot-noise
fingerprint, and a Gaussian approximation would remove it.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.transform import resize

# ── default degradation parameters ────────────────────────────────────────────
BLUR_SIGMA:   float = 1.5   # Gaussian PSF σ (px), DC / DN+DC operators
POISSON_LAM:  float = 50.0  # photons per unit flux — smaller = more shot noise
READ_SIGMA:   float = 3.0   # Gaussian read noise, in photon-count units
DS_FACTOR:    int   = 4     # SR downsampling factor (also the SR branch's DS_FACTOR)


# ── normalization ─────────────────────────────────────────────────────────────

def norm01(x: np.ndarray) -> np.ndarray:
    """Per-image [1st, 99.9th] percentile normalization to [0,1] float32.

    Percentile rather than min/max so a single hot pixel does not compress the
    dynamic range; applied to every synthesized class so they share a scale.
    """
    lo = np.percentile(x, 1.0)
    hi = np.percentile(x, 99.9)
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _norm01(x: np.ndarray) -> np.ndarray:   # backwards-compatible alias
    return norm01(x)


# ── operators ─────────────────────────────────────────────────────────────────

def apply_blur(x: np.ndarray, sigma: float = BLUR_SIGMA) -> np.ndarray:
    """Isotropic Gaussian blur.  x: (H,W) or (H,W,C)."""
    if sigma is None or sigma <= 0:
        return x.astype(np.float32).copy()
    return gaussian_filter(x, sigma=sigma, mode="reflect").astype(np.float32)


def add_poisson_gaussian(x: np.ndarray,
                         lam: float = POISSON_LAM,
                         read_sigma: float = READ_SIGMA,
                         rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Photon shot + read noise, re-normalized to [0,1].

    Model:  n = Poisson(x · λ) + N(0, σ_read²)
    x ∈ [0,1] is a normalized flux; λ scales it to a photon count (Poisson mean);
    σ_read is Gaussian read noise in the same photon-count units.
    """
    if rng is None:
        rng = np.random.default_rng()
    scaled = np.clip(x, 0.0, None) * lam
    shot   = rng.poisson(scaled).astype(np.float32)
    read   = rng.normal(0.0, read_sigma, size=x.shape).astype(np.float32)
    return norm01(shot + read)


def apply_downsample(x: np.ndarray, factor: int = DS_FACTOR) -> np.ndarray:
    """Reduce spatial bandwidth by `factor`, then restore the original grid.

    Block-average down to (H/f, W/f) and bicubic-upsample back, so the returned
    image has the input's shape but the information content of a `factor`-times
    smaller acquisition — the SR branch's input.  factor ≤ 1 is a no-op.
    """
    if factor is None or int(factor) <= 1:
        return x.astype(np.float32).copy()
    f = int(factor)
    H, W = x.shape[:2]
    lo = resize(x, (max(H // f, 1), max(W // f, 1)),
                order=1, anti_aliasing=True, preserve_range=True)
    up = resize(lo, (H, W), order=3, anti_aliasing=True, preserve_range=True)
    return np.clip(up, 0.0, 1.0).astype(np.float32)


# ── task → composition of operators ───────────────────────────────────────────

Operator = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def identity(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return x.astype(np.float32).copy()


def dn(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return add_poisson_gaussian(x, rng=rng)


def dc(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return apply_blur(x, sigma=BLUR_SIGMA)


def sr(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return apply_downsample(x, factor=DS_FACTOR)


def dn_dc(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return add_poisson_gaussian(apply_blur(x, sigma=BLUR_SIGMA), rng=rng)


def dn_dc_sr(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return apply_downsample(add_poisson_gaussian(apply_blur(x, sigma=BLUR_SIGMA),
                                                 rng=rng), factor=DS_FACTOR)


DEGRADATIONS: Dict[str, Operator] = {
    "identity": identity,
    "DN":       dn,
    "DC":       dc,
    "SR":       sr,
    "DN+DC":    dn_dc,
    "DN+DC+SR": dn_dc_sr,
}


def degradation_operators(names: Sequence[str]) -> List[Operator]:
    """Resolve class names to callables; unknown names raise KeyError early."""
    return [DEGRADATIONS[n] for n in names]


def synthesize(clean: np.ndarray,
               classes: Sequence[str] = ("identity", "DN", "DC", "SR", "DN+DC"),
               *,
               seed: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Apply each named degradation to `clean`; returns {class: image}.

    All classes come from the same base frame, so a classifier can only succeed
    by reading the degradation signature.  `clean` is expected in [0,1]; use
    `norm01` first if it is not.
    """
    clean = clean.astype(np.float32)
    rng = np.random.default_rng(seed)
    return {name: DEGRADATIONS[name](clean, rng) for name in classes}


# ── generic loading ───────────────────────────────────────────────────────────

IMAGE_SUFFIXES = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".npy"}


def load_frame(path: str | Path) -> np.ndarray:
    """Load one frame from .npy / .png / .tif / … and normalize to [0,1] float32.

    Multi-page TIFFs take the first page; RGB(A) is reduced by luminance.
    """
    p = Path(path)
    if p.suffix.lower() == ".npy":
        x = np.load(p)
    else:
        from skimage.io import imread
        x = imread(str(p))
    x = np.asarray(x, dtype=np.float32)
    while x.ndim > 2:
        x = x[0]                                   # stack / pages / channel
    return norm01(x)


# ── BioSR adapter (used by the self-tests in this bundle) ─────────────────────

BIOSR_ROOT = Path(os.environ.get("PRISM_BIOSR_ROOT", "Datasets/ER_full/ER"))
CLEAN_LEVEL = 6      # RawGTSIMData_level_06 is the highest-SNR paired file


def _open_mrc(path: Path) -> np.ndarray:
    import mrcfile
    with mrcfile.open(str(path), permissive=True) as m:
        return m.data.copy().astype(np.float32)


def load_clean_stack(cell: int, level: int = CLEAN_LEVEL) -> Optional[np.ndarray]:
    """Return the (n_frames, H, W) RawGTSIMData stack for one BioSR cell.

    Returns None if the file is missing so callers can skip gracefully.
    """
    p = (BIOSR_ROOT / f"Cell_{cell:03d}" / "RawGTSIMData"
         / f"RawGTSIMData_level_{level:02d}.mrc")
    if not p.exists():
        return None
    stack = _open_mrc(p)
    if stack.ndim != 3 or stack.shape[0] < 1:
        return None
    return stack


def sample_clean(cell: int, frame: int, level: int = CLEAN_LEVEL) -> Optional[np.ndarray]:
    """Return one clean float32 frame in [0,1], or None if missing."""
    stack = load_clean_stack(cell, level=level)
    if stack is None or frame >= stack.shape[0]:
        return None
    return norm01(stack[frame])


def synthesize_4class(cell: int, frame: int,
                      *,
                      blur_sigma: float = BLUR_SIGMA,
                      lam: float = POISSON_LAM,
                      read_sigma: float = READ_SIGMA,
                      seed: Optional[int] = None) -> Optional[Dict[str, np.ndarray]]:
    """BioSR convenience wrapper: {identity, DN, DC, DN+DC} for one frame.

    Kept for the self-tests in this bundle; the generic entry point is
    `synthesize()`.  Returns None if the cell/frame is missing.
    """
    clean = sample_clean(cell, frame)
    if clean is None:
        return None
    if seed is None:
        seed = (cell * 1_009 + frame) & 0x7FFFFFFF
    rng = np.random.default_rng(seed)
    blurred = apply_blur(clean, sigma=blur_sigma)
    return {
        "identity": clean,
        "DN":       add_poisson_gaussian(clean,   lam=lam, read_sigma=read_sigma, rng=rng),
        "DC":       blurred,
        "DN+DC":    add_poisson_gaussian(blurred, lam=lam, read_sigma=read_sigma, rng=rng),
    }


TRAIN_CELLS: List[int] = list(range(1,  56))    # Cell 1-55  (1980 samples)
TEST_CELLS:  List[int] = list(range(56, 69))    # Cell 56-68 (468 samples)


def enumerate_samples(cells: List[int], frames_per_cell: int = 9) -> List[tuple]:
    """List (cell, frame) pairs whose RawGTSIMData file exists."""
    out = []
    for c in cells:
        stack = load_clean_stack(c)
        if stack is None:
            continue
        for f in range(min(frames_per_cell, stack.shape[0])):
            out.append((c, f))
    return out


# ── smoke self-test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=False)
    src.add_argument("--image", type=str, help="any image file (.png/.tif/.npy)")
    src.add_argument("--cell",  type=int, default=1, help="BioSR cell index")
    ap.add_argument("--frame", type=int, default=0)
    args = ap.parse_args()

    if args.image:
        clean, tag = load_frame(args.image), args.image
    else:
        clean, tag = sample_clean(args.cell, args.frame), f"cell {args.cell} frame {args.frame}"
    if clean is None:
        print(f"{tag}: NOT FOUND"); raise SystemExit(1)

    result = synthesize(clean, seed=0)
    print(f"{tag}  {clean.shape} → {len(result)} classes")
    print(f"{'class':<10s}  {'min':>6s}  {'max':>6s}  {'mean':>6s}  {'std':>6s}")
    for name, img in result.items():
        print(f"{name:<10s}  {img.min():>6.3f}  {img.max():>6.3f}  "
              f"{img.mean():>6.3f}  {img.std():>6.3f}")
