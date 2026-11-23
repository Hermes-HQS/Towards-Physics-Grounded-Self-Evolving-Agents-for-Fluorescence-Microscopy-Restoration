"""Single-image Poisson-Gaussian noise parameter estimator.

Reference: Foi et al. 2008 "Practical Poissonian-Gaussian noise modeling and
fitting for single-image raw-data" (TIP), simplified for microscopy use case.

Model
-----
    var(x_pixel | signal μ) = a · μ + b

    where:
        a = Poisson gain (shot noise coefficient)  [photons^-1 in normalized units]
        b = Gaussian read noise variance           [same units^2 as x]

    σ_at_intensity(μ) = sqrt(a·μ + b)

Estimation
----------
1. Divide image into overlapping patches (default 8×8, stride 4).
2. For each patch: compute local mean μ_i and local variance σ²_i.
3. Reject patches with high gradient (edges/texture) — keep only "flat" patches
   where the observed local variance is dominated by noise, not structure.
4. Fit a robust linear regression:  σ²_i ≈ a · μ_i + b
   (using RANSAC-style trimming to reject outliers from residual structure).
5. Return (a, b) plus a global σ_mean = mean over patches of sqrt(a·μ_i + b).

Bootstrap stability (Efron 2020)
--------------------------------
Optionally resample the retained flat patches with replacement, refit (a, b)
``n_bootstrap`` times (default engineering start: 100), and report the sampling
distribution / percentile intervals.  This measures how sensitive the point
estimate is to which flat patches were kept — i.e. parameter-estimation
stability — rather than only returning a single (â, b̂).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class NoiseParameters:
    """Estimated Poisson-Gaussian noise parameters for one image."""
    a:            float     # Poisson gain (variance-per-photon slope)
    b:            float     # Gaussian read noise variance (intercept)
    sigma_mean:   float     # Mean sigma over the image = sqrt(mean(a·μ + b))
    r2:           float     # Coefficient of determination of the linear fit
    n_patches:    int       # Number of flat patches used
    intensity_range: tuple  # (min_μ, max_μ) of the retained patches

    # Optional bootstrap summary (filled when n_bootstrap > 0)
    a_std:        Optional[float] = None
    b_std:        Optional[float] = None
    a_ci:         Optional[Tuple[float, float]] = None   # percentile interval
    b_ci:         Optional[Tuple[float, float]] = None
    a_samples:    Optional[np.ndarray] = field(default=None, repr=False)
    b_samples:    Optional[np.ndarray] = field(default=None, repr=False)
    n_bootstrap:  int = 0
    # Scale-free instability: mean of relative CI half-widths for (a, b).
    # 0 = perfectly stable across resamples; larger = more sampling-sensitive.
    bootstrap_instability: Optional[float] = None

    def sigma_at(self, mu: np.ndarray) -> np.ndarray:
        """Return the noise sigma predicted at intensity level mu."""
        return np.sqrt(np.maximum(self.a * mu + self.b, 1e-12))

    @property
    def bootstrap_stability(self) -> Optional[float]:
        """Map instability → (0, 1]: higher means more stable estimates."""
        if self.bootstrap_instability is None:
            return None
        return float(1.0 / (1.0 + self.bootstrap_instability))

    def __repr__(self) -> str:
        base = (f"NoiseParameters(a={self.a:.5f}, b={self.b:.5f}, "
                f"σ_mean={self.sigma_mean:.5f}, R²={self.r2:.3f}, "
                f"n_patches={self.n_patches}")
        if self.n_bootstrap > 0 and self.a_ci is not None:
            base += (f", boot={self.n_bootstrap}, "
                     f"a_ci=[{self.a_ci[0]:.5f},{self.a_ci[1]:.5f}], "
                     f"b_ci=[{self.b_ci[0]:.5f},{self.b_ci[1]:.5f}], "
                     f"instab={self.bootstrap_instability:.3f}")
        return base + ")"


def _collect_flat_patch_stats(
    img: np.ndarray,
    patch_size:   int   = 8,
    stride:       int   = 4,
    gradient_pct: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (mu_flat, var_flat, mus_all, vars_all) for flat / all patches."""
    x = np.asarray(img, dtype=np.float64)
    H, W = x.shape
    P = patch_size

    ys = list(range(0, H - P + 1, stride))
    xs = list(range(0, W - P + 1, stride))
    n = len(ys) * len(xs)

    mus   = np.zeros(n, dtype=np.float64)
    vars_ = np.zeros(n, dtype=np.float64)
    grads = np.zeros(n, dtype=np.float64)

    k = 0
    for y0 in ys:
        for x0 in xs:
            p = x[y0:y0 + P, x0:x0 + P]
            mus[k] = p.mean()
            vars_[k] = p.var()
            dy = np.diff(p, axis=0)
            dx = np.diff(p, axis=1)
            grads[k] = np.sqrt(np.mean(dy ** 2) + np.mean(dx ** 2))
            k += 1

    grad_thresh = np.percentile(grads, gradient_pct)
    flat_mask = grads <= grad_thresh
    return mus[flat_mask], vars_[flat_mask], mus, vars_


def _relative_ci_halfwidth(lo: float, hi: float, point: float, eps: float = 1e-8) -> float:
    """(hi - lo) / (2 * max(|point|, eps)) — scale-free CI half-width."""
    return float((hi - lo) / (2.0 * max(abs(point), eps)))


def _bootstrap_fit_distribution(
    mu_flat: np.ndarray,
    var_flat: np.ndarray,
    n_bootstrap: int,
    ci: float,
    rng: np.random.Generator,
    max_iter: int = 3,
    trim_pct: float = 15.0,
) -> dict:
    """Resample flat patches with replacement; return a/b sample stats."""
    n = len(mu_flat)
    a_s = np.empty(n_bootstrap, dtype=np.float64)
    b_s = np.empty(n_bootstrap, dtype=np.float64)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        a_i, b_i, _ = _robust_linfit(
            mu_flat[idx], var_flat[idx], max_iter=max_iter, trim_pct=trim_pct
        )
        a_s[i] = max(float(a_i), 0.0)
        b_s[i] = max(float(b_i), 1e-8)

    alpha = (1.0 - ci) / 2.0
    q_lo, q_hi = 100.0 * alpha, 100.0 * (1.0 - alpha)
    a_ci = (float(np.percentile(a_s, q_lo)), float(np.percentile(a_s, q_hi)))
    b_ci = (float(np.percentile(b_s, q_lo)), float(np.percentile(b_s, q_hi)))
    return {
        "a_samples": a_s,
        "b_samples": b_s,
        "a_std": float(a_s.std(ddof=1)) if n_bootstrap > 1 else 0.0,
        "b_std": float(b_s.std(ddof=1)) if n_bootstrap > 1 else 0.0,
        "a_ci": a_ci,
        "b_ci": b_ci,
    }


def estimate_noise_params(
    img: np.ndarray,
    patch_size:   int   = 8,
    stride:       int   = 4,
    gradient_pct: float = 30.0,       # keep the flattest 30% of patches
    min_patches:  int   = 32,
    n_bootstrap:  int   = 0,          # 0 = point estimate only; 100 = eng. start
    ci:           float = 0.95,       # percentile interval level for bootstrap
    seed:         int   = 0,
    return_samples: bool = False,     # keep full a/b bootstrap vectors
) -> NoiseParameters:
    """Estimate Poisson-Gaussian noise parameters from a single image.

    Parameters
    ----------
    img : (H, W) float32 in [0, 1]
        Input image with real (unknown) noise.
    patch_size : int
        Patch side length used for local mean/variance estimation.
    stride : int
        Step between patch top-left corners.
    gradient_pct : float
        Percentile of patch gradient below which patches are kept as "flat".
        Default 30 = keep the flattest 30%.
    min_patches : int
        Minimum number of flat patches required for the linear fit.
        If fewer are available, falls back to a constant-variance estimate
        (Gaussian-only, a=0).
    n_bootstrap : int
        Number of with-replacement resamples of flat patches used to assess
        (a, b) stability.  0 disables bootstrap (legacy point estimate).
        100 is the recommended engineering starting point.
    ci : float
        Nominal coverage of the percentile interval reported for (a, b).
    seed : int
        RNG seed for bootstrap resampling (reproducible).
    return_samples : bool
        If True, attach the full bootstrap vectors to ``NoiseParameters``.

    Returns
    -------
    NoiseParameters
    """
    x = np.asarray(img, dtype=np.float64)
    H, W = x.shape
    P = patch_size

    if H < P or W < P:
        return NoiseParameters(
            a=0.0, b=float(x.var()),
            sigma_mean=float(x.std()),
            r2=0.0, n_patches=0,
            intensity_range=(float(x.min()), float(x.max())),
        )

    mu_flat, var_flat, mus, vars_ = _collect_flat_patch_stats(
        x, patch_size=P, stride=stride, gradient_pct=gradient_pct
    )

    if len(mu_flat) < min_patches:
        var_all = float(np.median(vars_))
        return NoiseParameters(
            a=0.0, b=var_all,
            sigma_mean=float(np.sqrt(var_all)),
            r2=0.0, n_patches=len(mu_flat),
            intensity_range=(float(mus.min()), float(mus.max())),
        )

    a, b, r2 = _robust_linfit(mu_flat, var_flat, max_iter=3, trim_pct=15.0)
    a = max(a, 0.0)
    b = max(b, 1e-8)
    sigma_mean = float(np.sqrt(np.mean(a * x + b)))

    params = NoiseParameters(
        a=float(a), b=float(b),
        sigma_mean=sigma_mean,
        r2=float(r2),
        n_patches=int(len(mu_flat)),
        intensity_range=(float(mu_flat.min()), float(mu_flat.max())),
    )

    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        boot = _bootstrap_fit_distribution(
            mu_flat, var_flat, n_bootstrap=n_bootstrap, ci=ci, rng=rng
        )
        params.n_bootstrap = int(n_bootstrap)
        params.a_std = boot["a_std"]
        params.b_std = boot["b_std"]
        params.a_ci = boot["a_ci"]
        params.b_ci = boot["b_ci"]
        if return_samples:
            params.a_samples = boot["a_samples"]
            params.b_samples = boot["b_samples"]
        rel_a = _relative_ci_halfwidth(boot["a_ci"][0], boot["a_ci"][1], a)
        rel_b = _relative_ci_halfwidth(boot["b_ci"][0], boot["b_ci"][1], b)
        params.bootstrap_instability = float(0.5 * (rel_a + rel_b))

    return params


def bootstrap_noise_params(
    img: np.ndarray,
    n_bootstrap: int = 100,
    ci: float = 0.95,
    seed: int = 0,
    return_samples: bool = True,
    **kwargs,
) -> NoiseParameters:
    """Convenience wrapper: always run bootstrap (default 100 resamples).

    Returns the full-sample point estimate plus bootstrap distribution /
    percentile intervals for (a, b).  See ``estimate_noise_params``.
    """
    return estimate_noise_params(
        img,
        n_bootstrap=n_bootstrap,
        ci=ci,
        seed=seed,
        return_samples=return_samples,
        **kwargs,
    )


def _robust_linfit(x, y, max_iter=3, trim_pct=15.0):
    """Iterative least-squares with outlier trimming.

    Fit y = a*x + b by OLS; drop the trim_pct% of samples with the largest
    absolute residual; refit; repeat up to max_iter times.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.ones_like(x, dtype=bool)

    for _ in range(max_iter):
        xm = x[mask]; ym = y[mask]
        if len(xm) < 3:
            break
        a, b = np.polyfit(xm, ym, deg=1)
        y_pred = a * xm + b
        resid = np.abs(ym - y_pred)
        thresh = np.percentile(resid, 100 - trim_pct)
        keep = resid <= thresh
        new_mask = mask.copy()
        idx_inmask = np.where(mask)[0]
        new_mask[idx_inmask[~keep]] = False
        if new_mask.sum() < 3:
            break
        mask = new_mask

    xm = x[mask]; ym = y[mask]
    if len(xm) < 3:
        return float(np.mean(y)), 0.0, 0.0
    a, b = np.polyfit(xm, ym, deg=1)
    y_pred = a * xm + b
    ss_res = float(np.sum((ym - y_pred) ** 2))
    ss_tot = float(np.sum((ym - ym.mean()) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return float(a), float(b), float(r2)


# ── smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)

    # Case 1: pure Gaussian noise (a=0)
    x0 = rng.normal(0.5, 0.05, (256, 256)).clip(0, 1).astype(np.float32)
    p0 = estimate_noise_params(x0, n_bootstrap=100, return_samples=True)
    print("Pure Gaussian (true a=0, σ=0.05):", p0)

    # Case 2: pure Poisson (a > 0, b ≈ 0)
    clean = 0.3 + 0.4 * rng.random((256, 256))
    a_true = 0.002
    x1 = clean + rng.normal(0, np.sqrt(a_true * clean), clean.shape)
    p1 = estimate_noise_params(x1.astype(np.float32), n_bootstrap=100)
    print(f"Pure Poisson (true a={a_true}, b=0):", p1)

    # Case 3: mixed Poisson + Gaussian (typical low-light microscopy)
    a_true, b_true = 0.003, 0.0002
    x2 = clean + rng.normal(0, np.sqrt(a_true * clean + b_true), clean.shape)
    p2 = bootstrap_noise_params(x2.astype(np.float32), n_bootstrap=100)
    print(f"Mixed P+G (true a={a_true}, b={b_true}):", p2)
    print(f"  a samples: mean={p2.a_samples.mean():.5f}  "
          f"std={p2.a_std:.5f}  ci95={p2.a_ci}")
    print(f"  b samples: mean={p2.b_samples.mean():.5f}  "
          f"std={p2.b_std:.5f}  ci95={p2.b_ci}")
    print(f"  stability={p2.bootstrap_stability:.4f}  "
          f"instability={p2.bootstrap_instability:.4f}")
