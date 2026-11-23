"""Task-aware fidelity verifier — paper §3.3 / Eq. (3).

Given current state x_t and candidate x̂ from tool d:

    r_d  = x_t − F_d(x̂)
    s_FC = std(r_d) / (σ̄ + ε)          # σ̄ = RMS of predicted noise on F_d(x̂)
    s_SP = ‖∇² r_d‖₁ / (‖∇² x_t‖₁ + ε)
    accept ⇔  s_FC ∈ I^FC_d  ∧  s_SP ∈ I^SP_d

F_d is identity for DN; Gaussian PSF (optional haze mix) for DC / DN+DC.
Intervals I^FC / I^SP are task-specific (Appendix).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Literal

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from prism.perception.noise_estimator import estimate_noise_params, NoiseParameters


TaskHint = Literal["DN", "DC", "identity", "DN+DC", "SR", "auto"]

# Admissible intervals (fixed before evaluation).
I_FC: dict[str, tuple[float, float]] = {
    "DN":       (0.05, 5.0),
    "DC":       (0.0, 50.0),
    "DN+DC":    (0.05, 50.0),
    "SR":       (0.0, 50.0),
    "identity": (0.0, float("inf")),
    "auto":     (0.05, 5.0),
}
I_SP: dict[str, tuple[float, float]] = {
    "DN":       (0.0, 5.0),
    "DC":       (0.0, 20.0),
    "DN+DC":    (0.0, 20.0),
    "SR":       (0.0, 25.0),
    "identity": (0.0, float("inf")),
    "auto":     (0.0, 5.0),
}


def _laplacian_map(img: np.ndarray) -> np.ndarray:
    from scipy.ndimage import convolve
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    return convolve(img.astype(np.float64), k, mode="reflect")


def laplacian_l1(img: np.ndarray) -> float:
    """‖∇² u‖₁ / |Ω|."""
    return float(np.mean(np.abs(_laplacian_map(img))))


def _in_interval(v: float, lo_hi: tuple[float, float]) -> bool:
    lo, hi = lo_hi
    return lo <= v <= hi


@dataclass
class VerifierResult:
    """Output of PhysicsVerifier.verify()."""

    score:       float           # 1.0 accept / 0.0 reject
    verdict:     str             # "PASS" | "FAIL"
    uncertainty: np.ndarray      # |r_d| / σ_pred
    residual:    np.ndarray      # r_d

    # diagnostics (logging / memory strength; not the accept gate)
    magnitude_score:    float
    consistency_score:  float
    whiteness_score:    float
    leakage_score:      float

    noise_params:       NoiseParameters
    task:               str
    residual_std:       float
    sigma_predicted:    float
    autocorr_lag1:      float
    signal_correlation: float
    s_fc:               float = 0.0
    s_sp:               float = 0.0


class PhysicsVerifier:
    """Eq. (3) interval gate over s_FC and s_SP."""

    def __init__(
        self,
        pass_threshold: float = 0.40,   # unused by Eq.(3); API compat
        fail_threshold: float = 0.15,   # unused by Eq.(3); API compat
        psf_sigma:      float = 1.5,
        weights:        tuple = (0.35, 0.25, 0.20, 0.20),  # unused; API compat
        patch_size:     int   = 8,
        i_fc: Optional[dict] = None,
        i_sp: Optional[dict] = None,
    ):
        self.pass_threshold = pass_threshold
        self.fail_threshold = fail_threshold
        self.psf_sigma      = psf_sigma
        self.patch_size     = patch_size
        w = np.array(weights, dtype=np.float64)
        self.weights        = w / w.sum()
        self.i_fc = dict(I_FC if i_fc is None else i_fc)
        self.i_sp = dict(I_SP if i_sp is None else i_sp)

    def verify(
        self,
        x_deg: np.ndarray,
        y_hat: np.ndarray,
        task:  TaskHint = "auto",
        psf_sigma: Optional[float] = None,
        noise_params: Optional[NoiseParameters] = None,
        haze_weight: Optional[float] = None,
        haze_sigma:  Optional[float] = None,
    ) -> VerifierResult:
        """Verify candidate ``y_hat`` against current state ``x_deg`` (= x_t)."""
        x = np.asarray(x_deg, dtype=np.float64)
        y = np.asarray(y_hat, dtype=np.float64)
        sigma_psf = psf_sigma if psf_sigma is not None else self.psf_sigma
        hw = float(haze_weight) if haze_weight is not None else 0.0
        hs = float(haze_sigma)  if haze_sigma  is not None else 0.0
        if hw > 0.0 and hs <= 0.0:
            hw = 0.0

        task_used = task if task != "auto" else "DN"
        # SR uses identity reproject when called directly.
        task_fwd = "identity" if task_used == "SR" else task_used

        if noise_params is None:
            noise_params = estimate_noise_params(x, patch_size=self.patch_size)

        Fy = self._forward_model(y, task_fwd, sigma_psf,
                                 haze_weight=hw, haze_sigma=hs)
        n_hat = x - Fy

        sigma_pred_map = noise_params.sigma_at(np.clip(Fy, 0.0, 1.0))
        sigma_pred_mean = float(np.sqrt(np.mean(sigma_pred_map ** 2)))
        eps = 1e-8
        std_residual = float(n_hat.std())
        s_fc = std_residual / (sigma_pred_mean + eps)
        s_sp = laplacian_l1(n_hat) / (laplacian_l1(x) + eps)

        # Soft diagnostics (not the accept gate).
        magnitude_score = self._magnitude_score(std_residual, sigma_pred_mean)
        consistency_score = self._consistency_score(n_hat, Fy, noise_params)
        autocorr = self._autocorr_lag1(n_hat)
        whiteness_score = self._whiteness_score(autocorr)
        signal_corr = self._corr_pearson(n_hat, Fy)
        leakage_score = float(np.exp(-0.5 * (signal_corr / 0.15) ** 2))

        key = task_used if task_used in self.i_fc else "DN"
        ok_fc = _in_interval(s_fc, self.i_fc[key])
        ok_sp = _in_interval(s_sp, self.i_sp[key])
        if std_residual < 1e-8:          # near-identity residual
            ok_fc, ok_sp = True, True

        accept = bool(ok_fc and ok_sp)
        uncertainty = (np.abs(n_hat) / np.maximum(sigma_pred_map, 1e-6)).astype(np.float32)

        return VerifierResult(
            score=1.0 if accept else 0.0,
            verdict="PASS" if accept else "FAIL",
            uncertainty=uncertainty,
            residual=n_hat.astype(np.float32),
            magnitude_score=magnitude_score,
            consistency_score=consistency_score,
            whiteness_score=whiteness_score,
            leakage_score=leakage_score,
            noise_params=noise_params,
            task=task_used,
            residual_std=std_residual,
            sigma_predicted=sigma_pred_mean,
            autocorr_lag1=autocorr,
            signal_correlation=signal_corr,
            s_fc=s_fc,
            s_sp=s_sp,
        )

    def batch_verify(
        self, x_list: list[np.ndarray], y_list: list[np.ndarray],
        task: TaskHint = "auto", psf_sigma: Optional[float] = None,
        haze_weight: Optional[float] = None,
        haze_sigma:  Optional[float] = None,
    ) -> list[VerifierResult]:
        return [
            self.verify(x, y, task=task, psf_sigma=psf_sigma,
                        haze_weight=haze_weight, haze_sigma=haze_sigma)
            for x, y in zip(x_list, y_list)
        ]

    # ── forward model ────────────────────────────────────────────────────────

    def _forward_model(self, y: np.ndarray, task: str, sigma_psf: float,
                       haze_weight: float = 0.0,
                       haze_sigma:  float = 0.0) -> np.ndarray:
        if task in ("DN", "identity", "SR"):
            return y
        if task in ("DC", "DN+DC"):
            sharp = gaussian_filter(y, sigma=sigma_psf, mode="reflect")
            if haze_weight > 0.0:
                haze = gaussian_filter(y, sigma=haze_sigma, mode="reflect")
                return (1.0 - haze_weight) * sharp + haze_weight * haze
            return sharp
        raise ValueError(f"Unknown task: {task}")

    # ── diagnostics ──────────────────────────────────────────────────────────

    def _consistency_score(self, n_hat: np.ndarray, Fy: np.ndarray,
                            np_est: NoiseParameters) -> float:
        P = self.patch_size
        mu_map  = uniform_filter(Fy, size=P, mode="reflect")
        mean_n  = uniform_filter(n_hat, size=P, mode="reflect")
        mean_n2 = uniform_filter(n_hat ** 2, size=P, mode="reflect")
        var_map = np.clip(mean_n2 - mean_n ** 2, 0.0, None)

        step = P // 2 if P >= 4 else 1
        mus  = mu_map[::step, ::step].ravel()
        vars_ = var_map[::step, ::step].ravel()
        keep = (mus > 0.0) & (vars_ >= 0.0) & np.isfinite(mus) & np.isfinite(vars_)
        if keep.sum() < 8:
            return 0.5
        mus, vars_ = mus[keep], vars_[keep]
        pred = np.maximum(np_est.a * mus + np_est.b, 1e-8)
        rel_err = np.median(np.abs(np.log((vars_ + 1e-8) / pred)))
        return float(np.exp(-rel_err / np.log(2.0)))

    @staticmethod
    def _autocorr_lag1(r: np.ndarray) -> float:
        r_z = r - r.mean()
        var = float(np.mean(r_z ** 2))
        if var < 1e-12:
            return 0.0
        c_h = float(np.mean(r_z[:, :-1] * r_z[:, 1:])) / var
        c_v = float(np.mean(r_z[:-1, :] * r_z[1:, :])) / var
        return (abs(c_h) + abs(c_v)) / 2.0

    @staticmethod
    def _corr_pearson(a: np.ndarray, b: np.ndarray) -> float:
        af = a.ravel() - a.mean()
        bf = b.ravel() - b.mean()
        denom = np.sqrt(np.sum(af**2) * np.sum(bf**2)) + 1e-12
        return float(np.sum(af * bf) / denom)

    @staticmethod
    def _magnitude_score(std_r: float, sigma_pred: float) -> float:
        r = max(std_r, 1e-9) / max(sigma_pred, 1e-9)
        return float(np.exp(-abs(np.log(r)) / np.log(2.0)))

    @staticmethod
    def _whiteness_score(autocorr: float) -> float:
        k = np.log(2.0) / 0.10
        return float(np.exp(-k * max(autocorr, 0.0)))


def verify_and_rollback(
    verifier: PhysicsVerifier,
    x_deg:    np.ndarray,
    y_hat:    np.ndarray,
    task:     TaskHint = "auto",
    fallback: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, VerifierResult]:
    """Verify; on FAIL return ``fallback`` (default: x_deg)."""
    result = verifier.verify(x_deg, y_hat, task=task)
    if result.verdict == "FAIL":
        return (fallback if fallback is not None else x_deg.copy()), result
    return y_hat, result


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    H, W = 128, 128
    clean = gaussian_filter(rng.random((H, W)), sigma=3.0)
    clean = ((clean - clean.min()) / (clean.max() - clean.min())).astype(np.float32)
    x_deg = np.clip(clean + rng.normal(0, 0.05, (H, W)), 0, 1).astype(np.float32)

    v = PhysicsVerifier()
    for label, y in [
        ("clean GT", clean),
        ("identity", x_deg),
        ("random", rng.random((H, W), dtype=np.float32)),
    ]:
        r = v.verify(x_deg, y, task="DN")
        print(f"{label:<12} verdict={r.verdict}  s_FC={r.s_fc:.3f}  s_SP={r.s_sp:.3f}")
