"""Scheduler: given a Planner branch, pick a tool from that branch's pool.

Default expert pool (9 tools, matches paper / ``types.py``):

    DN → {bm3d, nlm, swinir_dn}
    DC → {wiener, rl, usrnet}
    SR → {bicubic, tv_upsample, edsr}

HeuristicScheduler uses φ(x_t):

    DN — high noise → swinir_dn; mid → bm3d; mild → nlm
    DC — severe HF loss → usrnet; mid → rl; mild → wiener
    SR — residual noise / strong need → edsr; else tv_upsample / bicubic

Subclass ``BaseScheduler`` and implement ``choose(branch, state)``.
"""
from __future__ import annotations

import numpy as np

from prism.perception.physics_perception import FEATURE_NAMES
from prism.planner.types import (
    BRANCH_DN, BRANCH_DC, BRANCH_SR, DN_POOL, DC_POOL, SR_POOL,
    PlanningState,
)

FEAT_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


class BaseScheduler:
    """Abstract scheduler.  Subclasses implement `choose`."""

    def choose(self, branch: str, state: PlanningState) -> tuple[str, str]:
        """Return (tool_name, reason_str). Must be in ``state.allowed_tools(branch)``."""
        raise NotImplementedError


class HeuristicScheduler(BaseScheduler):
    """Physics-informed picker over the active branch pool (default: 9 tools)."""

    NOISE_MID     = 0.03
    NOISE_LOW     = 0.015
    HF_SLOPE_HARD = -30.0
    HF_SLOPE_MID  = -15.0

    def choose(self, branch: str, state: PlanningState) -> tuple[str, str]:
        pool = state.allowed_tools(branch)
        if not pool:
            raise RuntimeError(
                f"Scheduler called with branch={branch!r} but no tools are allowed. "
                f"Planner should not have emitted this branch."
            )
        if len(pool) == 1:
            return pool[0], f"only-tool-available={pool[0]}"

        phi = state.phi_curr
        sigma = float(phi[FEAT_IDX["noise_sigma_mean"]])
        hf    = float(phi[FEAT_IDX["frc_hf_slope"]])

        if branch == BRANCH_DN:
            return self._pick_dn(pool, sigma)
        if branch == BRANCH_DC:
            return self._pick_dc(pool, hf)
        if branch == BRANCH_SR:
            return self._pick_sr(pool, sigma)
        raise ValueError(f"HeuristicScheduler received unexpected branch: {branch!r}")

    def _first_in(self, pool: list[str], prefs: list[str], reason: str) -> tuple[str, str]:
        for name in prefs:
            if name in pool:
                return name, reason
        return pool[0], "fallback"

    def _pick_dn(self, pool: list[str], sigma: float) -> tuple[str, str]:
        if sigma >= self.NOISE_MID:
            return self._first_in(
                pool, ["swinir_dn", "bm3d", "nlm"],
                f"σ={sigma:.3f}≥{self.NOISE_MID}→neural/strong DN",
            )
        if sigma >= self.NOISE_LOW:
            return self._first_in(
                pool, ["bm3d", "nlm", "swinir_dn"],
                f"σ={sigma:.3f}→classical BM3D",
            )
        return self._first_in(
            pool, ["nlm", "bm3d", "swinir_dn"],
            f"σ={sigma:.3f}<{self.NOISE_LOW}→mild NLM",
        )

    def _pick_dc(self, pool: list[str], hf: float) -> tuple[str, str]:
        if hf <= self.HF_SLOPE_HARD:
            return self._first_in(
                pool, ["usrnet", "rl", "wiener"],
                f"hf_slope={hf:.1f}≤{self.HF_SLOPE_HARD}→USRNet",
            )
        if hf <= self.HF_SLOPE_MID:
            return self._first_in(
                pool, ["rl", "wiener", "usrnet"],
                f"hf_slope={hf:.1f}→Richardson–Lucy",
            )
        return self._first_in(
            pool, ["wiener", "rl", "usrnet"],
            f"hf_slope={hf:.1f}>{self.HF_SLOPE_MID}→conservative Wiener",
        )

    def _pick_sr(self, pool: list[str], sigma: float) -> tuple[str, str]:
        if sigma >= self.NOISE_MID:
            return self._first_in(
                pool, ["edsr", "tv_upsample", "bicubic"],
                f"σ={sigma:.3f}≥{self.NOISE_MID}→EDSR",
            )
        if sigma >= self.NOISE_LOW:
            return self._first_in(
                pool, ["tv_upsample", "edsr", "bicubic"],
                f"σ={sigma:.3f}→TV upsample",
            )
        return self._first_in(
            pool, ["bicubic", "tv_upsample", "edsr"],
            f"σ={sigma:.3f}<{self.NOISE_LOW}→bicubic",
        )


class RandomScheduler(BaseScheduler):
    """Uniform-random scheduler — for baselines / ablation."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def choose(self, branch: str, state: PlanningState) -> tuple[str, str]:
        pool = state.allowed_tools(branch)
        if not pool:
            raise RuntimeError(f"branch={branch!r} has no allowed tools")
        tool = pool[int(self.rng.integers(0, len(pool)))]
        return tool, "random"


class FixedScheduler(BaseScheduler):
    """Always return the configured tool — for baselines / oracle probes.

    Example::

        FixedScheduler({"DN": "bm3d", "DC": "wiener", "SR": "bicubic"})
    """

    def __init__(self, mapping: dict[str, str]):
        for br, tool in mapping.items():
            if br == BRANCH_DN and tool not in DN_POOL:
                raise ValueError(f"tool {tool!r} not in DN_POOL={DN_POOL}")
            if br == BRANCH_DC and tool not in DC_POOL:
                raise ValueError(f"tool {tool!r} not in DC_POOL={DC_POOL}")
            if br == BRANCH_SR and tool not in SR_POOL:
                raise ValueError(f"tool {tool!r} not in SR_POOL={SR_POOL}")
        self.mapping = dict(mapping)

    def choose(self, branch: str, state: PlanningState) -> tuple[str, str]:
        tool = self.mapping.get(branch)
        allowed = state.allowed_tools(branch)
        if tool is None or tool not in allowed:
            if not allowed:
                raise RuntimeError(f"branch={branch!r} has no allowed tools")
            return allowed[0], f"fixed→{tool}?masked, fallback={allowed[0]}"
        return tool, f"fixed={tool}"


if __name__ == "__main__":
    from prism.planner.types import _empty_history

    print("pools:", DN_POOL, DC_POOL, SR_POOL)
    assert len(DN_POOL) + len(DC_POOL) + len(SR_POOL) == 9, "default pool must be 9 tools"

    phi = np.zeros(len(FEATURE_NAMES))
    phi[FEAT_IDX["noise_sigma_mean"]] = 0.05
    phi[FEAT_IDX["frc_hf_slope"]]     = -40.0
    st = PlanningState(phi_y=phi.copy(), phi_curr=phi.copy(),
                       history=_empty_history())

    sch = HeuristicScheduler()
    print("DN:", sch.choose(BRANCH_DN, st))
    print("DC:", sch.choose(BRANCH_DC, st))
    print("SR:", sch.choose(BRANCH_SR, st))

    st.history["failed_swinir_dn"] = True
    print("DN (swinir_dn masked):", sch.choose(BRANCH_DN, st))

    phi_blur = phi.copy()
    phi_blur[FEAT_IDX["noise_sigma_mean"]] = 0.01
    st_blur = PlanningState(phi_y=phi_blur.copy(), phi_curr=phi_blur.copy(),
                            history=_empty_history())
    print("SR (low-noise):", sch.choose(BRANCH_SR, st_blur))
