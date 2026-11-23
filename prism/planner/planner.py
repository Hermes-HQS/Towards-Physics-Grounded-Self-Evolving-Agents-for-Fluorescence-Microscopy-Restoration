"""Planners: emit the next branch (STOP / DN / DC / SR) from PlanningState.

    input  : PlanningState  (φ(y), φ(x_t), Δφ, history, depth)
    output : (branch, reason_str)

Must respect ``state.allowed_actions()``. Inputs are reference-free physics
features and history only (no runtime DICE).

Implementations
---------------
HeuristicPlanner      physics-threshold rules
FixedSequencePlanner  hard-coded schedule (baselines)
OraclePlanner         external DICE lookup (offline / oracle gap only)
"""
from __future__ import annotations

import numpy as np

from prism.perception.physics_perception import FEATURE_NAMES
from prism.planner.types import (
    BRANCH_STOP, BRANCH_DN, BRANCH_DC, BRANCH_SET,
    PlanningState,
)

FEAT_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


# ── base class ───────────────────────────────────────────────────────────────

class BasePlanner:
    """Abstract Planner.  Subclasses implement `decide`."""

    def decide(self, state: PlanningState) -> tuple[str, str]:
        """Return (branch, reason_str).

        Must be one of state.allowed_actions().  The Workflow will assert this.
        """
        raise NotImplementedError


# ── HeuristicPlanner ─────────────────────────────────────────────────────────

class HeuristicPlanner(BasePlanner):
    """Physics-informed rule planner.

        R1  STOP if the current image already looks identity-like
            (frc_hf_slope > HF_SLOPE_IDENTITY AND noise_sigma < NOISE_MID).

        R2  depth == 0:
              noise-dominant / both severe → DN first;
              HF-loss-dominant or mid case → DC.

        R3  depth == 1: use Δφ + residual σ/HF to decide a second op or STOP.

        R4  if the recommended branch is masked → STOP.
    """

    HF_SLOPE_IDENTITY = -5.0
    HF_SLOPE_HARD     = -30.0
    NOISE_MID         = 0.03

    D_NOISE_HELPED     = -0.005    # Δσ: more negative means noise dropped
    D_HF_RECOVERED     = +5.0      # Δhf: more positive means HF recovered

    def decide(self, state: PlanningState) -> tuple[str, str]:
        allowed = state.allowed_actions()
        phi = state.phi_curr
        sigma = float(phi[FEAT_IDX["noise_sigma_mean"]])
        hf    = float(phi[FEAT_IDX["frc_hf_slope"]])

        # R1 identity check — dominates all other rules
        if hf > self.HF_SLOPE_IDENTITY and sigma < self.NOISE_MID:
            return BRANCH_STOP, f"R1 identity (σ={sigma:.3f}<{self.NOISE_MID}, hf={hf:.1f}>{self.HF_SLOPE_IDENTITY})"

        if state.depth == 0:
            rec, why = self._recommend_first_step(sigma, hf)
        else:
            rec, why = self._recommend_second_step(state, sigma, hf)

        # R4: fall back to STOP if the recommended branch is masked
        if rec not in allowed:
            return BRANCH_STOP, f"{why} → {rec} masked (allowed={list(allowed)}), STOP"
        return rec, why

    def _recommend_first_step(self, sigma: float, hf: float) -> tuple[str, str]:
        """First-step rules R2a–e."""
        noisy   = sigma >= self.NOISE_MID
        hf_bad  = hf   <= self.HF_SLOPE_HARD

        if noisy and hf_bad:
            return BRANCH_DN, f"R2c σ={sigma:.3f}≥{self.NOISE_MID} & hf={hf:.1f}≤{self.HF_SLOPE_HARD} both severe → DN first"
        if noisy:
            return BRANCH_DN, f"R2a σ={sigma:.3f}≥{self.NOISE_MID}, hf ok → DN"
        if hf_bad:
            return BRANCH_DC, f"R2b σ={sigma:.3f}<{self.NOISE_MID}, hf={hf:.1f}≤{self.HF_SLOPE_HARD} → DC"
        return BRANCH_DC, f"R2e mid case (σ={sigma:.3f}, hf={hf:.1f}) → DC"

    def _recommend_second_step(self, state: PlanningState,
                                sigma: float, hf: float) -> tuple[str, str]:
        """Second-step rules R3 — reads Δφ and residual noise/HF state."""
        d = state.delta_phi
        d_sigma = float(d[FEAT_IDX["noise_sigma_mean"]])
        d_hf    = float(d[FEAT_IDX["frc_hf_slope"]])

        if state.history["used_DN"]:
            if d_sigma <= self.D_NOISE_HELPED and hf <= self.HF_SLOPE_HARD:
                return BRANCH_DC, (f"R3 after DN, Δσ={d_sigma:+.4f}≤{self.D_NOISE_HELPED} "
                                    f"& residual hf={hf:.1f}≤{self.HF_SLOPE_HARD} → DC")
            return BRANCH_STOP, (f"R3 after DN, Δσ={d_sigma:+.4f} or residual hf={hf:.1f} "
                                  "doesn't justify further DC → STOP")

        if state.history["used_DC"]:
            if d_hf >= self.D_HF_RECOVERED and sigma >= self.NOISE_MID:
                return BRANCH_DN, (f"R3 after DC, Δhf={d_hf:+.1f}≥{self.D_HF_RECOVERED} "
                                    f"& residual σ={sigma:.3f}≥{self.NOISE_MID} → DN")
            return BRANCH_STOP, (f"R3 after DC, Δhf={d_hf:+.1f} or residual σ={sigma:.3f} "
                                  "doesn't justify further DN → STOP")

        return BRANCH_STOP, "R3 unexpected: depth==1 but no branch used"


# ── FixedSequencePlanner (for baselines) ─────────────────────────────────────

class FixedSequencePlanner(BasePlanner):
    """Emit a hard-coded branch schedule.  STOPs when schedule is exhausted.

    Example
    -------
        FixedSequencePlanner(["DN", "DC"])   # always run DN → DC → stop
    """

    def __init__(self, schedule: list[str]):
        for b in schedule:
            if b not in BRANCH_SET or b == BRANCH_STOP:
                raise ValueError(f"invalid branch {b!r} in schedule")
        self.schedule = list(schedule)

    def decide(self, state: PlanningState) -> tuple[str, str]:
        if state.depth >= len(self.schedule):
            return BRANCH_STOP, f"fixed schedule exhausted at depth={state.depth}"
        want = self.schedule[state.depth]
        allowed = state.allowed_actions()
        if want not in allowed:
            return BRANCH_STOP, f"fixed→{want} masked (allowed={list(allowed)}), STOP"
        return want, f"fixed step {state.depth}: {want}"


# ── OraclePlanner (offline debugging only) ───────────────────────────────────

class OraclePlanner(BasePlanner):
    """Pick the branch whose oracle DICE is highest among allowed actions.

    Requires ``oracle_fn(branch) -> float``. Offline / oracle-gap only.
    """

    def __init__(self, oracle_fn):
        self.oracle_fn = oracle_fn

    def decide(self, state: PlanningState) -> tuple[str, str]:
        allowed = state.allowed_actions()
        best_b, best_v = BRANCH_STOP, self.oracle_fn(BRANCH_STOP)
        for b in allowed:
            if b == BRANCH_STOP:
                continue
            v = self.oracle_fn(b)
            if v > best_v:
                best_b, best_v = b, v
        return best_b, f"oracle argmax score={best_v:.3f}"


# ── smoke test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from prism.planner.types import _empty_history

    phi = np.zeros(len(FEATURE_NAMES))
    phi[FEAT_IDX["noise_sigma_mean"]] = 0.05
    phi[FEAT_IDX["frc_hf_slope"]]     = -10.0

    st = PlanningState(phi_y=phi.copy(), phi_curr=phi.copy(),
                       history=_empty_history())
    p = HeuristicPlanner()
    print("noisy+hf-ok, t=0:", p.decide(st))

    phi2 = phi.copy()
    phi2[FEAT_IDX["noise_sigma_mean"]] = 0.005
    phi2[FEAT_IDX["frc_hf_slope"]]     = -40.0
    st2 = PlanningState(phi_y=phi2.copy(), phi_curr=phi2.copy(),
                        history=_empty_history())
    print("clean+hf-bad, t=0:", p.decide(st2))

    phi3 = phi.copy()
    phi3[FEAT_IDX["noise_sigma_mean"]] = 0.005
    phi3[FEAT_IDX["frc_hf_slope"]]     = 0.0
    st3 = PlanningState(phi_y=phi3.copy(), phi_curr=phi3.copy(),
                        history=_empty_history())
    print("identity-like, t=0:", p.decide(st3))
