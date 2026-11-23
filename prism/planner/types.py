"""State / action / result dataclasses for Planner, Scheduler, and Workflow.

Action space: {STOP, DN, DC, SR}. No same-branch repeat; FAIL masks that tool;
STOP always allowed; planner decides when to stop (no fixed max_depth).

Planning state at step t:

    s_t = [ φ(y), φ(x_t), Δφ_t, h_t ]

φ is the 11-D physics perception vector; Δφ_t = φ(x_t)−φ(x_{t-1}) (zeros at t=0);
h_t tracks used branches / failed tools.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Dict

import numpy as np

# ── Action space enum-as-str ─────────────────────────────────────────────────
Branch = str  # one of: "STOP", "DN", "DC", "SR"

BRANCH_STOP = "STOP"
BRANCH_DN   = "DN"
BRANCH_DC   = "DC"
BRANCH_SR   = "SR"
BRANCH_SET  = frozenset({BRANCH_STOP, BRANCH_DN, BRANCH_DC, BRANCH_SR})

# ── Tool pools (EXPERT_POOL env, set BEFORE import) ──────────────────────────
#   default     — 3+3+3 classical + learned mix
#   mutex       — 2+2+2 (DnCNN / USRNet / EDSR)
#   fancy       — 2+2+2 (FFDNet / DPIR / SwinIR-SRx2)
#   specialist  — task-specific (SwinIR-M grayDN / DPIR / SwinIR-SRx2)
import os as _os

_POOL_NAME = (_os.environ.get("EXPERT_POOL") or "default").strip().lower()

if _POOL_NAME == "specialist":
    DN_POOL: tuple[str, ...] = ("bm3d", "swinir_graydn")
    DC_POOL: tuple[str, ...] = ("wiener", "dpir")
    SR_POOL: tuple[str, ...] = ("lanczos", "swinir_srx2")
elif _POOL_NAME == "fancy":
    # Public natural-image weights only (FFDNet / DPIR-IRCNN|DRUNet / SwinIR-SR).
    # Intentionally excludes BioSR-finetuned swinir_dn / dfcan / rcan.
    DN_POOL: tuple[str, ...] = ("bm3d", "ffdnet")
    DC_POOL: tuple[str, ...] = ("wiener", "dpir")
    SR_POOL: tuple[str, ...] = ("lanczos", "swinir_srx2")
elif _POOL_NAME == "mutex":
    DN_POOL: tuple[str, ...] = ("bm3d", "dncnn")
    DC_POOL: tuple[str, ...] = ("wiener", "usrnet")
    SR_POOL: tuple[str, ...] = ("bicubic", "edsr")
else:
    DN_POOL: tuple[str, ...] = ("bm3d", "nlm", "swinir_dn")
    DC_POOL: tuple[str, ...] = ("wiener", "rl", "usrnet")
    SR_POOL: tuple[str, ...] = ("bicubic", "tv_upsample", "edsr")

TOOL_TO_BRANCH: dict[str, Branch] = {
    **{t: BRANCH_DN for t in DN_POOL},
    **{t: BRANCH_DC for t in DC_POOL},
    **{t: BRANCH_SR for t in SR_POOL},
}

# Oracle expert_only bank for the active pool (eval scripts may override).
FANCY_EXPERT_TOOLS: tuple[str, ...] = (
    "bm3d", "ffdnet", "wiener", "dpir", "lanczos", "swinir_srx2",
)
SPECIALIST_EXPERT_TOOLS: tuple[str, ...] = (
    "bm3d", "swinir_graydn", "wiener", "dpir", "lanczos", "swinir_srx2",
)
MUTEX_EXPERT_TOOLS: tuple[str, ...] = ("bm3d", "dncnn", "wiener", "usrnet", "edsr", "bicubic")
# Full default pool = 9 tools (3 per axis); used by oracle / expert_only helpers.
DEFAULT_EXPERT_TOOLS: tuple[str, ...] = (
    "bm3d", "nlm", "swinir_dn",
    "wiener", "rl", "usrnet",
    "bicubic", "tv_upsample", "edsr",
)

_POOL_EXPERT_TOOLS = {
    "default": DEFAULT_EXPERT_TOOLS,
    "fancy": FANCY_EXPERT_TOOLS,
    "specialist": SPECIALIST_EXPERT_TOOLS,
    "mutex": MUTEX_EXPERT_TOOLS,
}


def expert_tools_for_pool(name=None) -> tuple[str, ...]:
    key = (name or _POOL_NAME or "default").strip().lower()
    return _POOL_EXPERT_TOOLS.get(key, DEFAULT_EXPERT_TOOLS)

# ── history flag helper ──────────────────────────────────────────────────────

def _empty_history() -> dict[str, bool]:
    """Fresh history: no branch used, no tool failed / used."""
    h = {"used_DN": False, "used_DC": False, "used_SR": False}
    for t in DN_POOL + DC_POOL + SR_POOL:
        h[f"used_{t}"]   = False
        h[f"failed_{t}"] = False
    return h


# ── PlanningState ────────────────────────────────────────────────────────────

@dataclass
class PlanningState:
    """The full state observed by the Planner at every decision step.

    A PlanningState carries:
        - phi_y:       11-D physics vector of the ORIGINAL input image y.
        - phi_curr:    11-D physics vector of the CURRENT image x_t.
        - phi_prev:    11-D physics vector of the PREVIOUS image x_{t-1},
                       or None at t=0.
        - depth:       number of executed steps so far (0..).
        - history:     dict of binary flags (which branches / tools were used
                       / failed).  Written by the Workflow after each step.

    The Planner reads it; the Workflow writes to it.
    """

    phi_y:     np.ndarray                      # (11,) — original φ(y)
    phi_curr:  np.ndarray                      # (11,) — φ(x_t)
    phi_prev:  Optional[np.ndarray] = None     # (11,) — φ(x_{t-1}); None at t=0
    depth:     int  = 0
    history:   dict = field(default_factory=_empty_history)
    # Optional raw pixels of the current image x_t, attached by the Workflow
    # before each planner.decide() so vision-capable backends can see the image.
    x_curr:    Optional[np.ndarray] = None     # (H, W) float32 in [0, 1]

    # ── Optional image metadata ────────────────────────────────────────────
    # Populated by the Workflow when available. Threaded into MemoryBank
    # retrieval so similar-structure / similar-modality experience is
    # preferred over pure φ-cosine matches, and into vision-aware backends
    # as textual grounding. All optional — None means "not known" and the
    # planner falls back to phi-only retrieval (v1 behaviour).
    structure: Optional[str] = None            # "ER-mrc" | "ER-hf" | "F-actin-hf" | "MT-hf" | …
    modality:  Optional[str] = None            # "SIM-raw" | "widefield-fluor" | …
    clip_emb:  Optional[np.ndarray] = None     # (512,) BiomedCLIP semantic vector

    # ── Optional acquisition metadata ──────────────────────────────────────
    # Optical constants and per-sample acquisition parameters — threaded
    # through into MemoryBank.query_two_stage so bank retrieval can prefer
    # entries acquired on the same optical scope.  All three are optional;
    # when None on either side the corresponding dimension is dropped from
    # the acquisition-tier similarity (see bank._acq_similarity).
    pixel_size_nm: Optional[float] = None      # per-structure, nm/pixel
    objective_na:  Optional[float] = None      # objective numerical aperture
    acq_params:    Optional[Dict[str, Optional[float]]] = None
    # ^^^ fixed keys: laser_power_pct, exposure_ms, gain, averaging_n

    # --- convenience views used by rule-based planner / scheduler ------------

    @property
    def delta_phi(self) -> np.ndarray:
        """Δφ = φ(x_t) − φ(x_{t-1}); zeros at t=0."""
        if self.phi_prev is None:
            return np.zeros_like(self.phi_curr)
        return self.phi_curr - self.phi_prev

    def vector(self) -> np.ndarray:
        """Flatten state into a single feature vector (14 + 14 + 14 + |h|,)."""
        h_vec = np.array(
            [1.0 if v else 0.0 for v in self.history.values()],
            dtype=np.float64,
        )
        return np.concatenate([self.phi_y, self.phi_curr, self.delta_phi, h_vec])

    # --- action-mask logic (planning-side constraints) -----------------------

    def allowed_actions(self) -> tuple[Branch, ...]:
        """Return the set of branches the Planner may emit given constraints.

        Rules (all "hard" — enforced by the Workflow before Planner emits):
            - STOP always allowed.
            - DN forbidden if:   used_DN is True  (no DN→DN)
                              OR every DN tool is masked as failed.
            - DC forbidden if:   used_DC is True  (no DC→DC)
                              OR every DC tool is masked as failed.
            - SR forbidden if:   used_SR is True  (no SR→SR)
                              OR every SR tool is masked as failed.
        No max_depth gate — the planner decides when to STOP.
        """
        allowed: list[Branch] = [BRANCH_STOP]
        # DN
        if (not self.history["used_DN"]) and any(
            not self.history[f"failed_{t}"] for t in DN_POOL
        ):
            allowed.append(BRANCH_DN)
        # DC
        if (not self.history["used_DC"]) and any(
            not self.history[f"failed_{t}"] for t in DC_POOL
        ):
            allowed.append(BRANCH_DC)
        # SR
        if (not self.history["used_SR"]) and any(
            not self.history[f"failed_{t}"] for t in SR_POOL
        ):
            allowed.append(BRANCH_SR)
        return tuple(allowed)

    def allowed_tools(self, branch: Branch) -> tuple[str, ...]:
        """Return the tools in `branch`'s pool that are not masked as failed."""
        if branch == BRANCH_DN:
            pool = DN_POOL
        elif branch == BRANCH_DC:
            pool = DC_POOL
        elif branch == BRANCH_SR:
            pool = SR_POOL
        else:
            pool = ()
        return tuple(t for t in pool if not self.history[f"failed_{t}"])


# ── Step / Workflow result records ───────────────────────────────────────────

@dataclass
class StepResult:
    """Bookkeeping for a single executed workflow step."""
    step_id:   int
    branch:    Branch                # "DN" | "DC"
    tool:      str                   # the actual tool name executed
    accepted:  bool                  # verifier said PASS/UNCERTAIN (not FAIL)
    rolled_back: bool                # if True: verifier FAIL → image restored to pre-step
    verifier_score:   float
    verifier_verdict: str            # "PASS" | "UNCERTAIN" | "FAIL"
    physics_verify_task: str         # what task hint we passed to the verifier
    elapsed_s: float
    # optional planner-side diagnostics (why did the Planner pick this branch?)
    planner_reason:   str = ""
    scheduler_reason: str = ""
    # ── Structured Plan snapshot ───────────────────────────────────────────
    # Populated by PlanBasedWorkflow only (SequentialWorkflow leaves them None).
    # plan_metadata : the planner's degradation-severity call at this step,
    #                 e.g. {"DN":"high","DC":"medium","DS":"absent"}.
    # plan_trajectory: the full REMAINING trajectory the planner emitted this
    #                  step (of which trajectory[0] is what actually ran).
    plan_metadata:   Optional[dict] = None
    plan_trajectory: Optional[list] = None


# ── Structured Plan output ───────────────────────────────────────────────────
# Replaces the old (action, reason) contract for LLMPlanner. See
#
# Level codes mirror v5 dataset GT labels level_dn / level_dc / level_ds
# ∈ {-1, 0, 1, 2}. The mapping lets us score planner metadata against the
# dataset without ambiguity.
LEVEL_CODES:    tuple[str, ...] = ("absent", "low", "medium", "high")
LEVEL_FROM_INT: dict[int, str]  = {-1: "absent", 0: "low", 1: "medium", 2: "high"}
LEVEL_TO_INT:   dict[str, int]  = {v: k for k, v in LEVEL_FROM_INT.items()}
DEG_AXES:       tuple[str, ...] = ("DN", "DC", "DS")


@dataclass
class PlannedStep:
    """One step of a planner-emitted trajectory: which branch, which tool.

    `branch` ∈ {DN, DC, SR} (STOP is represented by an empty trajectory).
    `tool`   must be a member of the branch's pool (DN_POOL / DC_POOL / SR_POOL).
    """
    branch: Branch
    tool:   str


@dataclass
class Plan:
    """Structured planner output — replaces the old (action, reason) tuple.

    metadata   : planner's severity estimate for each degradation axis.
                 keys = DEG_AXES, values ∈ LEVEL_CODES.
    trajectory : ORDERED list of remaining PlannedStep the planner intends
                 to execute. The workflow executes only
                 trajectory[0] then re-plans; the rest is a preview.
                 An EMPTY trajectory means STOP-now (identity output).
    raw_json   : the raw text the LLM emitted (for debug / audit).
    """
    metadata:   dict           # {"DN": "high", "DC": "medium", "DS": "absent"}
    trajectory: list           # list[PlannedStep]
    raw_json:   str = ""

    def is_stop(self) -> bool:
        """Empty trajectory → STOP-now (identity output)."""
        return len(self.trajectory) == 0

    def head(self) -> Optional[PlannedStep]:
        """First planned step (what the workflow actually executes next)."""
        return self.trajectory[0] if self.trajectory else None


@dataclass
class WorkflowResult:
    """End-of-workflow record (returned by SequentialWorkflow.run)."""
    y_input:    np.ndarray           # (H,W) float32 — original y
    x_final:    np.ndarray           # (H,W) float32 — final restored image
    steps:      list[StepResult]     # in execution order (may be empty for STOP-at-0)
    stopped_by: str                  # "planner_stop" | "max_depth" | "no_actions"
    total_time_s: float
    # Physics trajectory (one per step + initial φ(y)).
    phi_trajectory: list[np.ndarray] = field(default_factory=list)

    # ── convenience views (accepted vs all) ───────────────────────────────
    def accepted_steps(self) -> list[StepResult]:
        """Steps that were verifier-accepted (PASS/UNCERTAIN) — the REAL chain."""
        return [s for s in self.steps if s.accepted]

    def rolled_back_steps(self) -> list[StepResult]:
        """Steps that were rolled back (verifier FAIL) — diagnostic only."""
        return [s for s in self.steps if s.rolled_back]

    def chain_str(self) -> str:
        """Human-readable chain, ACCEPTED steps only ('identity' if empty)."""
        s = self.accepted_steps()
        return " → ".join(f"{x.branch}:{x.tool}" for x in s) if s else "identity"

    def depth_accepted(self) -> int:
        """Number of ACCEPTED steps — the true chain depth."""
        return len(self.accepted_steps())

    def summary(self) -> str:
        chain = self.chain_str()
        rb = len(self.rolled_back_steps())
        rb_str = f" (+{rb} rollbacks)" if rb else ""
        return (f"WorkflowResult(chain=[{chain}]{rb_str}, "
                f"depth={self.depth_accepted()}, "
                f"stopped_by={self.stopped_by}, time={self.total_time_s:.2f}s)")
