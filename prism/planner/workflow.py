"""Sequential and plan-based restoration workflows.

SequentialWorkflow
    re-perceive → planner.decide → scheduler.choose → execute → verify
    PASS/UNCERTAIN accept; FAIL rollback and mask that tool.

PlanBasedWorkflow
    re-perceive → planner.plan → execute trajectory[0] only → verify
    empty trajectory = STOP; then re-plan (no scheduler in the loop).

Invariants: φ(x_t) is fresh each iteration; FAIL masks only the tool used;
rollback does not advance depth (attempt counter still increments).
"""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

from prism.perception.physics_perception import physics_features_vec, FEATURE_NAMES
from prism.planner.planner    import BasePlanner
from prism.planner.scheduler  import BaseScheduler
from prism.planner.types      import (
    BRANCH_STOP, BRANCH_DN, BRANCH_DC, BRANCH_SR,
    DN_POOL, DC_POOL, SR_POOL,
    PlanningState, StepResult, WorkflowResult,
    _empty_history,
)

# Type alias for a tool callable: (image, **kwargs) -> image
ToolFn = Callable[..., np.ndarray]


# ── tool registry helper ─────────────────────────────────────────────────────

def _save_png(arr: np.ndarray, path: Path) -> None:
    """Persist a float32 [0,1] (H,W) image as an 8-bit PNG. Best-effort:
    swallows errors so debug plumbing can never crash a run."""
    try:
        import PIL.Image as _I
    except ImportError:
        return
    try:
        a = np.clip(arr, 0.0, 1.0)
        a = (a * 255.0 + 0.5).astype(np.uint8)
        path.parent.mkdir(parents=True, exist_ok=True)
        _I.fromarray(a).save(path)
    except Exception as e:
        print(f"[dump-io] png save warn {path.name}: {e}")


def build_default_tool_registry() -> dict[str, ToolFn]:
    """Re-export of ``prism.tools.registry.build_default_tool_registry``."""
    from prism.tools.registry import build_default_tool_registry as _build
    return _build()


# ── main workflow class ──────────────────────────────────────────────────────

class SequentialWorkflow:
    """Iterative Planner + Scheduler + Verifier loop.

    Parameters
    ----------
    planner    : BasePlanner    emits branch ∈ {STOP, DN, DC, SR}
    scheduler  : BaseScheduler  picks the tool inside the emitted branch
    verifier   : PhysicsVerifier  or None (skip physics verification)
    tools      : dict[str, ToolFn]  tool name → callable(image, **kwargs)
    max_attempts: safety net on total iterations including rollback retries (default 6)
    verbose    : print step-by-step decisions to stdout
    """

    def __init__(
        self,
        planner:      BasePlanner,
        scheduler:    BaseScheduler,
        verifier      = None,                # phaseD.physics_verifier.PhysicsVerifier | None
        tools:        Optional[dict[str, ToolFn]] = None,
        max_attempts: int  = 6,
        verbose:      bool = False,
    ):
        self.planner    = planner
        self.scheduler  = scheduler
        self.verifier   = verifier
        self.tools      = tools if tools is not None else build_default_tool_registry()
        self.max_attempts = int(max_attempts)
        self.verbose    = bool(verbose)

        # Sanity check: every tool referenced by the pools must resolve.
        missing = [t for t in (DN_POOL + DC_POOL + SR_POOL) if t not in self.tools]
        if missing:
            raise ValueError(f"tool registry missing pool tools: {missing}")

    # ── public API ───────────────────────────────────────────────────────────

    def run(self, y_input: np.ndarray) -> WorkflowResult:
        """Execute the planner loop on `y_input`.  Returns WorkflowResult."""
        if y_input.ndim != 2:
            raise ValueError(f"expected (H,W) image, got shape {y_input.shape}")
        y = y_input.astype(np.float32).copy()

        t_start = time.perf_counter()

        # Initial perception — φ(y) is fixed for the whole workflow (state input).
        phi_y = physics_features_vec(y).astype(np.float64)
        state = PlanningState(
            phi_y=phi_y.copy(),
            phi_curr=phi_y.copy(),         # at t=0, current == y
            phi_prev=None,
            depth=0,
            history=_empty_history(),
        )

        steps: list[StepResult] = []
        phi_traj: list[np.ndarray] = [phi_y.copy()]
        x = y.copy()                        # current best image
        attempts = 0
        stopped_by = "planner_stop"

        while True:
            # Guard against pathological retry loops.
            if attempts >= self.max_attempts:
                stopped_by = "max_attempts"
                break

            # Attach current image so vision-capable planners can see x_t.
            state = replace(state, x_curr=x)

            # If the planner has no legal non-STOP action, terminate.
            allowed = state.allowed_actions()
            if allowed == (BRANCH_STOP,):
                # Nothing left to do — call planner so a STOP reason is recorded.
                br, why = self.planner.decide(state)
                self._log(f"[t={state.depth}] planner→{br}  ({why})")
                stopped_by = "no_actions"
                break

            # 1) Planner
            branch, why_p = self.planner.decide(state)
            self._log(f"[t={state.depth}] planner→{branch}  ({why_p})")
            if branch == BRANCH_STOP:
                stopped_by = "planner_stop"
                break

            if branch not in allowed:
                # Defensive: planner emitted a masked action. Log and STOP.
                self._log(f"[t={state.depth}] WARN planner returned masked branch "
                          f"{branch!r}, allowed={allowed} → forcing STOP")
                stopped_by = "planner_illegal"
                break

            # 2) Scheduler
            tool, why_s = self.scheduler.choose(branch, state)
            self._log(f"[t={state.depth}]  scheduler→{tool}  ({why_s})")
            if tool not in state.allowed_tools(branch):
                self._log(f"[t={state.depth}]  WARN scheduler returned masked tool "
                          f"{tool!r}, allowed={state.allowed_tools(branch)} → STOP")
                stopped_by = "scheduler_illegal"
                break

            # 3) Execute the tool
            t0 = time.perf_counter()
            try:
                y_next = self.tools[tool](x)
                y_next = np.clip(y_next, 0.0, 1.0).astype(np.float32)
                exec_ok = True
                exec_err = ""
            except Exception as e:
                y_next = x
                exec_ok = False
                exec_err = f"exec_error: {e}"
            elapsed = time.perf_counter() - t0

            # 4) Physics verification against current state x_t (Alg. 1)
            verdict, score, task_used = "PASS", 1.0, self._task_hint(state, branch)
            if exec_ok and self.verifier is not None:
                pp = self._physics_params()
                task_d = branch if branch in ("DN", "DC", "SR") else task_used
                vr = self.verifier.verify(
                    x, y_next, task=task_d,
                    psf_sigma=pp.get("psf_sigma"),
                    haze_weight=pp.get("haze_weight"),
                    haze_sigma=pp.get("haze_sigma"),
                )
                verdict = vr.verdict
                score = float(vr.score)
                task_used = task_d

            # 5) Accept / rollback + mask
            if not exec_ok or verdict == "FAIL":
                # Rollback: image unchanged, mask the tool.
                new_hist = dict(state.history)
                new_hist[f"failed_{tool}"] = True
                state = replace(state, history=new_hist)
                actual_verdict = verdict if exec_ok else "EXEC_FAIL"
                steps.append(StepResult(
                    step_id=len(steps), branch=branch, tool=tool,
                    accepted=False, rolled_back=True,
                    verifier_score=score, verifier_verdict=actual_verdict,
                    physics_verify_task=task_used,
                    elapsed_s=elapsed,
                    planner_reason=why_p,
                    scheduler_reason=why_s + (f" | {exec_err}" if exec_err else ""),
                ))
                self._log(f"[t={state.depth}]  {tool} verdict={verdict} "
                          f"score={score:.3f}  → ROLLBACK+MASK")
                # Notify LLMPlanner of the rollback so it can update session memory
                if hasattr(self.planner, "notify_rollback"):
                    self.planner.notify_rollback(
                        branch=branch, tool=tool,
                        step=state.depth,
                        verdict=actual_verdict, score=score,
                    )
                attempts += 1
                # Do NOT increment depth: the step "didn't happen".
                continue

            # PASS → accept (Eq. 3 is binary)
            x = y_next
            new_hist = dict(state.history)
            new_hist[f"used_{tool}"]  = True
            new_hist[f"used_{branch}"] = True
            phi_next = physics_features_vec(x).astype(np.float64)
            phi_traj.append(phi_next.copy())
            state = replace(
                state,
                phi_prev=state.phi_curr.copy(),
                phi_curr=phi_next,
                depth=state.depth + 1,
                history=new_hist,
            )
            steps.append(StepResult(
                step_id=len(steps), branch=branch, tool=tool,
                accepted=True, rolled_back=False,
                verifier_score=score, verifier_verdict=verdict,
                physics_verify_task=task_used,
                elapsed_s=elapsed,
                planner_reason=why_p,
                scheduler_reason=why_s,
            ))
            self._log(f"[t={state.depth}]  {tool} verdict={verdict} "
                      f"score={score:.3f}  → ACCEPTED")
            attempts += 1

        total_time = time.perf_counter() - t_start
        return WorkflowResult(
            y_input=y_input.astype(np.float32).copy(),
            x_final=x,
            steps=steps,
            stopped_by=stopped_by,
            total_time_s=total_time,
            phi_trajectory=phi_traj,
        )

    # ── private helpers ──────────────────────────────────────────────────────

    def _task_hint(self, state: PlanningState, next_branch: str) -> str:
        """Task hint passed to PhysicsVerifier.verify.

        Reflects the CUMULATIVE task after applying `next_branch`:
            - only DN so far + next=DN  → "DN"
            - only DC so far + next=DC  → "DC"
            - either DN before + next=DC → "DN+DC"
            - either DC before + next=DN → "DN+DC"
            - never used and next=DN     → "DN"
            - never used and next=DC     → "DC"
            - next=SR (bicubic / tv_upsample) → cumulative DN+DC history,
              because SR tools are pure upsampling; they add no new DN or DC
              correction, so the forward model is whatever was applied before.
        """
        used_dn = state.history["used_DN"] or next_branch == BRANCH_DN
        used_dc = state.history["used_DC"] or next_branch == BRANCH_DC
        if used_dn and used_dc:
            return "DN+DC"
        if used_dn:
            return "DN"
        if used_dc:
            return "DC"
        return "identity"

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _physics_params(self) -> Dict[str, Optional[float]]:
        """Extract per-sample physics params for the verifier.

        Reads `self.planner._current_meta["modality_params"]` if the planner
        exposes it (set via `LLMPlanner.set_current_sample(sid, modality_params=...)`).
        Returns a dict with keys {psf_sigma, haze_weight, haze_sigma}; missing
        entries are None → verifier falls back to its instance-level psf_sigma
        and no-haze forward model.

        This is the ONE place the workflow asks the planner for forward-model
        parameters; keeping it isolated means adding e.g. anisotropic PSF
        later is a one-method change.
        """
        mp: Dict[str, Any] = {}
        meta = getattr(getattr(self, "planner", None), "_current_meta", None)
        if isinstance(meta, dict):
            mp = meta.get("modality_params") or {}
        return {
            "psf_sigma":   mp.get("psf_sigma"),
            "haze_weight": mp.get("haze_weight"),
            "haze_sigma":  mp.get("haze_sigma"),
        }


# ── Plan-based workflow ─────────────────────────────────────────────────────

class PlanBasedWorkflow:
    """Closed-loop workflow driven by LLMPlanner.plan() → Plan.

    Differs from SequentialWorkflow in three ways:
      1. No scheduler — tool comes from plan.trajectory[0].tool (planner picks both).
      2. Each iteration re-calls planner (full re-plan on new state).
      3. Records the FULL plan (metadata + trajectory) into each StepResult
         so downstream can compute plan-validity metrics against dataset GT.

    All accept / rollback / verifier / fail-mask / attempt-cap semantics are
    identical to SequentialWorkflow.

    Parameters
    ----------
    planner      : an object with `.plan(state) -> Plan`.  Typically LLMPlanner.
    verifier     : PhysicsVerifier or None (skip physics verification)
    tools        : dict[str, ToolFn]
    max_attempts : safety cap on total iterations including rollback retries
    verbose      : print step-by-step decisions to stdout
    """

    def __init__(
        self,
        planner,                                      # duck-typed on .plan()
        verifier      = None,
        tools:        Optional[dict[str, ToolFn]] = None,
        max_attempts: int  = 6,
        verbose:      bool = False,
        memory_bank   = None,   # MemoryBank | None — Alg.1 EVOLVE inside loop
        sample_meta:  Optional[dict] = None,
    ):
        if not hasattr(planner, "plan"):
            raise TypeError(
                f"PlanBasedWorkflow needs a planner with .plan(state) → Plan; "
                f"got {type(planner).__name__} without such a method."
            )
        self.planner    = planner
        self.verifier   = verifier
        self.tools      = tools if tools is not None else build_default_tool_registry()
        self.max_attempts = int(max_attempts)
        self.verbose    = bool(verbose)
        self.memory_bank = memory_bank
        self.sample_meta = dict(sample_meta or {})

        missing = [t for t in (DN_POOL + DC_POOL + SR_POOL) if t not in self.tools]
        if missing:
            raise ValueError(f"tool registry missing pool tools: {missing}")

        # dump-io: when set, run() persists step-by-step {input, tool_output}
        # PNGs plus a step-meta.txt per sample, and propagates the same dir
        # to `self.planner.dump_io_dir` so the planner writes prompt+completion
        # per plan() call side-by-side.  Zero cost when None.
        self.dump_io_dir: Optional[Path] = None
        self.dump_io_sid: Optional[int]  = None

    # ── public API ───────────────────────────────────────────────────────────

    def run(self, y_input: np.ndarray) -> WorkflowResult:
        """Execute the plan loop on `y_input`.  Returns WorkflowResult."""
        if y_input.ndim != 2:
            raise ValueError(f"expected (H,W) image, got shape {y_input.shape}")
        y = y_input.astype(np.float32).copy()

        # dump-io: propagate the run-scope dir/sid to the planner (so its
        # plan() calls persist prompt+completion into the same folder), then
        # save the raw input image and a per-sample step-meta log header.
        _dump_dir: Optional[Path] = None
        _step_log: list[str]      = []
        if self.dump_io_dir is not None:
            _dump_dir = Path(self.dump_io_dir)
            _dump_dir.mkdir(parents=True, exist_ok=True)
            if hasattr(self.planner, "dump_io_dir"):
                self.planner.dump_io_dir = _dump_dir
                self.planner.dump_io_sid = self.dump_io_sid
                self.planner._dump_call_idx = 0
            _tag = (f"sid{int(self.dump_io_sid):05d}"
                    if self.dump_io_sid is not None else "sidNONE")
            _save_png(y_input, _dump_dir / f"{_tag}_y_input.png")

        t_start = time.perf_counter()

        phi_y = physics_features_vec(y).astype(np.float64)
        state = PlanningState(
            phi_y=phi_y.copy(),
            phi_curr=phi_y.copy(),
            phi_prev=None,
            depth=0,
            history=_empty_history(),
        )

        steps: list[StepResult] = []
        phi_traj: list[np.ndarray] = [phi_y.copy()]
        x = y.copy()
        attempts = 0
        stopped_by = "planner_stop"

        while True:
            if attempts >= self.max_attempts:
                stopped_by = "max_attempts"
                break

            state = replace(state, x_curr=x)

            allowed = state.allowed_actions()
            # If only STOP is left, ask the planner once (for a metadata
            # snapshot at the terminal state) and terminate.
            if allowed == (BRANCH_STOP,):
                _ = self.planner.plan(state)
                stopped_by = "no_actions"
                break

            # 1) Planner emits full Plan (metadata + trajectory)
            plan_obj = self.planner.plan(state)
            self._log(f"[t={state.depth}] plan  meta={plan_obj.metadata}  "
                      f"trajectory=" + str([(s.branch, s.tool) for s in plan_obj.trajectory]))
            if plan_obj.is_stop():
                stopped_by = "planner_stop"
                break

            head = plan_obj.head()
            branch, tool = head.branch, head.tool

            # 2) Legality gates (planner's own plan() should already have
            # cleaned these, but stay defensive so eval can't crash).
            if branch not in allowed:
                self._log(f"[t={state.depth}] WARN planner emitted masked branch "
                          f"{branch!r}, allowed={allowed} → forcing STOP")
                stopped_by = "planner_illegal"
                break
            if tool not in state.allowed_tools(branch):
                self._log(f"[t={state.depth}] WARN planner emitted masked tool "
                          f"{tool!r} for branch {branch!r} → forcing STOP")
                stopped_by = "planner_illegal_tool"
                break

            # Snapshot the plan (metadata + trajectory) for this step.
            plan_meta_snap = dict(plan_obj.metadata)
            plan_traj_snap = [{"branch": s.branch, "tool": s.tool}
                              for s in plan_obj.trajectory]

            # 3) Execute the head-step tool
            # Pass psf_sigma when the active sample has optics metadata so
            # DC tools (usrnet / dpir / wiener wrappers) can condition on PSF.
            t0 = time.perf_counter()
            try:
                _pp = self._physics_params()
                _kw = {}
                if _pp.get("psf_sigma") is not None:
                    _kw["psf_sigma"] = float(_pp["psf_sigma"])
                y_next = self.tools[tool](x, **_kw) if _kw else self.tools[tool](x)
                y_next = np.clip(y_next, 0.0, 1.0).astype(np.float32)
                exec_ok = True
                exec_err = ""
            except TypeError:
                # Tool does not accept kwargs — fall back to positional-only.
                try:
                    y_next = self.tools[tool](x)
                    y_next = np.clip(y_next, 0.0, 1.0).astype(np.float32)
                    exec_ok = True
                    exec_err = ""
                except Exception as e:
                    y_next = x
                    exec_ok = False
                    exec_err = f"exec_error: {e}"
            except Exception as e:
                y_next = x
                exec_ok = False
                exec_err = f"exec_error: {e}"
            elapsed = time.perf_counter() - t0

            # 4) Physics verification against *current* state x_t (Alg. 1).
            phi_before = state.phi_curr.copy()
            verdict, score, task_used = "PASS", 1.0, self._task_hint(state, branch)
            if exec_ok and self.verifier is not None:
                pp = self._physics_params()
                # Prefer the planner branch as task d when it is DN/DC/SR.
                task_d = branch if branch in ("DN", "DC", "SR") else task_used
                vr = self.verifier.verify(
                    x, y_next, task=task_d,
                    psf_sigma=pp.get("psf_sigma"),
                    haze_weight=pp.get("haze_weight"),
                    haze_sigma=pp.get("haze_sigma"),
                )
                verdict = vr.verdict
                score = float(vr.score)
                task_used = task_d

            # dump-io: save this step's input + tool output before we branch
            # on accept/reject so the verdict is captured in the meta.
            if _dump_dir is not None:
                _sidx = len(steps)   # id this step will get in StepResult
                _tag_ = (f"sid{int(self.dump_io_sid):05d}"
                         if self.dump_io_sid is not None else "sidNONE")
                _save_png(x,      _dump_dir / f"{_tag_}_step{_sidx}_before.png")
                _save_png(y_next, _dump_dir / f"{_tag_}_step{_sidx}_after.png")
                _step_log.append(
                    f"step {_sidx:>2}  branch={branch}  tool={tool}  "
                    f"verify={verdict}  score={score:.4f}  "
                    f"exec_ok={exec_ok}  elapsed={elapsed:.2f}s  "
                    f"plan_meta={plan_meta_snap}  "
                    f"plan_trajectory={plan_traj_snap}"
                )

            # 5) Accept / rollback + mask (Alg. 1: x←x_t, EXCLUDE(u_t))
            if not exec_ok or verdict == "FAIL":
                new_hist = dict(state.history)
                new_hist[f"failed_{tool}"] = True
                state = replace(state, history=new_hist)
                actual_verdict = verdict if exec_ok else "EXEC_FAIL"
                steps.append(StepResult(
                    step_id=len(steps), branch=branch, tool=tool,
                    accepted=False, rolled_back=True,
                    verifier_score=score, verifier_verdict=actual_verdict,
                    physics_verify_task=task_used,
                    elapsed_s=elapsed,
                    planner_reason="",          # retired under Plan contract
                    scheduler_reason=exec_err,
                    plan_metadata=plan_meta_snap,
                    plan_trajectory=plan_traj_snap,
                ))
                self._log(f"[t={state.depth}]  {tool} verdict={verdict} "
                          f"score={score:.3f}  → ROLLBACK+MASK")
                if hasattr(self.planner, "notify_rollback"):
                    self.planner.notify_rollback(
                        branch=branch, tool=tool,
                        step=state.depth,
                        verdict=actual_verdict, score=score,
                    )
                # Alg. 1 line 18: EVOLVE even on reject (negative feedback).
                self._evolve_step(
                    phi_before, phi_before, branch, tool,
                    actual_verdict, score, step_idx=len(steps) - 1,
                )
                attempts += 1
                # depth NOT incremented on rollback (the step "didn't happen")
                continue

            # PASS → accept (Eq. 3 has no UNCERTAIN band)
            x = y_next
            new_hist = dict(state.history)
            new_hist[f"used_{tool}"]   = True
            new_hist[f"used_{branch}"] = True
            phi_next = physics_features_vec(x).astype(np.float64)
            phi_traj.append(phi_next.copy())
            state = replace(
                state,
                phi_prev=state.phi_curr.copy(),
                phi_curr=phi_next,
                depth=state.depth + 1,
                history=new_hist,
            )
            steps.append(StepResult(
                step_id=len(steps), branch=branch, tool=tool,
                accepted=True, rolled_back=False,
                verifier_score=score, verifier_verdict=verdict,
                physics_verify_task=task_used,
                elapsed_s=elapsed,
                planner_reason="",
                scheduler_reason="",
                plan_metadata=plan_meta_snap,
                plan_trajectory=plan_traj_snap,
            ))
            self._log(f"[t={state.depth}]  {tool} verdict={verdict} "
                      f"score={score:.3f}  → ACCEPTED")
            # Alg. 1 line 18: EVOLVE after each verified step.
            self._evolve_step(
                phi_before, phi_next, branch, tool,
                verdict, score, step_idx=len(steps) - 1,
            )
            attempts += 1

        total_time = time.perf_counter() - t_start

        # dump-io: flush per-sample step log + final image
        if _dump_dir is not None:
            _tag = (f"sid{int(self.dump_io_sid):05d}"
                    if self.dump_io_sid is not None else "sidNONE")
            _save_png(x, _dump_dir / f"{_tag}_x_final.png")
            (_dump_dir / f"{_tag}_steps.txt").write_text(
                f"stopped_by = {stopped_by}\n"
                f"total_time_s = {total_time:.3f}\n"
                f"n_steps = {len(steps)}\n\n"
                + "\n".join(_step_log)
            )

        return WorkflowResult(
            y_input=y_input.astype(np.float32).copy(),
            x_final=x,
            steps=steps,
            stopped_by=stopped_by,
            total_time_s=total_time,
            phi_trajectory=phi_traj,
        )

    # ── private helpers (identical to SequentialWorkflow) ────────────────────

    def _evolve_step(self, phi_before, phi_after, branch, tool,
                     verdict, score, step_idx: int) -> None:
        """Paper Alg. 1 EVOLVEMEMORY — no-op when memory_bank is None."""
        if self.memory_bank is None:
            return
        from prism.planner.memory.online_admission import evolve_memory_step
        evolve_memory_step(
            self.memory_bank,
            phi_before=phi_before,
            phi_after=phi_after,
            branch=branch,
            tool=tool,
            verdict="PASS" if verdict == "PASS" else "FAIL",
            score=float(score),
            sample_meta=self.sample_meta,
            step_idx=step_idx,
        )

    def _task_hint(self, state: PlanningState, next_branch: str) -> str:
        """Cumulative task hint for PhysicsVerifier — same rules as SequentialWorkflow."""
        used_dn = state.history["used_DN"] or next_branch == BRANCH_DN
        used_dc = state.history["used_DC"] or next_branch == BRANCH_DC
        if used_dn and used_dc:
            return "DN+DC"
        if used_dn:
            return "DN"
        if used_dc:
            return "DC"
        return "identity"

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _physics_params(self) -> Dict[str, Optional[float]]:
        """See SequentialWorkflow._physics_params for the contract."""
        mp: Dict[str, Any] = {}
        meta = getattr(getattr(self, "planner", None), "_current_meta", None)
        if isinstance(meta, dict):
            mp = meta.get("modality_params") or {}
        # Prefer sample_meta modality_params when set on the workflow.
        sm = (self.sample_meta or {}).get("modality_params") or {}
        for k in ("psf_sigma", "haze_weight", "haze_sigma"):
            if sm.get(k) is not None:
                mp[k] = sm[k]
        return {
            "psf_sigma":   mp.get("psf_sigma"),
            "haze_weight": mp.get("haze_weight"),
            "haze_sigma":  mp.get("haze_sigma"),
        }


# ── smoke test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """Toy smoke test using a mock tool registry + HeuristicPlanner + HeuristicScheduler.

    Does NOT load SwinIR / BM3D — uses fake tools so this file can be exercised
    standalone.  The real integration test lives in test_planner_smoke.py.
    """
    import warnings
    warnings.filterwarnings("ignore")

    from prism.planner.planner   import HeuristicPlanner
    from prism.planner.scheduler import HeuristicScheduler

    rng = np.random.default_rng(0)
    H, W = 128, 128
    # A synthetic noisy blurred image so φ(x) actually varies
    from scipy.ndimage import gaussian_filter
    clean = gaussian_filter(rng.random((H, W)), sigma=3.0).astype(np.float32)
    clean = (clean - clean.min()) / (clean.max() - clean.min() + 1e-6)
    y = np.clip(gaussian_filter(clean, sigma=1.5) + rng.normal(0, 0.05, (H, W)), 0, 1).astype(np.float32)

    # Mock tools — cheap ops that visibly change the physics
    def fake_bm3d(x, **_):      return gaussian_filter(x, 0.7).astype(np.float32)
    def fake_nlm(x, **_):       return gaussian_filter(x, 0.6).astype(np.float32)
    def fake_rl(x, **_):        return np.clip(2*x - gaussian_filter(x, 1.0), 0, 1).astype(np.float32)
    def fake_wiener(x, **_):    return np.clip(1.5*x - 0.5*gaussian_filter(x, 1.0), 0, 1).astype(np.float32)
    def fake_bicubic(x, **_):   return np.clip(gaussian_filter(x, 0.4), 0, 1).astype(np.float32)
    def fake_tv_up(x, **_):     return np.clip(gaussian_filter(x, 0.3), 0, 1).astype(np.float32)

    mock_tools = {"bm3d": fake_bm3d, "nlm": fake_nlm,
                  "rl": fake_rl, "wiener": fake_wiener,
                  "bicubic": fake_bicubic, "tv_upsample": fake_tv_up}

    wf = SequentialWorkflow(
        planner=HeuristicPlanner(),
        scheduler=HeuristicScheduler(),
        verifier=None,                # skip verifier for pure smoke test
        tools=mock_tools,
        max_attempts=6,
        verbose=True,
    )

    print("── smoke test: noisy + blurry synthetic image ──")
    res = wf.run(y)
    print(res.summary())
    for s in res.steps:
        print(f"   step[{s.step_id}] {s.branch}:{s.tool}  planner=({s.planner_reason})")
