"""Memory evolution helpers — paper §3.4 / Algorithm 1.

Primary path (Alg. 1 line 18, inside the loop):
    evolve_memory_step(...)  — admit one verified (state, action) after VERIFY.

Legacy whole-trace gate (optional offline / ablation):
    admit_trace(...)         — three-signal AND over a finished WorkflowResult.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from prism.planner.memory.bank import MemoryBank

# ────────────────────────────────────────────────────────────────────────────
# Defaults — tunable via admit_trace(..., **cfg)
# ────────────────────────────────────────────────────────────────────────────
DEFAULT_TAU_STEP_MEAN      = 0.40      # signal A floor on mean per-step score
DEFAULT_TAU_END_SCORE      = 0.40      # signal B floor on end-to-end score
DEFAULT_END_ALLOWED        = frozenset({"PASS"})  # Eq.(3) is binary accept/reject
DEFAULT_DEDUP_SIM          = 0.95
DEFAULT_ONLINE_STRENGTH    = 1.0       # below oracle's ~1.4–2.6; grows via feedback
_FAIL_VERDICTS             = frozenset({"FAIL", "EXEC_FAIL"})


def evolve_memory_step(
    bank: MemoryBank,
    *,
    phi_before,
    phi_after,
    branch: str,
    tool: str,
    verdict: str,
    score: float,
    sample_meta: Optional[Dict[str, Any]] = None,
    step_idx: int = 0,
    src: str = "online",
    dedup_sim_threshold: float = DEFAULT_DEDUP_SIM,
    online_init_strength: float = DEFAULT_ONLINE_STRENGTH,
) -> Dict[str, Any]:
    """Algorithm 1 EVOLVEMEMORY for one step (paper §3.4).

    - ACCEPT (verdict == PASS): admit the transition, or strength++ on dedup hit.
    - REJECT (FAIL): do not insert; optionally demote a near-duplicate prior
      via negative feedback (mislead / confidence penalty).
    """
    meta = sample_meta or {}
    action = f"{branch}:{tool}"
    out: Dict[str, Any] = {"action": action, "verdict": verdict, "added": 0, "dedup": 0}

    if verdict != "PASS":
        # Selective eviction signal (ii): frequently retrieved but misleading.
        nearest_id, sim = _nearest_dedup(
            bank, phi_before, action, meta, dedup_sim_threshold
        )
        if nearest_id is not None:
            bank.feedback(nearest_id, correct=False)
            out["feedback_neg"] = nearest_id
            out["sim"] = sim
        return out

    nearest_id, sim = _nearest_dedup(
        bank, phi_before, action, meta, dedup_sim_threshold
    )
    if nearest_id is not None:
        bank.feedback(nearest_id, correct=True)
        out["dedup"] = 1
        out["entry_id"] = nearest_id
        out["sim"] = sim
        return out

    eid = bank.add(
        phi=np.asarray(phi_before, dtype=np.float32),
        chain=action,
        phi_after=np.asarray(phi_after, dtype=np.float32),
        step_idx=int(step_idx),
        verifier_score=float(score),
        verifier_verdict=str(verdict),
        strength=float(online_init_strength),
        src=src,
        status="committed",
        structure=meta.get("structure") or "unknown",
        modality=meta.get("modality"),
        pixel_size_nm=meta.get("pixel_size_nm"),
        objective_na=meta.get("objective_na"),
        acq_params=meta.get("modality_params"),
    )
    out["added"] = 1
    out["entry_id"] = eid
    return out


@dataclass
class AdmissionResult:
    """Outcome of a single admit_trace() call."""
    admitted:  bool
    reason:    str              # short tag: "ok" / "reject:C/not-natural-stop" / etc.
    n_steps:   int              # number of accepted steps in the trace
    n_added:   int              # new entries inserted into the bank
    n_dedup:   int              # near-neighbors matched → feedback() instead of add()
    signals:   Dict[str, Any] = field(default_factory=dict)


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────
def _trace_cumulative_task(accepted_steps) -> str:
    """Collapse an entire accepted-step list into a single PhysicsVerifier task tag.

    Mirrors the per-step `_task_hint_cumulative` used in
    build_v5_oracle_stepwise_bank.py and workflow._task_hint, but scanned over
    all accepted branches at once (not up-to-current).
    """
    used_dn = used_dc = used_sr = False
    for s in accepted_steps:
        br = getattr(s, "branch", "")
        if   br == "DN": used_dn = True
        elif br == "DC": used_dc = True
        elif br == "SR": used_sr = True
    if used_sr:               return "DN+DC"
    if used_dn and used_dc:   return "DN+DC"
    if used_dn:               return "DN"
    if used_dc:               return "DC"
    return "identity"


def _signal_A(accepted_steps, tau_step_mean: float) -> Dict[str, Any]:
    """Per-step verifier aggregate."""
    verdicts = [getattr(s, "verifier_verdict", "") for s in accepted_steps]
    scores   = [float(getattr(s, "verifier_score", 0.0)) for s in accepted_steps]
    bad = [v for v in verdicts if v in _FAIL_VERDICTS]
    mean_score = float(np.mean(scores)) if scores else 1.0   # identity trace: vacuous pass
    ok = (len(bad) == 0) and (mean_score >= tau_step_mean)
    return dict(
        ok         = ok,
        verdicts   = verdicts,
        mean_score = mean_score,
        n_fail     = len(bad),
        tau        = tau_step_mean,
    )


def _signal_B(verifier, y_input, x_final, task_cum, sample_meta,
              tau_end_score: float, allowed: frozenset) -> Dict[str, Any]:
    """End-to-end verifier self-consistency."""
    mp = sample_meta.get("modality_params", {}) or {}
    psf    = float(mp.get("psf_sigma", 0.0))
    hw_raw = float(mp.get("haze_weight", 0.0))
    hs_raw = float(mp.get("haze_sigma",  0.0))
    try:
        vr = verifier.verify(
            np.asarray(y_input, dtype=np.float32),
            np.asarray(x_final, dtype=np.float32),
            task        = task_cum,
            psf_sigma   = psf if psf > 0 else None,
            haze_weight = hw_raw if hw_raw > 0 else None,
            haze_sigma  = hs_raw if hs_raw > 0 else None,
        )
        verdict = str(vr.verdict)
        score   = float(vr.score)
        err     = ""
    except Exception as e:                                   # pragma: no cover
        verdict, score, err = "EXEC_FAIL", 0.0, f"{type(e).__name__}: {e}"
    ok = (verdict in allowed) and (score >= tau_end_score)
    return dict(
        ok      = ok,
        verdict = verdict,
        score   = score,
        task    = task_cum,
        tau     = tau_end_score,
        allowed = sorted(allowed),
        err     = err,
    )


def _signal_C(result, require_natural_stop: bool) -> Dict[str, Any]:
    """Chain natural STOP."""
    stopped_by = str(getattr(result, "stopped_by", ""))
    ok = (not require_natural_stop) or (stopped_by == "planner_stop")
    return dict(ok=ok, stopped_by=stopped_by, require=require_natural_stop)


def _nearest_dedup(bank: MemoryBank, phi_before, action: str, sample_meta,
                   dedup_sim: float):
    """Return (entry_id_to_feedback, top_sim) if a near-duplicate exists, else (None, top_sim)."""
    s1, _ = bank.query_two_stage(
        np.asarray(phi_before, dtype=np.float32),
        k1 = 1,
        k2 = 1,                       # we only need stage-1 top-1; keep stage-2 tiny
        structure = sample_meta.get("structure") or "unknown",
        modality  = sample_meta.get("modality"),
        clip_emb  = None,
        pixel_size_nm = sample_meta.get("pixel_size_nm"),
        objective_na  = sample_meta.get("objective_na"),
        acq_params    = None,
    )
    if not s1:
        return None, 0.0
    entry, sim, _ = s1[0]
    if sim >= dedup_sim and entry.chain == action:
        return entry.entry_id, sim
    return None, sim


# ────────────────────────────────────────────────────────────────────────────
# Main entry point
# ────────────────────────────────────────────────────────────────────────────
def admit_trace(
    bank:         MemoryBank,
    result:       Any,                 # WorkflowResult (avoid hard dep)
    verifier:     Any,                 # PhysicsVerifier
    sample_meta:  Dict[str, Any],      # keys: structure, modality, pixel_size_nm,
                                       #       objective_na, modality_params
    trace_id:     int,
    *,
    tau_step_mean:       float      = DEFAULT_TAU_STEP_MEAN,
    tau_end_score:       float      = DEFAULT_TAU_END_SCORE,
    end_allowed_verdicts: Any       = DEFAULT_END_ALLOWED,
    require_natural_stop: bool      = True,
    dedup_sim_threshold: float      = DEFAULT_DEDUP_SIM,
    online_init_strength: float     = DEFAULT_ONLINE_STRENGTH,
    reject_on_rollback:  bool       = False,
    allow_identity_admission: bool  = True,
    dry_run:             bool       = False,
    ungated:             bool       = False,
) -> AdmissionResult:
    """Evaluate a finished trace and conditionally commit it to the bank.

    Parameters
    ----------
    bank : MemoryBank
        Schema-v5 bank; this call may insert new entries or feedback() existing ones.
    result : WorkflowResult (duck-typed)
        Must expose: `y_input`, `x_final`, `accepted_steps()`, `stopped_by`,
        `phi_trajectory`.  (We never mutate it.)
    verifier : PhysicsVerifier (duck-typed)
        Must expose `verify(x_deg, y_hat, task=, psf_sigma=, haze_weight=, haze_sigma=)`.
    sample_meta : dict
        Per-sample context: structure (str), modality (str), pixel_size_nm (float),
        objective_na (float), modality_params (dict with psf_sigma / haze_weight /
        haze_sigma).  The caller is responsible for having pre-computed
        `psf_sigma = sqrt(sigma_psf_opt**2 + dc_blur**2)` in modality_params.
    trace_id : int
        Monotonic id used in `src="online:tid={trace_id}"` for provenance.
    dry_run : bool
        If True, compute all three signals + nearest-neighbor lookups but DO NOT
        mutate the bank.  `n_added` / `n_dedup` are counted as if the add had
        happened.

    Returns
    -------
    AdmissionResult
    """
    end_allowed = frozenset(end_allowed_verdicts)

    accepted = list(result.accepted_steps())
    phi_traj = list(getattr(result, "phi_trajectory", []))

    # ── Signal C: natural stop ──────────────────────────────────────────────
    sig_c = _signal_C(result, require_natural_stop)
    # ── Signal A: per-step verifier aggregate ───────────────────────────────
    sig_a = _signal_A(accepted, tau_step_mean)
    # ── Signal B: end-to-end verifier self-consistency ──────────────────────
    task_cum = _trace_cumulative_task(accepted)
    sig_b = _signal_B(verifier, result.y_input, result.x_final, task_cum,
                      sample_meta, tau_end_score, end_allowed)
    signals = {"A": sig_a, "B": sig_b, "C": sig_c}

    # Optional stricter gate: reject any trace that had a rollback.
    rollback_count = len(result.rolled_back_steps()) \
        if hasattr(result, "rolled_back_steps") else 0
    signals["rollbacks"] = rollback_count

    def _reject(reason: str) -> AdmissionResult:
        return AdmissionResult(
            admitted = False,
            reason   = reason,
            n_steps  = len(accepted),
            n_added  = 0,
            n_dedup  = 0,
            signals  = signals,
        )

    # Ungated ablation: still *compute* A/B/C for logging, but never reject.
    if not ungated:
        if not sig_c["ok"]:
            return _reject(f"reject:C/not-natural-stop[{sig_c['stopped_by']}]")
        if not sig_a["ok"]:
            return _reject(
                f"reject:A/n_fail={sig_a['n_fail']}"
                f",mean={sig_a['mean_score']:.3f}<{tau_step_mean}"
                if sig_a["n_fail"] == 0 else
                f"reject:A/n_fail={sig_a['n_fail']}"
            )
        if not sig_b["ok"]:
            return _reject(
                f"reject:B/{sig_b['verdict']}({sig_b['score']:.2f}),task={task_cum}"
            )
        if reject_on_rollback and rollback_count > 0:
            return _reject(f"reject:rollback({rollback_count})")
    else:
        signals["ungated"] = True

    # Identity trace: no steps to insert; optionally record phi_y as STOP.
    if len(accepted) == 0:
        if not allow_identity_admission:
            return _reject("reject:identity-disallowed")
        if phi_traj:
            if not dry_run:
                bank.add(
                    phi            = phi_traj[0],
                    chain          = "identity",
                    phi_after      = phi_traj[0],
                    step_idx       = 0,
                    verifier_score = 1.0,
                    verifier_verdict = "STOP",
                    strength       = online_init_strength,
                    src            = f"online:tid={trace_id}",
                    status         = "committed",
                    structure      = sample_meta.get("structure") or "unknown",
                    modality       = sample_meta.get("modality"),
                    pixel_size_nm  = sample_meta.get("pixel_size_nm"),
                    objective_na   = sample_meta.get("objective_na"),
                )
            return AdmissionResult(
                admitted=True, reason="ok:identity",
                n_steps=0, n_added=1, n_dedup=0, signals=signals,
            )
        # Identity trace with no phi_trajectory is pathological — skip quietly.
        return _reject("reject:identity-no-phi")

    # Non-identity: iterate accepted steps, add-or-feedback each.
    # phi_trajectory alignment: phi_traj[i] is phi_before, phi_traj[i+1] is phi_after.
    if len(phi_traj) != len(accepted) + 1:                     # pragma: no cover
        return _reject(f"reject:phi-misaligned({len(phi_traj)}vs{len(accepted)+1})")

    n_added = 0
    n_dedup = 0
    per_step_log: List[Dict[str, Any]] = []

    structure = sample_meta.get("structure") or "unknown"
    modality  = sample_meta.get("modality")
    pix_nm    = sample_meta.get("pixel_size_nm")
    na        = sample_meta.get("objective_na")

    for i, step in enumerate(accepted):
        phi_before = phi_traj[i]
        phi_after  = phi_traj[i + 1]
        action     = f"{step.branch}:{step.tool}"

        eid, top_sim = _nearest_dedup(
            bank, phi_before, action, sample_meta, dedup_sim_threshold)

        if eid is not None:
            if not dry_run:
                bank.feedback(eid, correct=True)
            n_dedup += 1
            per_step_log.append(dict(
                i=i, action=action, mode="feedback",
                entry_id=eid, sim=top_sim,
            ))
            continue

        if not dry_run:
            bank.add(
                phi              = phi_before,
                chain            = action,
                phi_after        = phi_after,
                step_idx         = i,
                verifier_score   = float(step.verifier_score),
                verifier_verdict = str(step.verifier_verdict),
                strength         = online_init_strength,
                src              = f"online:tid={trace_id}",
                status           = "committed",
                structure        = structure,
                modality         = modality,
                pixel_size_nm    = pix_nm,
                objective_na     = na,
            )
        n_added += 1
        per_step_log.append(dict(
            i=i, action=action, mode="add", sim_top=top_sim,
            verdict=str(step.verifier_verdict),
            score=float(step.verifier_score),
        ))

    signals["per_step"] = per_step_log
    return AdmissionResult(
        admitted = True,
        reason   = f"ok:added={n_added},dedup={n_dedup}",
        n_steps  = len(accepted),
        n_added  = n_added,
        n_dedup  = n_dedup,
        signals  = signals,
    )
