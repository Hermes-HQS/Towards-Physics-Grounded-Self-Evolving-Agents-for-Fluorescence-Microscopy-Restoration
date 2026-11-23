"""MemoryBank — retrieval-augmented planning memory for LLMPlanner.

Extends the base bank with:

    - Structured metadata on each entry:
        * `structure`  — biological structure ("ER-mrc"/"F-actin-hf"/…)
        * `modality`   — imaging modality  ("SIM-widefield"/"generic-fluor"/…)
        * `clip_emb`   — optional 512-D BiomedCLIP semantic vector
    - Rich per-step `trajectory` (verifier verdict, rollback, reflection, …)
      alongside the aggregate `chain` string.
    - Retrieval accepts structure / modality / clip_emb to sharpen matches:
        * `hard_filter=True` (default when `structure` given) restricts
          candidates to same-structure entries then ranks by cosine(phi).
        * Otherwise a soft affinity boost is added:
              sim = (1 - λ_c)·cos(phi) + λ_c·cos(clip)
                    + w_s · 1[structure matches]
                    + w_m · 1[modality matches]
    - `format_block` for Stage-1 now unfolds the trajectory (verify /
      rollback / reflection) so the planner LLM sees the FULL prior recipe,
      not just its chain summary.
    - Backwards compatible: legacy `bank.json` (no metadata / trajectory)
      loads unchanged; every new field has a sensible default.

Entry lifecycle:  pending → committed → evicted
Retrieval (two-stage with FAISS):
    Stage 1: top-1 nearest φ(y) (+ optional structure/clip filter/boost)
    Stage 2: MMR-diversified top-k from larger candidate pool
Strength update:
    feedback(correct=True)  → strength += 1  (cap STRENGTH_MAX)
    feedback(correct=False) → strength -= 0.5; evict when strength ≤ 0
Eviction heuristic: n_misled / n_used_as_neighbor > 0.4
                    AND n_used_as_neighbor ≥ 5 → strength -= 0.5
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None  # type: ignore

ADMIT_THRESHOLD = 0.90
STRENGTH_MAX    = 10.0
STRENGTH_INIT   = 3.0
WEAK_THRESHOLD  = 1.0      # shown with "(weak)" label in prompt

# similarity blend weights (see query_two_stage docs)
DEFAULT_W_CLIP     = 0.30     # weight of CLIP cosine within the degradation tier
DEFAULT_W_STRUCT   = 0.10     # soft bonus for matching structure
DEFAULT_W_MODALITY = 0.05     # soft bonus for matching modality
DEFAULT_MIN_SAME_STRUCT = 3   # if hard-filter finds < this many, back off to soft

# ── acquisition tier ───────────────────────────────────────────────────────
# Two-tier similarity: degradation (phi+clip) and acquisition (pixel/NA/params).
# See docstring on _acq_similarity for the graceful-missing renormalization.
DEFAULT_W_DEG   = 0.65        # weight of the degradation tier in combined score
DEFAULT_W_ACQ   = 0.15        # weight of the acquisition tier
SIGMA_PX        = 0.5         # pixel_size ratio tolerance (log space)
SIGMA_NA        = 0.15        # NA absolute-diff tolerance
SIGMA_ACQ       = 0.5         # acq_params ratio tolerance (log space)
ACQ_PARAM_KEYS  = ("laser_power_pct", "exposure_ms", "gain", "averaging_n")


class SimBreakdown(NamedTuple):
    """Per-component decomposition of a retrieval similarity score.

    Each field is Optional[float]:
      * phi    — cos(phi_query, phi_entry) ∈ [-1, 1]; always present.
      * clip   — cos(clip_query, clip_entry) or None when either side has no
                 CLIP embedding.
      * acq    — mean of exp(-|log ratio|/σ) over present acquisition
                 dimensions (pixel_size_nm, objective_na, acq_params) or
                 None when NOTHING is comparable.
    """
    phi:  Optional[float] = None
    clip: Optional[float] = None
    acq:  Optional[float] = None

# ── capacity management ────────────────────────────────────────────────────
# Priority score for eviction — higher = keep. See `_priority_score`.
DEFAULT_W_DICE       = 1.00   # committed dice
DEFAULT_W_STRENGTH   = 0.30   # feedback-adjusted strength
DEFAULT_W_HITS       = 0.30   # (hits - misled) / max(hits, 1)
DEFAULT_W_RECENCY    = 0.20   # exp(-age_days / halflife)
DEFAULT_W_DIVERSITY  = 0.40   # φ-distance to nearest same-structure neighbour
DEFAULT_RECENCY_HALFLIFE_DAYS = 14.0
DEFAULT_MIN_SIZE_FRAC = 0.10  # protection floor when enforcing capacity

_STATUS_PENDING   = "pending"
_STATUS_COMMITTED = "committed"
_STATUS_EVICTED   = "evicted"


# ─────────────────────────────────────────────────────────────────────────────
# TrajectoryStep — one row per executed step in the workflow that produced
# this memory entry.  Kept as a plain dict-serialisable dataclass so JSON
# round-trips without custom encoders.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrajectoryStep:
    step:              int   = 0
    branch:            str   = ""              # "DN"/"DC"/"SR"/"STOP"
    tool:              str   = ""              # e.g. "swinir_dn"
    verifier_verdict:  str   = ""              # "PASS"|"UNCERTAIN"|"FAIL"|""
    verifier_score:    float = 0.0
    accepted:          bool  = True            # False → rolled back
    rolled_back:       bool  = False
    planner_reason:    str   = ""              # why this branch
    scheduler_reason:  str   = ""              # why this tool within the branch
    reflection:        str   = ""              # post-step reflection text
    phi_after:         Optional[List[float]] = None    # 11-D phi after step
    elapsed_s:         float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# MemoryEntry
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MemoryEntry:
    # required
    phi:               List[float]           # 11-D physics vector (query key)
    chain:             str                   # e.g. "DN:swinir_dn→DC:rl"
    # utility / scoring
    dice:              Optional[float] = None
    verifier_score:    float = 0.0
    verifier_verdict:  str   = ""
    # ── metadata (NEW) ────────────────────────────────────────────────
    structure:         str   = "unknown"      # e.g. "ER-mrc"
    modality:          str   = "unknown"      # e.g. "SIM-widefield"
    clip_emb:          Optional[List[float]] = None    # 512-D
    # ── acquisition metadata ──────────────────────────────────────────
    # Optical constants (per-structure static lookup, see
    # acquisition registry fields:
    pixel_size_nm:     Optional[float] = None
    objective_na:      Optional[float] = None
    # Per-sample fixed-schema acquisition params (all Optional; datasets
    # that do not log a field leave it None). Retrieval similarity
    # renormalizes over the dimensions actually present on BOTH sides.
    # Fixed keys: laser_power_pct, exposure_ms, gain, averaging_n.
    acq_params:        Optional[Dict[str, Optional[float]]] = None
    # ── trajectory (NEW) ──────────────────────────────────────────────
    trajectory:        List[Dict[str, Any]] = field(default_factory=list)
    # ── step-level transition ─────────────────────────────────────────
    # When present, this entry represents a SINGLE (state, action, next_state)
    # transition rather than a whole-chain summary. `phi` is the pre-action
    # state (same query-key semantics as before), `chain` becomes a single
    # action string like "DN:swinir_dn", and `verifier_*` describe THIS
    # step's outcome (not the final chain's). phi_after is the post-action
    # state; step_idx is the position in the original oracle chain
    # (0 = first step, len(actions) = terminal `identity` STOP record).
    phi_after:         Optional[List[float]] = None    # 11-D state after step
    step_idx:          Optional[int]         = None    # position in origin chain
    # ── bookkeeping ───────────────────────────────────────────────────
    strength:           float = STRENGTH_INIT
    n_used_as_neighbor: int   = 0
    n_misled:           int   = 0
    ts:                 float = field(default_factory=time.time)
    last_retrieved_ts:  float = 0.0     # 0 → never retrieved
    src:                str   = "dataset"     # "dataset" | "online"
    status:             str   = _STATUS_PENDING
    entry_id:           int   = -1            # assigned by bank on insert

    # ── convenience ───────────────────────────────────────────────────
    def has_trajectory(self) -> bool:
        return bool(self.trajectory)

    def num_rollbacks(self) -> int:
        return sum(1 for s in self.trajectory if s.get("rolled_back", False))

    def num_accepted(self) -> int:
        return sum(1 for s in self.trajectory if s.get("accepted", False))


# Structure → default modality mapping.  Callers may override at add-time.
_STRUCT_TO_MODALITY: Dict[str, str] = {
    "ER-mrc":      "SIM-raw",
    "ER-hf":       "widefield-fluor",
    "F-actin-hf":  "widefield-fluor",
    "MT-hf":       "widefield-fluor",
}


def default_modality_for(structure: str) -> str:
    """Best-guess modality for a known structure label."""
    return _STRUCT_TO_MODALITY.get(structure, "unknown")


def _env_phi_dim_mask() -> Optional[np.ndarray]:
    """Read PHI_DIM_MASK env var ('0'/'1' string, 11 chars) → boolean mask.

    Returns None (= no ablation) if unset or all-ones.
    A '0' at index i means DROP dimension i from the cosine similarity.
    """
    mask_str = os.environ.get("PHI_DIM_MASK", "").strip()
    if not mask_str or mask_str == "1" * 11:
        return None
    if len(mask_str) != 11:
        raise ValueError(
            f"PHI_DIM_MASK must be 11 chars ('0'/'1'), got {len(mask_str)}"
        )
    drop_mask = np.array([c == "0" for c in mask_str], dtype=bool)
    # If nothing is dropped, return None (passthrough)
    return drop_mask if drop_mask.any() else None


class MemoryBank:
    """In-memory bank backed by a JSON sidecar and FAISS index for retrieval.

    Parameters
    ----------
    admit_threshold : min DICE to commit a pending entry (default 0.90)
    k1              : neighbours for stage-1 (default 1, direction reference)
    k2              : neighbours for stage-2 (default 5, diverse experience)
    pool_size       : FAISS candidate pool for MMR in stage-2 (default 20)
    mmr_lambda      : diversity weight in MMR (default 0.5)
    w_clip          : weight for CLIP-cosine when both phi and clip are used
    w_struct        : soft bonus for entries with matching `structure`
    w_modality      : soft bonus for entries with matching `modality`
    """

    def __init__(
        self,
        admit_threshold: float = ADMIT_THRESHOLD,
        k:  int = 3,          # legacy compat (used as k2 when k1/k2 not set)
        k1: int = 1,
        k2: int = 5,
        pool_size: int = 20,
        mmr_lambda: float = 0.5,
        w_clip:     float = DEFAULT_W_CLIP,
        w_struct:   float = DEFAULT_W_STRUCT,
        w_modality: float = DEFAULT_W_MODALITY,
        # ── acquisition tier weights ───────────────────────────────────────
        w_deg:      float = DEFAULT_W_DEG,
        w_acq:      float = DEFAULT_W_ACQ,
        # ── capacity management ─────────────────────────────────────────────
        max_size:      Optional[int]   = None,   # None → unlimited (legacy)
        min_size_frac: float           = DEFAULT_MIN_SIZE_FRAC,
        w_dice:        float           = DEFAULT_W_DICE,
        w_strength:    float           = DEFAULT_W_STRENGTH,
        w_hits:        float           = DEFAULT_W_HITS,
        w_recency:     float           = DEFAULT_W_RECENCY,
        w_diversity:   float           = DEFAULT_W_DIVERSITY,
        recency_halflife_days: float   = DEFAULT_RECENCY_HALFLIFE_DAYS,
    ):
        self.admit_threshold = admit_threshold
        self.k  = k
        self.k1 = k1
        self.k2 = k2
        self.pool_size = pool_size
        self.mmr_lambda = mmr_lambda
        self.w_clip     = w_clip
        self.w_struct   = w_struct
        self.w_modality = w_modality
        # acquisition tier
        self.w_deg = w_deg
        self.w_acq = w_acq
        # capacity params
        self.max_size      = max_size
        self.min_size_frac = min_size_frac
        self.w_dice       = w_dice
        self.w_strength   = w_strength
        self.w_hits       = w_hits
        self.w_recency    = w_recency
        self.w_diversity  = w_diversity
        self.recency_halflife_days = recency_halflife_days
        self.n_evicted_by_capacity: int = 0
        self._entries: List[MemoryEntry] = []
        self._next_id: int = 0
        # FAISS state (lazy-built)
        self._index: Optional[object] = None            # faiss.IndexFlatIP
        self._index_ids: List[int] = []                 # entry_id per index row
        self._index_dirty: bool = True
        # StandardScaler statistics (computed on rebuild from committed entries)
        self._phi_mean: Optional[np.ndarray] = None     # (14,) mean per dimension
        self._phi_std:  Optional[np.ndarray] = None     # (14,) std per dimension
        self._phi_epsilon: float = 1e-6                 # prevent division by zero
        # Ablation hook: boolean mask (14,) marking dims to DROP from the cosine
        # similarity. None / all-True = no ablation. Applied AFTER z-scoring and
        # BEFORE L2 normalization, to BOTH the index vectors and the query, so a
        # dropped dim contributes exactly 0 to the dot product (simply zeroing the
        # raw query dim would NOT work — z-score turns 0 into -mean/std ≠ 0).
        self._phi_dim_mask: Optional[np.ndarray] = _env_phi_dim_mask()

    def _apply_dim_mask(self, vec: np.ndarray) -> np.ndarray:
        """Zero out dropped dims of a (..., 14) array for ablation.

        Must be called AFTER z-scoring and BEFORE L2 normalization.
        Passthrough when no mask is configured.
        """
        if self._phi_dim_mask is None:
            return vec
        out = np.array(vec, dtype=np.float32, copy=True)
        out[..., self._phi_dim_mask] = 0.0
        return out

    # ── capacity management ─────────────────────────────────────────────────

    def _priority_score(
        self,
        e: MemoryEntry,
        now: float,
        diversity_by_id: Optional[Dict[int, float]] = None,
    ) -> float:
        """Composite keep-score.  Higher = more valuable → less likely to evict.

        Weighted sum of:
            dice       — committed image quality (0..1)
            strength   — feedback-driven trust (0..STRENGTH_MAX)
            hits       — (n_used − n_misled) / max(n_used, 1)   (−∞..1]
            recency    — exp(−age_days / halflife)              (0..1]
            diversity  — φ-distance to nearest same-structure neighbour (0..1]
                         (protects the ONLY representative of a rare region)
        """
        dice_norm = float(e.dice or 0.0)
        strength_norm = min(max(e.strength, 0.0) / max(STRENGTH_MAX, 1e-6), 1.0)
        if e.n_used_as_neighbor > 0:
            hit_rate = ((e.n_used_as_neighbor - e.n_misled)
                        / e.n_used_as_neighbor)
        else:
            hit_rate = 0.0
        # recency counts last-retrieved if any, else insertion time
        ref_ts   = max(e.last_retrieved_ts, e.ts)
        age_days = max(0.0, (now - ref_ts) / 86400.0)
        recency  = float(np.exp(-age_days
                                / max(self.recency_halflife_days, 1e-6)))
        diversity = 0.0
        if diversity_by_id is not None:
            diversity = float(diversity_by_id.get(e.entry_id, 0.0))
        return (
            self.w_dice      * dice_norm
            + self.w_strength * strength_norm
            + self.w_hits     * hit_rate
            + self.w_recency  * recency
            + self.w_diversity * diversity
        )

    def _diversity_distances(
        self, committed: List[MemoryEntry],
    ) -> Dict[int, float]:
        """For each committed entry, min L2 distance in φ-space to another
        entry of the SAME structure.  Entries with no same-structure sibling
        get diversity=1.0 (max protection — they are unique).
        """
        if not committed:
            return {}
        # group by structure
        by_struct: Dict[str, List[MemoryEntry]] = {}
        for e in committed:
            by_struct.setdefault(e.structure, []).append(e)
        out: Dict[int, float] = {}
        for entries in by_struct.values():
            if len(entries) <= 1:
                for e in entries:
                    out[e.entry_id] = 1.0
                continue
            vecs = np.asarray([e.phi for e in entries], dtype=np.float32)
            # unit-normalise so cos and L2 agree in interpretation
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms < 1e-9] = 1.0
            v = vecs / norms
            # pairwise L2 distances; ignore self (diag) by setting to +inf
            d = np.linalg.norm(v[:, None, :] - v[None, :, :], axis=-1)
            np.fill_diagonal(d, np.inf)
            nn = d.min(axis=1)                        # nearest-neighbour dist
            # normalise into [0,1] with a soft cap at max L2 for unit vectors (≈2)
            nn_norm = np.clip(nn / 2.0, 0.0, 1.0)
            for e, s in zip(entries, nn_norm):
                out[e.entry_id] = float(s)
        return out

    def enforce_capacity(self, verbose: bool = False) -> int:
        """Evict low-priority committed entries until |committed| ≤ max_size.

        Never evicts pending entries.  Never evicts below `min_size` floor
        (default 10% of max_size, rounded up).

        Returns the number of entries newly evicted this call.
        """
        if self.max_size is None:
            return 0
        committed = [e for e in self._entries if e.status == _STATUS_COMMITTED]
        if len(committed) <= self.max_size:
            return 0

        min_size = max(1, int(np.ceil(self.max_size * self.min_size_frac)))
        target   = max(self.max_size, min_size)      # floor is redundant here
        excess   = len(committed) - target
        if excess <= 0:
            return 0

        now = time.time()
        diversity = self._diversity_distances(committed)
        scored = sorted(
            committed,
            key=lambda e: self._priority_score(e, now, diversity),
        )
        victims = scored[:excess]
        for e in victims:
            e.status = _STATUS_EVICTED
            self.n_evicted_by_capacity += 1
            if verbose:
                print(f"  [capacity-evict] id={e.entry_id} "
                      f"chain={e.chain} dice={e.dice} "
                      f"strength={e.strength:.1f}")
        # Always log eviction summary (not gated by verbose)
        if len(victims) > 0:
            print(f"[MemoryBank] evicted {len(victims)} entries, "
                  f"kept top {target} by priority (strength/verifier/dice)")
        self._mark_dirty()
        return len(victims)

    # ── FAISS index management ──────────────────────────────────────────────

    def _rebuild_index(self) -> None:
        """Build or rebuild the FAISS index from committed entries.

        Computes StandardScaler statistics (mean, std) over committed φ vectors
        to normalize feature scales before L2 normalization, preventing
        high-variance dimensions (e.g. frc_hf_slope ~30) from dominating
        low-variance ones (e.g. gradient_sharp ~0.01).

        Statistics are computed regardless of whether faiss is available,
        ensuring numpy fallback path also benefits from standardization.
        """
        committed = [e for e in self._entries if e.status == _STATUS_COMMITTED]
        if not committed:
            self._index = None
            self._index_ids = []
            self._index_dirty = False
            self._phi_mean = None
            self._phi_std = None
            return

        # Compute StandardScaler statistics (always, for both faiss and numpy paths)
        vecs = np.array([e.phi for e in committed], dtype=np.float32)
        self._phi_mean = vecs.mean(axis=0).astype(np.float64)
        self._phi_std  = vecs.std(axis=0).astype(np.float64)
        # Clamp std to avoid a near-constant dimension from dominating the
        # z-scored vector. Historical note: the old 14-D oracle bank pinned
        # noise_ab_stability ≈ 1.0 across all entries (real std ≈ 1e-4);
        # a 0.05 floor keeps any such near-constant dim's z-scored Δ bounded.
        # The dim-killers (noise_b, frc_cutoff_bit, noise_ab_stability) are
        # gone in the current 11-D layout; the floor remains as cheap insurance.
        self._phi_std  = np.maximum(self._phi_std, 0.05)

        # Build FAISS index if available
        if faiss is None:
            self._index = None
            self._index_dirty = False
            return

        # Standardize (z-score) then L2-normalize
        vecs_z = (vecs - self._phi_mean) / (self._phi_std + self._phi_epsilon)
        vecs_z = self._apply_dim_mask(vecs_z)         # ablation: zero dropped dims
        faiss.normalize_L2(vecs_z)
        d = vecs_z.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(vecs_z)
        self._index = index
        self._index_ids = [e.entry_id for e in committed]
        self._index_dirty = False

    def _ensure_index(self) -> None:
        if self._index_dirty or self._index is None:
            self._rebuild_index()

    def _mark_dirty(self) -> None:
        self._index_dirty = True

    # ── public mutators ──────────────────────────────────────────────────────

    def add(
        self,
        phi:               np.ndarray,
        chain:             str,
        dice:              Optional[float] = None,
        verifier_score:    float = 0.0,
        verifier_verdict:  str   = "",
        strength:          float = STRENGTH_INIT,
        src:               str   = "online",
        status:            Optional[str] = None,
        *,
        structure:         str = "unknown",
        modality:          Optional[str] = None,
        clip_emb:          Optional[Sequence[float]] = None,
        trajectory:        Optional[Iterable[Any]] = None,
        # ── acquisition metadata (schema v4) ───────────────────────────
        pixel_size_nm:     Optional[float] = None,
        objective_na:      Optional[float] = None,
        acq_params:        Optional[Dict[str, Optional[float]]] = None,
        # ── step-level transition (schema v5) ──────────────────────────
        phi_after:         Optional[Sequence[float]] = None,
        step_idx:          Optional[int]             = None,
    ) -> int:
        """Insert an entry.

        Auto-commit if dice >= admit_threshold (unchanged from v1).  All new
        metadata / trajectory fields are keyword-only and optional.

        `trajectory` may be a list of `TrajectoryStep` dataclasses OR of dicts
        with the same keys; both are normalised to plain dicts for storage.
        """
        if status is None:
            if dice is not None and dice >= self.admit_threshold:
                status = _STATUS_COMMITTED
            else:
                status = _STATUS_PENDING

        # normalise trajectory → list[dict]
        traj_records: List[Dict[str, Any]] = []
        if trajectory is not None:
            for s in trajectory:
                if isinstance(s, TrajectoryStep):
                    traj_records.append(asdict(s))
                elif isinstance(s, dict):
                    traj_records.append(dict(s))
                else:
                    # accept any dataclass-like object
                    if hasattr(s, "__dict__"):
                        traj_records.append(dict(s.__dict__))
                    else:
                        raise TypeError(
                            f"trajectory step must be TrajectoryStep or dict, "
                            f"got {type(s).__name__}"
                        )

        if modality is None:
            modality = default_modality_for(structure)

        e = MemoryEntry(
            phi              = np.asarray(phi, dtype=np.float64).tolist(),
            chain            = chain,
            dice             = dice,
            verifier_score   = verifier_score,
            verifier_verdict = verifier_verdict,
            structure        = structure,
            modality         = modality,
            clip_emb         = (list(map(float, clip_emb))
                                if clip_emb is not None else None),
            trajectory       = traj_records,
            strength         = strength,
            src              = src,
            status           = status,
            entry_id         = self._next_id,
            # ── acquisition (schema v4) ─────────────────────────────────
            pixel_size_nm    = (float(pixel_size_nm)
                                if pixel_size_nm is not None else None),
            objective_na     = (float(objective_na)
                                if objective_na is not None else None),
            acq_params       = _normalise_acq_params(acq_params),
            # ── step-level transition (schema v5) ───────────────────────
            phi_after        = (np.asarray(phi_after, dtype=np.float64).tolist()
                                if phi_after is not None else None),
            step_idx         = (int(step_idx) if step_idx is not None else None),
        )
        self._entries.append(e)
        self._next_id += 1
        self._mark_dirty()
        # Enforce capacity AFTER admission — the new entry may itself be the
        # worst and get evicted, which is fine (acts as implicit admission
        # check by priority rather than a hard threshold).  No-op when
        # max_size is None (legacy behaviour).
        if self.max_size is not None:
            self.enforce_capacity()
        return e.entry_id

    def add_from_workflow(
        self,
        phi_y:      np.ndarray,
        result:     Any,                     # WorkflowResult (avoid hard dep)
        dice:       Optional[float] = None,
        *,
        structure:  str = "unknown",
        modality:   Optional[str] = None,
        clip_emb:   Optional[Sequence[float]] = None,
        src:        str = "online",
        # ── acquisition metadata (schema v4) ────────────────────────────
        pixel_size_nm: Optional[float] = None,
        objective_na:  Optional[float] = None,
        acq_params:    Optional[Dict[str, Optional[float]]] = None,
    ) -> int:
        """Convenience: build a MemoryEntry from a WorkflowResult.

        Extracts the accepted chain (via `result.chain_str()` if available),
        pulls per-step trajectory info from `result.steps`, and passes
        `result.phi_trajectory` through as `phi_after` on each accepted step.

        Falls back gracefully if `result` is a plain namespace / dict.
        """
        chain = _get(result, "chain_str", callable_ok=True) or "identity"
        steps: List[Any] = _get(result, "steps") or []
        phi_traj: List[Any] = _get(result, "phi_trajectory") or []

        traj: List[TrajectoryStep] = []
        for i, s in enumerate(steps):
            traj.append(TrajectoryStep(
                step             = _get(s, "step_id",           default=i),
                branch           = _get(s, "branch",            default=""),
                tool             = _get(s, "tool",              default=""),
                verifier_verdict = _get(s, "verifier_verdict",  default=""),
                verifier_score   = float(_get(s, "verifier_score", default=0.0)),
                accepted         = bool(_get(s, "accepted",     default=True)),
                rolled_back      = bool(_get(s, "rolled_back",  default=False)),
                planner_reason   = _get(s, "planner_reason",    default=""),
                scheduler_reason = _get(s, "scheduler_reason",  default=""),
                reflection       = _get(s, "reflection",        default=""),
                phi_after        = (list(map(float, phi_traj[i+1]))
                                    if i + 1 < len(phi_traj) else None),
                elapsed_s        = float(_get(s, "elapsed_s",   default=0.0)),
            ))
        return self.add(
            phi=phi_y, chain=chain, dice=dice,
            src=src, structure=structure, modality=modality,
            clip_emb=clip_emb, trajectory=traj,
            pixel_size_nm=pixel_size_nm,
            objective_na=objective_na,
            acq_params=acq_params,
        )

    def commit(self, entry_id: int, dice: float) -> bool:
        """Promote a pending entry if dice >= admit_threshold."""
        e = self._by_id(entry_id)
        if e is None or e.status != _STATUS_PENDING:
            return False
        e.dice = dice
        if dice >= self.admit_threshold:
            e.status = _STATUS_COMMITTED
            self._mark_dirty()
            return True
        return False

    def feedback(self, entry_id: int, correct: bool) -> None:
        """Update strength of a retrieved entry after observing outcome."""
        e = self._by_id(entry_id)
        if e is None or e.status == _STATUS_EVICTED:
            return
        e.n_used_as_neighbor += 1
        if correct:
            e.strength = min(e.strength + 1.0, STRENGTH_MAX)
        else:
            e.n_misled += 1
            e.strength -= 0.5
            if e.strength <= 0:
                e.status = _STATUS_EVICTED
                self._mark_dirty()
                return
        # Heuristic eviction: mislead rate > 40 % after ≥ 5 uses
        if (e.n_used_as_neighbor >= 5 and
                e.n_misled / e.n_used_as_neighbor > 0.4):
            e.strength -= 0.5
            if e.strength <= 0:
                e.status = _STATUS_EVICTED
                self._mark_dirty()

    # ── retrieval (two-stage) ───────────────────────────────────────────────

    def query(
        self, phi: np.ndarray, **kwargs: Any,
    ) -> List[Tuple[MemoryEntry, float]]:
        """Legacy-compatible: returns flat list of (entry, sim) with S1 first.

        Any keyword args (structure=…, modality=…, clip_emb=…, hard_filter=…,
        pixel_size_nm=…, objective_na=…, acq_params=…) pass through to
        `query_two_stage`.  The per-component `SimBreakdown` returned by
        `query_two_stage` is dropped here for backwards compat.
        """
        s1, s2 = self.query_two_stage(phi, **kwargs)
        seen: set = set()
        results: List[Tuple[MemoryEntry, float]] = []
        for e, sim, _ in s1 + s2:
            if e.entry_id not in seen:
                seen.add(e.entry_id)
                results.append((e, sim))
        return results

    def query_two_stage(
        self,
        phi:        np.ndarray,
        k1:         Optional[int] = None,
        k2:         Optional[int] = None,
        pool_size:  Optional[int] = None,
        mmr_lambda: Optional[float] = None,
        *,
        structure:  Optional[str] = None,
        modality:   Optional[str] = None,
        clip_emb:   Optional[np.ndarray] = None,
        hard_filter: Optional[bool] = None,
        w_clip:     Optional[float] = None,
        w_struct:   Optional[float] = None,
        w_modality: Optional[float] = None,
        # ── acquisition metadata ────────────────────────────────────────
        pixel_size_nm: Optional[float] = None,
        objective_na:  Optional[float] = None,
        acq_params:    Optional[Dict[str, Optional[float]]] = None,
        w_deg:      Optional[float] = None,
        w_acq:      Optional[float] = None,
        min_same_struct: int = DEFAULT_MIN_SAME_STRUCT,
    ) -> Tuple[List[Tuple[MemoryEntry, float, SimBreakdown]],
               List[Tuple[MemoryEntry, float, SimBreakdown]]]:
        """Two-stage retrieval with optional metadata / semantic conditioning.

        Parameters
        ----------
        phi         : 11-D physics vector (required — primary similarity key)
        structure   : if given, prefer entries with matching structure
        modality    : if given, add soft bonus for matching modality
        clip_emb    : optional 512-D BiomedCLIP embedding — blended with phi
                      inside the degradation tier
        pixel_size_nm, objective_na, acq_params :
                      optional acquisition-tier signals (schema v4).  Only
                      dimensions PRESENT on BOTH query and entry participate
                      in `s_acq`; if nothing overlaps, the acquisition tier
                      contributes 0 and its weight is absorbed into the
                      degradation tier.
        hard_filter : True → drop all entries whose structure ≠ `structure`
                      (falls back to soft boost if < min_same_struct remain).
                      Default: True when `structure` is provided, else False.

        Returns
        -------
        (stage1, stage2)
            stage1 : top-k1 direction references, list of
                     (entry, combined_sim, SimBreakdown)
            stage2 : MMR-diversified top-k2 (excluding stage1 ids), same
                     tuple shape as stage1.
        """
        k1         = k1         if k1         is not None else self.k1
        k2         = k2         if k2         is not None else self.k2
        pool_size  = pool_size  if pool_size  is not None else self.pool_size
        mmr_lambda = mmr_lambda if mmr_lambda is not None else self.mmr_lambda
        w_clip     = w_clip     if w_clip     is not None else self.w_clip
        w_struct   = w_struct   if w_struct   is not None else self.w_struct
        w_modality = w_modality if w_modality is not None else self.w_modality
        w_deg      = w_deg      if w_deg      is not None else self.w_deg
        w_acq      = w_acq      if w_acq      is not None else self.w_acq
        if hard_filter is None:
            hard_filter = structure is not None

        self._ensure_index()

        committed = [e for e in self._entries if e.status == _STATUS_COMMITTED]
        if not committed:
            return [], []

        # ── Stage-A: cosine(phi) over the FAISS index or numpy fallback ────
        phi_sims_by_id = self._all_phi_cosines(np.asarray(phi, dtype=np.float32))

        # ── Stage-B: optional CLIP re-blend ────────────────────────────────
        if (clip_emb is not None and w_clip > 0.0
                and any(e.clip_emb is not None for e in committed)):
            clip_sims_by_id = self._all_clip_cosines(
                np.asarray(clip_emb, dtype=np.float32)
            )
        else:
            clip_sims_by_id = {}

        # Normalise the query-side acq_params dict once.
        q_acq_params = _normalise_acq_params(acq_params)

        # ── Stage-C: assemble combined score + breakdown per candidate ─────
        def combined_with_breakdown(
            e: MemoryEntry,
        ) -> Tuple[float, SimBreakdown]:
            cos_phi  = phi_sims_by_id.get(e.entry_id, 0.0)
            cos_clip = clip_sims_by_id.get(e.entry_id)
            # Degradation tier: internal phi ↔ clip blend.
            if cos_clip is not None:
                s_deg = (1.0 - w_clip) * cos_phi + w_clip * cos_clip
            else:
                s_deg = cos_phi
            # Acquisition tier — None ⇒ nothing comparable on this pair.
            s_acq = _acq_similarity(
                pixel_size_nm, objective_na, q_acq_params, e,
            )
            # Tier blend with graceful missing-value renormalization:
            # if s_acq is None, roll its weight back into the deg tier.
            if s_acq is None:
                tier_score = s_deg
            else:
                w_sum = w_deg + w_acq
                if w_sum <= 1e-9:
                    tier_score = 0.0
                else:
                    tier_score = (w_deg * s_deg + w_acq * s_acq) / w_sum
            bonus = 0.0
            if structure and e.structure == structure:
                bonus += w_struct
            if modality and e.modality == modality:
                bonus += w_modality
            return tier_score + bonus, SimBreakdown(
                phi=cos_phi, clip=cos_clip, acq=s_acq,
            )

        # ── Stage-D: candidate pool ────────────────────────────────────────
        pool = committed
        if hard_filter and structure:
            filtered = [e for e in committed if e.structure == structure]
            if len(filtered) >= min_same_struct:
                pool = filtered
            # else: fall through to full pool with soft bonus only

        # rank by combined score (keep the per-component breakdown alongside)
        scored: List[Tuple[MemoryEntry, float, SimBreakdown]] = []
        for e in pool:
            sim, bd = combined_with_breakdown(e)
            scored.append((e, sim, bd))
        scored.sort(key=lambda x: -x[1])

        # Stage 1: top-k1
        stage1 = scored[:min(k1, len(scored))]

        # Stage 2: MMR over larger pool (excluding stage1 ids)
        pool_scored = scored[:min(pool_size, len(scored))]
        stage1_ids = {e.entry_id for e, _, _ in stage1}
        stage2 = self._mmr_select(
            [(e.entry_id, sim, bd) for e, sim, bd in pool_scored],
            stage1_ids, k2, mmr_lambda,
        )

        # Recency bookkeeping — every retrieved entry counts as recently seen.
        # Used by _priority_score.recency at eviction time.
        now = time.time()
        for e, _, _ in stage1 + stage2:
            e.last_retrieved_ts = now

        return stage1, stage2

    def _all_phi_cosines(self, phi: np.ndarray) -> Dict[int, float]:
        """Return {entry_id → cosine(phi, e.phi)} for all committed entries.

        Uses StandardScaler normalization (computed from committed entries during
        index rebuild) before L2-normalization to ensure dimension-balanced cosine
        similarity.
        """
        committed = [e for e in self._entries if e.status == _STATUS_COMMITTED]
        if not committed:
            return {}
        # FAISS path — do a big search (up to pool_size) then supplement any
        # missing entries with numpy on the tail.
        n = len(committed)
        if self._index is not None and self._phi_mean is not None:
            q = phi.reshape(1, -1).astype(np.float32).copy()
            # Apply StandardScaler transform
            q_z = (q - self._phi_mean) / (self._phi_std + self._phi_epsilon)
            q_z = self._apply_dim_mask(q_z)           # ablation: zero dropped dims
            faiss.normalize_L2(q_z)
            D, I = self._index.search(q_z, n)
            return {
                self._index_ids[int(I[0][j])]: float(D[0][j])
                for j in range(n)
                if I[0][j] >= 0
            }
        # numpy fallback (with StandardScaler if statistics available)
        q64 = phi.astype(np.float64)
        if self._phi_mean is not None and self._phi_std is not None:
            # Apply StandardScaler transform
            q64 = (q64 - self._phi_mean) / (self._phi_std + self._phi_epsilon)
            q64 = self._apply_dim_mask(q64)           # ablation: zero dropped dims
        qn = np.linalg.norm(q64)
        if qn < 1e-9:
            return {e.entry_id: 0.0 for e in committed}
        q64 /= qn
        out = {}
        for e in committed:
            v = np.asarray(e.phi, dtype=np.float64)
            if self._phi_mean is not None and self._phi_std is not None:
                # Apply StandardScaler transform
                v = (v - self._phi_mean) / (self._phi_std + self._phi_epsilon)
                v = self._apply_dim_mask(v)           # ablation: zero dropped dims
            vn = np.linalg.norm(v)
            out[e.entry_id] = float(v @ q64 / vn) if vn > 1e-9 else 0.0
        return out

    def _all_clip_cosines(self, clip: np.ndarray) -> Dict[int, float]:
        """Return {entry_id → cosine(clip, e.clip_emb)} for entries that have
        a clip_emb.  Others are omitted so the blend falls back to phi-only."""
        c = clip.astype(np.float64)
        cn = np.linalg.norm(c)
        if cn < 1e-9:
            return {}
        c /= cn
        out: Dict[int, float] = {}
        for e in self._entries:
            if e.status != _STATUS_COMMITTED or e.clip_emb is None:
                continue
            v = np.asarray(e.clip_emb, dtype=np.float64)
            vn = np.linalg.norm(v)
            if vn < 1e-9:
                continue
            out[e.entry_id] = float(v @ c / vn)
        return out

    def _mmr_select(
        self,
        candidates: List[Tuple[int, float, SimBreakdown]],
        exclude_ids: set,
        k: int,
        lam: float,
    ) -> List[Tuple[MemoryEntry, float, SimBreakdown]]:
        """Maximal Marginal Relevance — reward chain diversity + dice utility."""
        selected: List[Tuple[MemoryEntry, float, SimBreakdown]] = []
        selected_chains: set = set()
        used_ids = set(exclude_ids)

        for _ in range(k):
            best_entry = None
            best_sim   = 0.0
            best_bd    = SimBreakdown()
            best_score = -float("inf")
            best_eid   = -1
            for eid, sim, bd in candidates:
                if eid in used_ids:
                    continue
                e = self._by_id(eid)
                if e is None:
                    continue
                chain_div  = 1.0 if e.chain not in selected_chains else 0.0
                dice_bonus = (e.dice if e.dice is not None else 0.0) * 0.1
                score = (1.0 - lam) * sim + lam * chain_div + dice_bonus
                if score > best_score:
                    best_score, best_entry, best_sim, best_bd, best_eid = \
                        score, e, sim, bd, eid
            if best_entry is None:
                break
            selected.append((best_entry, best_sim, best_bd))
            selected_chains.add(best_entry.chain)
            used_ids.add(best_eid)
        return selected

    # ── prompt formatting ───────────────────────────────────────────────────

    def format_block(
        self,
        results: List[Tuple[MemoryEntry, float]],
        stage1: Optional[List[Tuple[MemoryEntry, float, SimBreakdown]]] = None,
        stage2: Optional[List[Tuple[MemoryEntry, float, SimBreakdown]]] = None,
        *,
        show_trajectory_stage1: bool = True,
        show_trajectory_stage2: bool = False,
    ) -> str:
        """Render retrieval results as structured prompt blocks.

        Stage-1 unfolds the full repair trajectory by default (this is the
        planner's "reference recipe"); stage-2 stays compact to keep the
        prompt short.  Set `show_trajectory_stage2=True` for full stage-2
        trajectories too (verbose).

        Both stage lists carry 3-tuples ``(entry, sim, SimBreakdown)`` since
        schema v4.  The legacy single-list ``results`` path accepts either
        2-tuples ``(entry, sim)`` (older callers) or 3-tuples.
        """
        if stage1 is not None and stage2 is not None:
            return self._format_two_stage(
                stage1, stage2,
                show_trajectory_stage1=show_trajectory_stage1,
                show_trajectory_stage2=show_trajectory_stage2,
            )
        # Legacy single-list format (accepts 2- OR 3-tuples for back-compat)
        if not results:
            return ""
        lines = [f"## Similar past cases (memory bank, k={len(results)})"]
        for rank, item in enumerate(results, 1):
            if len(item) == 3:
                e, sim, bd = item
            else:
                e, sim = item
                bd = SimBreakdown()
            lines.append(self._one_line(rank, e, sim, bd))
        lines.append("")
        return "\n".join(lines)

    # ---- helpers ----

    @staticmethod
    def _one_line(
        rank: int,
        e:    MemoryEntry,
        sim:  float,
        bd:   Optional[SimBreakdown] = None,
    ) -> str:
        dice_str = f"dice={e.dice:.3f}" if e.dice is not None else "dice=?"
        weak_tag = " (weak)" if e.strength < WEAK_THRESHOLD else ""
        struct_tag = _struct_tag(e) if e.structure != "unknown" else ""
        breakdown_str = _breakdown_str(bd) if bd is not None else ""
        return (
            f"  {rank}. sim={sim:.3f}{breakdown_str}  chain={e.chain}  "
            f"{dice_str}  strength={e.strength:.1f}{weak_tag}{struct_tag}"
        )

    @staticmethod
    def _traj_block(e: MemoryEntry, indent: str = "     ") -> List[str]:
        """Render the trajectory of one entry as bulleted lines."""
        if not e.trajectory:
            return []
        lines = [f"{indent}trajectory ({len(e.trajectory)} steps, "
                 f"{e.num_accepted()} accepted, {e.num_rollbacks()} rolled back):"]
        for k, s in enumerate(e.trajectory, 1):
            v_v = s.get("verifier_verdict", "")
            v_s = s.get("verifier_score", 0.0)
            rb  = s.get("rolled_back", False)
            acc = s.get("accepted", True)
            status = "ROLLBACK" if rb else ("ACCEPTED" if acc else "PROPOSED")
            head = (f"{indent}  {k:>2}. {s.get('branch','?'):<4}:"
                    f"{s.get('tool','?'):<14}  verify={v_v or '·'}"
                    f"({v_s:.2f})  {status}")
            lines.append(head)
            planner_reason = (s.get("planner_reason") or "").strip()
            sched_reason   = (s.get("scheduler_reason") or "").strip()
            reflection     = (s.get("reflection") or "").strip()
            if planner_reason:
                lines.append(f"{indent}      why-branch: {planner_reason}")
            if sched_reason:
                lines.append(f"{indent}      why-tool:   {sched_reason}")
            if reflection:
                lines.append(f"{indent}      reflection: {reflection}")
        return lines

    def _format_two_stage(
        self,
        stage1: List[Tuple[MemoryEntry, float, SimBreakdown]],
        stage2: List[Tuple[MemoryEntry, float, SimBreakdown]],
        *,
        show_trajectory_stage1: bool = True,
        show_trajectory_stage2: bool = False,
    ) -> str:
        # Step-level mode: entries carry phi_after → render action-centric view.
        # Legacy whole-chain mode (phi_after=None everywhere) falls through to
        # the previous dice-based renderer for back-compat with schema-v4 banks.
        is_stepwise = _is_stepwise(stage1) or _is_stepwise(stage2)
        if is_stepwise:
            return self._format_two_stage_stepwise(stage1, stage2)
        return self._format_two_stage_legacy(
            stage1, stage2,
            show_trajectory_stage1=show_trajectory_stage1,
            show_trajectory_stage2=show_trajectory_stage2,
        )

    def _format_two_stage_stepwise(
        self,
        stage1: List[Tuple[MemoryEntry, float, SimBreakdown]],
        stage2: List[Tuple[MemoryEntry, float, SimBreakdown]],
    ) -> str:
        """Action-centric rendering for step-level transition entries.

        Each entry represents (phi_before, action, phi_after, verdict). We
        emit lines that read like decision-level advice:
          "at a nearly identical state, action X was verified PASS;
           action Y was FAIL (reason apparent from Δφ)".
        """
        lines: List[str] = []
        if stage1:
            lines.append(
                "## Memory: step-level transitions from most similar past states")
            for e, sim, bd in stage1:
                v_v = e.verifier_verdict or "·"
                v_s = e.verifier_score
                step_tag = (f"step {e.step_idx}"
                            if e.step_idx is not None else "step ?")
                struct_tag = _struct_tag(e) if e.structure != "unknown" else ""
                delta_str = _top_delta_str(e)
                lines.append(
                    f"### Nearest state (sim={sim:.3f})"
                )
                lines.append(
                    f"  → previously took action `{e.chain}` → "
                    f"verifier={v_v}({v_s:.2f}){delta_str}"
                )
                tail_bits = [step_tag]
                if struct_tag:
                    tail_bits.append(struct_tag.strip(" []"))
                lines.append(f"    [{', '.join(tail_bits)}]")
            lines.append("")

        if stage2:
            lines.append(
                f"## Diverse action experience "
                f"(top-{len(stage2)} by MMR, different actions prioritised)"
            )
            for rank, (e, sim, bd) in enumerate(stage2, 1):
                v_v = (e.verifier_verdict or "·")
                v_s = e.verifier_score
                delta_str = _top_delta_str(e)
                suffix = ""
                if e.chain == "identity":
                    suffix = "  (terminal state — image already clean enough)"
                lines.append(
                    f"  {rank}. sim={sim:.3f}  action={e.chain:<22s}  "
                    f"verify={v_v}({v_s:.2f}){delta_str}{suffix}"
                )
            lines.append("")

        return "\n".join(lines)

    def _format_two_stage_legacy(
        self,
        stage1: List[Tuple[MemoryEntry, float, SimBreakdown]],
        stage2: List[Tuple[MemoryEntry, float, SimBreakdown]],
        *,
        show_trajectory_stage1: bool = True,
        show_trajectory_stage2: bool = False,
    ) -> str:
        lines: List[str] = []

        # ── Stage 1: direction reference (full trajectory by default) ──────
        if stage1:
            lines.append("## Stage-1: Direction reference "
                         "(nearest degradation + optional structure match)")
            for e, sim, bd in stage1:
                dice_str = f"dice={e.dice:.3f}" if e.dice is not None else "dice=?"
                struct_tag = _struct_tag(e) if e.structure != "unknown" else ""
                breakdown_str = _breakdown_str(bd)
                lines.append(
                    f"  → sim={sim:.3f}{breakdown_str}  chain={e.chain}  "
                    f"{dice_str}{struct_tag}"
                    "  (nearly identical degradation & imaging modality; "
                    "its recipe is a strong starting point)"
                )
                if show_trajectory_stage1 and e.has_trajectory():
                    lines.extend(self._traj_block(e))
            lines.append("")

        # ── Stage 2: diverse experience (compact by default) ───────────────
        if stage2:
            lines.append(
                f"## Stage-2: Diverse processing experience "
                f"(top-{len(stage2)} by MMR, different chains prioritised)"
            )
            for rank, (e, sim, bd) in enumerate(stage2, 1):
                lines.append(self._one_line(rank, e, sim, bd))
                if show_trajectory_stage2 and e.has_trajectory():
                    lines.extend(self._traj_block(e))
            lines.append("")

        return "\n".join(lines)

    # ── persistence ──────────────────────────────────────────────────────────

    def save(self, path: Path | str) -> None:
        path = Path(path)
        data = {
            "admit_threshold": self.admit_threshold,
            "k":               self.k,
            "k1":              self.k1,
            "k2":              self.k2,
            "pool_size":       self.pool_size,
            "mmr_lambda":      self.mmr_lambda,
            "w_clip":          self.w_clip,
            "w_struct":        self.w_struct,
            "w_modality":      self.w_modality,
            # ── acquisition tier (schema v4) ────────────────────────────────
            "w_deg":           self.w_deg,
            "w_acq":           self.w_acq,
            # ── capacity (schema v3) ────────────────────────────────────────
            "max_size":        self.max_size,
            "min_size_frac":   self.min_size_frac,
            "w_dice":          self.w_dice,
            "w_strength":      self.w_strength,
            "w_hits":          self.w_hits,
            "w_recency":       self.w_recency,
            "w_diversity":     self.w_diversity,
            "recency_halflife_days": self.recency_halflife_days,
            "n_evicted_by_capacity": self.n_evicted_by_capacity,
            "next_id":         self._next_id,
            "schema_version":  5,
            "entries":         [asdict(e) for e in self._entries],
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path | str) -> "MemoryBank":
        path = Path(path)
        data = json.loads(path.read_text())
        bank = cls(
            admit_threshold=data.get("admit_threshold", ADMIT_THRESHOLD),
            k=data.get("k", 3),
            k1=data.get("k1", 1),
            k2=data.get("k2", 5),
            pool_size=data.get("pool_size", 20),
            mmr_lambda=data.get("mmr_lambda", 0.5),
            w_clip=data.get("w_clip",     DEFAULT_W_CLIP),
            w_struct=data.get("w_struct", DEFAULT_W_STRUCT),
            w_modality=data.get("w_modality", DEFAULT_W_MODALITY),
            # acquisition tier (schema v4+; older files fall back to defaults)
            w_deg=data.get("w_deg", DEFAULT_W_DEG),
            w_acq=data.get("w_acq", DEFAULT_W_ACQ),
            # capacity — schema v3+ (silently defaults for v1/v2 files)
            max_size=data.get("max_size", None),
            min_size_frac=data.get("min_size_frac", DEFAULT_MIN_SIZE_FRAC),
            w_dice=data.get("w_dice",           DEFAULT_W_DICE),
            w_strength=data.get("w_strength",   DEFAULT_W_STRENGTH),
            w_hits=data.get("w_hits",           DEFAULT_W_HITS),
            w_recency=data.get("w_recency",     DEFAULT_W_RECENCY),
            w_diversity=data.get("w_diversity", DEFAULT_W_DIVERSITY),
            recency_halflife_days=data.get(
                "recency_halflife_days", DEFAULT_RECENCY_HALFLIFE_DAYS),
        )
        bank._next_id = data.get("next_id", 0)
        bank.n_evicted_by_capacity = int(data.get("n_evicted_by_capacity", 0))
        allowed = {f.name for f in fields(MemoryEntry)}
        for d in data.get("entries", []):
            # ignore unknown keys (forward-compat); fill defaults for missing
            clean = {k: v for k, v in d.items() if k in allowed}
            e = MemoryEntry(**clean)
            bank._entries.append(e)
        return bank

    # ── stats ────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        total     = len(self._entries)
        committed = sum(1 for e in self._entries if e.status == _STATUS_COMMITTED)
        pending   = sum(1 for e in self._entries if e.status == _STATUS_PENDING)
        evicted   = sum(1 for e in self._entries if e.status == _STATUS_EVICTED)
        with_traj = sum(1 for e in self._entries if e.has_trajectory())
        with_clip = sum(1 for e in self._entries if e.clip_emb is not None)
        with_meta = sum(1 for e in self._entries if e.structure != "unknown")
        # capacity utilisation (committed / max_size); N/A when unlimited
        if self.max_size is None or self.max_size <= 0:
            capacity_usage = None
        else:
            capacity_usage = round(committed / self.max_size, 3)
        return dict(
            total=total, committed=committed, pending=pending, evicted=evicted,
            faiss_indexed=len(self._index_ids) if self._index_ids else 0,
            with_trajectory=with_traj,
            with_clip_emb=with_clip,
            with_structure_meta=with_meta,
            max_size=self.max_size,
            capacity_usage=capacity_usage,
            evicted_by_capacity=self.n_evicted_by_capacity,
        )

    # ── private ──────────────────────────────────────────────────────────────

    def _by_id(self, entry_id: int) -> Optional[MemoryEntry]:
        for e in self._entries:
            if e.entry_id == entry_id:
                return e
        return None


# ─────────────────────────────────────────────────────────────────────────────
# acquisition-tier helpers
# ─────────────────────────────────────────────────────────────────────────────

def _normalise_acq_params(
    d: Optional[Dict[str, Optional[float]]],
) -> Optional[Dict[str, Optional[float]]]:
    """Return a copy of `d` limited to fixed-schema keys, floats or None.

    Silently drops unknown keys (forward-compat) and coerces numeric values
    to Python floats.  Returns None when the input is falsy AND when
    filtering removes every key.
    """
    if not d:
        return None
    out: Dict[str, Optional[float]] = {}
    for k in ACQ_PARAM_KEYS:
        if k not in d:
            continue
        v = d.get(k)
        if v is None:
            out[k] = None
        else:
            try:
                out[k] = float(v)
            except (TypeError, ValueError):
                out[k] = None
    return out or None


def _acq_similarity(
    q_pixel_nm:   Optional[float],
    q_na:         Optional[float],
    q_acq:        Optional[Dict[str, Optional[float]]],
    e:            "MemoryEntry",
) -> Optional[float]:
    """Mean-per-dimension acquisition similarity ∈ (0, 1], or None.

    For each acquisition dimension present on BOTH query and entry
    (pixel_size_nm, objective_na, and each key of acq_params) we compute:

        pixel:  exp(-|log(q_pixel / e_pixel)| / SIGMA_PX)
        NA:     exp(-|q_na - e_na| / SIGMA_NA)
        acq_k:  exp(-|log(q_k / e_k)| / SIGMA_ACQ)     (skip if either ≤ 0)

    Returns the arithmetic mean over the participating dimensions.
    If NO dimension is comparable (either side missing everything), returns
    None so the caller can renormalize weights back into the degradation tier.
    """
    parts: List[float] = []

    if q_pixel_nm is not None and e.pixel_size_nm is not None \
            and q_pixel_nm > 0 and e.pixel_size_nm > 0:
        parts.append(
            math.exp(-abs(math.log(q_pixel_nm / e.pixel_size_nm)) / SIGMA_PX)
        )
    if q_na is not None and e.objective_na is not None:
        parts.append(math.exp(-abs(q_na - e.objective_na) / SIGMA_NA))

    if q_acq and e.acq_params:
        for k in ACQ_PARAM_KEYS:
            a = q_acq.get(k)
            b = e.acq_params.get(k)
            if a is None or b is None:
                continue
            if a <= 0 or b <= 0:
                # log-ratio undefined; skip rather than crash
                continue
            parts.append(math.exp(-abs(math.log(a / b)) / SIGMA_ACQ))

    if not parts:
        return None
    return float(sum(parts) / len(parts))


def _breakdown_str(bd: Optional[SimBreakdown]) -> str:
    """Render "  (φ=0.82  acq=0.91  clip=—)" or "" when nothing to show."""
    if bd is None:
        return ""
    def _fmt(x: Optional[float]) -> str:
        return f"{x:.2f}" if x is not None else "—"
    # Only render when at least one component is present (typical).
    if bd.phi is None and bd.acq is None and bd.clip is None:
        return ""
    return f"  (φ={_fmt(bd.phi)}  acq={_fmt(bd.acq)}  clip={_fmt(bd.clip)})"


def _struct_tag(e: "MemoryEntry") -> str:
    """Render "  [ER-mrc/SIM-raw  62nm/NA1.49]" — optical suffix optional."""
    tag = f"{e.structure}/{e.modality}"
    optical: List[str] = []
    if e.pixel_size_nm is not None:
        px = e.pixel_size_nm
        if abs(px - round(px)) < 0.05:
            optical.append(f"{int(round(px))}nm")
        else:
            optical.append(f"{px:.1f}nm")
    if e.objective_na is not None:
        optical.append(f"NA{e.objective_na:.2f}")
    if optical:
        tag += "  " + "/".join(optical)
    return f"  [{tag}]"


# ─────────────────────────────────────────────────────────────────────────────
# Step-level transition rendering helpers (schema v5)
# ─────────────────────────────────────────────────────────────────────────────

# Short labels for the 11-D phi vector (noise 0-1, optical 2-4, FRC 5-8,
# sharpness 9-10).  Used for the "Δφ_<name>" tags shown next to each
# step-level transition.  Mirrors FEATURE_NAMES in physics_perception.
_PHI_SHORT_NAMES: Tuple[str, ...] = (
    "noise_a", "noise_sig",                 # 0-1  Poisson-Gaussian (a, σ_mean)
    "nyq_er",  "rad_spec", "spec_cen",      # 2-4  optical (nyquist, spectrum, centroid)
    "frc_auc", "frc_c_h",                   # 5-6  FRC area / half-bit crossing
    "frc_hf_s","frc_mid",                   # 7-8  FRC HF slope, mid-band
    "grad_sh", "lap_e",                     # 9-10 sharpness (gradient, laplacian)
)


def _is_stepwise(
    pairs: List[Tuple["MemoryEntry", float, "SimBreakdown"]],
) -> bool:
    """True iff at least one entry carries phi_after (step-level transition)."""
    for item in pairs or []:
        e = item[0]
        if getattr(e, "phi_after", None) is not None:
            return True
    return False


def _top_delta_str(e: "MemoryEntry", top_k: int = 2) -> str:
    """Render "  Δφ_<a>=±N.NN  Δφ_<b>=±N.NN" for top-k dims by |Δphi|.

    Returns an empty string when the entry has no phi_after (legacy whole-chain
    entry), shapes mismatch, or all deltas are below 1e-4 (identity STOP).
    """
    phi_a = getattr(e, "phi_after", None)
    if phi_a is None or not e.phi:
        return ""
    try:
        pb = np.asarray(e.phi,  dtype=np.float32)
        pa = np.asarray(phi_a,  dtype=np.float32)
    except Exception:
        return ""
    if pb.shape != pa.shape:
        return ""
    delta = pa - pb
    abs_d = np.abs(delta)
    order = np.argsort(-abs_d)[:top_k]
    parts: List[str] = []
    for i in order:
        if abs_d[int(i)] < 1e-4:
            break
        name = (_PHI_SHORT_NAMES[int(i)]
                if 0 <= int(i) < len(_PHI_SHORT_NAMES) else f"d{int(i):02d}")
        parts.append(f"Δφ_{name}={delta[int(i)]:+.2f}")
    if not parts:
        return ""
    return "  " + "  ".join(parts)


# ─────────────────────────────────────────────────────────────────────────────
# tiny attr/callable/dict getter for `add_from_workflow`
# ─────────────────────────────────────────────────────────────────────────────

def _get(obj: Any, name: str, default: Any = None,
         callable_ok: bool = False) -> Any:
    """Read `obj.name` (attribute) or `obj[name]` (mapping) or callable() —
    whichever exists.  Returns `default` if nothing matches."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    v = getattr(obj, name, None)
    if v is None:
        return default
    if callable_ok and callable(v):
        try:
            return v()
        except Exception:
            return default
    return v
