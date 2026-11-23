"""LLM-driven planner: emit a structured Plan from the current state.

The planner returns metadata (per-axis severity) plus a trajectory of
{branch, tool} steps. An empty trajectory means STOP. The workflow executes
only trajectory[0], re-perceives, and calls plan() again.

Backend is a callable (prompt, images=None) -> str; this module has no
HTTP / SDK dependency. Malformed replies fall back to STOP.
"""
from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from prism.perception.physics_perception import FEATURE_NAMES
from prism.planner.planner import BasePlanner


# Optional anchored φ rendering (PHI_FMT=anchored): per-dim z-score buckets.
_PHI_REF_STATS: Optional[dict] = None

def _load_phi_ref_stats() -> Optional[dict]:
    global _PHI_REF_STATS
    if _PHI_REF_STATS is not None:
        return _PHI_REF_STATS
    p = Path(__file__).resolve().parent.parent.parent / "out" / "phi_ref_stats_11d.json"
    if not p.exists():
        return None
    import json as _json
    _PHI_REF_STATS = _json.loads(p.read_text())
    return _PHI_REF_STATS

def _render_phi_anchored(phi: np.ndarray, indent: str = "  ") -> str:
    """Render phi as sorted anchored rows. Falls back to raw list on failure."""
    s = _load_phi_ref_stats()
    if s is None or phi is None or len(phi) != len(s["feature_names"]):
        return "[" + ", ".join(f"{float(x):.4f}" for x in phi) + "]"
    names = s["feature_names"]
    mu  = np.asarray(s["mu"], dtype=np.float64)
    sd  = np.asarray(s["sd"], dtype=np.float64)
    q10 = np.asarray(s["q10"], dtype=np.float64)
    q30 = np.asarray(s["q30"], dtype=np.float64)
    q70 = np.asarray(s["q70"], dtype=np.float64)
    q90 = np.asarray(s["q90"], dtype=np.float64)
    rows = []
    for i, n in enumerate(names):
        v = float(phi[i])
        s_i = float(sd[i]) if sd[i] > 1e-12 else 1.0
        z = (v - float(mu[i])) / s_i
        c10, c30, c70, c90 = float(q10[i]), float(q30[i]), float(q70[i]), float(q90[i])
        if c10 >= c90 - 1e-10:
            # degenerate quantiles (e.g. frc_hf_slope p70≈p90≈0): fall back to σ
            bucket = ("VERY LOW" if z < -1.5 else "LOW" if z < -0.5
                      else "NOMINAL" if z < 0.5 else "HIGH" if z < 1.5 else "VERY HIGH")
        else:
            if   v <= c10: bucket = "VERY LOW"
            elif v <= c30: bucket = "LOW"
            elif v <= c70: bucket = "NOMINAL"
            elif v <= c90: bucket = "HIGH"
            else:          bucket = "VERY HIGH"
        rows.append((abs(z), n, v, bucket, z))
    rows.sort(key=lambda r: -r[0])
    lines = []
    for _az, n, v, bucket, z in rows:
        av = abs(v)
        if av == 0.0:       raw_s = "0"
        elif av < 1e-3:     raw_s = f"{v:.2e}"
        elif av < 1.0:      raw_s = f"{v:.4f}"
        else:               raw_s = f"{v:.3g}"
        sgn = "+" if z >= 0 else ""
        lines.append(f"{indent}{n:22s}  raw={raw_s:<10s}  [{bucket:<9s}, {sgn}{z:.1f}σ]")
    return "\n" + "\n".join(lines)


def _render_delta_anchored(delta: np.ndarray, indent: str = "  ") -> str:
    """Render delta_phi sorted by |Δ|/σ — only nonzero dims, no bucket labels
    (phi buckets use phi's ref distribution; zero delta is simply no change)."""
    s = _load_phi_ref_stats()
    if s is None or delta is None or len(delta) != len(s["feature_names"]):
        return "[" + ", ".join(f"{float(x):.4f}" for x in delta) + "]"
    names = s["feature_names"]
    sd = np.asarray(s["sd"], dtype=np.float64)
    rows = []
    for i, n in enumerate(names):
        dv = float(delta[i])
        s_i = float(sd[i]) if sd[i] > 1e-12 else 1.0
        norm = dv / s_i          # signed normalized change
        rows.append((abs(norm), n, dv, norm))
    rows.sort(key=lambda r: -r[0])
    lines = []
    for anorm, n, dv, norm in rows:
        if anorm < 0.05:          # suppress near-zero dims (< 0.05σ)
            continue
        av = abs(dv)
        if av == 0.0:       raw_s = "0"
        elif av < 1e-3:     raw_s = f"{dv:.2e}"
        elif av < 1.0:      raw_s = f"{dv:.4f}"
        else:               raw_s = f"{dv:.3g}"
        sgn = "+" if norm >= 0 else ""
        lines.append(f"{indent}{n:22s}  Δraw={raw_s:<10s}  [{sgn}{norm:.1f}σ]")
    if not lines:
        lines.append(f"{indent}(no significant change — all dims < 0.05σ)")
    return "\n" + "\n".join(lines)
from prism.planner.types import (
    BRANCH_STOP, BRANCH_DN, BRANCH_DC, BRANCH_SR, BRANCH_SET,
    DN_POOL, DC_POOL, SR_POOL, TOOL_TO_BRANCH,
    PlanningState,
    Plan, PlannedStep, LEVEL_CODES, DEG_AXES,
)

try:
    from prism.planner.memory.bank import MemoryBank
except ImportError:
    MemoryBank = None  # type: ignore

# Physics-prior fallback when memory retrieval is empty / cold.
from prism.planner.physics_prior import physics_prior_block


def _encode_image_png_b64(x: np.ndarray) -> str:
    """Encode a (H,W) float32 image in [0,1] as a data:image/png;base64 URI.

    Uses PIL if available, else numpy+zlib PNG encoder (falls back gracefully).
    """
    from PIL import Image  # PIL is a project dep (used elsewhere in the repo)
    arr = np.clip(x, 0.0, 1.0)
    u8  = (arr * 255.0 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="L").save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"

# Path to the distilled experience file (written by memory/distill_experience.py)
_EXPERIENCE_PATH = Path(__file__).parent / "memory" / "experience.json"

FEAT_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}

# Per-tool blurbs used to render the active DN/DC/SR pools into the prompt.
# Pools themselves come from prism.planner.types (honours EXPERT_POOL=mutex).
_TOOL_BLURBS: dict[str, str] = {
    "bm3d":          "classical patch-matching denoiser; DN-only",
    "nlm":           "classical non-local means; mildest DN",
    "swinir_dn":     "neural denoiser; stronger on moderate+ noise",
    "dncnn":         "DnCNN σ=50 residual denoiser; Gaussian-noise ONLY — hurts on DC/DS",
    "swinir_graydn": "SwinIR grayDN σ=50 (DFWB public weights, NOT BioSR-FT); DN-only",
    "ffdnet":        "FFDNet gray (public BSD/WED-class weights, NOT BioSR-FT); DN-only",
    "wiener":        "classical Wiener deconvolution; mild blur / conservative DC",
    "rl":            "Richardson-Lucy iterative deconvolution",
    "usrnet":        "USRNet sf=1 σ=0 pure deconvolver; DC-only",
    "dpir":          "DPIR PnP-HQS deblur (DRUNet or IRCNN prior, public weights); DC-only — needs PSF",
    "bicubic":       "plain ×2 interpolation; mildest SR",
    "tv_upsample":   "TV-regularised ×2 interpolation",
    "lanczos":       "Lanczos-3 ×2 classical SR; sharper than bicubic; SR-only",
    "edsr":          "EDSR ×2 HF recovery; SR-only — use ONLY when DS is medium/high",
    "swinir_srx2":   "SwinIR classical ×2 SR (DIV2K public weights, NOT BioSR-FT); SR-only — use ONLY when DS is medium/high",
}


def _tool_pool_block() -> str:
    """Render current DN/DC/SR pools into the planner prompt (mutex-aware)."""
    def _line(branch: str, pool: tuple[str, ...]) -> str:
        parts = []
        for t in pool:
            blur = _TOOL_BLURBS.get(t, "restoration tool")
            parts.append(f"`{t}` ({blur})")
        return f"- `{branch}`: " + " | ".join(parts)
    return "\n".join([
        _line("DN", DN_POOL),
        _line("DC", DC_POOL),
        _line("SR", SR_POOL),
    ])


# ── load distilled experience once at module import time ─────────────────────
def _load_experience(path: Path = _EXPERIENCE_PATH) -> str:
    """Return distilled experience text, or empty string if file not found."""
    try:
        data = json.loads(path.read_text())
        return data.get("distilled", "").strip()
    except Exception:
        return ""

_DISTILLED_EXPERIENCE: str = _load_experience()


# ── prompt template ─────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """## 1  Your role

You are the **sequential planning agent** in an agentic BioSR fluorescence-microscopy image restoration pipeline.
Your single job: given the current image state (physics features + the attached grayscale image), emit a structured **Plan** — an assessment of degradation severity AND an ordered trajectory of restoration steps to take next.
You pick BOTH the branch (DN / DC / SR) AND the specific tool for each step. The workflow will execute the FIRST step of your trajectory, re-perceive the image, then call you again for a fresh plan.
The **verifier** will accept or reject each tool's output — you do not need to predict that.

Goal: maximise structural fidelity (PSNR / SSIM / LPIPS) of the restored image relative to a clean ground truth you cannot see.

## 2  Degradation physics (BioSR widefield fluorescence microscopy)

Images suffer from up to three independent degradation types along orthogonal axes:
- **DN — additive photon + read noise (Poisson-Gaussian)**:  variance = a·μ + b.  "a" is the Poisson gain (photon shot noise), "b" is additive read noise variance.  Higher a or b → grainier image, especially in dim regions.
- **DC — optical blur (PSF convolution)**:  the point-spread function of the microscope smears fine structures.  Loss of high-frequency content: lower gradient sharpness, lower Laplacian energy, steeper spectral roll-off.
- **DS — resolution loss (down-sampling / low sampling)**:  effective pixel size larger than the diffraction limit; the image undersamples the true signal. Manifests as coarse pixelation, weak sub-Nyquist detail, and low FRC cutoff.

Some images are already clean (identity); some have only one axis; some have combinations of two or three.

## 3  Output format (STRICT)

Return EXACTLY one JSON object — no markdown fences, no prose, no explanation outside the JSON:

{{"metadata": {{"DN": "<level>", "DC": "<level>", "DS": "<level>"}}, "trajectory": [{{"branch": "<DN|DC|SR>", "tool": "<tool-name>"}}, ...]}}

**`metadata`** — severity per axis, `<level>` ∈ `{{absent, low, medium, high}}`. Report all three axes; `absent` means "this axis needs no restoration".
**Default assumption: every axis is `absent` until an IF branch below explicitly fires.** Only a matched IF/ELIF branch may assign a non-`absent` level; no visual impression, no prior, and no "safer to restore" reasoning may do so. If the features are ambiguous or the rules disagree with your intuition, keep `absent`.
- `DN` (additive noise): classify by `noise_sigma_mean` (feat 1), `absent` σ<0.025 · `low` 0.025–0.045 · `medium` 0.045–0.075 · `high` ≥0.075
- `DC` (optical blur): classify by `laplacian_e` (feat 10) **and** `frc_hf_slope` (feat 7), applying the first matching rule:
    1. IF `laplacian_e` > 0.03 AND `frc_hf_slope` > -5  → `absent`
    2. ELIF `laplacian_e` ∈ [0.001, 0.03]  → `low`
    3. ELIF `laplacian_e` < 0.001 AND `frc_hf_slope` ∈ (-40, -15]  → `medium`
    4. ELIF `laplacian_e` < 0.0005 AND `frc_hf_slope` ≤ -40  → `high`
    5. ELSE  → `absent`
- `DS` (resolution loss): classify by `nyquist_energy_ratio` (feat 2) **and** `spectral_centroid` (feat 4), applying the first matching rule:
    1. IF `nyquist_energy_ratio` > 0.001  → `absent`  (high-freq energy present → no downsample)
    2. ELIF `nyquist_energy_ratio` ≤ 0.001 AND `spectral_centroid` > 0.045  → `low`
    3. ELIF `nyquist_energy_ratio` ≤ 0.001 AND `spectral_centroid` ∈ [0.040, 0.045]  → `medium`
    4. ELIF `nyquist_energy_ratio` ≤ 0.0001 AND `spectral_centroid` < 0.040  → `high`
    5. ELSE  → `absent`

**Rule authority — mandatory.** `metadata` levels MUST be computed by applying the IF-THEN rules above to the φ features **(feat N)** numbers verbatim. Your visual impression of the attached image is NOT permitted to override the rule verdict — the image is used only to choose the tool inside a branch, never to change whether an axis is `absent` or how severe it is. DC/DS rules rest on loose features (single-feature ρ ≈ 0.3), so their ELSE clause fires often; treat every ELSE as `absent`. Do not "round up to be safe" — an axis that the rule maps to `absent` must be reported `absent` regardless of what the image looks like to you. Images that are genuinely degraded will trigger the IF branches on their own.

**`trajectory`** — ordered list of `{{"branch": ..., "tool": ...}}` steps. Every `tool` must be in its branch's pool:
{tool_pool_block}

**Scheduling discipline.** Only `trajectory[0]` executes before you are called again on the re-perceived image. Therefore:
- Emit `trajectory[0]` for the **single most severe non-`absent` axis** (order among non-absent axes: SR → DC → DN, matching reverse-of-degradation).
- Prefer **single-step** `trajectory` (length 1). Trailing items are a non-binding preview — do NOT eagerly plan 2–3 steps unless the compound degradation is unambiguous.
- `[]` = STOP (accept current image; all axes `absent`). Choose STOP whenever you cannot clearly point to a specific degradation to remove — restoration is not free: every applied tool risks introducing artifacts on parts that were already acceptable.
- Example (noisy + blurry): `{{"metadata":{{"DN":"medium","DC":"high","DS":"absent"}},"trajectory":[{{"branch":"DC","tool":"usrnet"}}]}}` — one step; DN will be decided in the next call after DC completes.
- Example (clean enough): `{{"metadata":{{"DN":"absent","DC":"absent","DS":"absent"}},"trajectory":[]}}` — STOP, no restoration applied.

## 4  Meta-rules — ordering & recovery strategy

**Memory authority**: each memory entry is a single-step **transition** — a past (state → action → verifier verdict) tuple answering "at a state like mine, what did action X actually do?". When the nearest state's similarity ≥ 0.50 AND its structure+modality match yours, treat its action and verdict as a strong prior for `trajectory[0]`: prefer actions tagged `verifier=PASS`, avoid those tagged `FAIL` on near-identical states. You may deviate from a PASS action if the attached image clearly contradicts it, but when similarity is high, memory outweighs intuition. The rules below apply when no high-sim match exists.

{experience}

{bank_block}
## 5  Physics features — 11-D reference-free descriptor

The 11 features are computed from the image **without** access to clean ground truth.
Below is the ordered list with physical meaning; rows marked **used by §3 … rule** are the ones whose numeric values directly determine the `metadata` levels.

| Index | Name | Meaning |
|-------|------|---------|
| 0 | noise_a | Poisson gain (slope of var-vs-mean fit) |
| 1 | noise_sigma_mean | Mean pixel-wise noise std = mean(sqrt(a·x+b)) — **used by §3 DN rule** |
| 2 | nyquist_energy_ratio | Fraction of spectral energy above Nyquist/2 — **used by §3 DS rule** |
| 3 | radial_spectrum_slope | Log-log slope of radial PSD |
| 4 | spectral_centroid | Centroid of radial PSD (normalised freq) — **used by §3 DS rule** |
| 5 | frc_auc | Fourier Ring Correlation area under curve |
| 6 | frc_cutoff_half | FRC resolution cutoff (1/2-bit threshold) |
| 7 | frc_hf_slope | Slope of FRC in high-freq tail — **used by §3 DC rule** |
| 8 | frc_mid_energy | FRC value at mid-frequency band |
| 9 | gradient_sharp | Mean gradient magnitude (Sobel) |
| 10 | laplacian_e | Mean absolute Laplacian — **used by §3 DC rule** |

The physics features above are the **primary numeric evidence** for every decision you make. The §3 IF-THEN rules convert them into `metadata` levels — apply those rules literally to these numbers, never from visual impression. For `trajectory[0]`, use the metadata levels plus the feature deltas (`delta_phi`) to pick the branch/tool; a high-similarity memory entry (sim ≥ 0.50, structure+modality match) may steer the tool, but the metadata levels always come from the features.

## 6  Current state

phi(y)     original input   = {phi_y}
phi(x_t)   current image    = {phi_curr}
delta_phi  from last step   = {delta_phi}

Feature names (same order): {feature_names}
Step index (no fixed step budget): {depth}

{psd_hf_block}
## 7  History flags
{history_lines}
{failure_memory_block}
## 8  Allowed branches right now
{allowed}   (STOP is expressed as `trajectory: []`, not listed above)

If an attached image is present, integrate what you see (grain, blur, fine structure, resolution) with the numeric features above."""


# ── backend type alias (str prompt in → str JSON reply out) ─────────────────
LLMBackend = Callable[[str], str]

# ── session failure memory entry ─────────────────────────────────────────────
class FailureEntry:
    """Records one rollback event within the current image's workflow session."""
    __slots__ = ("branch", "tool", "step", "verdict", "score")
    def __init__(self, branch: str, tool: str, step: int,
                 verdict: str = "FAIL", score: float = 0.0):
        self.branch  = branch
        self.tool    = tool
        self.step    = step
        self.verdict = verdict
        self.score   = score


class EchoBackend:
    """Testing backend that returns a fixed Plan JSON."""

    def __init__(
        self,
        trajectory: Optional[list] = None,
        metadata:   Optional[dict] = None,
        # optional legacy kwargs → one-step trajectory
        action:     Optional[str] = None,
        reason:     str = "",   # ignored
    ):
        # build a 1-step trajectory from a plain action if needed
        if trajectory is None:
            if action and action != BRANCH_STOP:
                pool = {BRANCH_DN: DN_POOL, BRANCH_DC: DC_POOL, BRANCH_SR: SR_POOL}[action]
                trajectory = [{"branch": action, "tool": pool[0]}]
            else:
                trajectory = []
        if metadata is None:
            metadata = {a: "absent" for a in DEG_AXES}
        self.trajectory = trajectory
        self.metadata   = metadata

    def __call__(self, prompt: str, images: Optional[List[str]] = None) -> str:
        return json.dumps({"metadata": self.metadata, "trajectory": self.trajectory})


class HeuristicMirrorBackend:
    """Rule-based stand-in backend: wraps HeuristicPlanner into Plan JSON.

    Used for demos without an MLLM. Severity metadata is best-effort only.
    """

    def __init__(self):
        # local import to avoid a circular reference
        from prism.planner.planner import HeuristicPlanner
        self._hp = HeuristicPlanner()

    def __call__(self, prompt: str, images: Optional[List[str]] = None) -> str:
        state = _state_from_prompt(prompt)
        action, _reason = self._hp.decide(state)

        # Best-effort metadata: pick 'medium' for the branch we chose,
        # 'absent' for the others. STOP → all absent.
        meta = {a: "absent" for a in DEG_AXES}
        traj: list = []
        if action == BRANCH_DN:
            meta["DN"] = "medium"
            traj = [{"branch": BRANCH_DN, "tool": DN_POOL[0]}]
        elif action == BRANCH_DC:
            meta["DC"] = "medium"
            traj = [{"branch": BRANCH_DC, "tool": DC_POOL[0]}]
        elif action == BRANCH_SR:
            meta["DN"] = "medium"; meta["DC"] = "medium"
            traj = [{"branch": BRANCH_SR, "tool": SR_POOL[0]}]

        return json.dumps({"metadata": meta, "trajectory": traj})


# ── prompt construction / response parsing ───────────────────────────────────

def build_prompt(
    state: PlanningState,
    session_failures: Optional[List["FailureEntry"]] = None,
    experience: Optional[str] = None,
    bank_block: str = "",
) -> str:
    """Render a PlanningState into the prompt string.

    Allowed branches omit STOP (STOP = empty trajectory).
    """
    def _fmt(v: np.ndarray) -> str:
        import os as _os2
        # Image-only ablation: withhold numeric φ from the planner prompt.
        if _os2.environ.get("OMIT_PHI", "0") == "1":
            return "n/a (ablation: φ withheld — decide from the attached image)"
        if _os2.environ.get("PHI_FMT", "raw") == "anchored":
            return _render_phi_anchored(v)
        return "[" + ", ".join(f"{float(x):.4f}" for x in v) + "]"

    def _fmt_delta(v: np.ndarray) -> str:
        import os as _os2
        if _os2.environ.get("OMIT_PHI", "0") == "1":
            return "n/a (ablation: φ withheld)"
        if _os2.environ.get("PHI_FMT", "raw") == "anchored":
            return _render_delta_anchored(v)
        return "[" + ", ".join(f"{float(x):.4f}" for x in v) + "]"

    exp_text = experience if experience is not None else _DISTILLED_EXPERIENCE

    hist_lines = "\n".join(f"- {k}: {v}" for k, v in state.history.items())

    if session_failures:
        fail_lines = "\n".join(
            f"- step {f.step}: tried {f.branch}:{f.tool} → {f.verdict} "
            f"(score={f.score:.3f}); do not repeat this tool in this branch"
            for f in session_failures
        )
        failure_block = f"## Session failure memory (this image only)\n{fail_lines}\n\n"
    else:
        failure_block = ""

    allowed_branches = [b for b in state.allowed_actions() if b != BRANCH_STOP]

    # Auxiliary DS/DN indicator (not in φ); computed from the current
    # image pixels if available, else emitted as 'n/a' so prompt renders.
    # Env toggle PSD_HF_FRAC_OFF=1 forces 'n/a (disabled)' for A/B comparison
    # against a prompt-only baseline (DS identification-rate control arm).
    import os as _os
    if _os.environ.get("PSD_HF_FRAC_OFF", "0") == "1":
        psd_hf = "n/a (disabled)"
    else:
        try:
            from prism.perception.physics_perception import psd_hf_frac as _psd_hf_frac
            if state.x_curr is not None:
                psd_hf = f"{float(_psd_hf_frac(state.x_curr)):.4f}"
            else:
                psd_hf = "n/a (no current image attached)"
        except Exception:
            psd_hf = "n/a"
    if _os.environ.get("PSD_HF_FRAC_OFF", "0") == "1":
        psd_hf_block = ""
    else:
        psd_hf_block = (
            "**Auxiliary DS/DN indicator** — `psd_hf_frac` = fraction of radial PSD energy above 0.4·Nyquist on x_t:\n"
            f"`psd_hf_frac(x_t) = {psd_hf}`\n"
            "Reference anchors (medians over held-out clean BioSR GT + each single-axis degradation):\n"
            "clean≈0.001, DN≈0.030 (↑30×), DC≈0.0002 (↓5×), DS≈0.0004 (↓2.3×).\n"
            "Use it as a tiebreaker when the φ vector gives weak signal: "
            "value ≫ 0.01 → DN dominates; value ≪ 0.0005 → DC dominates; "
            "value in 0.0003–0.0007 is characteristic DS. "
            "This is the strongest single DS indicator we have (effect 0.87/consistency 1.00 at nominal params).\n"
        )

    return PROMPT_TEMPLATE.format(
        feature_names        = ", ".join(FEATURE_NAMES),
        experience           = exp_text if exp_text else "(none available)",
        bank_block           = bank_block + "\n" if bank_block else "",
        depth                = state.depth,
        phi_y                = _fmt(state.phi_y),
        phi_curr             = _fmt(state.phi_curr),
        delta_phi            = _fmt_delta(state.delta_phi),
        psd_hf_frac          = psd_hf,
        psd_hf_block         = psd_hf_block,
        history_lines        = hist_lines,
        failure_memory_block = failure_block,
        allowed              = allowed_branches,
        tool_pool_block      = _tool_pool_block(),
    )


# Legacy regex kept for parse_response (see below).
_RESP_RE = re.compile(r'\{[^{}]*"action"[^{}]*\}', re.S)
# Match the outermost balanced-brace JSON object in the response.
# `.*?` in the inner class captures newlines because of the re.S flag.
_PLAN_RE = re.compile(r'\{.*"metadata".*"trajectory".*\}', re.S)


def _validate_metadata(meta_obj) -> dict:
    """Return a validated metadata dict with all 3 axes present.

    Missing / invalid values are coerced to "absent".
    """
    out: dict = {}
    if not isinstance(meta_obj, dict):
        return {a: "absent" for a in DEG_AXES}
    for axis in DEG_AXES:
        v = meta_obj.get(axis, meta_obj.get(axis.lower(), "absent"))
        v = str(v).strip().lower() if v is not None else "absent"
        out[axis] = v if v in LEVEL_CODES else "absent"
    return out


def _validate_trajectory(traj_obj) -> list:
    """Return a validated list[PlannedStep] filtering out malformed entries."""
    out: list = []
    if not isinstance(traj_obj, list):
        return out
    seen_branches: set = set()
    for raw in traj_obj:
        if not isinstance(raw, dict):
            continue
        branch = str(raw.get("branch", "")).strip().upper()
        tool   = str(raw.get("tool",   "")).strip().lower()
        # branch must be a proper restoration branch (STOP excluded — empty
        # trajectory expresses STOP)
        if branch not in (BRANCH_DN, BRANCH_DC, BRANCH_SR):
            continue
        # tool must belong to the branch's pool
        pool = {BRANCH_DN: DN_POOL, BRANCH_DC: DC_POOL, BRANCH_SR: SR_POOL}[branch]
        if tool not in pool:
            continue
        # no repeated branch across the trajectory
        if branch in seen_branches:
            continue
        seen_branches.add(branch)
        out.append(PlannedStep(branch=branch, tool=tool))
    return out


def parse_plan(text: str) -> Plan:
    """Extract a Plan from a raw LLM response string.

    Tolerant parser:
      1. strip whitespace, try `json.loads` on the whole string.
      2. on failure, regex-search for the outermost balanced object with
         both "metadata" and "trajectory" keys and json.loads the match.
      3. on ANY error (empty / bad JSON / missing keys / bad values):
         return a safe-STOP Plan (empty trajectory + all-absent metadata)
         with `raw_json` preserving the offending input for audit.

    Metadata is coerced to 3 required axes (invalid values → "absent").
    Trajectory entries with unknown branches/tools or duplicated branches
    are silently dropped.
    """
    raw = (text or "").strip()
    if not raw:
        return Plan(metadata={a: "absent" for a in DEG_AXES},
                    trajectory=[], raw_json="")

    obj = None
    try:
        obj = json.loads(raw)
    except Exception:
        m = _PLAN_RE.search(raw)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None

    if not isinstance(obj, dict):
        return Plan(metadata={a: "absent" for a in DEG_AXES},
                    trajectory=[], raw_json=raw)

    metadata   = _validate_metadata(obj.get("metadata", {}))
    trajectory = _validate_trajectory(obj.get("trajectory", []))
    return Plan(metadata=metadata, trajectory=trajectory, raw_json=raw)


def parse_response(text: str) -> tuple[str, str]:
    """Legacy parser — returns (action, reason) from OLD-format JSON.

    Kept for tests / demos that still
    build old-schema responses. Callers using the new Plan output should
    use parse_plan() instead.
    """
    text = (text or "").strip()
    if not text:
        return BRANCH_STOP, "parse_error: empty response"
    try:
        obj = json.loads(text)
    except Exception:
        m = _RESP_RE.search(text)
        if not m:
            return BRANCH_STOP, f"parse_error: no JSON object found in: {text[:80]!r}"
        try:
            obj = json.loads(m.group(0))
        except Exception as e:
            return BRANCH_STOP, f"parse_error: {e}"
    action = str(obj.get("action", "")).strip().upper()
    reason = str(obj.get("reason", "")).strip()
    if action not in BRANCH_SET:
        return BRANCH_STOP, f"parse_error: bad action {action!r}"
    return action, reason or "(no reason)"


def _state_from_prompt(prompt: str) -> PlanningState:
    """Reverse `build_prompt` — recover the PlanningState needed by HeuristicMirrorBackend.

    Kept small on purpose (only the fields HeuristicPlanner reads): the two
    physics vectors, the history dict, and the depth counter.
    """
    from prism.planner.types import _empty_history

    def _parse_vec(line: str) -> np.ndarray:
        s = line.split("=", 1)[-1].strip().strip("[]")
        return np.array([float(v) for v in s.split(",")], dtype=np.float64)

    phi_y = phi_curr = delta_phi = None
    depth = 0
    history = _empty_history()

    for raw in prompt.splitlines():
        line = raw.strip()
        if line.startswith("phi(y)"):
            phi_y = _parse_vec(line)
        elif line.startswith("phi(x_t)"):
            phi_curr = _parse_vec(line)
        elif line.startswith("delta_phi"):
            delta_phi = _parse_vec(line)
        elif line.startswith("## Current state (step index"):
            m = re.search(r"step index\s*=\s*(\d+)", line)
            if m: depth = int(m.group(1))
        elif line.startswith("- ") and ":" in line and \
                (line.split(":")[0][2:] in history):
            key = line.split(":")[0][2:]
            val = line.split(":", 1)[1].strip().lower() == "true"
            history[key] = val

    phi_prev = None
    if depth > 0 and phi_curr is not None and delta_phi is not None:
        phi_prev = phi_curr - delta_phi

    return PlanningState(
        phi_y=phi_y if phi_y is not None else np.zeros(len(FEATURE_NAMES)),
        phi_curr=phi_curr if phi_curr is not None else np.zeros(len(FEATURE_NAMES)),
        phi_prev=phi_prev,
        depth=depth,
        history=history,
    )


# ── LLMPlanner ───────────────────────────────────────────────────────────────

class LLMPlanner(BasePlanner):
    """Planner that delegates decisions to an LLM backend.

    Primary API: `plan(state) -> Plan` (metadata + trajectory).
    Legacy: `decide(state) -> (branch, "")` returns the head branch.
    """

    def __init__(
        self,
        backend:    LLMBackend,
        on_masked:  str = "stop",
        experience: Optional[str] = None,
        bank=None,           # Optional[MemoryBank]
        bank_k: Optional[int] = None,
        send_image: bool = False,
        # physics-prior fallback for cold / empty memory
        cold_sim_threshold:  float = 0.30,
        physics_prior_on_cold: bool = True,
        # Optional per-sample metadata for memory retrieval
        # (structure, modality, clip_emb, optics fields).
        sample_meta: Optional[Dict[int, Dict[str, Any]]] = None,
    ):
        if on_masked not in ("stop", "raise"):
            raise ValueError(f"on_masked must be 'stop' or 'raise', got {on_masked!r}")
        self.backend    = backend
        self.on_masked  = on_masked
        self.experience = experience
        self.bank       = bank
        self.bank_k     = bank_k
        self.send_image = bool(send_image)
        self.cold_sim_threshold    = float(cold_sim_threshold)
        self.physics_prior_on_cold = bool(physics_prior_on_cold)
        self.sample_meta: Dict[int, Dict[str, Any]] = dict(sample_meta or {})
        self._session_failures: List[FailureEntry] = []
        self._retrieved_ids: List[int] = []
        # observability: last decision's source of guidance
        self._last_context_source: str = "unknown"   # "memory"|"physics_prior"|"none"
        # observability: last emitted Plan (for eval / debug scaffolding)
        self._last_plan: Optional[Plan] = None
        # current sample id + resolved metadata
        self._current_sid:  Optional[int]         = None
        self._current_meta: Dict[str, Any]        = {}
        # dump-io: if set, plan() persists the full prompt + raw completion
        # per call to `<dump_io_dir>/sid<sid>_call<k>_prompt.txt` and
        # `..._completion.txt`.  `_dump_call_idx` is reset by
        # `set_current_sample()` or by an external setter for `dump_io_sid`.
        self.dump_io_dir: Optional[Path]     = None
        self.dump_io_sid: Optional[int]      = None
        self._dump_call_idx: int             = 0
        self._last_prompt:     Optional[str] = None
        self._last_completion: Optional[str] = None

    def reset_session(self) -> None:
        """Clear session failure memory and retrieved ids. Call before each image."""
        self._session_failures = []
        self._retrieved_ids = []
        self._last_plan = None
        self._current_sid  = None
        self._current_meta = {}

    def set_current_sample(self, sid: int, **override: Any) -> None:
        """Bind the current sample id + resolve its metadata from `sample_meta`.

        `override` kwargs win over the `sample_meta[sid]` entry (useful for
        one-off tests that don't want to build a lookup table).  Accepted
        keys are anything in the schema: structure, modality, clip_emb,
        pixel_size_nm, objective_na, acq_params.
        """
        self._current_sid = int(sid)
        meta = dict(self.sample_meta.get(int(sid), {}))
        # explicit overrides win
        for k, v in override.items():
            if v is not None:
                meta[k] = v
        self._current_meta = meta

    def notify_rollback(
        self,
        branch:  str,
        tool:    str,
        step:    int,
        verdict: str = "FAIL",
        score:   float = 0.0,
    ) -> None:
        self._session_failures.append(
            FailureEntry(branch=branch, tool=tool, step=step,
                         verdict=verdict, score=score)
        )

    def bank_feedback(self, correct: bool) -> None:
        """Propagate outcome to retrieved neighbours (call after DICE is known)."""
        if self.bank is None:
            return
        for eid in self._retrieved_ids:
            self.bank.feedback(eid, correct)

    # ── shared context builder (used by plan() and legacy decide adapter) ─
    def _build_context(self, state: PlanningState) -> Tuple[str, Optional[List[str]]]:
        """Build (bank_block, images) for the current state.

        Runs bank retrieval (step 0 only), physics-prior fallback, and PNG
        encoding of the current image. Returns the combined context block
        (memory + image note) and the base64 image list (or None).
        """
        bank_block = ""
        self._last_context_source = "unknown"

        # Memory retrieval runs at every depth: phi_curr is a
        # moving target as the image is restored step by step, and the
        # retrieval must track it to answer "which action is best from
        # HERE".  Earlier builds gated this on `state.depth == 0`, which
        # starved depth>=1 of memory signal entirely.
        top1_sim: float = 0.0
        s1 = s2 = []
        # v4: prefer per-sample metadata stashed via set_current_sample();
        # fall back to PlanningState fields.
        # Resolved OUTSIDE the `if bank is not None` guard so the
        # physics-prior fallback below can reuse structure/modality.
        cm = self._current_meta
        q_structure = cm.get("structure") or getattr(state, "structure", None)
        q_modality  = cm.get("modality")  or getattr(state, "modality",  None)
        q_clip      = cm.get("clip_emb")
        if q_clip is None:
            q_clip = getattr(state, "clip_emb", None)
        q_pixel_nm  = cm.get("pixel_size_nm")
        if q_pixel_nm is None:
            q_pixel_nm = getattr(state, "pixel_size_nm", None)
        q_na        = cm.get("objective_na")
        if q_na is None:
            q_na = getattr(state, "objective_na", None)
        q_acq       = cm.get("acq_params")
        if q_acq is None:
            q_acq = getattr(state, "acq_params", None)

        if self.bank is not None:
            k2 = self.bank_k if self.bank_k is not None else self.bank.k2
            s1, s2 = self.bank.query_two_stage(
                state.phi_curr, k2=k2,
                structure=q_structure,
                modality=q_modality,
                clip_emb=q_clip,
                pixel_size_nm=q_pixel_nm,
                objective_na=q_na,
                acq_params=q_acq,
            )
            # Accumulate across depths so feedback() can reward every entry
            # that participated in the sample's full restoration trajectory.
            self._retrieved_ids.extend(e.entry_id for e, _, _ in s1 + s2)
            if s1:
                top1_sim = float(s1[0][1])

        memory_cold = (
            self.bank is None
            or not s1
            or top1_sim < self.cold_sim_threshold
        )

        if not memory_cold:
            bank_block = self.bank.format_block([], stage1=s1, stage2=s2)
            self._last_context_source = "memory"
        elif self.physics_prior_on_cold:
            header = ("COLD-START PHYSICS PRIOR — no memory match"
                      if self.bank is not None else
                      "PHYSICS PRIOR — memory bank not attached")
            bank_block = physics_prior_block(
                state.phi_curr,
                structure=q_structure,
                modality=q_modality,
                header=header,
            )
            if s1 and self.bank is not None:
                weak_block = self.bank.format_block(
                    [], stage1=s1, stage2=s2,
                    show_trajectory_stage1=False,
                )
                if weak_block:
                    bank_block += (
                        "\n## Weak matches (below cold-similarity "
                        f"threshold {self.cold_sim_threshold:.2f}) — "
                        "use only if physics prior is consistent\n"
                        + weak_block
                    )
            self._last_context_source = "physics_prior"
        else:
            bank_block = (
                "## Memory: cold miss  (no similar past case; "
                "physics-prior fallback disabled by config)\n"
            )
            self._last_context_source = "none"

        images: Optional[List[str]] = None
        image_note = ""
        if self.send_image and state.x_curr is not None:
            try:
                images = [_encode_image_png_b64(state.x_curr)]
                image_note = (
                    "\n## Attached image\n"
                    "The attached grayscale PNG is **x_t** (current image, step {depth}).\n"
                    "Examine it for:\n"
                    "- **Grain / speckle** → DN axis severity (correlates with high noise_sigma_mean)\n"
                    "- **Blurry / diffuse edges, loss of fine filaments** → DC axis severity "
                    "(correlates with low gradient_sharp / laplacian_e)\n"
                    "- **Pixelated, coarse detail** → DS axis severity "
                    "(correlates with low frc_cutoff_half / spectral_centroid)\n"
                    "- **Clean, sharp ER tubular network** → all axes `absent` → STOP\n"
                    "Use the image as a cross-check against the numeric features and against "
                    "the memory block (§4 Stage-1/Stage-2) recommendations. "
                    "If the visual impression contradicts the memory recipe, prefer the memory "
                    "unless the image clearly looks clean (then STOP).\n"
                ).format(depth=state.depth)
            except Exception as e:
                image_note = f"\n(image attach failed: {type(e).__name__}: {e})\n"

        return bank_block + image_note, images

    # ── PRIMARY: structured Plan output ─────────────────────────────────────
    def plan(self, state: PlanningState) -> Plan:
        """Emit a structured Plan (metadata + trajectory) for the current state.

        The workflow calls this once per iteration.
        Trajectory violations (masked branch, masked tool) are filtered at
        parse time; if the head step ends up violating `state.allowed_*`,
        the plan is downgraded per `self.on_masked` (either safe-STOP or
        raise).
        """
        bank_block, images = self._build_context(state)

        prompt = build_prompt(
            state,
            session_failures=self._session_failures if self._session_failures else None,
            experience=self.experience,
            bank_block=bank_block,
        )

        if images is not None:
            try:
                raw = self.backend(prompt, images=images)
            except TypeError:
                raw = self.backend(prompt)
        else:
            raw = self.backend(prompt)

        # dump-io: persist full prompt + raw completion for offline inspection.
        # Guarded so the production path pays zero cost when disabled.
        self._last_prompt     = prompt
        self._last_completion = raw
        if self.dump_io_dir is not None:
            try:
                d = Path(self.dump_io_dir)
                d.mkdir(parents=True, exist_ok=True)
                tag = (f"sid{int(self.dump_io_sid):05d}"
                       if self.dump_io_sid is not None else "sidNONE")
                k = self._dump_call_idx
                (d / f"{tag}_call{k}_prompt.txt").write_text(prompt or "")
                (d / f"{tag}_call{k}_completion.txt").write_text(raw or "")
                # also stash the number of images attached (base64 payload
                # sizes explode the disk footprint if written verbatim, so we
                # only note the count and the byte length of the first image).
                if images is not None:
                    first = images[0] if images else ""
                    (d / f"{tag}_call{k}_images.meta").write_text(
                        f"n_images = {len(images)}\n"
                        f"first_len_bytes = {len(first)}\n"
                    )
                self._dump_call_idx = k + 1
            except Exception as e:
                # never let observability crash the run
                print(f"[dump-io] warn: {e}")

        p = parse_plan(raw)

        # Legality gate on the head step (only what we're about to execute).
        # Trailing steps that violate constraints are dropped by
        # _validate_trajectory already; we still guard the head against
        # dynamic per-state masks (allowed_actions / allowed_tools).
        allowed_branches = set(state.allowed_actions())
        cleaned: list = []
        used_branches: set = set()
        for step in p.trajectory:
            if step.branch in used_branches:
                continue    # duplicate in trajectory (already filtered but be safe)
            if step.branch not in allowed_branches:
                # branch already used or all its tools failed — skip
                continue
            if step.tool not in state.allowed_tools(step.branch):
                # tool masked as failed — skip this step but keep looking
                continue
            cleaned.append(step)
            used_branches.add(step.branch)

        # If the cleaned trajectory is empty AND the raw LLM output was
        # non-empty (i.e. the LLM proposed steps we couldn't honour), fall
        # back per on_masked policy.
        if p.trajectory and not cleaned and self.on_masked == "raise":
            raise ValueError(
                "LLM proposed only masked/illegal trajectory steps; "
                f"raw={p.raw_json[:200]!r}"
            )

        p_final = Plan(metadata=p.metadata,
                       trajectory=cleaned,
                       raw_json=p.raw_json)
        self._last_plan = p_final
        return p_final

    # ── legacy adapter ─────────────────────────────────────────────────────
    def decide(self, state: PlanningState) -> Tuple[str, str]:
        """Return (head.branch, "") from plan(); empty trajectory → STOP."""
        p = self.plan(state)
        if p.is_stop():
            return BRANCH_STOP, ""
        return p.head().branch, ""


# ── smoke test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from prism.planner.types import _empty_history

    phi = np.zeros(len(FEATURE_NAMES))
    phi[FEAT_IDX["noise_sigma_mean"]] = 0.05
    phi[FEAT_IDX["frc_hf_slope"]]     = -40.0
    st = PlanningState(phi_y=phi.copy(), phi_curr=phi.copy(),
                       history=_empty_history())

    print("── build_prompt (head) ──")
    print(build_prompt(st)[:600], "...")

    print("\n── EchoBackend + plan() ──")
    p = LLMPlanner(EchoBackend(trajectory=[{"branch": "DN", "tool": "bm3d"}],
                               metadata={"DN": "high", "DC": "absent", "DS": "absent"}))
    plan_out = p.plan(st)
    print(f"  metadata   = {plan_out.metadata}")
    print(f"  trajectory = {[(s.branch, s.tool) for s in plan_out.trajectory]}")
    print(f"  is_stop    = {plan_out.is_stop()}")

    print("\n── EchoBackend + legacy decide() adapter ──")
    print(p.decide(st))

    print("\n── HeuristicMirror backend ──")
    p2 = LLMPlanner(HeuristicMirrorBackend())
    plan2 = p2.plan(st)
    print(f"  metadata   = {plan2.metadata}")
    print(f"  trajectory = {[(s.branch, s.tool) for s in plan2.trajectory]}")
