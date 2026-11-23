"""Physics-prior fallback for the planning prompt.

When MemoryBank retrieval yields NO usable neighbours (bank is empty, no
committed entries survive the metadata filter, or every stage-1 hit is below
the "cold" similarity threshold), the planner needs SOMETHING actionable in
its prompt other than raw feature numbers.  Otherwise the LLM has to derive
the whole recipe from first principles on every cold start, which produces
inconsistent early plans and burns tokens.

This module decodes an 11-D physics vector into a compact block of
threshold-based rules + branch-order recommendations, optionally sharpened
with structure / modality metadata.  It is CALLED ONLY on cache misses —
when the bank has warm hits, its formatted retrieval block wins.

Rule design
-----------
Each rule looks like:

    if <feature> <op> <threshold>:
        vote(branch=<X>, weight=<w>, reason=<explanation>)

Votes are accumulated into a per-branch score; the top-scoring branches
become the "recommended order".  The formatted block includes:

    1) Feature snapshot in plain language
    2) Fired rules with reasons
    3) Modality-specific priors (if metadata known)
    4) Recommended branch preference order
    5) Warnings for degenerate cases (extreme SNR loss, etc.)

The output is a self-contained prompt block that reads exactly like a
memory-retrieval block, so downstream prompt assembly stays uniform.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Feature index — must match physics_perception.FEATURE_NAMES order.
# We keep a local copy so this module has no hard import dependency on the
# physics extractor (the planner may run on a machine without the extractor
# stack installed).
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_NAMES = (
    "noise_a", "noise_sigma_mean",
    "nyquist_energy_ratio", "radial_spectrum_slope", "spectral_centroid",
    "frc_auc", "frc_cutoff_half",
    "frc_hf_slope", "frc_mid_energy",
    "gradient_sharp", "laplacian_e",
)
_IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


# ─────────────────────────────────────────────────────────────────────────────
# Threshold table — physics-informed (not learned).  Tuned by inspecting the
# feature distributions across the v3 dataset:
#     noise_sigma_mean : identity ≈ 0.005; DN class ≈ 0.02-0.05
#     gradient_sharp   : identity ≈ 0.05-0.20; DC class ≈ 0.005-0.02
#     frc_hf_slope     : identity ≈ -10; DS class ≈ -50 to -80
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Rule:
    feature:   str          # feature name from FEATURE_NAMES
    op:        str          # ">" or "<"
    threshold: float
    branch:    str          # "DN" | "DC" | "SR" | "STOP"
    weight:    float        # 0..1 confidence
    reason:    str          # explanation shown to the LLM

    def fires(self, phi: np.ndarray) -> bool:
        v = float(phi[_IDX[self.feature]])
        return v > self.threshold if self.op == ">" else v < self.threshold


# Ordered list; each rule votes for a branch.  Multiple rules per branch
# stack so a strong signal (e.g. σ ≫ threshold) accumulates weight.
_RULES: Tuple[Rule, ...] = (
    # ── DN votes ────────────────────────────────────────────────────────────
    Rule("noise_sigma_mean", ">", 0.030, "DN", 1.0,
         "σ_noise > 0.030 (heavy grain / speckle) → DN is the primary priority"),
    Rule("noise_sigma_mean", ">", 0.015, "DN", 0.6,
         "σ_noise > 0.015 (moderate noise) → DN likely beneficial"),
    Rule("noise_sigma_mean", ">", 0.008, "DN", 0.3,
         "σ_noise > 0.008 (mild noise) → try DN if a light tool is available"),

    # ── DC votes ────────────────────────────────────────────────────────────
    Rule("gradient_sharp", "<", 0.020, "DC", 1.0,
         "gradient_sharp < 0.020 (edges diffuse) → strong blur; DC primary"),
    Rule("gradient_sharp", "<", 0.050, "DC", 0.5,
         "gradient_sharp < 0.050 (mildly soft) → DC helpful"),
    Rule("laplacian_e", "<", 0.005, "DC", 0.5,
         "laplacian_energy < 0.005 → high-freq structure faded; DC useful"),
    Rule("frc_cutoff_half", "<", 0.35, "DC", 0.5,
         "frc_cutoff_half < 0.35 → resolution < ~half-Nyquist; DC/SR indicated"),
    Rule("spectral_centroid", "<", 0.15, "DC", 0.4,
         "spectral_centroid < 0.15 → energy in low freq (likely blur/haze)"),

    # ── SR votes (resolution-limited beyond what DC alone can fix) ──────────
    Rule("frc_hf_slope", "<", -40.0, "SR", 0.9,
         "frc_hf_slope < -40 (steep HF drop) → HF energy lost; SR needed"),
    Rule("frc_hf_slope", "<", -25.0, "SR", 0.4,
         "frc_hf_slope < -25 → some HF loss; SR may help"),
    Rule("radial_spectrum_slope", "<", -2.5, "SR", 0.4,
         "radial spectrum slope < -2.5 → strong low-pass; SR candidate"),

    # ── STOP votes (image already good, or tools would make it worse) ───────
    Rule("gradient_sharp", ">", 0.100, "STOP", 0.5,
         "gradient_sharp > 0.100 → edges already crisp; STOP if σ is low"),
    Rule("frc_cutoff_half", ">", 0.65, "STOP", 0.4,
         "frc_cutoff_half > 0.65 → resolution near Nyquist; likely clean"),
    Rule("noise_sigma_mean", "<", 0.005, "STOP", 0.3,
         "σ_noise < 0.005 → essentially noiseless; skip DN"),
)


# ─────────────────────────────────────────────────────────────────────────────
# Modality-specific priors (when metadata is known)
# ─────────────────────────────────────────────────────────────────────────────

_MODALITY_PRIORS: Dict[str, Dict[str, float]] = {
    # weights added to branch scores on top of feature rules
    "SIM-raw":         {"STOP": 0.4, "DN": 0.5, "DC": 0.2, "SR": 0.1},
    "widefield-fluor": {"DC":   0.6, "DN": 0.4, "SR": 0.3},
    "widefield-haze":  {"DC":   1.0, "DN": 0.3, "SR": 0.2,
                        "WARN": "Strong low-freq haze — DC tools that "
                                "assume tight PSF (Wiener) may fail; prefer "
                                "iterative or robust deconv"},
    "confocal":        {"DN":   0.9, "DC": 0.3, "SR": 0.2},
    "2P":              {"DN":   1.0, "DC": 0.2, "SR": 0.1,
                        "WARN": "Photon-starved — DN is nearly always needed "
                                "first; further steps depend on residual σ"},
}

_STRUCTURE_PRIORS: Dict[str, Dict[str, float]] = {
    # thin-filament structures are OVER-SHARPEN sensitive
    "MT-hf":       {"DC_max_weight": 0.7,   # cap DC score; overshoot risk high
                    "WARN": "Microtubules — thin filaments; DC with strong σ "
                            "risks ringing / broken continuity"},
    "F-actin-hf":  {"DC_max_weight": 0.8,
                    "WARN": "F-actin — thin filaments; be conservative with DC"},
    "ER-mrc":      {"DN": 0.3},   # ER tubular is DN-tolerant
    "ER-hf":       {"DN": 0.2},
}


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def compute_branch_scores(
    phi:       np.ndarray,
    structure: Optional[str] = None,
    modality:  Optional[str] = None,
) -> Tuple[Dict[str, float], List[str], List[str]]:
    """Run rules + modality/structure priors and return (scores, reasons, warnings)."""
    scores: Dict[str, float] = {"STOP": 0.0, "DN": 0.0, "DC": 0.0, "SR": 0.0}
    reasons: List[str] = []
    warnings: List[str] = []

    if phi.shape[0] != len(FEATURE_NAMES):
        raise ValueError(
            f"phi has {phi.shape[0]} dims, expected {len(FEATURE_NAMES)} "
            f"(matching FEATURE_NAMES)"
        )

    # 1) feature-threshold rules
    for r in _RULES:
        if r.fires(phi):
            scores[r.branch] += r.weight
            reasons.append(f"[{r.branch:<4}] {r.reason}")

    # 2) modality priors
    if modality and modality in _MODALITY_PRIORS:
        for k, v in _MODALITY_PRIORS[modality].items():
            if k == "WARN":
                warnings.append(f"[modality={modality}] {v}")
            elif k in scores:
                scores[k] += float(v)

    # 3) structure priors (may cap or boost)
    if structure and structure in _STRUCTURE_PRIORS:
        for k, v in _STRUCTURE_PRIORS[structure].items():
            if k == "WARN":
                warnings.append(f"[structure={structure}] {v}")
            elif k == "DC_max_weight":
                scores["DC"] = min(scores["DC"], float(v))
            elif k in scores:
                scores[k] += float(v)

    return scores, reasons, warnings


def _feature_snapshot(phi: np.ndarray) -> List[str]:
    """One-line summary of the numerically-interesting features."""
    def _fmt(name: str, precision: int = 4) -> str:
        v = float(phi[_IDX[name]])
        return f"{name}={v:.{precision}f}"
    return [
        "  Feature snapshot:",
        "    " + " | ".join([_fmt("noise_sigma_mean"),
                             _fmt("gradient_sharp"),
                             _fmt("laplacian_e", 5)]),
        "    " + " | ".join([_fmt("frc_hf_slope", 2),
                             _fmt("frc_cutoff_half"),
                             _fmt("spectral_centroid")]),
    ]


def physics_prior_block(
    phi:       np.ndarray,
    structure: Optional[str] = None,
    modality:  Optional[str] = None,
    header:    str = "COLD-START PHYSICS PRIOR",
    max_reasons: int = 8,
) -> str:
    """Render a self-contained prompt block from `phi` + optional metadata.

    Called by the planner when MemoryBank retrieval returns no usable
    neighbours (empty bank, or all stage-1 hits below the cold-similarity
    threshold).  Layout mirrors MemoryBank.format_block so the LLM sees a
    consistent surface either way.

    Returns
    -------
    str : ready-to-insert prompt block, ending with a blank line.
          Empty string if `phi` is None / empty.
    """
    if phi is None or getattr(phi, "shape", (0,))[0] == 0:
        return ""

    scores, reasons, warnings = compute_branch_scores(phi, structure, modality)

    lines: List[str] = [
        f"## {header}",
        "  (no matching case in memory — deriving initial plan from "
        "physics features + metadata)",
        "",
    ]

    # 1) Feature snapshot
    lines.extend(_feature_snapshot(phi))
    if structure or modality:
        meta = []
        if structure: meta.append(f"structure={structure}")
        if modality:  meta.append(f"modality={modality}")
        lines.append("    " + "  ".join(meta))
    lines.append("")

    # 2) Fired rules (top-N by weight so prompt stays compact)
    if reasons:
        lines.append("  Rules fired:")
        for r in reasons[:max_reasons]:
            lines.append(f"    - {r}")
        if len(reasons) > max_reasons:
            lines.append(f"    - ... ({len(reasons)-max_reasons} more)")
        lines.append("")
    else:
        lines.append("  (no threshold rules fired — image looks close to clean)")
        lines.append("")

    # 3) Warnings
    if warnings:
        lines.append("  Warnings:")
        for w in warnings:
            lines.append(f"    ⚠ {w}")
        lines.append("")

    # 4) Recommended branch order
    ordered = sorted(scores.items(), key=lambda kv: -kv[1])
    picks = [f"{b}({s:.2f})" for b, s in ordered if s > 0]
    if picks:
        lines.append("  Recommended branch order  (score, higher = more urgent):")
        lines.append("    " + "  →  ".join(picks))
    else:
        lines.append("  Recommended branch order:  STOP")
        lines.append("    (no rule fired; image seems close to clean)")
    lines.append("")

    # 5) Explicit instruction to the LLM
    lines.append(
        "  Use the ordered branches above as a starting hypothesis.  You "
        "should still consider Δφ trends in the CURRENT state and reject "
        "any branch you deem unsafe."
    )
    lines.append("")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# CLI / smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Case A: noisy widefield-haze (heavy DN + DC pressure)
    phi_noisy = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    phi_noisy[_IDX["noise_sigma_mean"]]      = 0.045
    phi_noisy[_IDX["gradient_sharp"]]        = 0.015
    phi_noisy[_IDX["laplacian_e"]]           = 0.003
    phi_noisy[_IDX["frc_hf_slope"]]          = -55.0
    phi_noisy[_IDX["frc_cutoff_half"]]       = 0.28
    phi_noisy[_IDX["spectral_centroid"]]     = 0.12
    print(physics_prior_block(phi_noisy,
                              structure="ER-mrc",
                              modality="widefield-haze"))
    print()

    # Case B: clean image (STOP prior)
    phi_clean = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    phi_clean[_IDX["noise_sigma_mean"]]  = 0.003
    phi_clean[_IDX["gradient_sharp"]]    = 0.150
    phi_clean[_IDX["frc_cutoff_half"]]   = 0.72
    print(physics_prior_block(phi_clean))
