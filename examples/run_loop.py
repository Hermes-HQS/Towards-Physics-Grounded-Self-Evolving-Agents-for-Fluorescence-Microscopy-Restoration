"""Minimal end-to-end example: one image through the closed loop.

    python3 examples/run_loop.py                      # synthetic + heuristic backend
    python3 examples/run_loop.py path/to/image.png    # a real image

    # Paper configuration (MLLM). Set API key first:
    #   export LLM_API_KEY=sk-...
    #   export LLM_API_BASE=https://your-endpoint.example
    #   PRISM_USE_MLLM=1 python3 examples/run_loop.py

Runs plan → execute → verify(x_t) → accept/rollback → per-step memory evolve
(Algorithm 1), then prints the trajectory and bank size.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prism.planner.llm_planner import LLMPlanner, HeuristicMirrorBackend
from prism.planner.memory.bank import MemoryBank
from prism.planner.workflow import PlanBasedWorkflow, build_default_tool_registry
from prism.verifier.physics_verifier import PhysicsVerifier


def synthetic_image(seed: int = 0, n: int = 128) -> np.ndarray:
    """Smooth structures + Poisson-Gaussian noise, in [0, 1]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    img = 0.5 + 0.15 * np.sin(xx / 6.0) + 0.10 * np.cos(yy / 9.0)
    img += 0.08 * np.exp(-((xx - n / 2) ** 2 + (yy - n / 2) ** 2) / 400.0)
    noisy = rng.poisson(np.clip(img, 0, 1) * 30.0) / 30.0
    noisy += rng.standard_normal((n, n)) * 0.055
    return np.clip(noisy, 0, 1).astype(np.float32)


def load_image(path: str) -> np.ndarray:
    from skimage.io import imread
    from skimage.color import rgb2gray
    x = imread(path)
    if x.ndim == 3:
        x = rgb2gray(x)
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99.9)
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


def main() -> None:
    if len(sys.argv) > 1:
        x = load_image(sys.argv[1])
        meta = {"structure": "ER-hf", "modality": "widefield-fluor"}
        print(f"input      : {sys.argv[1]}  {x.shape}")
    else:
        x = synthetic_image()
        meta = {"structure": "ER", "modality": "widefield"}
        print(f"input      : synthetic placeholder {x.shape}")

    verifier = PhysicsVerifier()
    bank = MemoryBank()

    if os.environ.get("PRISM_USE_MLLM", "0") == "1":
        from prism.planner.openai_backend import OpenAIBackend
        backend = OpenAIBackend(model=os.environ.get("PRISM_MODEL", "qwen3-vl-plus"))
        print(f"backend    : OpenAIBackend ({backend.model})")
    else:
        backend = HeuristicMirrorBackend()
        print("backend    : HeuristicMirrorBackend (set PRISM_USE_MLLM=1 for MLLM)")

    planner = LLMPlanner(backend)
    wf = PlanBasedWorkflow(
        planner,
        tools=build_default_tool_registry(),
        verifier=verifier,
        memory_bank=bank,
        sample_meta=meta,
        max_attempts=6,
    )
    result = wf.run(x)

    print(f"chain      : {result.chain_str()}")
    print(f"stopped_by : {result.stopped_by}")
    print(f"steps      : {len(result.steps)}")
    for s in result.steps:
        print(f"  {s.branch}:{s.tool:<12s} "
              f"verdict={s.verifier_verdict:<9s} score={s.verifier_score:.3f} "
              f"accepted={s.accepted} rolled_back={s.rolled_back}")
    print(f"bank size  : {bank.stats()}")


if __name__ == "__main__":
    main()
