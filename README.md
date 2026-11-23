# PRISM — core code for the Method section

Reference implementation of §3 of *Towards Physics-Grounded Self-Evolving Agents
for Fluorescence Microscopy Restoration* (`PRISM20261115.pdf`). Mapping notes:
**[CODE_TO_METHOD.md](CODE_TO_METHOD.md)**.

```
prism/perception/      §3.1  φ(x_t): Table 2 (11 quantities; φ11 = E[(∇²x)²])
prism/planner/         §3.2  agenda planning + Algorithm 1 loop
prism/verifier/        §3.3  Eq. (3): s_FC ∈ I^FC ∧ s_SP ∈ I^SP
prism/planner/memory/  §3.4  Eq. (4) retrieval + per-step EVOLVE
prism/tools/           expert pools
prism/planner/openai_backend.py   MLLM API backend (key via env)
```

Aligned with the paper manuscript:

- **Verifier** decides by interval gates on `s_FC` and residual-Laplacian `s_SP`.
- **VERIFY** always uses the *current* state `x_t` (not the original `y`).
- **Rollback** restores `x_t` and excludes only the failed tool (`EXCLUDE(u_t)`).
- **Memory EVOLVE** runs *inside* the loop after each verified step.
- **Laplacian φ11** is `mean((∇²x)²)` as in Table 2.

## Install

```bash
python3 -m pip install numpy scipy scikit-image faiss-cpu
```

`faiss-cpu` is optional (`MemoryBank` falls back to numpy).

## API key slots (MLLM)

Never commit secrets. Export before running with an MLLM backend:

```bash
export LLM_API_KEY=sk-...
export LLM_API_BASE=https://api.openai.com   # no trailing /v1
```

See [`.env.example`](.env.example). Constructor override is also supported:

```python
from prism.planner.openai_backend import OpenAIBackend
backend = OpenAIBackend(model="qwen3-vl-plus",
                        api_key="sk-...", api_base="https://...")
```

## Run

```bash
python3 examples/run_loop.py                 # HeuristicMirrorBackend (no key)
PRISM_USE_MLLM=1 python3 examples/run_loop.py   # needs LLM_API_KEY + LLM_API_BASE
```

## Minimal usage

```python
from prism.perception.physics_perception import physics_features_vec
from prism.planner.llm_planner       import LLMPlanner, HeuristicMirrorBackend
from prism.planner.memory.bank       import MemoryBank
from prism.planner.workflow          import PlanBasedWorkflow, build_default_tool_registry
from prism.verifier.physics_verifier import PhysicsVerifier

phi = physics_features_vec(image)          # (11,) — Table 2 order
bank = MemoryBank()

wf = PlanBasedWorkflow(
        LLMPlanner(HeuristicMirrorBackend()),  # or OpenAIBackend(...)
        tools=build_default_tool_registry(),
        verifier=PhysicsVerifier(),
        memory_bank=bank,                      # Alg.1 per-step EVOLVE
        sample_meta={"structure": "ER", "modality": "widefield"},
        max_attempts=6)
result = wf.run(image)
```

## Two properties

1. **Closed loop.** Every iteration recomputes `φ(x_t)`, plans a fresh agenda, executes only the first pair, and verifies against `x_t`.
2. **Selective rejection.** `FAIL` → `x` unchanged + mask that tool only; depth does not advance. Memory still evolves (negative feedback on near duplicates).

## Learned experts

Checkpoints are not redistributed. Pool names are registered and routed to classical fallbacks so the loop runs out of the box.

## License / data

Code for review. BioSR / FMD / W2S are not redistributed; see the paper.
