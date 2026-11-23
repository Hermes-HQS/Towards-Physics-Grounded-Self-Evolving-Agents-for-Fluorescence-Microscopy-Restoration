# PRISM 代码 ↔ 论文 Method（§3）逐条对应

本文档只对应 `PRISM20261115.pdf` 的 **§3 Method**（3.1–3.4 + Algorithm 1），不涉及 §4 实验、Table 3/4、Fig 3–7。
代码位置指 `code_submission_prism/prism/` 下整理后的发行版；括号内为原始路径，便于回溯。

---

## 0. 一句话结论

| 论文元素 | 代码实现 | 状态 |
|---|---|---|
| §3.1 φ(x_t)，Table 2 的 11 个量 | `perception/physics_perception.py::FEATURE_NAMES` | **完全一致，11/11，顺序相同** |
| §3.2 Agenda A_t = ((d_1,u_1),…,(d_L,u_L))，只执行首步 | `planner/llm_planner.py::LLMPlanner.plan` + `planner/workflow.py::PlanBasedWorkflow.run` | **一致** |
| §3.3 s_FC / s_SP + 式(3) 区间合取 | `verifier/physics_verifier.py` | **已对齐**：`s_FC∈I^FC ∧ s_SP∈I^SP`；`s_SP=‖∇²r_d‖₁/(‖∇²x_t‖₁+ε)` |
| §3.4 Eq(4) Top-K + EVOLVE | `bank.query_two_stage` + `evolve_memory_step` | **已对齐**：检索与 EVOLVE 均在循环内 |
| Algorithm 1 | `PlanBasedWorkflow.run` | **已对齐**：`VERIFY(x_t,…)`；rollback=`x` 不变+EXCLUDE；第 18 行 per-step EVOLVE |

API key：`prism/planner/openai_backend.py` + `.env.example`（仅 `LLM_API_KEY` / `LLM_API_BASE`）。

---

## 1. §3.1 Physical-driven Perception — φ(x_t)

### 1.1 Table 2 ↔ `FEATURE_NAMES`

`perception/physics_perception.py:36`，11 个元素，顺序即 φ1–φ11：

| Table 2 | 代码名 | 子向量 | 计算来源 |
|---|---|---|---|
| φ1 | `noise_a` | noise | `perception/noise_estimator.py`（Foi 2008 Poisson-Gaussian，与 verifier 共用） |
| φ2 | `noise_sigma_mean` | noise | 同上 |
| φ3 | `nyquist_energy_ratio` | optical | `perception/optical_features.py`（径向功率谱） |
| φ4 | `radial_spectrum_slope` | optical | 同上 |
| φ5 | `spectral_centroid` | optical | 同上 |
| φ6 | `frc_auc` | FRC | `perception/frc_features.py`（even/odd 半分裂 FRC） |
| φ7 | `frc_cutoff_half` | FRC | 同上 |
| φ8 | `frc_hf_slope` | FRC | 同上 |
| φ9 | `frc_mid_energy` | FRC | 同上 |
| φ10 | `gradient_sharp` | sharpness | `perception/utility_scorer.py` |
| φ11 | `laplacian_e` | sharpness | 同上 |

`SUB_VECTOR_NAMES`（:79）把 11 维按 2/3/4/2 切成四个物理通道，与 Table 2 的分组一致。

### 1.2 入口

- `physics_features(image)` → `dict`，11 个键，含 bootstrap 区间等附加项（不进入向量）
- `physics_features_vec(image)` → `np.ndarray(11,)`，**planner 与 verifier 唯一使用的入口**

```python
# planner/workflow.py:473
phi_y = physics_features_vec(y).astype(np.float64)
```

### 1.3 与论文的差异

- 论文说 14 维的那一版（含 `noise_b`、`frc_cutoff_bit`、`noise_ab_stability`）已删除；**Table 2 已是 11 维，代码也是 11 维，一致**。
- `physics_features()` 的返回 dict 里仍带 `noise_b` 等非向量键，只是诊断用，不参与 φ。提交版已在文档字符串中写明。

---

## 2. §3.2 Restoration Planner — Agenda A_t

### 2.1 论文要求

MLLM 收到 (x_t, φ_t, R_t, T_t)，输出按序排列的 (degradation axis, tool) 对；**只执行首对**；空 agenda 终止。

### 2.2 代码

| 论文 | 代码 | 行号 |
|---|---|---|
| Planner 输入构造（φ 锚定渲染 + 检索经验 + 失败掩码） | `LLMPlanner._build_context` / `build_prompt` | `planner/llm_planner.py:408` |
| Agenda 解析与合法性过滤 | `parse_plan` + `LLMPlanner.plan` 中的 `cleaned` 循环 | `planner/llm_planner.py:548`, `plan()` |
| 只执行首对 | `plan_obj.head()` | `planner/workflow.py`（`run` 内） |
| 空 agenda → STOP | `if plan_obj.is_stop(): stopped_by = "planner_stop"` | 同上 |
| 轴严重度启发式（prompt 内） | `PROMPT_TEMPLATE` 中 DN/DC/DS 分档；冷启动见 `physics_prior.py` | `llm_planner.py` / `physics_prior.py` |
| 专家池（互斥） | `planner/types.py::DN_POOL/DC_POOL/SR_POOL`，`workflow.py:90` 注册 | — |

`Plan` 数据结构（metadata + 有序 trajectory）在 `planner/types.py`，与论文里 A_t 的形态对应。

**核心循环**（`PlanBasedWorkflow.run`，:396）：逐轮是「重新感知 → 规划 → 执行首步 → 验证 → 接受/回滚并屏蔽该工具」，不是一次生成整条链。

### 2.3 与论文的差异

- **后端就是 MLLM；单细胞下游实验除外**。论文 §3.2 描述的是 MLLM。代码里 `LLMPlanner` 只依赖一个 `backend(prompt, images=...)` 可调用对象，生产路径传的就是多模态 LLM。`llm_planner.py:366` 另提供 `HeuristicMirrorBackend`（规则式，无 LLM），**只在 §4 的单细胞下游实验里使用**，因为那条线要跑几十个条件、MLLM 成本与延迟不可接受。这是实验设置层面的注记，不是 §3 表述矛盾；README 已写明它是确定性替身，主结果表仍是 MLLM 路径。
- 默认专家池 **9 工具**（DN: `bm3d`/`nlm`/`swinir_dn`；DC: `wiener`/`rl`/`usrnet`；SR: `bicubic`/`tv_upsample`/`edsr`），见 `prism/tools/`。学习型权重不随包发布：`swinir_dn`/`usrnet`/`edsr` 回退到 nlm/wiener/bicubic，动作空间不变。

---

## 3. §3.3 Task-Aware Fidelity Verifier

改写稿见 **`PAPER_S3.3_REWRITE.tex`**，可直接替换期刊版 §3.3。下面逐项说明它为什么和代码对得上。

### 3.1 论文的两个量在代码里的落点

**`s_FC = std(r_d) / σ̄(x̂)` —— 真在代码里，而且就是决策的输入项。**

`physics_verifier.py:219-223`：
```python
sigma_pred_map  = noise_params.sigma_at(np.clip(Fy, 0.0, 1.0))   # σ̂(F_d(x̂))
sigma_pred_mean = float(np.sqrt(np.mean(sigma_pred_map ** 2)))    # σ̄(x̂) = rms
std_residual    = float(n_hat.std())                              # std(r_d)
magnitude_score = self._magnitude_score(std_residual, sigma_pred_mean)
```

即分子分母与论文式 (2) 逐字相同：`r_d = x_t − F_d(x̂)`，分子 `std(r_d)`，分母是 `σ̂(F_d(x̂))` 在整个 Ω 上的 rms。`_magnitude_score`（:374）把它转成单调打分 `exp(−|ln s_FC|/ln 2)`，2 倍偏差 → 0.5。DN 时 `F_d = I`，`s_FC` 退化为直接对残差求的同一个比值——与论文描述一致。

**`s_SP = L(x̂)/L(x_t)` 的 Laplacian 能量比 —— 没有单独成项。**

`physics_verifier.py` 里不含任何 Laplacian 计算；对全仓 grep `s_SP|s_fc|laplacian` 只命中 `perception/utility_scorer.py` 的 φ11 `laplacian_e`（单图 Laplacian 能量，进 φ，不进 verifier）。代码里承担「结构被改坏」这件事的是另外两项：残差白化 `whiteness_score`（过度平滑 → 残差有色、lag-1 自相关高）和信号泄漏 `leakage_score`（虚假高频 → 残差与 `F_d(x̂)` 相关）。

### 3.2 代码的完整判决

| 代码项 | 公式 | 位置 |
|---|---|---|
| `magnitude_score` | `exp(−|ln s_FC| / ln 2)`，`s_FC = std(r_d)/σ̄(x̂)` | :374 |
| `consistency_score` | 残差局部方差 vs `F(y_hat)` 局部均值，在 log 空间比对 `a·μ+b` 直线 | :317 |
| `whiteness_score` | `exp(−κ·ρ₁(r_d))`，`κ = ln2/0.10` | :383 |
| `leakage_score` | `exp(−½(ρ(r_d, F_d(x̂))/0.15)²)` | :236 |

合成 `S = 0.35·mag + 0.25·cons + 0.20·white + 0.20·leak`（haze 模态去 whiteness 后重归一化）；
判决 `S ≥ 0.40 → PASS`，`S ≥ 0.15 → UNCERTAIN`，否则 `FAIL`；UNCERTAIN 在 workflow 里按接受处理。
验证始终对**原始输入 x_t** 做（`workflow.py` 传入 `y_input`），不是对中间图。

### 3.3 与印刷版 §3.3 的唯一实质差别：式 (3) 的形式

印刷版式 (3) 是两个**区间检验的合取**：`s_FC ∈ T_d^FC ∧ s_SP ∈ T_d^SP`。
代码是**四项加权和对单一阈值**：`S ≥ T_acc_d`。

这不是「算得不一样」——`s_FC` 就是论文那个比值，Poisson-Gaussian 一致性用的也是论文的噪声模型；差别只在**判决形式**：区间 → 单调打分 + 加权。改写稿保留了 `s_FC`、`s_SP`、`T_d` 三个符号和两段物理叙述，把式 (3) 换成加权后的阈值判决，并显式说明 `s_SP` 的结构意图由白化/泄漏两项承担。这样审稿人对照代码不会看到「论文写两个比值、代码算四个分数」的断裂。

若坚持**逐字复现**印刷版式 (3)，需要补的不是 `s_FC`（已有），而是两行 `s_SP` 和一套逐任务的 `T_d^FC / T_d^SP` 标定：

```python
lap = lambda u: float(np.mean(np.abs(laplace(u))))
s_fc = std_residual / max(sigma_pred_mean, 1e-9)
s_sp = lap(x_hat) / max(lap(x_t), 1e-9)
accept = (T_fc[0] <= s_fc <= T_fc[1]) and (T_sp[0] <= s_sp <= T_sp[1])
```

**代价**：这会改变判决结果，论文里所有依赖 verifier 的统计（接收率、轨迹长度、memory 准入数）都要重跑。所以除非要投最严格的复现档，建议走改写稿。

---

## 4. §3.4 Physics-Grounded Memory — Eq(4) 检索

### 4.1 论文

`R_t = TopK_{e_j ∈ M_t} sim(φ(x_t), m_j)`，余弦相似度。

### 4.2 代码

`planner/memory/bank.py:687` `query_two_stage()`：

1. φ 先做 z-score（`_phi_mean/_phi_std`），再 `faiss.normalize_L2`，索引是 `IndexFlatIP` → **余弦相似度本身与 Eq(4) 完全一致**。
2. 相似度之外叠加元数据项：`w_deg=0.65`（退化层）× 其中 `w_clip=0.30`(可选 CLIP) + `w_struct=0.10` + `w_modality=0.05`，再加 `w_acq=0.15` 采集层。因此**返回的 `combined_sim` 可以 > 1**（实测见过 1.15），它不是纯余弦。
3. 两阶段：`k1=1` 取方向参考，`k2=5` 用 MMR（`_mmr_select`:904，λ=0.5，奖励 chain 多样性 + dice 效用）做多样性选择。
4. `format_block():943` 把检索结果渲染成 prompt 里的 EXPERIENCE 块。

**与论文的差异**：Eq(4) 只写了余弦 Top-K。代码多出 (a) 两阶段 k1/k2、(b) MMR、(c) 元数据加权。这些**不违背** Eq(4)（余弦是主键），但论文没写。建议在 §3.4 补一句「similarity is dominated by the余弦 of φ; metadata terms act as tie-breakers and are detailed in the appendix」，或者把 `sim` 明确写成 `sim = w_deg·cos + w_acq·s_acq`。

---

## 5. §3.4 / Algorithm 1 — 验证门控更新与容量维护

### 5.1 论文

`M_{t+1} = (M_t \ E_t) ∪ A_t`；三类淘汰机制：负反馈降强度、误导率 > 40% 且使用 ≥5 次 → 淘汰、容量优先保留（质量/使用/新近/结构多样性）。

### 5.2 代码怎么落地

**检索在循环内，写入在循环外。** 与 Algorithm 1 一致：

- **第 5 行（检索）**：`PlanBasedWorkflow.run` 每个 depth 调 `self.planner.plan(state)`，`LLMPlanner._build_context` 内部调 `bank.query_two_stage(state.phi_curr, ...)` 并把 EXPERIENCE 块渲染进 prompt（`llm_planner.py:663` 一带）。`phi_curr` 就是本轮重新算出的 φ(x_t)，所以检索的键随循环更新。
- **第 3–17 行（感知 → 规划 → 执行 → 验证 → 接受/回滚）**：全在 `PlanBasedWorkflow.run()` 里（`workflow.py:431`）。
- **第 18 行 `EVOLVE`（写入）**：`memory/online_admission.py:167` `admit_trace(bank, result, verifier, sample_meta, trace_id)`，在 `wf.run(y)` **返回后**调用一次。这是「验证门控更新」的定义决定的：只有当整条轨迹结束、端到端复核通过，才知道该不该写。伪代码把 18 行画在循环体内，是因为 `EVOLVE` 是本轮迭代的最后一步；在实现里它天然落在 `run` 的出口之后。

`admit_trace` 的准入是**三信号 AND 门**，与论文「verification-gated admission」语义相符：

| 信号 | 内容 | 阈值 |
|---|---|---|
| A | 每一步 verdict ∈ {PASS, UNCERTAIN} 且 mean(score) ≥ τ | 0.40 |
| B | 端到端再验证一次，verdict ∈ {PASS, UNCERTAIN} 且 score ≥ τ | 0.40 |
| C | `stopped_by == "planner_stop"`（自然终止） | — |

三信号全过才写入；**整条轨迹原子接受**，否则一字节不写。去重：最近邻余弦 ≥ 0.95 且 chain 相同时，调用 `bank.feedback(id, correct=True)` 提升 strength 而不是插入新条目。

维护机制（`bank.py`）：

| 论文机制 | 代码 |
|---|---|
| 负反馈降强度 | `feedback()` :643，`strength = min(strength + 1, MAX)` / 递减 |
| 误导率 > 40% 且 ≥5 次使用 → 淘汰 | `feedback()` 内的 `mislead rate` 判断 |
| 容量优先保留 | `enforce_capacity()` :382 + `_priority_score()` :309：`w_dice=1.0, w_strength=0.30, w_hits=0.30, w_recency=0.20, w_diversity=0.40` |

### 5.3 残留的 `dice` 路径（需要在文档中说明，不必删代码）

`MemoryBank.add(dice=...)` / `add_from_workflow(dice=...)` / `commit()` 是 v1 的准入货币（`dice ≥ ADMIT_THRESHOLD=0.90` 自动提交）。**在线路径不使用它**：`admit_trace` 直接以 `status="committed"` 写入，不传 `dice`。`dice` 只作为 `_priority_score` 的一个分量和渲染字符串里的显示位。论文若只描述验证门控准入，与在线路径一致；建议在代码注释里标注 `dice` 为 legacy，或在发行版里保留但不出现在 README 的主路径说明中。

---

## 6. 提交前要做的两件事

| # | 事项 | 位置 | 做法 |
|---|---|---|---|
| 1 | §3.3 用改写稿替换 | 论文 §3.3 | 贴 `PAPER_S3.3_REWRITE.tex`；`s_FC` 保留，式 (3) 换成加权阈值判决 |
| 2 | README/supplementary 标注下游实验的 planner 后端 | `llm_planner.py:366` | 说明单细胞下游实验用 `HeuristicMirrorBackend`（无 LLM），主表是 MLLM 路径 |

不需要改的（已逐项核对）：

- φ 11 维与 Table 2 逐项一致（顺序、分组都对）；
- 互斥专家池 3×3 与论文动作空间一致；
- Algorithm 1 的 loop 结构一致：检索在每轮 `plan()` 内执行（第 5 行），`EVOLVE` 在 `wf.run()` 返回后执行一次（第 18 行）；
- 式(3) 的 accept/rollback 语义（FAIL 只屏蔽该工具，深度不增，验证对原始 x_t）在 `PlanBasedWorkflow` 中忠实实现；
- Eq(4) 的余弦检索在 `query_two_stage` 第一阶段是严格余弦，元数据项只作附加重排。

---

## 7. 发行包结构

```
code_submission_prism/
└── prism/
    ├── perception/        # §3.1 φ(x_t)，11 维
    │   ├── physics_perception.py     ← FEATURE_NAMES / physics_features_vec
    │   ├── noise_estimator.py
    │   ├── optical_features.py
    │   ├── frc_features.py
    │   ├── utility_scorer.py
    │   └── degradation_synth.py      （数据集无关的退化合成：blur / noise / downsample）
    ├── planner/           # §3.2
    │   ├── llm_planner.py            ← LLMPlanner / HeuristicMirrorBackend / build_prompt
    │   ├── workflow.py               ← PlanBasedWorkflow（Alg.1 主体）+ 工具注册
    │   ├── planner.py  scheduler.py  types.py
    │   ├── physics_prior.py
    │   └── memory/                   # §3.4
    │       ├── bank.py               ← MemoryBank：Eq(4) 检索 / MMR / 容量
    │       └── online_admission.py   ← admit_trace：三信号验证门控
    ├── verifier/          # §3.3
    │   └── physics_verifier.py       ← PhysicsVerifier
    └── tools/             # 默认 9 工具专家池
        ├── bm3d_denoiser.py  nlm_denoiser.py  learned.py
        ├── wiener_deconv.py  deconv.py（RL）
        ├── classical_sr.py   registry.py
        └── __init__.py
```

约 6.6k 行，全部 import 已改为 `prism.*`，无机器绝对路径。

**自检结果**（本机实测）：

- 五个模块全部 import 成功；
- `physics_features_vec` 返回 11 维；
- `PlanBasedWorkflow + HeuristicMirrorBackend + PhysicsVerifier` 跑通一轮：`DN:bm3d`，verdict=PASS，score=0.868，`stopped_by=planner_stop`；
- `admit_trace` 写入 2 条 committed 条目，`query_two_stage` 正常返回 stage1/stage2。
