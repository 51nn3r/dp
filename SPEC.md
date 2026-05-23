# Спецификация: Shapley-Dreamer

## 0. Статус

Документ фиксирует архитектуру проекта после согласований 2026-05-23. Заменяет старую спецификацию из чата и устаревший `ARCHITECTURE.md`.

Ключевые принципы:
1. Shapley — отдельный top-level модуль (`code/shapley/`), не часть Dreamer.
2. Shapley не запускает модели, среду и scorer — только генерирует сценарии и считает значения по словарю результатов.
3. Counterfactual rollouts исполняет Dreamer-side executor через реальные вызовы LLM и копию среды.
4. Основной потребитель Shapley — RewardModel внутри WorldModel.
5. OMI критик — классический value/Q critic Dreamer'а, target = discounted return.
6. **Действие агента — только `cell_idx` (категориальный)**. Plan и result генерируются LLM, которая концептуально является **обучаемой частью среды**. Actor имеет одну голову — `cell_head`.
7. Actor обучается в latent imagination через WM, без вызовов реальной среды. В imagination варьируется только `cell_idx`; plan/result latent берутся из реального trace (frozen).
8. LLM учится отдельно на real trace через CE + OMI signal (frozen OMI, differentiable forward).
9. WorldModel — Transformer-based (без RNN), state = `cat([h_t, z_t])`, где `h_t` — memory tokens, `z_t` — observation-anchored латент. Training через teacher forcing.
10. LatentSpace re-encode'ит trace каждый training step (latent_space параметры тоже обучаются, кэшировать нельзя).
11. Component-level credit, MC/Hierarchical Shapley, stochastic categorical latents — расширения, не MVP.

---

## 1. Математическая модель и алгоритмы

### 1.1. Задача

Агент решает входную задачу `x` (query) серией reasoning-шагов через структурированную текстовую память (cells). После `T` шагов среда выдаёт скалярную награду `R(τ) = final_score`. Промежуточных наград нет:

```
r_0 = r_1 = … = r_{T-1} = 0
r_T = final_score
```

Цель: превратить sparse `final_score` в dense per-step contributions `φ[t]` через real counterfactual Shapley, и использовать `φ` как сигнал для обучения RewardModel, OMI critic и actor/LLM.

### 1.2. Пайплайн

```
real rollout
  → EpisodeTrace
  → Computor.create_scenarios(steps=[0..T-1])
  → list[ActionScenario]
  → DreamerExecutor исполняет реальные counterfactual rollouts (копируя env)
  → dict[scenario_id, score]
  → Computor.compute_shapley(scores)
  → torch.Tensor[T]  ← φ
  → RewardModel / OMI / Actor / LLM training
```

`φ[t]` — единственный credit-signal во всём pipeline. Никаких обёрток типа `ShapleyCreditTargets` нет.

### 1.3. Состояние, действие, EpisodeTrace

**Состояние среды:**
```
state = (query, cells[0..C-1], step_idx, done, metadata)
```
Cells — текстовая память reasoning-процесса. Среда поддерживает `snapshot()` и `restore(snapshot)` (deepcopy для arithmetic env).

**Действие агента** — только `selected_cell_idx_t` (категориальное по C ячейкам). Plan и result генерируются LLM, которая концептуально является **обучаемой частью среды**:
```
plan_text_t            ← planner_LLM(planner_prompt(state_t))           [часть среды]
selected_cell_idx_t    ← Actor.select_cell(state_t, plan_latent_t)      [policy action]
result_text_t          ← result_LLM(result_prompt(...))                  [часть среды]
state_{t+1} = env.step(selected_cell_idx_t, result_text_t)              [true env]
```

Внутри WorldModel «шаг агента» включает все три компонента — потому что все три влияют на следующий state и на reward. С точки зрения policy gradient — действие одно (cell_idx).

**EpisodeTrace** хранит для каждого шага: содержимое ячеек на входе, plan_text, selected_cell_idx, result_text, latent representation (`h_t`, `z_t`, plan_latent, cell_latent, result_latent). На выходе — `final_state`, `final_score`, опционально `phi: Tensor[T]`.

### 1.4. ActionScenario и counterfactual value

Игрок Shapley в MVP — целый шаг `t`. Сценарий описывается маской по шагам:
```
S ⊆ {0..T-1}
t ∈ S  → шаг реально исполняется (planner + selector + result + env.step)
t ∉ S  → шаг пропускается полностью (НЕ no-op):
         модели не вызываются, env не меняется, в trace нет StepTrace
```

Counterfactual value:
```
τ_S = ExecuteScenario(x, S)         # реальные вызовы LLM, copy of env
V(S) = scorer.score_trace(τ_S)
```

Граничные случаи:
- `V(∅)`: все шаги пропущены → пустой trace → scorer возвращает 0 (для `ArithmeticScorer` это «нет ответа»).
- `V(N)`: score реального полного rollout'а.

Стохастичность LLM **принимаем**. `V(S)` для одного `S` может плавать между запусками. Поэтому **prefix caching обязателен внутри одного Shapley-цикла** (см. § 1.12), иначе `V(S)` и `V(S∪{i})` несовместимы.

### 1.5. Shapley contribution

Exact Shapley:
```
φ[i] = Σ_{S ⊆ N\{i}}  [|S|! (T − |S| − 1)! / T!] · (V(S ∪ {i}) − V(S))
```

Свойство эффективности:
```
Σ_i φ[i] = V(N) − V(∅)
```

Аппроксимации (MC, Hierarchical) — § 1.6.

### 1.6. AbstractShapleyComputor

API:
```python
ScenarioId = str

class AbstractShapleyComputor(ABC):
    _config: ComputorConfig          # содержит wrappee, если применимо
    _cache: dict                     # композитная структура: какие группы шагов
                                     # этот Computor строил и кому делегировал

    def __init__(self, config: ComputorConfig):
        self._config = config
        self._cache = {}

    def create_scenarios(self, steps: list[int]) -> list[ActionScenario]:
        groups = self._build_scenarios(steps)
        self._cache[tuple(steps)] = composite_info(groups)
        wrappee = self._config.wrappee
        if wrappee is None:
            return groups_to_leaf_scenarios(groups)
        return flatten([wrappee.create_scenarios(g) for g in groups])

    @abstractmethod
    def _build_scenarios(self, steps: list[int]) -> list[group]: ...

    def compute_shapley(
        self, scenario_values: dict[ScenarioId, float]
    ) -> torch.Tensor:
        # 1. восстановить композит из self._cache; raise при несоответствии
        # 2. ДП по дереву: на каждом узле phi внутреннего уровня
        # 3. вернуть tensor[len(top-level steps)]
```

Конфиги — wrappee хранится в конфиге, не отдельным аргументом:
```python
@dataclass
class ExactConfig:
    pass  # exact не имеет wrappee — он leaf

@dataclass
class MonteCarloConfig:
    n_samples: int
    wrappee: AbstractShapleyComputor | None = None

@dataclass
class HierarchicalConfig:
    groups_per_level: int
    wrappee: AbstractShapleyComputor | None = None
```

Композиция:
```python
mc = MonteCarloShapleyComputor(MonteCarloConfig(
    n_samples=64,
    wrappee=HierarchicalShapleyComputor(HierarchicalConfig(
        groups_per_level=2,
        wrappee=ExactShapleyComputor(ExactConfig()),
    )),
))
```

Семантика:
- `ExactShapleyComputor._build_scenarios(steps)` — все `2^|steps|` coalitions; `compute_shapley` — формула § 1.5.
- `MonteCarloShapleyComputor._build_scenarios(steps)` — k случайных перестановок; `compute_shapley` усредняет marginal contributions.
- `HierarchicalShapleyComputor._build_scenarios(steps)` — разбивка на `groups_per_level` непересекающихся блоков; для каждого блока вызывается wrappee; на верхнем уровне phi блока распределяется через свойство эффективности на phi игроков внутри блока.

MVP: только `ExactShapleyComputor`, `T ≤ 4` → 16 coalitions. MC и Hierarchical — расширения (Фаза 8).

### 1.7. Латентное пространство

Параметры:
- `D` — depth (embedding dim после projection)
- `C` — число cells
- `T_q, T_c, T_p, T_r` — output_steps для query / cell / plan / result
- `T_h` — число memory-токенов (≈ T_q дефолт)
- `T_z = T_q + C·T_c + T_p` — длина observation-латента (включает plan)

Формы:
```
z_t ∈ [T_z, D]                       observation-anchored латент
  └── slots: [query (T_q) | cells (C·T_c) | plan (T_p)]
h_t ∈ [T_h, D]                       deterministic memory tokens
state_t = cat([h_t, z_t]) ∈ [T_h + T_z, D]

plan_latent_t   ∈ [T_p, D]            (отдельный action-аргумент к WM/Actor)
cell_latent_t   ∈ [1, D]              one_hot(cell_idx) → Linear(C, D)
result_latent_t ∈ [T_r, D]
action_tokens_t = cat([plan_t, cell_t, result_t]) ∈ [T_p + 1 + T_r, D]
```

**Plan в z_t.** Plan-латент кодируется в `z_t` (а не только подаётся как action-аргумент), потому что при выборе cell actor обязан учитывать только что озвученный планнером шаг. Plan-слоты идут после ячеек. `encode_state(state, plan_text)` принимает план опционально: для `s_t` это `step[t].plan_text` (план, сгенерированный AT `s_t`), для `final_state` план пустой (`""` → таргет `-100`, BERT-MLM не учится на этой группе).

Plan дублируется (в `z_t` через encoding и как отдельный action-аргумент `plan_latent_t` для WM/Actor) — это компромисс: минимум API-изменений в WM и Actor. Альтернатива (выкинуть plan_latent из action) — отдельная задача.

State и action остаются раздельными тензорами; никакого cat'а action внутрь state.

**Windowing.** Текст переменной длины → фиксированное число латентных токенов через скользящие окна. Для каждого типа текста — свой `WindowConfig` с `output_steps`, `min_window_size`, `strategy`. Стратегии: uniform sliding (MVP), word boundary, sentence boundary, arithmetic-specific.

**Soft-token путь LLM** (для дифференцируемого обучения):
```
LLM logits → top-k embeddings → SoftTokenLatentProjector → plan/result latent
```
Совместим по форме с replay-путём (`[T_p, D]` / `[T_r, D]`).

**Initial state:**
- `h_0` — `nn.Parameter(randn(T_h, D))`, общий для всех trace.
- `z_0 = LatentSpace.encode_state(s_0)`.

**Re-encode каждый train_step.** Параметры `LatentSpace` (windowing projections, attention queries, cell-Linear) обучаются вместе с WM. Поэтому latent'ы НЕ кэшируются в replay buffer — они кодируются заново на каждом training step из raw text. Это дороже, но корректно (как в Dreamer V3).

**Дефолты MVP-config:**
```
D = 64
T_q = 4, T_c = 2, T_p = 4, T_r = 4, T_h = 4
C = 4  (env)
MAX_STEPS = 4, HORIZON = 4
γ = 0.95
λ_transition = 1.0, λ_reward = 1.0, λ_continue = 1.0, λ_recon = 0.1
ce_weight = 1.0, omi_weight = 0.1, entropy_weight = 0.01
batch_size = 4
imagination_starts_per_batch = 16
attention_layers = 2, attention_heads = 4, dropout = 0.1
```

### 1.8. WorldModel

WorldModel — Transformer-based. Никаких RNN/GRU.

**Transition:**
```python
def WM.transition(state_t, plan_t, cell_t, result_t):
    inp = cat([h_t, z_t, plan_t, cell_t, result_t], dim=time)
    out = TransformerEncoder(inp)
    h_{t+1} = out[:T_h]
    z_{t+1} = out[T_h : T_h + T_z]
    return state_{t+1} = cat([h_{t+1}, z_{t+1}])
```

**Reward head:**
```python
r̂_t = RewardPredictor(state_t, plan_t, cell_t, result_t)
target: φ[t]   ← из Shapley
loss:   MSE(r̂_t, φ[t])
```
Reward читается до transition, на `(state_t, a_t)`, как требует § 3.2 / Dreamer-классика.

**Continue head:**
```python
ĉ_t = ContinuePredictor(state_{t+1})
target: done flag
loss:   BCE(ĉ_t, done_t)
```

**Reconstructor (anchor, BERT-MLM-style, per-group):**
```python
z_t ∈ [L_max, D]                                   ← латент со слотами по группам query/cells/plan
group_layout: [(0, T_q), (T_q, T_c), …, (offset, T_p)]
                                                   ← 2 + C групп: query, cell_0..cell_{C-1}, plan

# expand каждого слота в M позиций через M отдельных Linear(D, D)
unfolded[i, m] = position_unfolders[m](z[i])       ∈ [L_max, M, D]
# sum-pool слотов внутри каждой группы (важно: «по отдельности слот содержит важную, но не полную информацию»)
group_feats[g, m, :] = Σ_{i ∈ group g} unfolded[i, m, :]   ∈ [n_groups, M, D]
bert_out   = BERTLikeTransformer(group_feats)              ∈ [n_groups, M, D]
proj       = Linear(D, H)(bert_out)                        ∈ [n_groups, M, H]
logits     = LLM.lm_head(proj)                              ∈ [n_groups, M, V]
target_ids[g, :] = tokenizer.encode(item_g.text)[:M]        ← полный текст group g (query, cell, plan)
                                                              остальное паддится -100
L_recon    = F.cross_entropy(logits.flatten(0,2), target.flatten(),
                              ignore_index=-100)             # bounded в [0, log V]
```

Внутри BERT'а маски нет — все M позиций равнозначны. Маскировка вступает только на стороне CE через `ignore_index=-100`: gradient автоматически течёт только по первым `n` реальным BPE-токенам каждой группы, и через них — только в первые `n` Linear'ов `position_unfolders`. Остальные позиции получают gradient на других группах, где они оказываются «реальными».

`item_g.text` берётся из `SequenceItemBuilder.state_to_items(state)` + добавляется plan item с `text=plan_text or ""`. Пустой plan ⇒ target всех `-100` ⇒ группа plan не даёт loss'а, но слоты plan всё ещё участвуют в forward (просто учат WM ничего не предсказывать там).

Реконструируется только z-часть. h не имеет якоря — учится свободно через градиенты от reward/transition/continue/actor/OMI.

**Почему BERT-MLM а не MSE-в-embedding-space.** Anchor должен быть bounded by design. Continuous regression в raw embedding-space (`MSE(recon_vec, raw_embed)`) технически тот же тип loss'а, что у Dreamer-VAE pixel-recon, но raw LLM embeddings имеют scale ~100 на канал и dim ~2048 — MSE между двумя такими тензорами без выравнивания scale'ов нестабилен и доминирует WM total loss. BERT-MLM (vocab-level cross-entropy) bounded by softmax + log: `L_recon ∈ [0, log V]`. Tied lm_head из LLM экономит ~75MB параметров и даёт already-trained проекцию в vocab. Обучаемая часть — только `proj: Linear(D, H)` (~256k параметров).

**Полный loss WorldModel'а:**
```
L_WM = λ_transition · MSE(z_{t+1}_pred, z_{t+1}_encoded)
     + λ_reward     · MSE(r̂_t, φ[t])
     + λ_continue   · BCE(ĉ_t, done_t)
     + λ_recon      · L_recon                ← CE, bounded в [0, log V]
```

`λ_transition` касается **только z-части**; на h transition supervised loss'а нет.

Stochastic categorical latents (Dreamer V3 RSSM) — расширение. MVP: deterministic z_t.

**Training режим WM.** Используется **teacher forcing**: на каждом шаге `t` WM получает реальные `(state_t, plan_t, cell_t, result_t)` из закодированного trace и предсказывает `state_{t+1}` независимо. Ошибка не накапливается между шагами. Это упрощает loss landscape и стандартно для Dreamer V3.

### 1.9. OMI critic (value/Q)

OMI — классический value/Q critic Dreamer'а.

```python
V̂_t = OMICritic(state_t, plan_t, cell_t, result_t)
```

Target — discounted return над φ-rewards:
```
G_t = Σ_{k=t}^{T-1} γ^{k-t} · φ[k]
γ   = 0.95
```

Loss:
```
L_OMI = MSE(V̂_t, G_t)
```

MVP: чистый MC return (по полному trace в imagination). λ-return / TD(λ) — расширение.

### 1.10. Actor и LLM

**Actor.** Одна голова — `cell_head`: categorical over `C` ячеек. Действие — `cell_idx`.
```
cell_logits_t = Actor(state_t, plan_latent_t)    ∈ [C]
cell_idx_t    ~ Categorical(softmax(cell_logits_t))
```

В imagination actor выдаёт только `cell_idx`. `plan_latent_t` и `result_latent_t` для воображаемого шага h **берутся из реального trace**, на котором стартовала imagination (frozen — не обучаются в этом loop'е). Так actor учится «при тех же планах LLM выбирать лучшую ячейку».

Loss actor'а — REINFORCE с baseline:
```
A_t       = G_t − V̂_t
L_actor   = -E[ A_t · log π(cell_idx_t | state_t, plan_latent_t) ] + α · entropy(π)
```

LLM в imagination **не вызывается**. LLM = «обучаемая часть среды», учится отдельно.

**LLM** учится отдельно, на реальном trace, с frozen OMI:
```
plan_soft   = LLM.forward_topk(planner_prompt, plan_target_tokens)
plan_latent = SoftTokenLatentProjector(plan_soft)
# аналогично для result
omi_score   = OMICritic(state_t, plan_latent, cell_latent, result_latent)  # OMI frozen, forward differentiable
L_LLM       = ce_weight · CE - omi_weight · omi_score
```

Градиент течёт через OMI в SoftTokenLatentProjector и XGBLoRA.

### 1.11. Inference (real rollout)

```python
s_0 = env.reset(query)
trace = EpisodeTrace(query)
h = h_0  # learnable parameter
for t in 0..MAX_STEPS-1:
    z_t            = LatentSpace.encode_state(s_t)
    state_t        = cat([h, z_t])
    plan_text_t    = planner_LLM(planner_prompt(s_t))
    plan_latent_t  = LatentSpace.encode_plan(plan_text_t)
    cell_idx_t     = Actor.select_cell(state_t, plan_latent_t)
    result_text_t  = result_LLM(result_prompt(s_t, plan_text_t, cell_idx_t))
    cell_latent_t  = LatentSpace.encode_cell(cell_idx_t)
    result_latent  = LatentSpace.encode_result(result_text_t)
    state_{t+1}    = WM.transition(state_t, plan_latent_t, cell_latent_t, result_latent)
    h              = state_{t+1}[:T_h]
    s_{t+1}        = env.step(cell_idx_t, result_text_t)
    trace.append(StepTrace(...))
    if s_{t+1}.done: break
trace.final_score = scorer.score_trace(trace)
ReplayBuffer.add(trace)
```

### 1.12. Shapley counterfactual прогон

Trainer копирует среду и прогоняет сценарии с prefix cache.

```python
def execute_scenarios(query, scenarios, planner_llm, result_llm, actor, env, scorer):
    scores = {}
    cache  = {}     # ключ: tuple масок по шагам до текущего → (env_snapshot, partial_trace)
    for scenario in scenarios:
        env_snap, partial = restore_or_init(cache, scenario.steps, env, query)
        for step_scn in remaining_steps(scenario, partial):
            key = mask_prefix(scenario, step_scn.step_idx)
            if step_scn.mask.is_all_disabled:
                continue
            # all_enabled (partial mask → NotImplementedError в MVP)
            plan   = planner_llm.generate(planner_prompt(env_state))
            cell   = actor.select_cell(...)
            result = result_llm.generate(result_prompt(...))
            env_state = env.step(cell, result)
            partial.append(StepTrace(...))
            cache[key] = (env.snapshot(), partial.copy())
        scores[scenario.scenario_id] = scorer.score_trace(partial)
    return scores
```

Кэш ключуется на последовательности масок до текущего шага. Для empty scenario (все шаги skipped) — `scorer.score_trace(empty_trace)` возвращает 0.

### 1.13. Training step

```python
batch = ReplayBuffer.sample(N traces)

# 1. Shapley targets
for trace in batch:
    scenarios       = computor.create_scenarios(list(range(len(trace))))
    scores          = execute_scenarios(trace.query, scenarios, ...)   # copies env
    trace.phi       = computor.compute_shapley(scores)                  # tensor[T]

# 2. WorldModel train (на real traces)
for trace in batch:
    state_seq, action_seq = LatentSpace.encode_trace(trace, h_0)
    state_next_pred, r̂, ĉ = WM.unroll(state_seq, action_seq)
    L_WM = λ_t · MSE(state_next_pred.z_part, state_seq[1:].z_part)
         + λ_r · MSE(r̂, trace.phi)
         + λ_c · BCE(ĉ, done_seq)
         + λ_recon · LatentReconstructor.loss(state_seq.z_part, target_embeddings)
    backward + wm_opt.step()

# 3. Imagination + Actor/OMI (latent, без env)
for (trace, t_start) in sampled (trace, step) pairs from batch:
    state    = state_seq[t_start]                       # из закодированного real trace
    imagined = []
    for h in 0..HORIZON-1:
        # plan/result берутся из real trace на абсолютном шаге (t_start + h)
        # (frozen — не обучаются в этом loop'е)
        plan_h, result_h = trace.plan_latent[t_start + h], trace.result_latent[t_start + h]
        cell_logits      = Actor(state, plan_h)
        cell_idx         ~ Categorical(softmax(cell_logits))
        cell_latent      = LatentSpace.encode_cell(cell_idx)
        next_state       = WM.transition(state, plan_h, cell_latent, result_h)
        r̂                = WM.reward(state, plan_h, cell_latent, result_h)
        ĉ                = WM.continue_(next_state)
        imagined.append((state, plan_h, cell_idx, cell_latent, result_h, r̂, ĉ))
        state = next_state
    G_h = compute_mc_returns(imagined.r̂, imagined.ĉ, γ)   # discount с continue prob
    L_OMI   = MSE(OMI(state_h, plan_h, cell_latent_h, result_h), G_h)
    A_h     = G_h - V̂_h
    L_actor = -E[A_h · log π(cell_idx_h | state_h, plan_h)] + α · entropy(π)
    backward + opt.step() (отдельные оптимизаторы для OMI и actor)

# 4. LLM/XGBLoRA train (на real traces, OMI frozen)
for trace in batch:
    plan_soft, plan_ce       = LLM.forward_topk(planner_prompt_t, plan_text_t)
    plan_latent_t            = SoftTokenLatentProjector(plan_soft)
    # аналогично result
    omi_score = OMICritic(state_t, plan_latent_t, cell_latent_t, result_latent_t)
    L_LLM = ce_weight · (plan_ce + result_ce) - omi_weight · omi_score
    backward + llm_opt.step()
```

Среда участвует **только** в шаге 1 (Shapley scenarios) и в inference (real rollout, до батча).

### 1.14. Батчи и gradient accumulation

LLM-вызовы (planner + result) — главный bottleneck по латентности. WM/Actor/OMI на латентах дёшевы, но MSE/CE по `[T_steps · L_max · D]` тензорам легко OOM'ит на T4/L4 при `D=2048`. Чтобы влезать в один GPU при разумном `batch_size`, оба горячих участка работают с micro-батчами и accumulate-gradient'ом.

**Inference / Shapley executor — батчи запросов в LLM.**
- `BatchedActionScenarioExecutor` собирает все одношаговые LLM-вызовы (planner для текущих сред, result для выбранных ячеек) поперёк сценариев и эпизодов и шлёт их одним вызовом `LLM.batch_answer(prompts, max_batch=K)`.
- `BatchedDreamerRolloutRunner` так же шлёт `B` rollout'ов параллельно: на каждом шаге `t` собирает `B` planner-промптов, прокидывает их через LLM одним батч-вызовом, потом одним батчем — `B` result-промптов.
- `LocalQAModel.batch_answer(prompts, max_batch=K)` режет любой батч на под-батчи размера `K`, прогоняет через `model.generate(...)` и склеивает обратно. Гарантия: сколько бы prompt'ов ни пришло, в `generate(...)` уходит не больше `K`. Параметр `K = llm_max_batch` в CONFIG'е калибруется под доступную VRAM (на L4 идёт `K=10` с `max_new_tokens=64`).
- `do_sample=False` (greedy) — обязательно при батчевом decoding'е, иначе результаты non-deterministic по позиции в батче.

**Trainer'ы — micro-backward per step.**

Накопленные за rollout активации Transformer'ов растут как `O(T · L_max · D · n_layers)`. При `T=10, L_max=64, D=128, n_layers=4` и нескольких трейсах в батче FP32 forward тяжёлый, но влезает; полный backward от `L_WM_total` поверх такого forward'а — нет (наблюдалось `~300GB activations` для LLM-trainer). Поэтому оба тяжёлых trainer'а делают **micro-backward**: считают per-step loss, сразу `backward()`, освобождают граф, переходят к следующему шагу. В конце эпохи один `optimizer.step()` + `zero_grad()`.

`WorldModelTrainer.train_step`:
```python
opt.zero_grad()
for t in range(T):
    L_t = λ_t · MSE(z_pred_t, z_target_t)
        + λ_r · MSE(r̂_t, φ[t])
        + λ_c · BCE(ĉ_t, done_t)
        + λ_recon · L_recon_t                # CE по vocab, см. § 1.8
    L_t.backward()                            # граф для шага t освобождается
clip_grad_norm_(wm.parameters(), max_norm=1.0)
opt.step()
```

`LLMTraceGradientTrainer.train_step` — то же самое, но per-step loss считается через soft-token forward LLM + frozen OMI (см. § 1.13, шаг 4). Без grad accum активации одного шага уже близки к OOM'у на L4.

**Эквивалентность.** Micro-backward даёт **тот же градиент**, что один `loss = sum(L_t).backward()` (свойство линейности `∂/∂θ`). Numerically/математически идентично — разница только в peak memory. Это значит, что **micro-backward не лечит** проблему "loss взрывается": если raw scale L_t слишком большой, accumulate не спасёт. Нужны архитектурные ограничения (bounded recon loss — § 1.8) и grad clipping.

**Что НЕ батчуется.**
- Shapley scenario executor по сценариям одного query (между сценариями есть кэш `(env_snapshot, partial_trace)` — параллельный прогон ломает совместное использование кэша). Батчуются только LLM-вызовы внутри executor'а — это даёт основной выигрыш.
- Encoding `LocalEmbeddingModel.embed(...)` — уже батчевый по тексту, без специальной обвязки.

### 1.15. OMI input composition

```
plan_text   → SlidingWindow → plan_latent   ∈ [T_p, D]
cell_idx    → one_hot(C) → Linear(C, D)     → cell_latent ∈ [1, D]
result_text → SlidingWindow → result_latent ∈ [T_r, D]

action_tokens = cat([plan_latent, cell_latent, result_latent], dim=time) ∈ [T_p + 1 + T_r, D]
omi_input     = cat([h_t, z_t, action_tokens], dim=time)                  ∈ [T_h + T_z + T_p + 1 + T_r, D]

V̂ = OMICritic_Transformer(omi_input).pool() → scalar
```

Везде Transformer-блоки (multi-head attention + FFN). Без RNN.

### 1.16. Component-level credit (future)

Расширение: разложить `φ[t]` на вклады отдельных компонентов `generate_plan` / `select_cell` / `generate_result`. Тип `ActionComponentMask` готов под это; partial masks в MVP-executor'е поднимают `NotImplementedError`. MC/Hierarchical Computor'ы упрощают это (можно сделать иерархию step → components).

---

## 2. Код

### 2.1. `code/shapley/`

Чистая Shapley-библиотека без зависимости от Dreamer.

**`code/shapley/types.py`**
- `ActionComponent(StrEnum)` — `GENERATE_PLAN`, `SELECT_CELL`, `GENERATE_RESULT`. Для будущего component-level.
- `ActionComponentMask` (frozen dataclass) — три bool'а + `all_enabled()` / `all_disabled()` / `is_all_enabled` / `is_all_disabled`.
- `StepActionScenario` — `step_idx`, `mask`.
- `ActionScenario` — `scenario_id: str`, `query: str`, `steps: tuple[StepActionScenario, ...]`, `metadata: dict`.
- `ActionScenarioResult` — `scenario_id`, `score`, `metadata`. (Возможно лишний — executor может возвращать `dict[scenario_id, float]` напрямую. Решить при имплементации Фазы 2.)

`ShapleyCreditTargets` **удаляется** — больше не используется.

**`code/shapley/computor.py`** (новый, заменяет `model.py` и `hierarchical.py`)
- `ScenarioId = str`.
- `ComputorConfig` (базовый) и подклассы `ExactConfig`, `MonteCarloConfig`, `HierarchicalConfig` (с `wrappee` полем).
- `AbstractShapleyComputor(ABC)` — описан в § 1.6.
- `ExactShapleyComputor` — MVP, полный перебор.
- `MonteCarloShapleyComputor`, `HierarchicalShapleyComputor` — future (Фаза 8).

**`code/shapley/__init__.py`** — реэкспорт публичного API.

Старые `model.py`, `hierarchical.py`, `shapley.py`, `permutations.py` **удаляются** или сводятся в `computor.py` (старые `ExactShapley`/`MonteCarloShapley` были model-agnostic-функции, теперь они становятся методами Computor'ов).

### 2.2. `code/dreamer/`

**`code/dreamer/env.py`**
- `State` (frozen dataclass) — query, cells, step_idx, done, metadata. `.replace(...)` для clone-on-write.
- `Env` — gym-style: `reset(query) → State`, `step(cell_idx, result_text) → State`, `snapshot() → State`, `restore(snapshot)`. Snapshot — deepcopy для arithmetic env.

**`code/dreamer/traces.py`**
- `StepTrace` (frozen) — содержимое ячеек на входе, `plan_text`, `selected_cell_idx`, `cell_logits`, `result_text`. Латенты НЕ хранятся в trace — кодируются каждый train_step.
- `EpisodeTrace` (frozen) — `query`, `steps`, `final_state`, `final_score`, опциональное `phi: torch.Tensor | None` для Shapley-аннотации. Метод `.with_phi(phi) → EpisodeTrace`.

`CriticTargets` **удаляется** — больше не используется.

**`code/dreamer/prompts.py`** — `PlannerPromptBuilder`, `ResultPromptBuilder`. Без изменений.

**`code/dreamer/scoring.py`** — `Scorer(Protocol)`, `ArithmeticScorer`. Контракт: `score_trace(trace) → float` корректно обрабатывает пустой trace (`steps == []`) и возвращает 0.

**`code/dreamer/actor.py`**
- `Actor(nn.Module)` — одна голова `cell_head`: `forward(state_t, plan_latent_t) → cell_logits ∈ [C]`. Метод `select_cell(state_t, plan_latent_t) → (cell_idx, cell_logits)` для inference и rollout. Plan/result не предсказываются — они приходят от LLM как «часть среды».

**`code/dreamer/omi_critic.py`**
- `OMIInputComposer` — формирует `omi_input` по § 1.15.
- `OMICritic(nn.Module)` — Transformer → scalar `V̂`.

**`code/dreamer/world_model.py`**
- `LatentTransitionModel(nn.Module)` — Transformer encoder; принимает `(state_t, plan_t, cell_t, result_t)`, возвращает `state_{t+1}` = `cat([h_{t+1}, z_{t+1}])`.
- `RewardPredictor(nn.Module)` — на `(state_t, plan_t, cell_t, result_t) → scalar r̂_t`.
- `ContinuePredictor(nn.Module)` — на `state_{t+1} → continue logit`.
- `LatentReconstructor(nn.Module)` — BERT-MLM-style: pad-and-mask BERT-encoder поверх `z`, затем `Linear(D, H)` + tied `LLM.lm_head` (frozen), CE по vocab (§ 1.8).
- `WorldModel(nn.Module)` — композирует выше; методы `transition`, `reward`, `continue_`, `reconstruct`, `forward` (полный шаг), `unroll` (по trace), `initial_h`.

**`code/dreamer/imagination.py`**
- `ImaginedStep` (frozen) — `state`, `plan_latent`, `cell_idx`, `cell_logits`, `cell_latent`, `result_latent`, `reward_hat`, `continue_prob`.
- `ImaginedTrajectory` (frozen) — list of steps + initial state.
- `ImaginationRunner` — `imagine(state_start, plan_latents_frozen, result_latents_frozen, actor, world_model, latent_space, horizon) → ImaginedTrajectory`. `plan_latents_frozen` и `result_latents_frozen` берутся из real trace и подаются как фиксированные «outputs обучаемой среды».

**`code/dreamer/replay.py`**
- `ReplayBuffer` — deque, хранит EpisodeTrace (только raw text + final_score, без латентов). Sample by batch. Latent re-кодируются каждый training step (latent_space обучается, кэшировать нельзя).
- `TraceReplayer` — `encode(trace, latent_space) → trace_with_latents` вызывается на каждом training step из `DreamerTrainer.train_step`.
- `ReplayBatch` (frozen) — список trace'ов с latent и `phi: torch.Tensor`.

**`code/dreamer/rollout.py`** — `DreamerRolloutRunner.run(query) → EpisodeTrace`. Реальный rollout по § 1.11.

**`code/dreamer/batched_rollout.py`** — `BatchedDreamerRolloutRunner.run(queries) → list[EpisodeTrace]`. На каждом шаге собирает `B` planner-промптов в один batch-call, потом `B` result-промптов; см. § 1.14.

**`code/dreamer/action_scenario_executor.py`** (Фаза 2)
- `SequentialActionScenarioExecutor` — § 1.12. Зависимости: env, planner_qa_model, result_qa_model, actor, prompt_builders, scorer. Методы: `execute(scenarios) → dict[ScenarioId, float]`, `execute_one`, внутренние `_generate_plan`, `_select_cell`, `_generate_result`, `_extract_answer`. Prefix cache внутри `execute`.
- `BatchedActionScenarioExecutor` — то же API, но одношаговые LLM-вызовы (planner + result) собираются поперёк сценариев одного query и шлются в `LLM.batch_answer(prompts, max_batch=K)` (см. § 1.14).
- (Future) `PrefixCachingActionScenarioExecutor` — оптимизация.

**`code/dreamer/real_shapley_targets.py`** (Фаза 3)
- `RealCounterfactualShapleyTargetBuilder(computor, executor)` — `build(trace) → torch.Tensor`.

**`code/dreamer/training.py`**
- `WorldModelTrainer` — `train_step(trace_batch_with_phi)`; loss по § 1.8. Backward делается per-step (micro-backward, см. § 1.14), потом один `optimizer.step()` + grad clipping.
- `ImaginationActorCriticTrainer` — `train_step(state_batch)`; imagination → OMI loss + actor loss.
- `LLMTrainer` / `LLMTraceGradientTrainer` — `train_step(trace_batch)`; CE + OMI score, OMI frozen. Backward per-step (см. § 1.14).
- `DreamerTrainer` — оркестрирует: sample → shapley → WM → imagination AC → LLM. Логирует фазы через `CLILogger` (см. § 2.2).

`dreamer/shapley_targets.py` со старым `ShapleyTargetBuilder`/`StepValueFunction` **удаляется**.

**`code/dreamer/llm_training.py`** — может слиться с `training.LLMTrainer` или остаться отдельным модулем для `LLMTraceGradientTrainer`-логики.

**`code/dreamer/model_factory.py`**
- `DreamerComponents` (frozen) — env, latent_space, actor, world_model, omi_critic, planner_llm, result_llm, scorer, prompts.
- `DreamerModelFactory.build(config) → DreamerComponents`.

**`code/dreamer/objectives.py`** — `LossWeights`, агрегатор `DreamerLosses.compute_total_loss(**parts)`.

**`code/dreamer/__init__.py`** — публичная поверхность (сейчас пустой).

### 2.3. `code/dreamer/latent/`

**`code/dreamer/latent/base.py`**
- `LatentSpec` (frozen) — `T_q`, `T_c`, `T_p`, `T_r`, `T_h`, `C`, `D`, `num_item_types`, `embedding_dim`.
- `LatentState` — `h_t`, `z_t`, опционально cell-разбивка z.
- `LatentStep` — `state_before`, action latents, `state_after`.
- `LatentTrace` — список `LatentStep`'ов.
- `StateReconstruction` — pair (recon, target, mask) для loss'а.
- `LatentSpace(nn.Module)` — `encode_state(state) → z_t`, `encode_plan(text) → plan_latent`, `encode_result(text) → result_latent`, `encode_cell(idx) → cell_latent`, `encode_trace(trace, h_0) → LatentTrace`, `initial_h()`.

**`code/dreamer/latent/windowing.py`**
- `WindowConfig` (frozen) — output_steps, min_window_size, max_length, strategy.
- `WindowSelectionStrategy(Protocol)` + реализации: `SlidingWindowStrategy` (MVP, uniform), `WordBoundaryStrategy`, `SentenceBoundaryStrategy`, `ArithmeticWindowStrategy`.
- `WindowedTextEncoder(nn.Module)` — embeddings → windows → attention aggregation → fixed `[output_steps, D]`.

Имена обновлены под спеку (старое `WindowSpec`/`WindowedItemEncoder`/`UniformWindowStrategy` переименовать).

**`code/dreamer/latent/attention.py`** — `AttentionBlock`, `AttentionStack`, `AttentionPooler`. Без структурных изменений.

**`code/dreamer/latent/factory.py`** — `LatentSpaceFactory.build(config) → LatentSpace`. Поддерживает только `type: hybrid_attention` в MVP.

**`code/dreamer/latent/features.py`** — `ArithmeticFeatureExtractor`, `SequenceItemBuilder`. Без структурных изменений.

**`code/dreamer/latent/item_types.py`** — константы `QUERY`/`CELL`/`PLAN`/`RESULT`/`PAD`.

**`code/dreamer/llm_latent.py`** — `SoftTokenLatentProjector`. Без структурных изменений.

### 2.4. `code/nn/`

**`code/nn/providers/local/local_model_loader.py`** — `LocalModelLoader`. Без изменений.

**`code/nn/providers/local/local_qa_model.py`** — `LocalQAModel`: `answer`, `batch_answer(prompts, max_batch=K)`, `generate`, `forward_topk_embeddings`. `batch_answer` гарантирует, что в `model.generate(...)` не уходит больше `K` промптов за раз — режет батч на под-батчи и склеивает (см. § 1.14). Chat-template wrap делается внутри `_wrap_chat`. `do_sample=False` по умолчанию (greedy, чтобы результаты были стабильны по позиции в батче).

**`code/nn/providers/local/local_embedding_model.py`** — `LocalEmbeddingModel` с `output_hidden_states=True`. Работает и с `AutoModel`, и с `AutoModelForCausalLM`.

**`code/nn/patching/xgb_lora_patcher.py`** — `XGBLoRAPatcher`, `XGBLoRAConfig`, `XGBLoRALinear`. Без структурных изменений. (В корне `bp/gm/lora` лежит «настоящий» XGBLoRA из тезиса; локальная упрощённая версия в `nn/patching` — для Colab.)

---

## 3. План реализации с текущего состояния

Состояние на 2026-05-23: Фаза 1 (старая декомпозиция через `HierarchicalShapleyModel` / `ShapleyModel`) сделана, но требует переделки под новый API из § 2.1. WorldModel/training/replay написаны под старую модель reward (sparse + model-based ShapleyTargetBuilder), нужно переписать.

### Фаза 0. Cleanup старого кода

- Удалить `code/dreamer/shapley_targets.py` (старый `ShapleyTargetBuilder`, `StepValueFunction`, `BaseValueFunction`).
- Удалить `CriticTargets` из `code/dreamer/traces.py`.
- Удалить `ShapleyCreditTargets` из `code/shapley/types.py`.
- В `tests/test_smoke.py`, `tests/test_integration_dreamer.py`, `tests/test_integration_full_llm_pipeline.py`, `scripts/manual_pipeline_check.py` — отвязать от старого ShapleyTargetBuilder (временно закомментировать; перепишутся в Фазах 4–7).
- Удалить `code/shapley/permutations.py`, `code/shapley/shapley.py` (старые ExactShapley/MC) — функциональность переезжает в Computor'ы.

### Фаза 1. Shapley API под новый контракт

- В `code/shapley/types.py`: оставить `ActionComponent`, `ActionComponentMask`, `StepActionScenario`, `ActionScenario`. `ActionScenarioResult` — решить на месте, либо оставить, либо заменить на `dict[ScenarioId, float]` в API.
- Заменить `code/shapley/model.py` + `code/shapley/hierarchical.py` на `code/shapley/computor.py`:
  - `ScenarioId` alias.
  - `ComputorConfig`, `ExactConfig`, `MonteCarloConfig`, `HierarchicalConfig` (с `wrappee` полем).
  - `AbstractShapleyComputor(ABC)` с `create_scenarios` / `_build_scenarios` / `compute_shapley` / `_cache`.
  - `ExactShapleyComputor` (MVP).
  - `MonteCarloShapleyComputor`, `HierarchicalShapleyComputor` — заглушки, поднимают `NotImplementedError` (реализация — Фаза 8).
- Обновить `code/shapley/__init__.py`.
- Переписать `tests/test_shapley_scenarios.py` под новый API.
- Переписать `scripts/demo_hierarchical_shapley.py`.

### Фаза 2. Executor

- Добавить `Env.snapshot()` / `restore(snapshot)` в `code/dreamer/env.py`.
- Создать `code/dreamer/action_scenario_executor.py` с `SequentialActionScenarioExecutor` по § 1.12 + prefix cache.
- Семантика:
  - `all_enabled` шаг — реально исполняется.
  - `all_disabled` — skip, без вызовов моделей и env.step.
  - Partial mask → `NotImplementedError`.
  - Empty scenario — `scorer.score_trace(empty_trace)` → 0.
- Обеспечить, что `ArithmeticScorer` корректно обрабатывает пустой trace.

### Фаза 3. Real Shapley target builder

- `code/dreamer/real_shapley_targets.py`: `RealCounterfactualShapleyTargetBuilder(computor, executor)` с `.build(trace) → torch.Tensor[T]`.

### Фаза 4. WorldModel с (h_t, z_t) и Shapley reward

- Переписать `code/dreamer/world_model.py`:
  - `LatentTransitionModel` — Transformer encoder, на вход `cat([h_t, z_t, plan_t, cell_t, result_t])`, на выход `cat([h_{t+1}, z_{t+1}])`.
  - `RewardPredictor` — сигнатура `(state_t, plan_t, cell_t, result_t) → r̂_t`, target = `φ[t]`.
  - `ContinuePredictor` — на `state_{t+1}`.
  - `LatentReconstructor` — BERT-like.
  - `WorldModel.transition`, `WorldModel.reward`, `WorldModel.continue_`, `WorldModel.reconstruct`, `WorldModel.unroll`, `WorldModel.initial_h`.
- В `code/dreamer/latent/base.py`: добавить `T_h` в `LatentSpec`, `initial_h` в `LatentSpace`.
- Обновить `code/dreamer/training.py:WorldModelTrainer.train_step` — потреблять `trace.phi`, не `trace.final_score`.

### Фаза 5. Imagination + OMI + Actor

- Переписать `code/dreamer/actor.py`: одна голова `cell_head`; `Actor.forward(state, plan_latent) → cell_logits`; метод `select_cell`.
- Переписать `code/dreamer/imagination.py`: `ImaginedStep` (state, plan_latent_frozen, cell_idx, cell_latent, result_latent_frozen, r̂, ĉ); `ImaginationRunner.imagine(state_start, plan_latents_frozen, result_latents_frozen, actor, world_model, latent_space, horizon)`.
- Переписать `code/dreamer/omi_critic.py`: target = MC discounted return `G_t` с continue-discount.
- В `code/dreamer/training.py` создать `ImaginationActorCriticTrainer` (заменяет старый `ActorCriticTrainer`):
  - Sample `(trace, t_start)` пары из batch.
  - Imagine HORIZON шагов: actor выбирает cell, WM делает transition, plan/result берутся из real trace на абсолютных шагах `[t_start, t_start+1, …]`.
  - Compute `G_h = Σ (γ · ĉ_h→k)^{k−h} · r̂_k`.
  - `L_OMI = MSE(V̂(state_h, plan_h, cell_latent_h, result_h), G_h)`.
  - `L_actor = -E[A_h · log π(cell_idx_h | state_h, plan_h)] + α · entropy`.

### Фаза 6. DreamerTrainer orchestration

- Переписать `code/dreamer/training.py:DreamerTrainer.train_step`:
  1. Sample N traces из replay buffer.
  2. Для каждого trace: `scenarios = computor.create_scenarios(...)`, `scores = executor.execute(...)`, `trace.phi = computor.compute_shapley(scores)`.
  3. `WorldModelTrainer.train_step(batch_with_phi)`.
  4. `ImaginationActorCriticTrainer.train_step(batch)` — sample latent starts, imagine, OMI + actor loss.
  5. `LLMTrainer.train_step(batch)` — CE + OMI signal с frozen OMI.
- Решить, где живут `trace.phi`: либо как поле `EpisodeTrace`, либо параллельный `dict[trace_id → phi]` внутри `DreamerTrainer.train_step`. Дефолт — поле trace (mutable атрибут или новый «PhiAnnotated» wrapper).

### Фаза 7. Notebook и эксперименты

- В `notebooks/colab_experiment.ipynb`:
  - Удалить `fake_shapley` и старый `ShapleyTargetBuilder`.
  - Импортировать `ExactShapleyComputor`, `SequentialActionScenarioExecutor`, `RealCounterfactualShapleyTargetBuilder`.
  - `MAX_ENV_STEPS = 4` (норма).
- Переписать `scripts/manual_pipeline_check.py` на новый путь.
- Обновить логирование: scenario count, scenario execution time, mean scenario score, φ mean/std, WM reward loss, OMI loss, actor loss, LLM CE loss, OMI score, lora_grad_norm, validation accuracy.

### Фаза 8. Расширения (после MVP)

- `MonteCarloShapleyComputor` — реализация sampling.
- `HierarchicalShapleyComputor` — реализация блочной декомпозиции.
- Component-level credit (partial `ActionComponentMask`).
- `PrefixCachingActionScenarioExecutor` (если prefix cache в Sequential окажется недостаточным), `BatchedActionScenarioExecutor`.
- Stochastic categorical latents в z_t (Dreamer V3 RSSM).
- λ-return / TD(λ) target для OMI.
- Token-level Shapley (упоминается в `ARCHITECTURE.md`).
- Batched `generate` в `LocalQAModel`.