# Спецификация: Shapley-Dreamer

## 0. Статус

Документ фиксирует архитектуру проекта на 2026-05-24 после большого рефакторинга (commit-step, 2-вариант Hierarchical, phi penalty).

Ключевые принципы:
1. Shapley — отдельный top-level модуль (`code/shapley/`), не часть Dreamer.
2. Shapley не запускает модели, среду и scorer — только генерирует сценарии и считает значения по словарю результатов.
3. Counterfactual rollouts исполняет Dreamer-side executor через реальные вызовы LLM и копию среды. Каждый сценарий заканчивается обязательным **commit-шагом** (отдельный LLM-вызов, формирующий финальный ответ).
4. Основной потребитель Shapley — RewardModel внутри WorldModel. Shapley считается **только над thinking-шагами**; commit вынесен за скобки.
5. OMI критик — классический value/Q critic Dreamer'а, target = discounted return.
6. **Действие агента — только `cell_idx` (категориальный)**. Plan и result генерируются LLM, которая концептуально является **обучаемой частью среды**. Actor имеет одну голову — `cell_head`. В коде поддерживаются два варианта actor'а: нейронный (`Actor`) и LLM-based (`LLMCellActor`).
7. Actor обучается в latent imagination через WM, без вызовов реальной среды. В imagination варьируется только `cell_idx`; plan/result latent берутся из реального trace (frozen).
8. LLM учится отдельно на real trace через CE + OMI signal (frozen OMI, differentiable forward).
9. WorldModel — Transformer-based (без RNN), state = `cat([h_t, z_t])`. `h_t` сбрасывается к learnable `initial_memory_tokens` на каждом `encode_state` (см. § 1.7).
10. LatentSpace re-encode'ит trace каждый training step (параметры обучаются, кэшировать нельзя).
11. **Fitted iteration** (с 2026-05-24): `DreamerTrainer.train_round` — за раунд clear replay → собирается `rollouts_per_tick` свежих trace'ов → phi считается один раз → WM/AC/LLM фазы крутят `*_epochs_per_round` честных эпох. См. § 1.13.
12. **Commit-step (с 2026-05-24)**: после T thinking-шагов всегда вызывается LLM с `CommitPromptBuilder` → возвращает финальный ответ → `Env.commit(text)` записывает в `State.final_answer`. Scorer читает `trace.final_answer` напрямую, `_extract_answer` удалён. Commit терминален в WM (OMI bootstrap'ит).
13. **Hierarchical Шепли 2-вариант (с 2026-05-24)**: inner-phi для каждого блока считается с двумя backgrounds (others-on + others-off) и усредняется. Efficiency сохраняется для k=2 без scale-heuristic. См. § 1.6.
14. **Phi penalty (с 2026-05-24)**: `phi_eff[t] = phi[t] - PHI_PENALTY_COEF · max(scores) / log(T+1)` применяется в `RealCounterfactualShapleyTargetBuilder.build()`. Константы — `code/settings.py`.
15. Component-level credit, stochastic categorical latents — расширения, не MVP.
16. **NLP-QA трек** (с 2026-05-24): TruthfulQA loader, F1+EM scorer, free-scratchpad prompts, no-Dreamer LLM-only baseline. См. § 1.17.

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
        self, steps: list[int], scenario_values: dict[ScenarioId, float]
    ) -> torch.Tensor:
        # 1. достать композит из self._cache[tuple(steps)]; raise при отсутствии
        # 2. ДП по дереву: на каждом узле phi внутреннего уровня
        # 3. вернуть tensor[len(steps)]

    def clear_cache(self):
        # рекурсивно чистит self._cache + cache wrappee
        # вызывается между независимыми Shapley-циклами
```

Конфиги — wrappee хранится в конфиге, не отдельным аргументом:
```python
@dataclass
class ExactConfig:
    pass  # exact не имеет wrappee — он leaf

@dataclass
class MonteCarloConfig:
    n_groups: int                                  # (в коде называется n_groups, не n_samples)
    seed: int | None = None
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
- `ExactShapleyComputor._partition(steps)` — каждый шаг отдельным блоком; outer Шепли сводится к классическому exact.
- `MonteCarloShapleyComputor._partition(steps)` — k случайных перестановок-блоков; `compute_shapley` усредняет.
- `HierarchicalShapleyComputor._partition(steps)` — разбивка на `groups_per_level` непересекающихся блоков (contiguous chunks). Inner phi считается **двумя проходами wrappee**: один с другими блоками включёнными (`background_on`), второй с выключенными (`background_off = ∅`). Финальный `phi[step] = ½ (phi_inner_on[step] + phi_inner_off[step])`. Для k=2 это математически точно сохраняет efficiency без scale-нормировки. Для k>2 — корректная апроксимация без вырождений.

Старая scale-нормировка (`scale = phi_block / sum_inner`) удалена 2026-05-24 — она взрывалась при `sum_inner ≈ 0` (convergent overwrite кейсы).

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
- `initial_memory_tokens` — `nn.Parameter(randn(T_h, D))`, общий для всех trace.
- `z_0 = LatentSpace.encode_state(s_0)`.

**Memory reset на encode (важный нюанс реализации).** В коде `LatentSpace.encode_state(state)` всегда возвращает `h = initial_memory_tokens` — то есть при `encode_trace(trace)` каждый `LatentStep.prev_state.h` это один и тот же learnable parameter, а не пропагированный через `WM.transition` memory. WM учится `h_{t+1}` через свой forward, но в следующий training-step его `prev_state.h` сбрасывается обратно. Persistent h как RSSM-памяти в реализации сейчас нет — это сознательное упрощение под teacher-forcing режим.

**Re-encode каждый train_step.** Параметры `LatentSpace` (windowing projections, attention queries, cell-Linear, `initial_memory_tokens`) обучаются вместе с WM. Поэтому latent'ы НЕ кэшируются в replay buffer — они кодируются заново на каждом training step из raw text. Это дороже, но корректно (как в Dreamer V3).

**Дефолты MVP-config (актуальные значения в коде; conference/NLP конфиги переопределяют):**
```
D = 128                                  (в notebook'ах; класс default 64)
T_q = T_p = T_r = T_h = 8, T_c = 2
C = 6..10  (env)
MAX_STEPS = 6..10, HORIZON = 6..10
γ = 0.95
λ_transition = 1.0, λ_reward = 1.0, λ_continue = 1.0, λ_recon = 0.1
ce_weight = 1.0, omi_weight = 1.0 (в classе) / 0.05 (в notebook)
entropy_weight = 0.01
batch_size = 10..12
imagination_starts_per_batch = 16..24
attention_layers = 3, attention_heads = 8, dropout = 0.0 (класс default) / 0.1 (notebook)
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

**Cell selectors (rollout-side).** Для real rollout'ов нужен механизм выбирающий `cell_idx` ещё до того, как нейронный actor обучен. В коде есть два варианта `CellSelector` (interface):
- `LLMCellActor(qa_model, ActorPromptBuilder, n_cells)` — кидает в LLM текстовый prompt вида «Pick a slot in [0, C)» и парсит ответ. Используется в `conference_experiment.ipynb` и `nlp_qa_experiment.ipynb` как rollout-side selector. LLM возвращает int, `logits/probs` синтезируются (one-hot на выбранный slot).
- Нейронный `Actor` — используется внутри `ImaginationActorCriticTrainer` для обучения (там logits настоящие). В rollout'е тоже может быть использован, но в текущих notebook'ах rollout идёт через `LLMCellActor`.

Это разделение — компромисс: пока actor не обучен, LLM выбирает cell разумнее random init'а. После N тиков можно переключить rollout на нейронный actor (сейчас не делается явно).

**LLM** учится отдельно, на реальном trace, с frozen OMI:
```
plan_soft   = LLM.forward_topk(planner_prompt, plan_target_tokens)
plan_latent = SoftTokenLatentProjector(plan_soft)
# аналогично для result
omi_score   = OMICritic(state_t, plan_latent, cell_latent, result_latent)  # OMI frozen, forward differentiable
L_LLM       = ce_weight · CE - omi_weight · omi_score
```

Градиент течёт через OMI в SoftTokenLatentProjector и XGBLoRA.

**Известная проблема: mode collapse при vanilla.** Когда terminal reward sparse и LLM на baseline решает ≈ 0 задач, RewardPredictor выучивает почти-нулевой target → OMI-критик предсказывает ≈ 0 для всех состояний → `omi_score` в loss'е LLM-trainer'а становится шумом около нуля → остаётся только CE на собственных rollout'ах → self-imitation → drift в emoji / scratchpad-spam / нечитаемый мусор (наблюдалось на arithmetic с tick'а ~30). Fitted iteration частично смягчает (даёт OMI время сойтись на накопленных данных раньше, чем LLM начнёт обучаться). План Б — отключить LLM-фазу полностью (`llm_epochs_per_round=0`).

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
trace_steps = []
for t in 0..MAX_STEPS-1:                              # MAX_STEPS = thinking steps only
    plan_text_t    = planner_LLM(planner_prompt(s_t))
    cell_idx_t     = cell_selector.choose_cell(s_t, plan_text_t)
    result_text_t  = result_LLM(result_prompt(s_t, plan_text_t, cell_idx_t))
    s_{t+1}        = env.step(cell_idx_t, result_text_t)
    trace_steps.append(StepTrace(plan_text_t, cell_idx_t, actor_logits, result_text_t, s_t, s_{t+1}))

# commit phase — always one extra LLM call to produce the final answer
commit_text = commit_LLM(commit_prompt(s_T))
final_state = env.commit(commit_text)
trace = EpisodeTrace(query, steps=trace_steps, final_state=final_state, final_answer=commit_text)
trace.final_score = scorer.score_trace(trace)
ReplayBuffer.add(trace.with_phi(...))                  # phi считается на thinking-шагах (§ 1.13)
```

**Замечания о реализации:**
- Латенты в rollout'е не вычисляются (не нужны для среды и LLM). Они появляются только когда `TraceReplayer.encode(trace)` вызывается внутри trainer'а.
- `cell_selector` — `CellSelector` interface (см. § 1.10), конкретно `LLMCellActor` в текущих notebook'ах.
- `final_answer` приходит из commit-LLM, не из cells. `_extract_answer` удалён.
- Early-stop удалён вместе с commit-step рефакторингом — теперь rollout всегда делает `MAX_STEPS + 1` LLM-вызовов (T thinking + 1 commit). Compute saving потенциально через OMI-based early-stop как будущее расширение.
- Batched версия — `BatchedDreamerRolloutRunner.run_batch(queries)`: B planner-промптов одним batch-call'ом, потом B result, потом один батч-commit на всю пачку.

### 1.12. Shapley counterfactual прогон

Trainer копирует среду и прогоняет сценарии с prefix cache. **Каждый сценарий заканчивается commit-шагом** (LLM-вызов с `CommitPromptBuilder` → `env.commit(text)`), даже empty scenario (∅) — там commit пишет ответ при пустом scratchpad. Это даёт корректный `V(∅) > 0`, если LLM умеет угадать ответ без подсказок.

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

### 1.13. Training step (fitted iteration, с 2026-05-24)

Внешний цикл — раунды (`n_rounds`). Каждый раунд = (1) **чистим replay**, (2) собираем `rollouts_per_tick` свежих trace'ов и аннотируем phi (с penalty, см. § 1.14b), (3) WM / AC / LLM фазы крутят `*_epochs_per_round` честных эпох ровно по этим свежим trace'ам. Старые phi-аннотации из прошлых раундов выбрасываются.

```python
def DreamerTrainer.train_round(new_traces):
    # 1. clear replay → train on fresh only
    replay_buffer.clear()
    for trace in new_traces:
        phi_eff = shapley_target_builder.build(trace)                   # уже с penalty
        replay_buffer.add(trace.with_phi(phi_eff))

    if len(replay_buffer) < batch_size:
        return

    # 2-4. WM / AC / LLM фазы — N эпох каждая
    if wm_epochs_per_round > 0:
        _run_phase("WM", wm_epochs_per_round, world_model_trainer.train_step)

    if ac_epochs_per_round > 0:
        _run_phase("AC", ac_epochs_per_round, actor_critic_trainer.train_step)

    if llm_epochs_per_round > 0 and llm_trace_trainer is not None:
        _run_phase("LLM", llm_epochs_per_round, llm_trace_trainer.train_step)


def _run_phase(name, n_epochs, step_fn):
    for _ in range(n_epochs):
        for raw_batch in replay_buffer.iter_epoch(batch_size):           # shuffled, drop_last
            batch = trace_replayer.encode(raw_batch)                     # re-encode latents
            step_fn(batch)
```

**Per-trainer семантика (что считается на каждом step_fn):**

```python
# WM train_step(batch)
for trace in batch:                                                      # micro-backward per step
    state_seq, action_seq = batch.latent_traces[trace.idx]
    for t in 0..T-1:
        L_t = λ_t · MSE(state_next_pred.z, state_seq[t+1].z.detach())   # teacher forcing на z
            + λ_r · MSE(r̂_t, _reward_target(trace.phi, t))               # см. ниже про fallback
            + λ_c · BCE(ĉ_t, done_t)
            + λ_recon · L_recon_t                                         # CE по vocab, § 1.8
        L_t.backward()                                                    # граф шага t освобождается
clip_grad_norm_(wm.parameters(), 1.0)
wm_opt.step()

# AC train_step(batch)
sample (trace, t_start) pairs from batch
for (trace, t_start):
    state    = batch.latent_traces[trace.idx].steps[t_start].prev_state
    imagined = imagination_runner.imagine(state, plan_latents_frozen, result_latents_frozen, actor, horizon)
    G_h      = compute_mc_returns(imagined.r̂, imagined.ĉ, γ)             # discount × continue prob
    L_OMI    = MSE(OMI(state_h, plan_h, cell_latent_h, result_h), G_h)
    A_h      = G_h - V̂_h
    L_actor  = -E[A_h · log π(cell_idx_h | state_h, plan_h)] + α · entropy(π)
    backward + opt.step()                                                # отдельные opt для OMI и actor

# LLM train_step(batch) — micro-backward per micro
opt.zero_grad()
for trace in batch:
    for step in trace.steps:
        plan_soft, plan_ce       = LLM.forward_topk(planner_prompt(step.prev_state), step.plan_text)
        plan_latent              = SoftTokenLatentProjector(plan_soft)
        # аналогично result
        omi_score                = OMICritic(state, plan_latent, cell_latent, result_latent)  # frozen OMI
        L_micro                  = ce_weight · (plan_ce + result_ce) - omi_weight · omi_score
        L_micro.backward()
clip_grad_norm_ + llm_opt.step()
```

**`_reward_target` с fallback:** если `trace.phi is not None` (Shapley track) — target шага t = `phi[t]`. Если `phi is None` (vanilla track без Shapley) — target = `0` для всех шагов кроме последнего, на последнем = `final_score`. Это позволяет одному коду обучать и vanilla, и shapley conditions.

**OMI target = MC return над predicted r̂.** В imagination используется RewardPredictor (`r̂_t`), не реальный phi. Phi заходит только в WM через RewardPredictor's training target — то есть OMI учится на «выученной» аппроксимации phi.

**Конфигурация (текущие notebook'и):**
- `rollouts_per_tick = 100`
- `batch_size = 10..12`
- `n_rounds = 3..10` (зависит от эксперимента)
- `wm/ac/llm_epochs_per_round`: 1..2 (cap 3) — больше «честных» проходов = больше время; для Shapley conditions держим 2 потому что phi дорогие, хочется выжать больше use из каждого аннотированного trace.
- `replay_capacity`: `rollouts_per_tick × n_rounds + headroom`

**Phi caching.** Phi новых traces считается один раз — в момент `_annotate_with_phi` при add в replay. Внутри одного раунда phi-аннотированный trace переиспользуется `*_epochs_per_round` раз (по умолчанию 2). На следующем раунде буфер чистится, и старые phi теряются.

**Phi penalty (per-trace).** В `RealCounterfactualShapleyTargetBuilder.build()` после `compute_shapley` применяется штраф ко всем шагам:
```
penalty = PHI_PENALTY_COEF * max(scenario_scores) / log(T_think + PHI_PENALTY_LOG_OFFSET)
phi_eff = phi - penalty
```
Константы в `code/settings.py` (`PHI_PENALTY_COEF=0.2`, `PHI_PENALTY_LOG_OFFSET=1`). `max(scores)` — лучший counterfactual-скор (∈ [0,1] для F1), даёт scale-invariant per-trace штраф. RM учится на `phi_eff` → бесполезные шаги (phi ≈ 0) получают отрицательную «цену», полезные (phi ≫ 0) — положительную. См. § 1.10 про эффект на actor.

Среда участвует **только** в шаге 1 (Shapley scenarios при add) и в inference (real rollout перед раундом).

### 1.14. Батчи и gradient accumulation (реализовано)

Раньше было «future work»; на 2026-05-24 уже работает в conference/NLP notebook'ах.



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

### 1.17. NLP-QA трек (TruthfulQA + free-scratchpad)

Параллельный к arithmetic пайплайн для open-ended текстовых QA задач. Архитектурно идентичен — Env / WM / Actor / OMI / Shapley те же — отличаются только: scorer (token F1 + EM вместо exact arithmetic match), dataset (TruthfulQA вместо генератора арифметики), prompts (free-scratchpad без арифметической специфики), и добавлен `llm_only` baseline (без Dreamer вообще).

**Dataset.** `TruthfulQALoader` (`code/benchmarking/qa.py`) грузит `truthful_qa/generation` split через HuggingFace datasets и режет на train/val. Каждый `QAExample` имеет `query`, `answer` (best_answer), `metadata['correct_answers']` (все принятые aliases, включая best).

**Scorer.** `QAF1Scorer(golds_by_query)` (`code/dreamer/scoring.py`) — HotpotQA-style normalization (lowercase, strip articles/punctuation, collapse whitespace) → token F1 — max'ится по списку aliases. EM (exact match после normalization) short-circuit'ит к `1.0`. Unknown query → `0.0` (rollouts на невиданных вопросах не получают спурьезной награды).

**Prompts (free scratchpad).** `prompts_qa.py`:
- `QAPlannerPromptBuilder`: «выбери что записать в следующий slot; это может быть sub-question, факт, частичный вывод»
- `QAActorPromptBuilder`: «выбери slot для записи»
- `QAResultPromptBuilder`: «напиши промежуточную заметку, коротко»
- `QACommitPromptBuilder`: «прочитай scratchpad, выдай финальный ответ одним предложением (10-20 слов)»

С commit-step рефакторингом (2026-05-24) конвенция «slot `[N-1]` = final answer» удалена — commit формирует ответ напрямую, scratchpad нужен только как заметки для commit'а.

**`llm_only` baseline.** Изолированная функция `run_llm_only_baseline(seed)` (в notebook'е), не использует ни Env, ни Dreamer:
```python
prompts = [_qa_baseline_prompt(ex.query) for ex in val_examples]
preds   = qa.batch_answer(prompts)
for ex, pred in zip(val_examples, preds):
    fake_trace = EpisodeTrace(query=ex.query, ..., final_answer=pred)
    score = scorer.score_trace(fake_trace)
```
Считает mean F1 / EM против gold, dump'ит `predictions.jsonl` + `summary.json` с `n_rounds=0`. На plot'ах рисуется горизонтальной dashed-baseline на validation-графике.

**Conditions:** `['llm_only', 'vanilla', 'shapley_hierarchical']` — диспетчер в notebook'е роутит `llm_only` к `run_llm_only_baseline`, остальные к стандартному `run_condition(...)` через `DreamerTrainer.train_round`. Все три используют одну и ту же `qa` (LLM) и `scorer`.

**Конфигурация (`notebooks/nlp_qa_experiment.ipynb`):**
```
n_cells = 6, max_steps = 6
n_train = 500, n_val = 100
batch_size = 10, rollouts_per_tick = 100, n_rounds = 5
epochs_per_round_by_condition = {'vanilla': 2, 'shapley_hierarchical': 2}
```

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
- `StepTrace` (frozen) — содержимое ячеек на входе, `plan_text`, `selected_cell_idx`, `actor_logits` / `actor_probs` (от cell selector), `result_text`, `prev_state` / `next_state` (`Env.State`). Опциональные поля: `plan_token_ids`, `plan_topk_*`, `result_topk_*` (используются soft-token LLM trainer'ом). Латенты НЕ хранятся в trace — кодируются каждый train_step.
- `EpisodeTrace` (frozen) — `query`, `steps`, `final_state`, `final_score`, `final_answer: str | None` (извлекается из `final_state.cells` rollout-runner'ом), опциональное `phi: torch.Tensor | None` для Shapley-аннотации. Метод `.with_phi(phi) → EpisodeTrace`.

`CriticTargets` **удалён** — больше не используется.

**`code/dreamer/prompts.py`** — `PlannerPromptBuilder`, `ActorPromptBuilder`, `ResultPromptBuilder` для arithmetic задач. `ActorPromptBuilder` — для `LLMCellActor` (текстовый prompt «pick slot in [0, C)»).

**`code/dreamer/prompts_qa.py`** (NLP-QA трек) — `QAPlannerPromptBuilder`, `QAActorPromptBuilder`, `QAResultPromptBuilder` для free-scratchpad QA. Конвенция slot `[N-1]` = final-answer (см. § 1.17).

**`code/dreamer/scoring.py`**
- `Scorer(Protocol)` — `score_trace(trace) → float`.
- `ArithmeticScorer` — AST-eval `trace.query`, сравнивает с `trace.final_answer`. Корректно обрабатывает пустой trace (→ 0).
- `QAF1Scorer(golds_by_query)` — HotpotQA-style normalize + token F1, max по `correct_answers` aliases, EM short-circuits к 1.0 (§ 1.17).

**`code/dreamer/actor.py`**
- `CellSelector(Protocol)` — `choose_cell(state, plan_text) → CellDecision(cell_idx, logits, probs)`. Используется rollout-runner'ом и executor'ом.
- `Actor(nn.Module)` — нейронный actor: одна голова `cell_head`: `forward(state_t, plan_latent_t) → cell_logits ∈ [C]`. Метод `select_cell(state_t, plan_latent_t, sample=True) → (cell_idx, cell_logits)`. Используется в `ImaginationActorCriticTrainer`.
- `LLMCellActor(qa_model, ActorPromptBuilder, n_cells)` — LLM-based selector: формирует prompt → LLM возвращает int → CellDecision с one-hot logits. Используется в rollout'ах текущих notebook'ов. `batch_choose_cell(states, plan_texts)` для batched executor'а.
- `HeuristicCellSelector` — round-robin / random fallback для тестов.

**`code/dreamer/omi_critic.py`**
- `OMICritic(nn.Module)` — Transformer над `cat([h_t, z_t, plan, cell, result])` → pool → scalar `V̂`. Input composition встроена в `forward` (отдельного `OMIInputComposer` класса нет — старое название из спеки).
- `SoftTopKEmbeddingComposer` — для soft-token путей.

**`code/dreamer/world_model.py`**
- `LatentTransitionModel(nn.Module)` — Transformer encoder; принимает `(state_t, plan_t, cell_t, result_t)`, возвращает `state_{t+1}` = `cat([h_{t+1}, z_{t+1}])`.
- `RewardPredictor(nn.Module)` — на `(state_t, plan_t, cell_t, result_t) → scalar r̂_t`.
- `ContinuePredictor(nn.Module)` — на `state_{t+1} → continue logit`.
- `WorldModel(nn.Module)` — композит выше. Публичный API минимален: `forward(state, plan, cell, result) → (next_state, reward, continue_logit)`. `transition`/`reward_predictor`/`continue_predictor` — submodules. Методов `reward`/`continue_`/`reconstruct`/`unroll`/`initial_h` НЕТ (старая спека их обещала; reconstruction живёт в `HybridAttentionLatentSpace`, см. ниже).

**`code/dreamer/imagination.py`**
- `ImaginedStep` (frozen) — `state`, `plan_latent`, `cell_idx`, `cell_logits`, `cell_latent`, `result_latent`, `reward_hat`, `continue_prob`.
- `ImaginedTrajectory` (frozen) — list of steps + initial state.
- `ImaginationRunner` — `imagine(state_start, plan_latents_frozen, result_latents_frozen, actor, world_model, latent_space, horizon) → ImaginedTrajectory`. `plan_latents_frozen` и `result_latents_frozen` берутся из real trace и подаются как фиксированные «outputs обучаемой среды».

**`code/dreamer/replay.py`**
- `ReplayBuffer(capacity, rng)` — deque, хранит raw `EpisodeTrace` (с phi-аннотацией). Без латентов.
  - `add(trace)` — добавляет; при переполнении deque-old выкидывается.
  - `sample(batch_size) → list[EpisodeTrace]` — random без replacement из всего буфера (используется для legacy/quick API).
  - `iter_epoch(batch_size)` — генератор mini-batch'ей: shuffle всех traces → итерирует full batch'ами, drop_last partial. Используется внутри `DreamerTrainer._run_phase` как «честная» эпоха.
- `TraceReplayer(latent_space)` — `encode(raw_batch) → ReplayBatch` вызывается на каждом mini-batch внутри `_run_phase`.
- `ReplayBatch` (frozen, kw_only) — `traces: list[EpisodeTrace]`, `latent_traces: list[LatentTrace]`, `metadata: dict`.

**`code/dreamer/rollout.py`** — `DreamerRolloutRunner.run(query) → EpisodeTrace`. Реальный rollout по § 1.11; включает early-stop на `_is_solved`.

**`code/dreamer/batched_rollout.py`** — `BatchedDreamerRolloutRunner.run_batch(queries) → list[EpisodeTrace]`. На каждом шаге собирает `B` planner-промптов в один batch-call, потом `B` result-промптов; см. § 1.14.

**`code/dreamer/action_scenario_executor.py`**
- `SequentialActionScenarioExecutor` — § 1.12. Зависимости: env, planner_qa_model, result_qa_model, cell_selector, planner_prompt_builder, result_prompt_builder, scorer. Методы: `execute(scenarios) → dict[ScenarioId, float]`, `execute_one`. Prefix cache по `tuple(s.mask.is_all_enabled for s in scenario.steps[:length])`.

**`code/dreamer/batched_action_scenario_executor.py`** — `BatchedActionScenarioExecutor` — то же API, но одношаговые LLM-вызовы (planner + result) собираются поперёк сценариев одного query и шлются в `LLM.batch_answer(prompts, max_batch=K)`.

**`code/dreamer/real_shapley_targets.py`**
- `RealCounterfactualShapleyTargetBuilder(computor, executor)` — `build(trace) → torch.Tensor`.

**`code/dreamer/training.py`**
- `WorldModelTrainer` — `train_step(batch)`; loss по § 1.8 + per-step `_reward_target(trace.phi, t)` с sparse fallback (см. § 1.13). Дополнительный micro-step recon на `final_state`. Micro-backward per step, потом один `optimizer.step()` + grad clipping.
- `ImaginationActorCriticTrainer` — `train_step(batch)`; sample `(trace, t_start)` пар, imagination через `ImaginationRunner`, MC return `G_h = Σ γ^k · r̂_k`, `L_OMI = MSE(V̂, G_h)`, REINFORCE actor + entropy.
- `LLMTraceGradientTrainer` (в `llm_training.py`) — `train_step(traces, latent_traces)`; soft-token LLM forward → SoftTokenLatentProjector → frozen OMI; `loss = ce_weight · CE − omi_weight · omi_score`. Backward per step (micro-grad-accum).
- `DreamerTrainer` — fitted-iteration orchestrator: `train_round(new_traces)` → annotate phi → add → запускает WM / AC / LLM фазы по `*_epochs_per_round` (см. § 1.13). Параметры конструктора: `wm_epochs_per_round`, `ac_epochs_per_round`, `llm_epochs_per_round` (default = 1).

Старый класс `LLMTrainer` (предлагался в спеке) не существует — есть только `LLMTraceGradientTrainer`. `dreamer/shapley_targets.py`, `dreamer/critics.py`, `dreamer/llm_xgblora_*` удалены в Фазе 0.

**`code/dreamer/cli_logger.py`** — `CLILogger(enabled)` с методами `info / success / task(label, progress)`. Используется во всех trainer'ах и notebook'ах для структурированного вывода фаз/таймингов.

**`code/dreamer/llm_training.py`** — `LLMTraceGradientTrainer` (см. выше).

**`code/dreamer/llm_actor.py`** — `LLMTopKPlanGenerator`, `LLMTopKResultGenerator`, `LLMTopKLatentOutput`. Soft-token путь LLM для дифференцируемого обучения plan/result (используется в `LLMTraceGradientTrainer`).

**`code/dreamer/model_factory.py`**
- `DreamerComponents` (frozen) — только `latent_space, world_model, actor, omi_critic`. Остальное (env / LLMs / scorer / prompts) передаётся отдельно через конструкторы trainer'ов/rollout'ов — спорное решение оставлено как есть, переделывать в большой рефакторинг не стали.
- `DreamerModelFactory(latent_factory).build(config) → DreamerComponents`.

**`code/dreamer/objectives.py`** — `LossWeights` (`reconstruction_loss`, `transition_loss`, `reward_loss`, `continue_loss`, `entropy_loss`, + legacy поля `plan_critic_loss / result_critic_loss / actor_critic_loss / value_loss` из прошлой архитектуры — не используются, но оставлены для backward-compat в configs). `DreamerLosses(LossWeights).compute_total_loss(**parts)`.

**`code/dreamer/__init__.py`** — публичная поверхность.

### 2.3. `code/dreamer/latent/`

**`code/dreamer/latent/base.py`**
- `LatentSpec` (frozen) — `query_steps`, `cell_steps`, `plan_steps`, `result_steps`, `memory_steps`, `n_cells`, `depth`, `num_item_types`, `embedding_dim`, `feature_dim` (последнее — из `settings.TEXT_FEATURE_DIM`, не в исходной спеке).
- `LatentState` — `h`, `z`, `z_mask`, `h_mask`, `global_state`, опционально `cells` (per-cell разбивка z для actor input'а).
- `LatentStep` — `prev_state`, `next_state`, action-латенты (`plan`, `cell`, `result`), `reward`, опционально `metadata`.
- `LatentTrace` — список `LatentStep`'ов + initial state.
- `LatentSpace(nn.Module)` (interface) — `encode_state(state, plan_text=None) → LatentState`, `encode_step(prev, plan_text, cell_idx, result_text, next) → LatentStep`, `encode_trace(trace) → LatentTrace`, `encode_cell(cell_idx) → tensor[D]`, `initial_memory() → tensor[T_h, D]`. **Нет** отдельных `encode_plan` / `encode_result` — plan/result кодируются внутри `encode_step` через `window_item_encoder`.

**`code/dreamer/latent/hybrid_attention_latent.py`** — конкретная реализация `LatentSpace` (тип `hybrid_attention`):
- `HybridAttentionLatentSpace` — основной класс.
- `AttentionSequenceReconstructor` — BERT-MLM-style decoder поверх `z` (живёт здесь, не в WM).
- `HybridAttentionReconstructionLoss` — CE loss поверх vocab.

**`code/dreamer/latent/windowing.py`**
- `WindowSpec` (frozen) — `output_steps`, `min_window_size`. Стратегии живут отдельно (`WindowingConfig` / `WindowingFactory`).
- `WindowSelectionStrategy(Protocol)` + реализации: `UniformWindowStrategy` (MVP), `WordBoundaryStrategy`, `SentenceBoundaryStrategy`, `ArithmeticWindowStrategy`.
- `WindowedItemEncoder(nn.Module)` — embeddings → windows → attention aggregation → fixed `[output_steps, D]`.
- Дополнительные encoder'ы под разные типы текста: `HybridWindowedItemEncoder`, `TextWindowedItemEncoder`, `ArithmeticWindowedItemEncoder`.

(Старая спека предлагала переименовать `WindowSpec → WindowConfig`, `UniformWindowStrategy → SlidingWindowStrategy`, `WindowedItemEncoder → WindowedTextEncoder` — **не сделано**, код держит старые имена.)

**`code/dreamer/latent/attention.py`** — `AttentionBlock`, `AttentionStack`, `AttentionPooler`. Без структурных изменений.

**`code/dreamer/latent/factory.py`** — `LatentSpaceFactory.build(config) → LatentSpace`. Поддерживает только `type: hybrid_attention` в MVP.

**`code/dreamer/latent/features.py`** — `ArithmeticFeatureExtractor`, `SequenceItemBuilder`. Без структурных изменений.

**`code/dreamer/latent/item_types.py`** — константы `QUERY`/`CELL`/`PLAN`/`RESULT`/`PAD`.

**`code/dreamer/llm_latent.py`** — `SoftTokenLatentProjector`. Без структурных изменений.

### 2.4. `code/benchmarking/`

**`code/benchmarking/arithmetic.py`** — `ArithmeticDatasetGenerator(n_ops_min, n_ops_max, operand_min, operand_max, seed)` + `ArithmeticExample`. Генерирует случайные арифметические выражения и их ответы. Используется в `conference_experiment.ipynb`.

**`code/benchmarking/qa.py`** (NLP-QA трек) — `QAExample` + `TruthfulQALoader(seed).load(n_train, n_val) → (train, val)`. Грузит `truthful_qa/generation` через HuggingFace datasets, shuffle + slice. См. § 1.17.

**`code/benchmarking/splits.py`** — утилиты разбиения.

**`code/benchmarking/jsonl_io.py`** — IO для metrics/traces.

### 2.5. `code/nn/`

**`code/nn/providers/local/local_model_loader.py`** — `LocalModelLoader`. Без изменений.

**`code/nn/providers/local/local_qa_model.py`** — `LocalQAModel`: `answer`, `batch_answer(prompts, max_batch=K)`, `generate`, `forward_topk_embeddings`. `batch_answer` гарантирует, что в `model.generate(...)` не уходит больше `K` промптов за раз — режет батч на под-батчи и склеивает (см. § 1.14). Chat-template wrap делается внутри `_wrap_chat`. `do_sample=False` по умолчанию (greedy, чтобы результаты были стабильны по позиции в батче).

**`code/nn/providers/local/local_embedding_model.py`** — `LocalEmbeddingModel` с `output_hidden_states=True`. Работает и с `AutoModel`, и с `AutoModelForCausalLM`.

**`code/nn/patching/xgb_lora_patcher.py`** — `XGBLoRAPatcher`, `XGBLoRAConfig`, `XGBLoRALinear`. Без структурных изменений. (В корне `bp/gm/lora` лежит «настоящий» XGBLoRA из тезиса; локальная упрощённая версия в `nn/patching` — для Colab.)

---

## 3. План реализации и статус

Состояние на 2026-05-24: **Фазы 0–7 завершены**, MC/Hierarchical Computor'ы реализованы (Фаза 8 частично), Batched executor готов. Активная работа — Фаза 9 (NLP-QA) и стабилизация fitted-iteration.

### Фаза 0. Cleanup старого кода ✓ сделано

- Удалить `code/dreamer/shapley_targets.py` (старый `ShapleyTargetBuilder`, `StepValueFunction`, `BaseValueFunction`).
- Удалить `CriticTargets` из `code/dreamer/traces.py`.
- Удалить `ShapleyCreditTargets` из `code/shapley/types.py`.
- В `tests/test_smoke.py`, `tests/test_integration_dreamer.py`, `tests/test_integration_full_llm_pipeline.py`, `scripts/manual_pipeline_check.py` — отвязать от старого ShapleyTargetBuilder (временно закомментировать; перепишутся в Фазах 4–7).
- Удалить `code/shapley/permutations.py`, `code/shapley/shapley.py` (старые ExactShapley/MC) — функциональность переезжает в Computor'ы.

### Фаза 1. Shapley API под новый контракт ✓ сделано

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

### Фаза 2. Executor ✓ сделано

- Добавить `Env.snapshot()` / `restore(snapshot)` в `code/dreamer/env.py`.
- Создать `code/dreamer/action_scenario_executor.py` с `SequentialActionScenarioExecutor` по § 1.12 + prefix cache.
- Семантика:
  - `all_enabled` шаг — реально исполняется.
  - `all_disabled` — skip, без вызовов моделей и env.step.
  - Partial mask → `NotImplementedError`.
  - Empty scenario — `scorer.score_trace(empty_trace)` → 0.
- Обеспечить, что `ArithmeticScorer` корректно обрабатывает пустой trace.

### Фаза 3. Real Shapley target builder ✓ сделано

- `code/dreamer/real_shapley_targets.py`: `RealCounterfactualShapleyTargetBuilder(computor, executor)` с `.build(trace) → torch.Tensor[T]`.

### Фаза 4. WorldModel с (h_t, z_t) и Shapley reward ✓ сделано

- Переписать `code/dreamer/world_model.py`:
  - `LatentTransitionModel` — Transformer encoder, на вход `cat([h_t, z_t, plan_t, cell_t, result_t])`, на выход `cat([h_{t+1}, z_{t+1}])`.
  - `RewardPredictor` — сигнатура `(state_t, plan_t, cell_t, result_t) → r̂_t`, target = `φ[t]`.
  - `ContinuePredictor` — на `state_{t+1}`.
  - `LatentReconstructor` — BERT-like.
  - `WorldModel.transition`, `WorldModel.reward`, `WorldModel.continue_`, `WorldModel.reconstruct`, `WorldModel.unroll`, `WorldModel.initial_h`.
- В `code/dreamer/latent/base.py`: добавить `T_h` в `LatentSpec`, `initial_h` в `LatentSpace`.
- Обновить `code/dreamer/training.py:WorldModelTrainer.train_step` — потреблять `trace.phi`, не `trace.final_score`.

### Фаза 5. Imagination + OMI + Actor ✓ сделано

- Переписать `code/dreamer/actor.py`: одна голова `cell_head`; `Actor.forward(state, plan_latent) → cell_logits`; метод `select_cell`.
- Переписать `code/dreamer/imagination.py`: `ImaginedStep` (state, plan_latent_frozen, cell_idx, cell_latent, result_latent_frozen, r̂, ĉ); `ImaginationRunner.imagine(state_start, plan_latents_frozen, result_latents_frozen, actor, world_model, latent_space, horizon)`.
- Переписать `code/dreamer/omi_critic.py`: target = MC discounted return `G_t` с continue-discount.
- В `code/dreamer/training.py` создать `ImaginationActorCriticTrainer` (заменяет старый `ActorCriticTrainer`):
  - Sample `(trace, t_start)` пары из batch.
  - Imagine HORIZON шагов: actor выбирает cell, WM делает transition, plan/result берутся из real trace на абсолютных шагах `[t_start, t_start+1, …]`.
  - Compute `G_h = Σ (γ · ĉ_h→k)^{k−h} · r̂_k`.
  - `L_OMI = MSE(V̂(state_h, plan_h, cell_latent_h, result_h), G_h)`.
  - `L_actor = -E[A_h · log π(cell_idx_h | state_h, plan_h)] + α · entropy`.

### Фаза 6. DreamerTrainer orchestration ✓ сделано (переписан под fitted-iteration 2026-05-24)

- Переписать `code/dreamer/training.py:DreamerTrainer.train_step`:
  1. Sample N traces из replay buffer.
  2. Для каждого trace: `scenarios = computor.create_scenarios(...)`, `scores = executor.execute(...)`, `trace.phi = computor.compute_shapley(scores)`.
  3. `WorldModelTrainer.train_step(batch_with_phi)`.
  4. `ImaginationActorCriticTrainer.train_step(batch)` — sample latent starts, imagine, OMI + actor loss.
  5. `LLMTrainer.train_step(batch)` — CE + OMI signal с frozen OMI.
- Решить, где живут `trace.phi`: либо как поле `EpisodeTrace`, либо параллельный `dict[trace_id → phi]` внутри `DreamerTrainer.train_step`. Дефолт — поле trace (mutable атрибут или новый «PhiAnnotated» wrapper).

### Фаза 7. Notebook и эксперименты ✓ сделано (`conference_experiment.ipynb`)

- В `notebooks/colab_experiment.ipynb`:
  - Удалить `fake_shapley` и старый `ShapleyTargetBuilder`.
  - Импортировать `ExactShapleyComputor`, `SequentialActionScenarioExecutor`, `RealCounterfactualShapleyTargetBuilder`.
  - `MAX_ENV_STEPS = 4` (норма).
- Переписать `scripts/manual_pipeline_check.py` на новый путь.
- Обновить логирование: scenario count, scenario execution time, mean scenario score, φ mean/std, WM reward loss, OMI loss, actor loss, LLM CE loss, OMI score, lora_grad_norm, validation accuracy.

### Фаза 8. Расширения (частично сделано)

- ✓ `MonteCarloShapleyComputor` — реализация sampling.
- ✓ `HierarchicalShapleyComputor` — реализация блочной декомпозиции (с `scale = phi_block · inner_share / sum_inner` heuristic'ом).
- ✓ `BatchedActionScenarioExecutor` + `BatchedDreamerRolloutRunner` + `LocalQAModel.batch_answer`.
- ☐ Component-level credit (partial `ActionComponentMask`).
- ☐ `PrefixCachingActionScenarioExecutor` (если prefix cache в Sequential окажется недостаточным).
- ☐ Stochastic categorical latents в z_t (Dreamer V3 RSSM).
- ☐ λ-return / TD(λ) target для OMI.
- ☐ Token-level Shapley.

### Фаза 9. NLP-QA трек ✓ сделано (2026-05-24)

- ✓ `code/benchmarking/qa.py` — `TruthfulQALoader` + `QAExample`.
- ✓ `code/dreamer/scoring.py:QAF1Scorer` — HotpotQA-style normalize + F1 + EM, max по aliases.
- ✓ `code/dreamer/prompts_qa.py` — free-scratchpad Planner / Actor / Result builders с конвенцией slot `[N-1]` = final answer.
- ✓ `notebooks/nlp_qa_experiment.ipynb` — три condition'а: `llm_only` (no-Dreamer baseline), `vanilla` (sparse terminal F1), `shapley_hierarchical` (dense phi).
- ☐ Реальные запуски на TruthfulQA, сравнение с baseline.

### Фаза 10. Стабилизация и оптимизация

- ☐ Решить проблему mode collapse при vanilla (см. § 1.10): попробовать `llm_epochs_per_round=0`, асимметрию фаз (wm >> ac), warmup OMI.
- ☐ Memory carry-over: либо починить `encode_state` чтобы `h` пропагировался через WM (как в RSSM), либо явно зафиксировать reset как design choice в § 1.7 (сейчас второе).
- ☐ Per-round диагностика: histogram использования cell, output-quality агрегаты (длина / repetition / vocab diversity).
- ☐ Алерт при `|llm.omi_score| < 1e-3` (индикатор «мёртвого critic'а»).

### Фаза 11. Большой рефакторинг (R-series, 2026-05-24)

- ✓ **R1**: Hierarchical 2-вариант inner (`computor.py`) — scale-heuristic удалена, efficiency держится для k=2.
- ✓ **R3**: Phi penalty в `RealCounterfactualShapleyTargetBuilder` — константы `PHI_PENALTY_COEF=0.2`, `PHI_PENALTY_LOG_OFFSET=1` в `code/settings.py`.
- ✓ **R2**: Commit-step как отдельное действие — `Env.commit(text)`, `State.final_answer`, `CommitPromptBuilder` / `QACommitPromptBuilder`, обновлены rollout/batched_rollout/executor/batched_executor. `_extract_answer` удалён. Notebook'и (conference + nlp_qa) обновлены.
- ✓ **R4**: SPEC.md синхронизирована. Демо-скрипты (`demo_real_shapley_targets`, `demo_dreamer_trainer`, `demo_action_scenario_executor`, `manual_pipeline_check`) обновлены. Тесты прошли (193 passed, 4 skipped).