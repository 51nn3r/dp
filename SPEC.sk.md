# Špecifikácia: Shapley-Dreamer

## 0. Stav

Dokument fixuje architektúru projektu po dohodách z 2026-05-23. Nahrádza starú špecifikáciu z chatu a zastaraný `ARCHITECTURE.md`.

Kľúčové princípy:
1. Shapley je samostatný top-level modul (`code/shapley/`), nie súčasť Dreamer-a.
2. Shapley nespúšťa modely, prostredie ani scorer — len generuje scenarios a počíta hodnoty zo slovníka výsledkov.
3. Counterfactual rollouts vykonáva Dreamer-side executor cez reálne volania LLM a kópiu prostredia.
4. Hlavný konzument Shapley je RewardModel vnútri WorldModel-u.
5. OMI critic je klasický value/Q critic Dreamer-a, target = discounted return.
6. **Akcia agenta je len `cell_idx` (kategorická)**. Plan a result generuje LLM, ktoré je koncepčne **trénovateľnou súčasťou prostredia**. Actor má jednu hlavu — `cell_head`.
7. Actor sa trénuje v latent imagination cez WM, bez volaní reálneho prostredia. V imagination sa varíruje len `cell_idx`; plan/result latent sa berú z reálneho trace (frozen).
8. LLM sa trénuje samostatne na real trace cez CE + OMI signal (frozen OMI, differentiable forward).
9. WorldModel je Transformer-based (bez RNN), state = `cat([h_t, z_t])`, kde `h_t` sú memory tokens a `z_t` je observation-anchored latent. Tréning cez teacher forcing.
10. LatentSpace re-encoduje trace každý training step (parametre latent_space sa tiež trénujú, kešovať sa nedajú).
11. Component-level credit, MC/Hierarchical Shapley, stochastic categorical latents sú rozšírenia, nie MVP.

---

## 1. Matematický model a algoritmy

### 1.1. Úloha

Agent rieši vstupnú úlohu `x` (query) sériou reasoning-krokov cez štruktúrovanú textovú pamäť (cells). Po `T` krokoch prostredie vráti skalárnu odmenu `R(τ) = final_score`. Medziľahlé odmeny nie sú:

```
r_0 = r_1 = … = r_{T-1} = 0
r_T = final_score
```

Cieľ: premeniť sparse `final_score` na dense per-step contributions `φ[t]` cez real counterfactual Shapley a použiť `φ` ako signál pre tréning RewardModel-u, OMI critic-a a actor/LLM.

### 1.2. Pipeline

```
real rollout
  → EpisodeTrace
  → Computor.create_scenarios(steps=[0..T-1])
  → list[ActionScenario]
  → DreamerExecutor runs real counterfactual rollouts (copying env)
  → dict[scenario_id, score]
  → Computor.compute_shapley(scores)
  → torch.Tensor[T]  ← φ
  → RewardModel / OMI / Actor / LLM training
```

`φ[t]` je jediný credit-signal v celej pipeline. Žiadne obaly typu `ShapleyCreditTargets` nie sú.

### 1.3. Stav, akcia, EpisodeTrace

**Stav prostredia:**
```
state = (query, cells[0..C-1], step_idx, done, metadata)
```
Cells sú textová pamäť reasoning-procesu. Prostredie podporuje `snapshot()` a `restore(snapshot)` (deepcopy pre arithmetic env).

**Akcia agenta** je len `selected_cell_idx_t` (kategorická cez C buniek). Plan a result generuje LLM, ktoré je koncepčne **trénovateľnou súčasťou prostredia**:
```
plan_text_t            ← planner_LLM(planner_prompt(state_t))           [súčasť prostredia]
selected_cell_idx_t    ← Actor.select_cell(state_t, plan_latent_t)      [policy action]
result_text_t          ← result_LLM(result_prompt(...))                  [súčasť prostredia]
state_{t+1} = env.step(selected_cell_idx_t, result_text_t)              [true env]
```

Vnútri WorldModel-u „krok agenta“ zahŕňa všetky tri komponenty — pretože všetky tri ovplyvňujú nasledujúci state a reward. Z pohľadu policy gradient-u je akcia jedna (cell_idx).

**EpisodeTrace** ukladá pre každý krok: obsah buniek na vstupe, plan_text, selected_cell_idx, result_text, latent representation (`h_t`, `z_t`, plan_latent, cell_latent, result_latent). Na výstupe `final_state`, `final_score`, voliteľne `phi: Tensor[T]`.

### 1.4. ActionScenario a counterfactual value

Hráč Shapley v MVP je celý krok `t`. Scenario je opísaný maskou cez kroky:
```
S ⊆ {0..T-1}
t ∈ S  → krok sa reálne vykoná (planner + selector + result + env.step)
t ∉ S  → krok sa preskočí úplne (NIE no-op):
         modely sa nevolajú, env sa nemení, v trace nie je StepTrace
```

Counterfactual value:
```
τ_S = ExecuteScenario(x, S)         # real LLM calls, copy of env
V(S) = scorer.score_trace(τ_S)
```

Hraničné prípady:
- `V(∅)`: všetky kroky preskočené → prázdny trace → scorer vráti 0 (pre `ArithmeticScorer` je to „bez odpovede“).
- `V(N)`: score reálneho úplného rollout-u.

Stochastickosť LLM **akceptujeme**. `V(S)` pre jedno `S` môže kolísať medzi behmi. Preto je **prefix caching povinný v rámci jedného Shapley-cyklu** (pozri § 1.12), inak `V(S)` a `V(S∪{i})` nie sú kompatibilné.

### 1.5. Shapley contribution

Exact Shapley:
```
φ[i] = Σ_{S ⊆ N\{i}}  [|S|! (T − |S| − 1)! / T!] · (V(S ∪ {i}) − V(S))
```

Vlastnosť efektívnosti:
```
Σ_i φ[i] = V(N) − V(∅)
```

Aproximácie (MC, Hierarchical) — § 1.6.

### 1.6. AbstractShapleyComputor

API:
```python
ScenarioId = str

class AbstractShapleyComputor(ABC):
    _config: ComputorConfig          # contains wrappee if applicable
    _cache: dict                     # composite structure: which step groups
                                     # this Computor built and to whom it delegated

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
        # 1. restore composite from self._cache; raise on mismatch
        # 2. DP over the tree: phi at each inner-level node
        # 3. return tensor[len(top-level steps)]
```

Configs — wrappee sa drží v configu, nie ako samostatný argument:
```python
@dataclass
class ExactConfig:
    pass  # exact has no wrappee — it is a leaf

@dataclass
class MonteCarloConfig:
    n_samples: int
    wrappee: AbstractShapleyComputor | None = None

@dataclass
class HierarchicalConfig:
    groups_per_level: int
    wrappee: AbstractShapleyComputor | None = None
```

Kompozícia:
```python
mc = MonteCarloShapleyComputor(MonteCarloConfig(
    n_samples=64,
    wrappee=HierarchicalShapleyComputor(HierarchicalConfig(
        groups_per_level=2,
        wrappee=ExactShapleyComputor(ExactConfig()),
    )),
))
```

Sémantika:
- `ExactShapleyComputor._build_scenarios(steps)` — všetkých `2^|steps|` coalitions; `compute_shapley` — vzorec § 1.5.
- `MonteCarloShapleyComputor._build_scenarios(steps)` — k náhodných permutácií; `compute_shapley` priemeruje marginal contributions.
- `HierarchicalShapleyComputor._build_scenarios(steps)` — rozdelenie na `groups_per_level` disjunktných blokov; pre každý blok sa zavolá wrappee; na vrchnej úrovni sa phi bloku rozdistribuuje cez vlastnosť efektívnosti na phi hráčov vnútri bloku.

MVP: len `ExactShapleyComputor`, `T ≤ 4` → 16 coalitions. MC a Hierarchical sú rozšírenia (Fáza 8).

### 1.7. Latentný priestor

Parametre:
- `D` — depth (embedding dim po projection)
- `C` — počet cells
- `T_q, T_c, T_p, T_r` — output_steps pre query / cell / plan / result
- `T_h` — počet memory-tokenov (≈ T_q default)
- `T_z = T_q + C·T_c` — dĺžka observation-latentu

Tvary:
```
z_t ∈ [T_z, D]                       observation-anchored latent
h_t ∈ [T_h, D]                       deterministic memory tokens
state_t = cat([h_t, z_t]) ∈ [T_h + T_z, D]

plan_latent_t   ∈ [T_p, D]
cell_latent_t   ∈ [1, D]              one_hot(cell_idx) → Linear(C, D)
result_latent_t ∈ [T_r, D]
action_tokens_t = cat([plan_t, cell_t, result_t]) ∈ [T_p + 1 + T_r, D]
```

State a action sú samostatné tenzory. Žiadny cat action-u dovnútra state-u.

**Windowing.** Text premenlivej dĺžky → pevný počet latentných tokenov cez sliding windows. Pre každý typ textu vlastný `WindowConfig` s `output_steps`, `min_window_size`, `strategy`. Stratégie: uniform sliding (MVP), word boundary, sentence boundary, arithmetic-specific.

**Soft-token cesta LLM** (pre differentiable tréning):
```
LLM logits → top-k embeddings → SoftTokenLatentProjector → plan/result latent
```
Kompatibilná tvarovo s replay-cestou (`[T_p, D]` / `[T_r, D]`).

**Initial state:**
- `h_0` — `nn.Parameter(randn(T_h, D))`, spoločný pre všetky trace.
- `z_0 = LatentSpace.encode_state(s_0)`.

**Re-encode každý train_step.** Parametre `LatentSpace` (windowing projections, attention queries, cell-Linear) sa trénujú spolu s WM. Preto latenty NIE sú kešované v replay buffer-i — kódujú sa nanovo každý training step z raw textu. Je to drahšie, ale korektné (ako v Dreamer V3).

**Defaulty MVP-configu:**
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

WorldModel je Transformer-based. Žiadne RNN/GRU.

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
target: φ[t]   ← from Shapley
loss:   MSE(r̂_t, φ[t])
```
Reward sa číta pred transition, na `(state_t, a_t)`, ako vyžaduje § 3.2 / Dreamer-klasika.

**Continue head:**
```python
ĉ_t = ContinuePredictor(state_{t+1})
target: done flag
loss:   BCE(ĉ_t, done_t)
```

**Reconstructor (anchor):**
```python
z_t_padded ∈ [L_max, D]              ← pad z_t to fixed L_max
attn_mask  ∈ [L_max]                  ← 1 on real tokens
recon      = BERTLikeTransformer(z_t_padded, attn_mask) ∈ [L_max, E]
target     = LocalEmbeddingModel.embed(query + cells) → padded ∈ [L_max, E]
L_recon    = MSE(recon[mask], target[mask])
```
Rekonštruuje sa len z-časť. h nemá kotvu — učí sa voľne cez gradienty z reward/transition/continue/actor/OMI.

**Plný loss WorldModel-u:**
```
L_WM = λ_transition · MSE(z_{t+1}_pred, z_{t+1}_encoded)
     + λ_reward     · MSE(r̂_t, φ[t])
     + λ_continue   · BCE(ĉ_t, done_t)
     + λ_recon      · L_recon
```

`λ_transition` sa týka **len z-časti**; na h transition supervised loss nie je.

Stochastic categorical latents (Dreamer V3 RSSM) sú rozšírenie. MVP: deterministic z_t.

**Tréningový režim WM.** Používa sa **teacher forcing**: na každom kroku `t` WM dostáva reálne `(state_t, plan_t, cell_t, result_t)` z enkódovaného trace a predikuje `state_{t+1}` nezávisle. Chyba sa nehromadí medzi krokmi. Zjednodušuje to loss landscape a je to štandard pre Dreamer V3.

### 1.9. OMI critic (value/Q)

OMI je klasický value/Q critic Dreamer-a.

```python
V̂_t = OMICritic(state_t, plan_t, cell_t, result_t)
```

Target je discounted return cez φ-rewards:
```
G_t = Σ_{k=t}^{T-1} γ^{k-t} · φ[k]
γ   = 0.95
```

Loss:
```
L_OMI = MSE(V̂_t, G_t)
```

MVP: čistý MC return (cez plný trace v imagination). λ-return / TD(λ) je rozšírenie.

### 1.10. Actor a LLM

**Actor.** Jedna hlava — `cell_head`: categorical cez `C` buniek. Akcia je `cell_idx`.
```
cell_logits_t = Actor(state_t, plan_latent_t)    ∈ [C]
cell_idx_t    ~ Categorical(softmax(cell_logits_t))
```

V imagination actor produkuje len `cell_idx`. `plan_latent_t` a `result_latent_t` pre imaginovaný krok h **sa berú z reálneho trace**, na ktorom imagination odštartovala (frozen — netrénujú sa v tomto loop-e). Tak sa actor učí „pri rovnakých plánoch LLM vybrať lepšiu bunku“.

Loss actor-a — REINFORCE s baseline-om:
```
A_t       = G_t − V̂_t
L_actor   = -E[ A_t · log π(cell_idx_t | state_t, plan_latent_t) ] + α · entropy(π)
```

LLM v imagination **sa nevolá**. LLM = „trénovateľná súčasť prostredia“, učí sa samostatne.

**LLM** sa učí samostatne, na reálnom trace, s frozen OMI:
```
plan_soft   = LLM.forward_topk(planner_prompt, plan_target_tokens)
plan_latent = SoftTokenLatentProjector(plan_soft)
# same for result
omi_score   = OMICritic(state_t, plan_latent, cell_latent, result_latent)  # OMI frozen, forward differentiable
L_LLM       = ce_weight · CE - omi_weight · omi_score
```

Gradient tečie cez OMI do SoftTokenLatentProjector-a a XGBLoRA.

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

### 1.12. Shapley counterfactual beh

Trainer kopíruje prostredie a vykonáva scenarios s prefix cache.

```python
def execute_scenarios(query, scenarios, planner_llm, result_llm, actor, env, scorer):
    scores = {}
    cache  = {}     # key: tuple of step masks up to current → (env_snapshot, partial_trace)
    for scenario in scenarios:
        env_snap, partial = restore_or_init(cache, scenario.steps, env, query)
        for step_scn in remaining_steps(scenario, partial):
            key = mask_prefix(scenario, step_scn.step_idx)
            if step_scn.mask.is_all_disabled:
                continue
            # all_enabled (partial mask → NotImplementedError in MVP)
            plan   = planner_llm.generate(planner_prompt(env_state))
            cell   = actor.select_cell(...)
            result = result_llm.generate(result_prompt(...))
            env_state = env.step(cell, result)
            partial.append(StepTrace(...))
            cache[key] = (env.snapshot(), partial.copy())
        scores[scenario.scenario_id] = scorer.score_trace(partial)
    return scores
```

Cache je kľúčovaná postupnosťou masiek po aktuálny krok. Pre empty scenario (všetky kroky skipped) — `scorer.score_trace(empty_trace)` vracia 0.

### 1.13. Training step

```python
batch = ReplayBuffer.sample(N traces)

# 1. Shapley targets
for trace in batch:
    scenarios       = computor.create_scenarios(list(range(len(trace))))
    scores          = execute_scenarios(trace.query, scenarios, ...)   # copies env
    trace.phi       = computor.compute_shapley(scores)                  # tensor[T]

# 2. WorldModel train (on real traces)
for trace in batch:
    state_seq, action_seq = LatentSpace.encode_trace(trace, h_0)
    state_next_pred, r̂, ĉ = WM.unroll(state_seq, action_seq)
    L_WM = λ_t · MSE(state_next_pred.z_part, state_seq[1:].z_part)
         + λ_r · MSE(r̂, trace.phi)
         + λ_c · BCE(ĉ, done_seq)
         + λ_recon · LatentReconstructor.loss(state_seq.z_part, target_embeddings)
    backward + wm_opt.step()

# 3. Imagination + Actor/OMI (latent, no env)
for (trace, t_start) in sampled (trace, step) pairs from batch:
    state    = state_seq[t_start]                       # from encoded real trace
    imagined = []
    for h in 0..HORIZON-1:
        # plan/result are taken from real trace at absolute step (t_start + h)
        # (frozen — not trained in this loop)
        plan_h, result_h = trace.plan_latent[t_start + h], trace.result_latent[t_start + h]
        cell_logits      = Actor(state, plan_h)
        cell_idx         ~ Categorical(softmax(cell_logits))
        cell_latent      = LatentSpace.encode_cell(cell_idx)
        next_state       = WM.transition(state, plan_h, cell_latent, result_h)
        r̂                = WM.reward(state, plan_h, cell_latent, result_h)
        ĉ                = WM.continue_(next_state)
        imagined.append((state, plan_h, cell_idx, cell_latent, result_h, r̂, ĉ))
        state = next_state
    G_h = compute_mc_returns(imagined.r̂, imagined.ĉ, γ)   # discount with continue prob
    L_OMI   = MSE(OMI(state_h, plan_h, cell_latent_h, result_h), G_h)
    A_h     = G_h - V̂_h
    L_actor = -E[A_h · log π(cell_idx_h | state_h, plan_h)] + α · entropy(π)
    backward + opt.step() (separate optimizers for OMI and actor)

# 4. LLM/XGBLoRA train (on real traces, OMI frozen)
for trace in batch:
    plan_soft, plan_ce       = LLM.forward_topk(planner_prompt_t, plan_text_t)
    plan_latent_t            = SoftTokenLatentProjector(plan_soft)
    # same for result
    omi_score = OMICritic(state_t, plan_latent_t, cell_latent_t, result_latent_t)
    L_LLM = ce_weight · (plan_ce + result_ce) - omi_weight · omi_score
    backward + llm_opt.step()
```

Prostredie sa zúčastňuje **len** v kroku 1 (Shapley scenarios) a v inference (real rollout, pred batchom).

### 1.14. OMI input composition

```
plan_text   → SlidingWindow → plan_latent   ∈ [T_p, D]
cell_idx    → one_hot(C) → Linear(C, D)     → cell_latent ∈ [1, D]
result_text → SlidingWindow → result_latent ∈ [T_r, D]

action_tokens = cat([plan_latent, cell_latent, result_latent], dim=time) ∈ [T_p + 1 + T_r, D]
omi_input     = cat([h_t, z_t, action_tokens], dim=time)                  ∈ [T_h + T_z + T_p + 1 + T_r, D]

V̂ = OMICritic_Transformer(omi_input).pool() → scalar
```

Všade Transformer-bloky (multi-head attention + FFN). Bez RNN.

### 1.15. Component-level credit (future)

Rozšírenie: rozložiť `φ[t]` na príspevky jednotlivých komponentov `generate_plan` / `select_cell` / `generate_result`. Typ `ActionComponentMask` je pripravený na to; partial masks v MVP-executor-i hádžu `NotImplementedError`. MC/Hierarchical Computor-y to zjednodušujú (dá sa spraviť hierarchia step → components).

---

## 2. Kód

### 2.1. `code/shapley/`

Čistá Shapley-knižnica bez závislosti na Dreamer-i.

**`code/shapley/types.py`**
- `ActionComponent(StrEnum)` — `GENERATE_PLAN`, `SELECT_CELL`, `GENERATE_RESULT`. Pre budúci component-level.
- `ActionComponentMask` (frozen dataclass) — tri bool-y + `all_enabled()` / `all_disabled()` / `is_all_enabled` / `is_all_disabled`.
- `StepActionScenario` — `step_idx`, `mask`.
- `ActionScenario` — `scenario_id: str`, `query: str`, `steps: tuple[StepActionScenario, ...]`, `metadata: dict`.
- `ActionScenarioResult` — `scenario_id`, `score`, `metadata`. (Možno zbytočný — executor môže vracať `dict[scenario_id, float]` priamo. Rozhodnúť pri implementácii Fázy 2.)

`ShapleyCreditTargets` **sa odstraňuje** — viac sa nepoužíva.

**`code/shapley/computor.py`** (nový, nahrádza `model.py` a `hierarchical.py`)
- `ScenarioId = str`.
- `ComputorConfig` (base) a podtriedy `ExactConfig`, `MonteCarloConfig`, `HierarchicalConfig` (s `wrappee` poľom).
- `AbstractShapleyComputor(ABC)` — opísané v § 1.6.
- `ExactShapleyComputor` — MVP, plný enumeration.
- `MonteCarloShapleyComputor`, `HierarchicalShapleyComputor` — future (Fáza 8).

**`code/shapley/__init__.py`** — reexport verejného API.

Staré `model.py`, `hierarchical.py`, `shapley.py`, `permutations.py` **sa odstraňujú** alebo sa zlučujú do `computor.py` (staré `ExactShapley`/`MonteCarloShapley` boli model-agnostic funkcie, teraz sa stávajú metódami Computor-ov).

### 2.2. `code/dreamer/`

**`code/dreamer/env.py`**
- `State` (frozen dataclass) — query, cells, step_idx, done, metadata. `.replace(...)` pre clone-on-write.
- `Env` — gym-style: `reset(query) → State`, `step(cell_idx, result_text) → State`, `snapshot() → State`, `restore(snapshot)`. Snapshot — deepcopy pre arithmetic env.

**`code/dreamer/traces.py`**
- `StepTrace` (frozen) — obsah buniek na vstupe, `plan_text`, `selected_cell_idx`, `cell_logits`, `result_text`. Latenty sa v trace NEukladajú — kódujú sa každý train_step.
- `EpisodeTrace` (frozen) — `query`, `steps`, `final_state`, `final_score`, voliteľné `phi: torch.Tensor | None` pre Shapley-anotáciu. Metóda `.with_phi(phi) → EpisodeTrace`.

`CriticTargets` **sa odstraňuje** — viac sa nepoužíva.

**`code/dreamer/prompts.py`** — `PlannerPromptBuilder`, `ResultPromptBuilder`. Bez zmien.

**`code/dreamer/scoring.py`** — `Scorer(Protocol)`, `ArithmeticScorer`. Kontrakt: `score_trace(trace) → float` korektne spracuje prázdny trace (`steps == []`) a vráti 0.

**`code/dreamer/actor.py`**
- `Actor(nn.Module)` — jedna hlava `cell_head`: `forward(state_t, plan_latent_t) → cell_logits ∈ [C]`. Metóda `select_cell(state_t, plan_latent_t) → (cell_idx, cell_logits)` pre inference a rollout. Plan/result sa nepredikujú — prichádzajú z LLM ako „súčasť prostredia“.

**`code/dreamer/omi_critic.py`**
- `OMIInputComposer` — formuje `omi_input` podľa § 1.14.
- `OMICritic(nn.Module)` — Transformer → scalar `V̂`.

**`code/dreamer/world_model.py`**
- `LatentTransitionModel(nn.Module)` — Transformer encoder; prijíma `(state_t, plan_t, cell_t, result_t)`, vracia `state_{t+1}` = `cat([h_{t+1}, z_{t+1}])`.
- `RewardPredictor(nn.Module)` — na `(state_t, plan_t, cell_t, result_t) → scalar r̂_t`.
- `ContinuePredictor(nn.Module)` — na `state_{t+1} → continue logit`.
- `LatentReconstructor(nn.Module)` — BERT-like; pad-and-mask; rekonštruuje z-časť do embedding-priestoru (§ 1.8).
- `WorldModel(nn.Module)` — komponuje vyššie uvedené; metódy `transition`, `reward`, `continue_`, `reconstruct`, `forward` (plný krok), `unroll` (cez trace), `initial_h`.

**`code/dreamer/imagination.py`**
- `ImaginedStep` (frozen) — `state`, `plan_latent`, `cell_idx`, `cell_logits`, `cell_latent`, `result_latent`, `reward_hat`, `continue_prob`.
- `ImaginedTrajectory` (frozen) — list of steps + initial state.
- `ImaginationRunner` — `imagine(state_start, plan_latents_frozen, result_latents_frozen, actor, world_model, latent_space, horizon) → ImaginedTrajectory`. `plan_latents_frozen` a `result_latents_frozen` sa berú z real trace a podávajú sa ako fixované „outputs trénovateľného prostredia“.

**`code/dreamer/replay.py`**
- `ReplayBuffer` — deque, ukladá EpisodeTrace (len raw text + final_score, bez latentov). Sample by batch. Latenty sa re-kódujú každý training step (latent_space sa trénuje, kešovať nemožno).
- `TraceReplayer` — `encode(trace, latent_space) → trace_with_latents` sa volá na každom training step-e z `DreamerTrainer.train_step`.
- `ReplayBatch` (frozen) — zoznam trace-ov s latent a `phi: torch.Tensor`.

**`code/dreamer/rollout.py`** — `DreamerRolloutRunner.run(query) → EpisodeTrace`. Reálny rollout podľa § 1.11.

**`code/dreamer/action_scenario_executor.py`** (Fáza 2)
- `SequentialActionScenarioExecutor` — § 1.12. Závislosti: env, planner_qa_model, result_qa_model, actor, prompt_builders, scorer. Metódy: `execute(scenarios) → dict[ScenarioId, float]`, `execute_one`, interné `_generate_plan`, `_select_cell`, `_generate_result`, `_extract_answer`. Prefix cache vnútri `execute`.
- (Future) `PrefixCachingActionScenarioExecutor`, `BatchedActionScenarioExecutor` — optimizácie.

**`code/dreamer/real_shapley_targets.py`** (Fáza 3)
- `RealCounterfactualShapleyTargetBuilder(computor, executor)` — `build(trace) → torch.Tensor`.

**`code/dreamer/training.py`**
- `WorldModelTrainer` — `train_step(trace_batch_with_phi)`; loss podľa § 1.8.
- `ImaginationActorCriticTrainer` — `train_step(state_batch)`; imagination → OMI loss + actor loss.
- `LLMTrainer` — `train_step(trace_batch)`; CE + OMI score, OMI frozen.
- `DreamerTrainer` — orchestruje: sample → shapley → WM → imagination AC → LLM.

`dreamer/shapley_targets.py` so starým `ShapleyTargetBuilder`/`StepValueFunction` **sa odstraňuje**.

**`code/dreamer/llm_training.py`** — môže splynúť s `training.LLMTrainer` alebo zostať samostatným modulom pre `LLMTraceGradientTrainer`-logiku.

**`code/dreamer/model_factory.py`**
- `DreamerComponents` (frozen) — env, latent_space, actor, world_model, omi_critic, planner_llm, result_llm, scorer, prompts.
- `DreamerModelFactory.build(config) → DreamerComponents`.

**`code/dreamer/objectives.py`** — `LossWeights`, agregátor `DreamerLosses.compute_total_loss(**parts)`.

**`code/dreamer/__init__.py`** — verejné API (teraz prázdne).

### 2.3. `code/dreamer/latent/`

**`code/dreamer/latent/base.py`**
- `LatentSpec` (frozen) — `T_q`, `T_c`, `T_p`, `T_r`, `T_h`, `C`, `D`, `num_item_types`, `embedding_dim`.
- `LatentState` — `h_t`, `z_t`, voliteľne cell-rozdelenie z.
- `LatentStep` — `state_before`, action latents, `state_after`.
- `LatentTrace` — zoznam `LatentStep`-ov.
- `StateReconstruction` — pair (recon, target, mask) pre loss.
- `LatentSpace(nn.Module)` — `encode_state(state) → z_t`, `encode_plan(text) → plan_latent`, `encode_result(text) → result_latent`, `encode_cell(idx) → cell_latent`, `encode_trace(trace, h_0) → LatentTrace`, `initial_h()`.

**`code/dreamer/latent/windowing.py`**
- `WindowConfig` (frozen) — output_steps, min_window_size, max_length, strategy.
- `WindowSelectionStrategy(Protocol)` + implementácie: `SlidingWindowStrategy` (MVP, uniform), `WordBoundaryStrategy`, `SentenceBoundaryStrategy`, `ArithmeticWindowStrategy`.
- `WindowedTextEncoder(nn.Module)` — embeddings → windows → attention aggregation → fixed `[output_steps, D]`.

Mená sú aktualizované podľa špeky (staré `WindowSpec`/`WindowedItemEncoder`/`UniformWindowStrategy` premenovať).

**`code/dreamer/latent/attention.py`** — `AttentionBlock`, `AttentionStack`, `AttentionPooler`. Bez štruktúrnych zmien.

**`code/dreamer/latent/factory.py`** — `LatentSpaceFactory.build(config) → LatentSpace`. Podporuje len `type: hybrid_attention` v MVP.

**`code/dreamer/latent/features.py`** — `ArithmeticFeatureExtractor`, `SequenceItemBuilder`. Bez štruktúrnych zmien.

**`code/dreamer/latent/item_types.py`** — konštanty `QUERY`/`CELL`/`PLAN`/`RESULT`/`PAD`.

**`code/dreamer/llm_latent.py`** — `SoftTokenLatentProjector`. Bez štruktúrnych zmien.

### 2.4. `code/nn/`

**`code/nn/providers/local/local_model_loader.py`** — `LocalModelLoader`. Bez zmien.

**`code/nn/providers/local/local_qa_model.py`** — `LocalQAModel`: `answer`, `generate`, `forward_topk_embeddings`. Bez štruktúrnych zmien. Budúce: batched `generate` pre `BatchedActionScenarioExecutor`.

**`code/nn/providers/local/local_embedding_model.py`** — `LocalEmbeddingModel` s `output_hidden_states=True`. Funguje aj s `AutoModel`, aj s `AutoModelForCausalLM`.

**`code/nn/patching/xgb_lora_patcher.py`** — `XGBLoRAPatcher`, `XGBLoRAConfig`, `XGBLoRALinear`. Bez štruktúrnych zmien. (V koreni `bp/gm/lora` leží „skutočný“ XGBLoRA z tézy; lokálna zjednodušená verzia v `nn/patching` je pre Colab.)

---

## 3. Plán implementácie z aktuálneho stavu

Stav k 2026-05-23: Fáza 1 (stará dekompozícia cez `HierarchicalShapleyModel` / `ShapleyModel`) je hotová, ale vyžaduje prerobenie na nové API z § 2.1. WorldModel/training/replay sú napísané pod starý model reward-u (sparse + model-based ShapleyTargetBuilder), treba prepísať.

### Fáza 0. Cleanup starého kódu

- Odstrániť `code/dreamer/shapley_targets.py` (starý `ShapleyTargetBuilder`, `StepValueFunction`, `BaseValueFunction`).
- Odstrániť `CriticTargets` z `code/dreamer/traces.py`.
- Odstrániť `ShapleyCreditTargets` z `code/shapley/types.py`.
- V `tests/test_smoke.py`, `tests/test_integration_dreamer.py`, `tests/test_integration_full_llm_pipeline.py`, `scripts/manual_pipeline_check.py` — odviazať od starého ShapleyTargetBuilder-u (dočasne zakomentovať; prepíšu sa vo Fázach 4–7).
- Odstrániť `code/shapley/permutations.py`, `code/shapley/shapley.py` (staré ExactShapley/MC) — funkcionalita prechádza do Computor-ov.

### Fáza 1. Shapley API pod nový kontrakt

- V `code/shapley/types.py`: ponechať `ActionComponent`, `ActionComponentMask`, `StepActionScenario`, `ActionScenario`. `ActionScenarioResult` — rozhodnúť na mieste, buď ponechať, alebo nahradiť `dict[ScenarioId, float]` v API.
- Nahradiť `code/shapley/model.py` + `code/shapley/hierarchical.py` súborom `code/shapley/computor.py`:
  - `ScenarioId` alias.
  - `ComputorConfig`, `ExactConfig`, `MonteCarloConfig`, `HierarchicalConfig` (s `wrappee` poľom).
  - `AbstractShapleyComputor(ABC)` s `create_scenarios` / `_build_scenarios` / `compute_shapley` / `_cache`.
  - `ExactShapleyComputor` (MVP).
  - `MonteCarloShapleyComputor`, `HierarchicalShapleyComputor` — stuby, hádžu `NotImplementedError` (implementácia — Fáza 8).
- Aktualizovať `code/shapley/__init__.py`.
- Prepísať `tests/test_shapley_scenarios.py` pod nové API.
- Prepísať `scripts/demo_hierarchical_shapley.py`.

### Fáza 2. Executor

- Pridať `Env.snapshot()` / `restore(snapshot)` do `code/dreamer/env.py`.
- Vytvoriť `code/dreamer/action_scenario_executor.py` so `SequentialActionScenarioExecutor` podľa § 1.12 + prefix cache.
- Sémantika:
  - `all_enabled` krok — reálne sa vykoná.
  - `all_disabled` — skip, bez volaní modelov a env.step.
  - Partial mask → `NotImplementedError`.
  - Empty scenario — `scorer.score_trace(empty_trace)` → 0.
- Zabezpečiť, že `ArithmeticScorer` korektne spracuje prázdny trace.

### Fáza 3. Real Shapley target builder

- `code/dreamer/real_shapley_targets.py`: `RealCounterfactualShapleyTargetBuilder(computor, executor)` s `.build(trace) → torch.Tensor[T]`.

### Fáza 4. WorldModel s (h_t, z_t) a Shapley reward

- Prepísať `code/dreamer/world_model.py`:
  - `LatentTransitionModel` — Transformer encoder, na vstup `cat([h_t, z_t, plan_t, cell_t, result_t])`, na výstup `cat([h_{t+1}, z_{t+1}])`.
  - `RewardPredictor` — signatúra `(state_t, plan_t, cell_t, result_t) → r̂_t`, target = `φ[t]`.
  - `ContinuePredictor` — na `state_{t+1}`.
  - `LatentReconstructor` — BERT-like.
  - `WorldModel.transition`, `WorldModel.reward`, `WorldModel.continue_`, `WorldModel.reconstruct`, `WorldModel.unroll`, `WorldModel.initial_h`.
- V `code/dreamer/latent/base.py`: pridať `T_h` do `LatentSpec`, `initial_h` do `LatentSpace`.
- Aktualizovať `code/dreamer/training.py:WorldModelTrainer.train_step` — konzumovať `trace.phi`, nie `trace.final_score`.

### Fáza 5. Imagination + OMI + Actor

- Prepísať `code/dreamer/actor.py`: jedna hlava `cell_head`; `Actor.forward(state, plan_latent) → cell_logits`; metóda `select_cell`.
- Prepísať `code/dreamer/imagination.py`: `ImaginedStep` (state, plan_latent_frozen, cell_idx, cell_latent, result_latent_frozen, r̂, ĉ); `ImaginationRunner.imagine(state_start, plan_latents_frozen, result_latents_frozen, actor, world_model, latent_space, horizon)`.
- Prepísať `code/dreamer/omi_critic.py`: target = MC discounted return `G_t` s continue-discount.
- V `code/dreamer/training.py` vytvoriť `ImaginationActorCriticTrainer` (nahrádza starý `ActorCriticTrainer`):
  - Sample `(trace, t_start)` páry z batch-u.
  - Imagine HORIZON krokov: actor vyberá cell, WM robí transition, plan/result sa berú z real trace na absolútnych krokoch `[t_start, t_start+1, …]`.
  - Compute `G_h = Σ (γ · ĉ_h→k)^{k−h} · r̂_k`.
  - `L_OMI = MSE(V̂(state_h, plan_h, cell_latent_h, result_h), G_h)`.
  - `L_actor = -E[A_h · log π(cell_idx_h | state_h, plan_h)] + α · entropy`.

### Fáza 6. DreamerTrainer orchestration

- Prepísať `code/dreamer/training.py:DreamerTrainer.train_step`:
  1. Sample N traces z replay buffer-a.
  2. Pre každý trace: `scenarios = computor.create_scenarios(...)`, `scores = executor.execute(...)`, `trace.phi = computor.compute_shapley(scores)`.
  3. `WorldModelTrainer.train_step(batch_with_phi)`.
  4. `ImaginationActorCriticTrainer.train_step(batch)` — sample latent starts, imagine, OMI + actor loss.
  5. `LLMTrainer.train_step(batch)` — CE + OMI signal s frozen OMI.
- Rozhodnúť, kde žije `trace.phi`: buď ako pole `EpisodeTrace`, alebo paralelný `dict[trace_id → phi]` vnútri `DreamerTrainer.train_step`. Default — pole trace-u (mutable atribút alebo nový „PhiAnnotated“ wrapper).

### Fáza 7. Notebook a experimenty

- V `notebooks/colab_experiment.ipynb`:
  - Odstrániť `fake_shapley` a starý `ShapleyTargetBuilder`.
  - Importovať `ExactShapleyComputor`, `SequentialActionScenarioExecutor`, `RealCounterfactualShapleyTargetBuilder`.
  - `MAX_ENV_STEPS = 4` (norma).
- Prepísať `scripts/manual_pipeline_check.py` na novú cestu.
- Aktualizovať logovanie: scenario count, scenario execution time, mean scenario score, φ mean/std, WM reward loss, OMI loss, actor loss, LLM CE loss, OMI score, lora_grad_norm, validation accuracy.

### Fáza 8. Rozšírenia (po MVP)

- `MonteCarloShapleyComputor` — implementácia sampling-u.
- `HierarchicalShapleyComputor` — implementácia blokovej dekompozície.
- Component-level credit (partial `ActionComponentMask`).
- `PrefixCachingActionScenarioExecutor` (ak prefix cache v Sequential nebude stačiť), `BatchedActionScenarioExecutor`.
- Stochastic categorical latents v z_t (Dreamer V3 RSSM).
- λ-return / TD(λ) target pre OMI.
- Token-level Shapley (spomína sa v `ARCHITECTURE.md`).
- Batched `generate` v `LocalQAModel`.
