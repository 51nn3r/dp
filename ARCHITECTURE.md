# Dreamer + Double Shapley

Архитектура для конференции (deadline 2026-05-25). Полный rewrite текущего `code/shapley_dreamer/`.

## Компоненты

- `state` — поле с текущим запросом (input prompt + промежуточные результаты)
- `cells` — внешняя память, набор ячеек фиксированного размера; LLM пишет результаты execute-фазы в выбранную ячейку
- `LLM_θ` — один общий LM для plan-mode и execute-mode. Base-веса заморожены, обучаемая часть — XGBLoRA-обёртка из `bp/gm/lora` (`LoRA_SVD` / `LoRA_SVD_Zero` + enable-стратегия выбора подмножества адаптеров на шаг)
- `actor` — выбор ячейки, вход `(state, plan_emb)`, выход — категориальное распределение размера `N_cells`
- `actor_critic` — вектор `[depth]` из `(state, plan_emb, cell)`
- `plan_critic` — матрица `[T_plan, depth]` из последовательности soft-embedding'ов `s^plan`
- `result_critic` — матрица `[T_result, depth]` из последовательности `s^result`
- `omi_critic` — attention поверх конката `[actor_emb, plan_seq, result_seq]`, выход — скаляр `r̂_t`
- `V(state)` — value-head для bootstrap (стандартный Dreamer-критик, λ-target)
- `world_model` — RSSM (DreamerV3) или compact-вариант; используется для counterfactual rollouts при подсчёте Shapley

Все «нижние» критики (`actor_critic`, `plan_critic`, `result_critic`) — это `[..., depth]`-тензоры. `omi_critic` агрегирует их в скаляр `r̂_t` через attention; те же attention-веса распределяют Shapley-таргет обратно на компоненты.

## Continuous-сигнал из LLM

На каждом шаге генерации токена LLM выдаёт распределение `p(v | context)`. Извлекаем две вещи:

- `c_t = argmax(logits)` — дискретный токен, идёт автогрессивно в LLM на следующий шаг
- `s_t = Σ_{v: p(v) > k} p(v) · emb(v)` — soft-embedding, попадает в `s^plan` / `s^result` и подаётся критикам

`c` нужен для текстового pipeline (запись в ячейку, отображение). `s` — для дифференцируемого пути в `LLM_θ`: градиент от Shapley-таргетов уходит через `s_t` в LoRA-адаптеры (база остаётся frozen). Это и есть «обучение LLM через Shapley» — то, ради чего собрана вся декомпозиция.

## Forward-цикл одного шага

1. `[state, cells]` → LLM в plan-mode → `(c_1..c_{L_plan})` и `s^plan = (s_1..s_{L_plan})`
2. `[state, cells, plan_text]` → actor → `cell ~ π(·)`
3. `[state, cells, plan_text, cell]` → LLM в execute-mode → `(c, s^result)`; дискретный текст пишется в выбранную ячейку
4. Обновлённый `state`, переход к следующему шагу

## Обучение критиков

После каждого rollout'а:

1. Запоминаем по эпизоду `(state_t, plan_t, cell_t, result_t, s^plan_t, s^result_t, actor_dist_t)` для `t = 1..T`
2. **Step-level Shapley.** `φ_t` для шагов через counterfactual rollouts в `world_model`. Аппроксимация — ~10 MC-перестановок порядка шагов
3. **Component-level Shapley.** Внутри каждого шага `t` action разбивается на `(plan, cell, result)`. `2^3 = 8` подмножеств — exact Shapley: `φ_t^plan`, `φ_t^cell`, `φ_t^result`. Эффективность: `φ_t^plan + φ_t^cell + φ_t^result = φ_t`
4. **Token-level Shapley.** Внутри `plan` и `result` — ~10 MC-перестановок последовательностей `s^plan` / `s^result`, считаем `φ_per_token_group`
5. **Лосс.** `loss = MSE(omi_critic(actor_emb, plan_seq, result_seq), φ_t)`. Attention-веса omi-критика распределяют ошибку на три нижних критика с соответствующими таргетами (`φ_t^{plan|cell|result}`). Per-token таргеты подаются на `plan_critic` / `result_critic` по соответствующим timestep'ам
6. **Backward.** Градиент идёт: через `actor_dist` — в `actor`; в параметры всех критиков; через `s^plan` / `s^result` в `LLM_θ` — конкретно в LoRA-параметры (база frozen). Обновляются только те адаптеры, которые enable-стратегия включила на данный шаг

## Обучение actor и V

- `V(state)` учится bootstrap'ом: `V(state_t) ≈ r̂_t + γ V(state_{t+1})`, где `r̂_t` — выход omi_critic
- actor: policy gradient на advantage `A_t = G_t^λ − V(state_t)`. Так как `N_cells` мал, ожидание по действию берётся exact (а не sample-estimate)

## Baseline и положение в линейке экспериментов

- **V-bootstrap Dreamer** — make-or-break baseline. Та же `world_model`, тот же actor, но без Shapley: `r̂_t` = терминальная награда, размазанная стандартным λ-bootstrap. Это базовая точка, относительно которой меряется выигрыш Shapley на long-chain terminal-reward задачах
- Vanilla terminal-R Dreamer (текущая реализация) — отдельный нижний baseline; в честной таблице Dreamer считается V-bootstrap'ом

## Защита от gaming

Soft embedding `s_t` лежит в convex hull словаря — LLM не может произвольно уйти за пределы distribution. Дополнительно держим KL-anchor `KL(LoRA-LM ‖ base-LM)` к замороженной базе, чтобы LoRA-обновления через Shapley не уводили policy в дегенеративные режимы (повтор токенов, бессмысленные планы с высокой attention-массой).

## Незафиксированные гиперпараметры

Зафиксировать до старта кода:

- `depth` (единое число для всех критиков, кандидаты — 64 или 128)
- `k` или top-K для soft-embedding (порог `p = 0.05` либо фикс top-20)
- `N_cells`, `max T_episode`, `max L_plan`, `max L_result`
- `world_model`: остаёмся на текущем compact, либо апгрейд до DreamerV3 RSSM
- число MC-перестановок для step- и token-level Shapley (стартовое — 10)
- LoRA: тип (`LoRA_SVD` vs `LoRA_SVD_Zero`), rank, список target-модулей в LM (q/k/v/o, MLP), init-стратегия
- enable-стратегия: одна из `LoraEnableAll`, `WeightedSubset`, `GuaranteedUnderusedSubset`; доля включённых адаптеров на шаг
- KL-anchor: коэффициент `β` и форма (forward vs reverse KL)

## Что блокирует и чем рискуем

- Блокирует issues `#2` (эксперименты) и `#3` (paper)
- Главный риск к 2026-05-25: token-level Shapley × WM rollouts по стоимости. План Б — оставить step + component, token-level задвинуть в future work, если не успеваем
