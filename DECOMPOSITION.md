# DECOMPOSITION — the task in named parts, before any code

## 1. The subproblems

The task—*given the shop, obtain an ordering policy by each of three routes (order-up-to sweep, value iteration, Q-learning), score all three by one rule, see what changes when one condition of the shop changes, and recommend one route in writing*—breaks into seven named subproblems:

| ID | Subproblem | Responsibility |
|---|---|---|
| **S1** | **Shop Specification & Interfaces** | Defines the single-product shop parameters (capacity, prices, costs, optional delivery fee, demand distribution, starting stock, episode horizon), enforces legal orders (`0 <= order <= capacity - stock`), and exposes two separated views of the same shop: a black-box daily simulator and the exact transition/reward tables `(P, R)`. |
| **S2** | **Order-Up-To Policy Sweep** | Evaluates every deterministic order-up-to rule (`level = 0..capacity`) via Monte Carlo rollouts on the simulator with shared episode seeds, returning the level with the highest sample mean discounted return and its sample cost. |
| **S3** | **Value Iteration Planner** | Computes the exact infinite-horizon optimal policy from the transition table `P`, expected reward table `R`, legality mask, and discount factor `gamma < 1` by repeating the Bellman optimality backup until state values converge within tolerance `tol`. |
| **S4** | **Tabular Q-Learning Learner** | Learns an ordering policy purely from `n_steps` simulated days of experience (without access to `P` or `R`) using ε-greedy legal action selection, off-policy TD(0) updates with a per-pair decaying step size, and bootstrapping across calendar truncations. |
| **S5** | **Common Exact Policy Evaluator** | Computes one noise-free score for any legal policy—its exact expected infinite-horizon discounted return from `start_stock`—and expresses every route's loss as regret in tenge relative to the exact optimum from S3. |
| **S6** | **Controlled Experiment & Sensitivity Runner** | Runs S2, S3, and S4 under identical `(shop, gamma, scoring rule, seeds)` across the baseline shop (`order_fixed_cost = 0`), a modified shop with a chosen delivery fee (`order_fixed_cost = K > 0`), and matched day-budget sweeps (`1,000` to `100,000` days), saving aggregated statistics and costs to `results.json`. |
| **S7** | **Recommendation & Decision Analysis** | Combines S6's measured regrets, spreads, and costs with the underlying computational principles and information requirements of S2–S4 to recommend a route for a specific manager, identify reversal conditions, and state the limits of the comparison in `JUSTIFICATION.md`. |

### Completeness and non-overlap check

A reader can verify completeness by mapping every clause of the task statement to exactly one region of the decomposition:
- *"Given the shop"* → **S1**
- *"obtain an ordering policy by each of three routes (order-up-to sweep, value iteration, Q-learning)"* → **S2, S3, S4**
- *"score all three by one rule"* → **S5**
- *"see what changes when one condition of the shop changes"* (plus budget sensitivity) → **S6**
- *"recommend one route in writing"* → **S7**

No two subproblems overlap in role or output: S1 defines the environment and exact dynamics without searching for policies; S2–S4 each produce a candidate policy from mutually distinct information interfaces without aggregating cross-seed tables; S5 only evaluates given policies without modifying or selecting them; S6 orchestrates seeds, conditions, and budgets without redefining solver math or evaluation math; and S7 interprets recorded numbers without altering experiments.

### Why this set was not collapsed further

A smaller four-part set (Shop, Policy Solver, Evaluator/Experiment, Write-up) would still cover the task in name, but keeping **S2, S3, and S4** apart is essential because the central question of the lab is comparing routes with incompatible information contracts (episodic rollouts vs. exact `(P, R)` model vs. step-by-step online samples). Keeping **S5** separate from **S2–S4** ensures that a route's internal objective (such as S2's finite-horizon Monte Carlo return or S4's noisy Q-table) is never confused with the common exact scoring rule. Keeping **S6** separate from **S7** isolates reproducible numerical computation (`results.json`) from domain interpretation and manager-specific trade-offs (`JUSTIFICATION.md`).

---

## 2. Inputs, outputs and data flow

### Interface specification

Let $N = \text{capacity} + 1$ be both `n_states` (morning stock $s \in \{0,\dots,\text{capacity}\}$) and `n_actions` (order size $a \in \{0,\dots,\text{capacity}\}$).

| Subproblem | Inputs (name, type, shape) | Outputs (name, type, shape) | Invalid-input / failure handling |
|---|---|---|---|
| **S1: Shop Specification & Interfaces** | `params: ShopParams` (`capacity: int`, `price/unit_cost/holding_cost/shortage_cost/order_fixed_cost: int`, `demand_probs: tuple[float, ...]`, `start_stock: int`, `horizon: int`) | `env: InventoryEnv` (black-box `reset`/`step`), `mask: ndarray[bool]` `(N, N)`, `P: ndarray[float]` `(N, N, N)` with `P[a, s, s']`, `R: ndarray[float]` `(N, N)` | Rejects `capacity < 1`, `horizon < 1`, `start_stock` outside `[0, capacity]`, any negative price/cost/fee, or `demand_probs` negative / not summing to `1` (`ValueError`). `env.step` raises `RuntimeError` before `reset()` or after truncation, and `ValueError` for illegal orders (`order > capacity - stock`). |
| **S2: Order-Up-To Sweep** | `params: ShopParams` (via `env`), `gamma: float` in `[0, 1]`, `n_episodes: int >= 2`, `seed: int` | `result: StrategyResult` containing `policy: TablePolicy` (`probs: ndarray[float]` `(N, N)`), `env_steps: int` (`N * n_episodes * horizon`), `backups: int` (`0`), `seconds: float`, `detail: str` (picked level) | Raises `ValueError` if `n_episodes < 2` or `gamma` is outside `[0, 1]`. Because Monte Carlo returns are noisy, S2 may pick a slightly suboptimal level when two levels have close returns; it still returns a legal `TablePolicy`, and S5 exposes the resulting regret. |
| **S3: Value Iteration Planner** | `P: ndarray[float]` `(N, N, N)`, `R: ndarray[float]` `(N, N)`, `mask: ndarray[bool]` `(N, N)`, `gamma: float` in `[0, 1)`, `backup: BackupFn`, `tol: float > 0`, `max_sweeps: int >= 1` | `result: StrategyResult` containing optimal `policy: TablePolicy` `(N, N)`, `env_steps: int` (`0`), `backups: int` (`sweeps * mask.sum()`), `seconds: float`, `detail: str` (sweep count) | Raises `ValueError` if `gamma` is not in `[0, 1)`, if `backup` returns shape `!= (N, N)`, or if any legal entry of `Q` is `NaN`/`inf`. Raises `RuntimeError` if $\max_s |V_{\text{new}}(s) - V(s)| \ge \text{tol}$ after `max_sweeps`. Illegal entries are masked to `-inf` before greedy extraction, preventing illegal policies. |
| **S4: Tabular Q-Learning** | `env: InventoryEnv`, `mask: ndarray[bool]` `(N, N)`, `gamma: float` in `[0, 1)`, `n_steps: int >= 1`, `seed: int`, `choose_action: ChooseFn`, `update: UpdateFn`, `alpha: float > 0`, `alpha_half_life: float > 0`, `epsilon: float` in `[0, 1]` | `result: StrategyResult` containing learned greedy `policy: TablePolicy` `(N, N)`, `env_steps: int` (`n_steps`), `backups: int` (`n_steps`), `seconds: float`, `detail: str` (hyperparameters) | Raises `ValueError` if `gamma` is not in `[0, 1)` or `alpha_half_life <= 0`. Illegal entries are set to `-inf` and guarded by `mask`; if `choose_action` still emits an illegal order, `env.step` fails immediately with `ValueError`. If `n_steps` is too small for convergence, S4 still returns a legal greedy policy whose shortfall is measured by S5 rather than hidden. |
| **S5: Common Exact Evaluator** | `P: ndarray[float]` `(N, N, N)`, `R: ndarray[float]` `(N, N)`, `start_stock: int`, `policy: TablePolicy` `(N, N)`, `gamma: float` in `[0, 1)`, optional `optimum: float` | `score: float` ($V^\pi(s_0)$ in tenge) and `regret: float` ($V^*(s_0) - V^\pi(s_0)$ in tenge) | `TablePolicy` rejects non-square tables, negative entries, rows not summing to `1`, or nonzero probability on illegal orders (`ValueError`). Rejects `gamma >= 1` (`ValueError`), guaranteeing that $I - \gamma P_\pi$ is strictly diagonally dominant and invertible. |
| **S6: Experiment & Sensitivity Runner** | `base_params: ShopParams` (`fee = 0`), `fee_grid: list[int]`, chosen `fee_K: int > 0`, `gamma: float`, `seeds: tuple[int, ...]` (`len >= 2`), `sweep_episodes: int`, `q_steps: int`, `budget_grid: list[int]`, solver functions from S2–S4, evaluator S5 | `Comparison` tables for baseline, fee `K`, and budget grid; serialized `results.json` (`dict` containing parameters, per-route `score_mean/sd/min/max`, `regret_mean`, `env_steps`, `backups`, `seconds_per_run`, policy summaries) | Raises `ValueError` if fewer than two seeds are provided (no spread can be computed) or if `K <= 0` / invalid budgets are passed. Before writing `results.json`, checks for missing experiment entries and reports any gaps rather than silently omitting them. |
| **S7: Recommendation & Analysis** | `results.json` (plus notebook printed outputs), solver principles and assumptions from S1–S5 | `JUSTIFICATION.md` (recommendation tied to a manager profile, comparison evidence, reversal conditions, limits, AI-use declaration) | If a measured difference between two routes is smaller than the cross-seed spread (`sd`), S7 treats that gap as inconclusive rather than claiming a winner; missing numbers must never be fabricated or copied from another run. |

### Data flow

```text
ShopParams (fee = 0, fee = K > 0)
        │
        ▼
  [ S1: Shop Spec & Interfaces ]
     ├──► env (black-box daily simulator) + mask
     │       ├──► [ S2: Order-Up-To Sweep ] ──► policy_sweep, env_steps, sec ──┐
     │       └──► [ S4: Q-Learning ]          ──► policy_q, env_steps, backups ┼──► [ S5: Exact Evaluator ]
     └──► (P, R) exact model + mask                                            │       (uses P, R, gamma)
             ├──► [ S3: Value Iteration ]     ──► policy_vi (V*), backups ─────┘            │
             └──────────────────────────────────────────────────────────────►───────────────┘
                                                                                            │
                                                        score, regret = V* - score per seed ▼
                                                [ S6: Experiment & Sensitivity Runner ] ──► results.json
                                                  (baseline, fee sweep + chosen K, budget grid)
                                                                                            │
                                                                                            ▼
                                                [ S7: Recommendation & Decision Analysis ] ──► JUSTIFICATION.md
```

Execution order:
1. **S1** validates `ShopParams` and builds `env`, `mask`, `P`, and `R`.
2. **S3** runs once deterministically on `(P, R, mask, gamma)` and passes `policy_vi` to **S5** to establish the exact optimum $V^*(s_0)$.
3. For each seed in `seeds`, **S2** and **S4** run independently on `env` (never reading `P` or `R`) and pass their resulting policies to **S5** to obtain exact scores and regrets $V^*(s_0) - V^\pi(s_0)$.
4. **S6** repeats steps 1–3 for `order_fixed_cost = 0`, for the chosen delivery fee `K > 0`, and across the matched day-budget grid (`1,000`–`100,000` days), writing all verified metrics to `results.json`.
5. **S7** reads `results.json` and the exact run logs to produce the justified recommendation in `JUSTIFICATION.md`.

Because each interface fixes array shapes, types, and failure modes, a developer could implement any single subproblem (for example, S3's Bellman backup or S4's ε-greedy choice and TD update) from this specification alone without reading the internal code of the other subproblems.

---

## 3. Constraints, assumptions and the reason for the split

### Constraints by subproblem

- **Information isolation (S2, S3, S4):** S3 is the *only* solver permitted to read the transition tensor `P` and expected reward table `R`. S2 and S4 may interact only with the black-box simulator `env` and `mask`; passing `P` or `R` to S2 or S4 would break the distinction between model-based planning and sample-based / model-free methods.
- **Action legality (S1–S5):** Every action chosen during training/simulation and every action prescribed by a returned policy must satisfy `0 <= order <= capacity - stock`.
- **Fairness / identical experimental conditions (S5, S6):** All three routes must be scored by the same exact infinite-horizon scoring rule (`horizon=None`, `gamma = 0.95`, starting from `start_stock = 5`), on the same shop parameters, and the two stochastic routes (S2 and S4) must be repeated over the exact same set of ten seeds.
- **No external dependencies or fabricated evidence (S1–S7):** Code uses NumPy only (no GPU, no external API). Every number cited in S7 must come directly from S6's executed notebook outputs and `results.json`.
- **Truncation semantics (S1, S4):** Reaching `horizon = 100` days ends an episode by calendar truncation (`truncated = True`, `terminated = False`), not termination; S4 must still bootstrap from `max_{a'} Q(next_state, a')` on day 100.

### Assumptions and where each matters

1. **Finite, stationary Markov dynamics with zero lead time and lost sales** (matters to **S1, S3, S4, S5**): Morning stock `s` is a complete Markov state; orders arrive immediately before daily demand; unmet demand is lost rather than backlogged; prices, costs, and `demand_probs` do not drift over time.
2. **Exact `(P, R)` availability for planning and evaluation** (matters to **S3, S5**): We can construct exact `(P, R)` tables from known `demand_probs` so S3 can compute the exact optimum and S5 can score policies without simulation noise.
3. **Single scalar objective** (matters to **S5, S6, S7**): Policy quality is fully captured by expected infinite-horizon discounted profit from `start_stock = 5` at `gamma = 0.95`, ignoring risk aversion, cash-flow constraints, or variance of daily profit.
4. **Order-up-to family restriction** (matters to **S2**): Searching only over `order_up_to(S)` assumes an order-up-to policy is close to optimal; when a fixed delivery fee `K > 0` is introduced, the true optimum shifts toward an `(s, S)` reorder-point structure that S2's hypothesis class cannot represent.
5. **Simulated days are fast and free, unlike real shop days** (matters to **S6, S7**): Running `10,000–100,000` simulated days takes seconds in Python, whereas `100,000` real days is ~274 years; S7 must translate sample counts into real manager feasibility.
6. **Exploration and step-size schedule adequacy** (matters to **S4**): With fixed `epsilon = 0.2` and per-pair decaying step size `alpha / (1 + n / alpha_half_life)`, all reachable legal `(s, a)` pairs are assumed to be visited often enough within the budget for Q-values to rank the optimal action first.

### Rejected alternative split

**Alternative considered and rejected:** Splitting the task by **experimental phase / notebook section**—for example:
1. *Phase A: Baseline Shop (`fee = 0`) Comparison* (build shop, run all three routes, score them),
2. *Phase B: Delivery-Fee (`fee = K`) Comparison* (modify shop, re-run all three routes, score them),
3. *Phase C: Equal-Budget Comparison* (re-run sweep and Q-learning across budgets, score them),
4. *Phase D: Written Justification*.

**Why rejected:** Organizing by experiment stage mixes shop dynamics, three fundamentally different solvers, and policy evaluation inside each phase. That creates three concrete failure modes: (1) solver and scoring logic are duplicated or re-parameterized across phases, risking silent mismatches in `gamma`, truncation handling, or seed streams; (2) it obscures the strict information boundary separating model-based value iteration from simulator-only routes; and (3) a change to the evaluation rule or shop model would require touching multiple stages instead of a single module. Separating by functional responsibility (S1–S7) enforces one shop definition, three isolated solvers, one shared evaluator, and one parameterized experiment runner that reuses them across every condition.

### Single assumption that would hurt most if wrong

The most damaging assumption to fail is **Markov sufficiency of morning stock under stationary dynamics (specifically, zero delivery lead time and a fixed demand distribution)**. If supplier deliveries took even 1–2 days to arrive (requiring pipeline orders in the state) or customer demand shifted across seasons/weeks, the damage would not stay local to one route:
- **S1's** state representation (`stock` alone) would omit state variables required for the Markov property.
- **S3's** transition table `P` would be misspecified, so value iteration would optimize the wrong model and lose its optimality guarantee.
- **S4's** tabular `Q(s, a)` would alias genuinely different states (same shelf stock, different incoming orders or demand regimes) into the same entry, causing biased and non-converging estimates.
- **S5's** exact score—the ruler for the entire lab—would evaluate policies against an incorrect MDP, invalidating the regrets and rankings passed to **S6** and **S7**.

Every other assumption (such as the choice of `epsilon` or the restriction to order-up-to policies in S2) hurts at most one route or narrows the scope of the comparison; breaking stationarity and the Markov state invalidates the benchmark itself.
