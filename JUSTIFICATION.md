# JUSTIFICATION — which route, and why

## 1. What was held identical

### What I wrote vs. what was supplied

The shop definition, simulation environment, transition-model builder, exact evaluator, route drivers, comparison harness, and self-check functions were supplied unchanged in `lab07_core.py` (pasted into Code Cell 1 of `lab07_three_routes.ipynb`). I wrote the three `✏️` cells:

1. **`bellman_backup(p_next, reward, mask, v, gamma)` (Cell 6):** computes the one-step lookahead $Q(s, a) = R(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')$ via `np.einsum("ast,t->sa", p_next, v)` and masks illegal orders (`~mask`) to `-np.inf`.
2. **`epsilon_greedy(q, state, epsilon, mask, rng)` and `q_update(q, state, action, reward, next_state, alpha, gamma, mask)` (Cell 9):** `epsilon_greedy` draws a uniformly random legal order from `np.flatnonzero(mask[state])` with probability $\varepsilon$ and otherwise picks the legal `argmax`; `q_update` performs the in-place off-policy TD(0) update using $\max_{a' \text{ legal}} Q(s', a')$ via `q[next_state, mask[next_state]]`.
3. **Delivery fee choice (Cell 16):** `FIXED_COST = 300` tenge per delivery day.

### Verification checks: what passed, what they test, and what they miss

Both supplied checks passed (`check_bellman_backup: all three tests passed` and `check_q_learning: all tests passed`, confirmed in Cells 7, 10, and 21, with Cell 21 reporting `nothing missing in the notebook itself`).

- **`check_bellman_backup`** verifies output shape `(11, 11)`, the identity $Q = R$ when $V = 0$, the identity $Q = R + \gamma c$ for constant $V = c = 1000$ (confirming proper discounting and summation over next states), and five individual `(stock, order)` pairs on a non-uniform $V$ against direct expectation over `day_outcome`. It does **not** test the iterative stopping criterion or convergence (handled by `run_value_iteration`), behavior at `order_fixed_cost > 0`, or whether illegal entries are masked if a downstream consumer forgot to apply `mask`.
- **`check_q_learning`** verifies greedy selection at $\varepsilon = 0$, legality and multi-action coverage at $\varepsilon = 1$, empirical greedy frequency within `[0.80, 0.93]` at $\varepsilon = 0.2$, a single numerical TD update (`10.0 -> 18.7`), and non-mutation of all other `Q` entries. It does **not** test multi-step convergence, tie-breaking rules, per-pair step-size decay, calendar truncation bootstrapping on day 100, or sensitivity to `q` initialization.

### Controlled constants and deliberate differences

Across Parts 3, 4b, and 4c, all three routes shared:
- **Shop:** `SHOP = ShopParams()` (`order_fixed_cost = 0`, Cell 3) in Part 3; `SHOP_K = ShopParams(order_fixed_cost=300)` (Cells 16–17) in Parts 4b and 4c.
- **Discount factor:** `GAMMA = 0.95` (Cell 3).
- **Scoring rule:** `score_policy` (`exact_value(..., horizon=None)[start_stock]` from `start_stock = 5`, Cells 1, 4, 12, 17, 19), giving exact noise-free expected infinite-horizon return.
- **Random seeds:** `SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)` (10 runs) for both stochastic routes (Cells 3, 12, 17, 19).

Three things were **not** identical by design:
1. **Information access:** Value iteration reads the exact model `(P, R)`, whereas the sweep and Q-learning interact only with the black-box simulator `InventoryEnv`.
2. **Sample budgets in Parts 3 and 4b:** Value iteration uses `0` env steps (`25,476` expected backups at `K = 0`, `24,618` at `K = 300`); the sweep uses `30` episodes $\times$ `11` levels $\times$ `100` days = `33,000` env steps (`0` backups); Q-learning uses `100,000` env steps and `100,000` sample backups (about $3\times$ the sweep's days). Part 4c (Cell 19) removes this imbalance by matching day budgets, except that the sweep requires at least `2` episodes per level (`2,200` days) even at the `1,000`-day budget and rounds other budgets down to multiples of `1,100` days (`2,200`, `9,900`, `29,700`, `99,000`).
3. **Internal selection horizon vs. scoring horizon:** Internally, the sweep ranks order-up-to levels using 100-day simulated returns (for `order-up-to-4` at `K = 0`, Cell 4 shows `8,415.9` tenge over 100 days vs. `8,460.2` in the endless shop, a `44.3`-tenge truncation difference), while value iteration solves the infinite-horizon problem directly and Q-learning bootstraps across day-100 truncations to target the endless return.

---

## 2. Why each route behaves as it does

### Order-up-to sweep

- **Underlying principle:** Restricted parametric policy search over the 1-parameter base-stock family $\pi_S(s) = \max(S - s, 0)$, paired with Monte Carlo estimation (Law of Large Numbers) using shared episode seeds across candidate levels.
- **Expected vs. observed behavior:** Under linear ordering, holding, and lost-sales costs with no fixed delivery fee (`K = 0`), classical inventory theory establishes that a base-stock policy is optimal. Because the true optimum lies inside the sweep's search class and level 4 (`8,460.2`) beats its closest neighbor level 5 (`8,293.0`) by `167.2` tenge (Cell 4), the principle predicts zero structural bias and reliable selection once simulation variance is small. Our Part 3 run confirmed this: across all 10 seeds (`33,000` days each), the sweep picked level 4 every time (`mean = 8,460.2`, `sd = 0.0`, `regret = 0.0`). When a fixed delivery cost `K > 0` is added, classical `(s, S)` inventory theory predicts the optimum decouples the reorder trigger `s` from the target stock `S` to batch orders and avoid paying `K` every day. Because `order-up-to` forces `s = S - 1`, it suffers permanent **approximation bias**. Part 4a and 4b confirmed this dramatically: at `K = 300`, the optimum became `order up to 6 when stock <= 1` (`5,289.4`), while the sweep remained trapped at level 4 (`3,393.2`), locking in **`1,896.2` tenge** of regret that did not shrink at all between `29,700` days and `99,000` days (Cell 19).
- **Where it stops applying:** Any inventory regime whose optimal rule leaves the 1-parameter base-stock family—fixed delivery fees, minimum order sizes, bulk price breaks, positive delivery lead times, or multi-item shelf constraints. More simulated days drive variance to zero but cannot remove hypothesis-class bias.

### Value iteration

- **Underlying principle:** Exact dynamic programming via the Bellman optimality operator $\mathcal{T}$. For $\gamma \in [0, 1)$, $\mathcal{T}$ is a $\gamma$-contraction in the max-norm ($\|\mathcal{T}V_1 - \mathcal{T}V_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$), so by the Banach fixed-point theorem, repeated expected backups converge deterministically to the unique fixed point $V^*$, and the greedy policy with respect to $Q^*$ is globally optimal.
- **Expected vs. observed behavior:** Because each sweep averages exactly over the full transition tensor `P` and reward matrix `R`, the principle predicts zero variance, `0` environment samples, exact optimality under `score_policy`, and geometric convergence controlled by $\gamma^k$. Our runs confirmed all four: on `K = 0`, value iteration converged in `386` sweeps (`25,476` expected backups, `0.03` s) to `8,460.2` (`order up to 4 when stock <= 3`); on `K = 300`, it converged in `24,618` expected backups (`0.02` s) to `5,289.4` (`order up to 6 when stock <= 1`), adapting immediately to the `(s, S)` structure with `0.0` regret.
- **Where it stops applying:** (1) When `(P, R)` is unknown (cannot run at all) or misspecified (converges accurately to the optimal policy of the *wrong* shop); (2) when the state-action space is high-dimensional (per-sweep cost scales as $O(|S|^2 |A|)$, making exact tables intractable for multi-product shops or multi-day delivery pipelines); and (3) at $\gamma = 1$ in an endless shop, where $\mathcal{T}$ ceases to be a contraction and values diverge.

### Tabular Q-learning

- **Underlying principle:** Model-free, off-policy temporal-difference (TD(0)) stochastic approximation of the Bellman optimality equation from single-step experience `(s, a, r, s')`. Because it maintains an unrestricted entry for every legal `(s, a)` pair, preserves bootstrapping at calendar truncations, explores every legal action via $\varepsilon = 0.2$, and uses a per-pair decaying step size $\alpha_n = 0.5 / (1 + n / 50)$ satisfying the Robbins–Monro conditions ($\sum \alpha_n = \infty$, $\sum \alpha_n^2 < \infty$), $Q(s, a)$ converges to $Q^*(s, a)$ without needing `(P, R)` or a restricted policy class.
- **Expected vs. observed behavior:** First, because Q-learning does not restrict itself to order-up-to rules, we expected it to learn the `(s, S)` batch-ordering pattern at `K = 300` and decisively beat the sweep once given enough days. Confirmed: at `K = 300` and `100,000` days, Q-learning reached `mean regret = 34.4` tenge (vs. `1,896.2` for the sweep) and matched the exact optimum `5,289.4` on its best seed. Second, because each backup uses one noisy transition rather than a full expectation over `demand_probs`, we expected slower convergence per backup and finite-sample cross-seed variance. Confirmed: on `K = 0`, `100,000` sample backups still averaged `39.2` tenge regret (`sd = 41.5`, min `8,341.5`) compared with value iteration's `25,476` expected backups (`0.0` regret); on `K = 300`, mean regret dropped monotonically across budgets from `749.4` (`sd = 438.9`) at `1,000` days to `34.4` (`sd = 51.1`) at `100,000` days.
- **Where it stops applying:** (1) With a non-decaying step size ($\sum \alpha_n^2 = \infty$), estimates keep oscillating around $Q^*$ so extra days need not improve the greedy policy; (2) under tiny sample budgets or weak exploration ($\varepsilon \approx 0$), poorly visited states keep noisy estimates and high variance (`max regret = 1,506.4` at `1,000` days); (3) in continuous/large state spaces where tabular storage cannot generalize; (4) under non-stationary demand, where a decayed $\alpha_n$ freezes adaptation; and (5) if calendar truncation were mistakenly coded as termination, biasing every day-100 target downward.

---

## 3. What was measured

### Reproducible experimental conditions

All numbers below come directly from executing `lab07_three_routes.ipynb` top to bottom and are saved in `results.json`. Common settings: `ShopParams(capacity=10, price=500, unit_cost=300, holding_cost=40, shortage_cost=100, demand_probs=(0.10, 0.20, 0.25, 0.20, 0.12, 0.08, 0.05), start_stock=5, horizon=100)` (`mean demand = 2.48` units/day), `GAMMA = 0.95`, `SEEDS = 0..9` (10 seeds), `score_policy` at `start_stock = 5` (endless shop), sweep default `sweep_episodes = 30` (`33,000` days), Q-learning default `q_steps = 100,000` with `alpha = 0.5`, `alpha_half_life = 50.0` (`alpha / (1 + n / 50)`), `epsilon = 0.2`. Because every RNG stream is derived deterministically from `SEEDS`, anyone running the submitted notebook reproduces the exact scores and regrets (only `sec/run` varies by hardware).

### Part 3 — Lecture shop (`order_fixed_cost = 0`, 10 seeds, $\gamma = 0.95$)

Optimum (value iteration): **`8,460.2` tenge** (`order up to 4 when stock <= 3`).

| Route | Runs | Score mean | SD | Min | Max | Regret mean | Env steps | Backups | Sec/run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| order-up-to sweep | 10 | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 33,000 | 0 | 1.16 |
| value iteration | 1 | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 0 | 25,476 | 0.03 |
| Q-learning | 10 | 8,421.0 | 41.5 | 8,341.5 | 8,460.2 | 39.2 | 100,000 | 100,000 | 6.59 |

The sweep picked level 4 on all 10 seeds. Seed 0 of Q-learning happened to score `8,460.2` (`0.0` regret, Cell 10), while across all 10 seeds its worst run lost `118.7` tenge (`8,341.5`).

### Part 4a — Delivery-fee sensitivity sweep ($\gamma = 0.95$)

| Fee `K` (tenge) | Optimum | Best order-up-to | Level | Regret | Value iteration's policy |
|---:|---:|---:|---:|---:|---|
| 0 | 8,460.2 | 8,460.2 | 4 | 0.0 | order up to 4 when stock <= 3 |
| 50 | 7,670.1 | 7,615.7 | 4 | 54.3 | order up to 5 when stock <= 2 |
| 100 | 7,123.3 | 6,771.2 | 4 | 352.1 | order up to 5 when stock <= 2 |
| 200 | 6,065.5 | 5,082.2 | 4 | 983.3 | order up to 6 when stock <= 2 |
| **300** | **5,289.4** | **3,393.2** | **4** | **1,896.2** | **order up to 6 when stock <= 1** |
| 400 | 4,568.7 | 1,704.2 | 4 | 2,864.5 | order up to 7 when stock <= 1 |

**Why I chose `FIXED_COST = 300`:** A fee of `300` tenge equals one unit's wholesale purchase cost (`1.5×` the `200`-tenge gross unit margin). At `K = 50`, the sweep's regret (`54.3`) is close to Q-learning's cross-seed standard deviation (`41.5–51.1`), too small for a clean structural contrast. At `K = 300`, the optimal policy shifts into a wide batch-ordering `(s=1, S=6)` rule that keeps the shop solidly profitable (`5,289.4` tenge), while opening a massive **`1,896.2`-tenge** gap against the best order-up-to rule (`3,393.2`)—over $37\times$ Q-learning's `100,000`-day cross-seed `sd`—without collapsing the sweep score near zero as happens at `K = 400` (`1,704.2`).

### Part 4b — Modified shop (`order_fixed_cost = 300`, 10 seeds, $\gamma = 0.95$)

Optimum (value iteration): **`5,289.4` tenge** (`order up to 6 when stock <= 1`).

| Route | Runs | Score mean | SD | Min | Max | Regret mean | Env steps | Backups | Sec/run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| order-up-to sweep | 10 | 3,393.2 | 0.0 | 3,393.2 | 3,393.2 | 1,896.2 | 33,000 | 0 | 0.86 |
| value iteration | 1 | 5,289.4 | 0.0 | 5,289.4 | 5,289.4 | 0.0 | 0 | 24,618 | 0.02 |
| Q-learning | 10 | 5,255.0 | 51.1 | 5,126.0 | 5,289.4 | 34.4 | 100,000 | 100,000 | 4.88 |

The sweep again picked level 4 on all 10 seeds.

### Part 4c — Matched day budgets (`order_fixed_cost = 300`, 10 seeds, $\gamma = 0.95$)

| Budget (days) | Q-learning regret mean | Q-learning SD | Q-learning max | Sweep episodes | Sweep days used | Sweep regret mean | Sweep regret max |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 749.4 | 438.9 | 1,506.4 | 2 | 2,200 | 1,973.0 | 2,434.2 |
| 3,000 | 367.9 | 322.0 | 1,122.5 | 2 | 2,200 | 1,973.0 | 2,434.2 |
| 10,000 | 302.5 | 337.0 | 958.3 | 9 | 9,900 | 1,919.3 | 2,126.4 |
| 30,000 | 79.2 | 60.1 | 194.8 | 27 | 29,700 | 1,896.2 | 1,896.2 |
| 100,000 | 34.4 | 51.1 | 163.5 | 90 | 99,000 | 1,896.2 | 1,896.2 |

Q-learning's mean regret was below the sweep's at **every tested budget** (`[1000, 3000, 10000, 30000, 100000]`). Even at `1,000` days, Q-learning's worst seed (`1,506.4`) outperformed the sweep's mean (`1,973.0`, using `2,200` days).

### Why regret and why shared seeds

- **Regret rather than raw score or percentage:** Raw scores depend on the shop's profitability (`8,460.2` at `K = 0` vs. `5,289.4` at `K = 300`) and can go negative (e.g., `order-up-to-0` scores `-2,221.6` even at `K = 0`), making relative percentages meaningless or sign-flipped. Regret (`optimum - score` in tenge) directly measures money left on the table by a route on a common zero-anchored scale.
- **Same ten seeds:** Repeating both stochastic routes over identical seeds (`0..9`) reveals single-run variance (`sd`, `min`, `max`) and prevents drawing conclusions from a lucky run—such as Q-learning's `0.0`-regret seed 0 at `K = 0` (Cell 10), which would otherwise hide the `39.2`-tenge mean regret and `118.7`-tenge worst-seed loss.

---

## 4. The choice, and what would reverse it

### Recommendation and target shop manager

I recommend **value iteration** for a **real-world small-shop manager** who knows their cost parameters (capacity, prices, delivery fee) and has historical daily sales records sufficient to construct the transition and reward tables `(P, R)`, and for whom **every day of live trial-and-error costs a real calendar day** (no free high-speed simulator to burn tens of thousands of days, and real financial loss from exploring random orders 20% of days).

### Why value iteration beats both alternatives (accuracy vs. cost)

- **Against the order-up-to sweep:** On the fee-free shop (`K = 0`), both achieve `0.0` regret (`8,460.2`), but value iteration requires `0` days of experience and `0.03` s (`25,476` backups) versus `33,000` simulated days and `1.16` s for the sweep. As soon as a delivery fee exists (`K = 300`), value iteration wins by **`1,896.2` tenge** (`5,289.4` vs. `3,393.2`) in `0.02` s (`24,618` backups, `0` days), automatically discovering the `(s=1, S=6)` policy that the sweep cannot reach even after `99,000` days.
- **Against Q-learning:** On `K = 0`, value iteration saves **`39.2` tenge** on average (and **`118.7` tenge** on Q-learning's worst seed, `8,341.5`) while replacing `100,000` days (~274 years of real shop operation) and `6.59` s with `0` days and `0.03` s (`0.0` seed variance vs. `sd = 41.5`). On `K = 300`, value iteration saves **`34.4` tenge** on average (and up to **`163.5` tenge** worst case, `sd = 51.1`) against `100,000`-day Q-learning (`4.88` s), and saves **`749.4` tenge** on average (up to **`1,506.4` tenge** worst case) against a `1,000`-day Q-learning budget (still nearly three years of live operation).

### Conditions that would reverse the recommendation

1. **Choose Q-learning instead** if the manager has **no transition table `(P, R)`**, has access to a **fast simulator** (so `30,000–100,000` simulated days cost seconds rather than centuries), and operates under a **fixed delivery fee or nonlinear cost structure** (`K = 300`). In that regime value iteration cannot run, and Q-learning beats the order-up-to sweep at every tested budget—cutting mean regret from `1,896.2` tenge down to `79.2` at `30,000` days and `34.4` at `100,000` days.
2. **Choose the order-up-to sweep instead** if `(P, R)` is unavailable, a **fast simulator** is available, **no fixed delivery fee applies (`K = 0`)** (so base-stock policies are optimal or near-optimal), and deterministic reproducibility matters. At `K = 0`, the sweep achieved `0.0` regret (`sd = 0.0`) in `33,000` simulated days (`1.16` s), outperforming `100,000`-day Q-learning (`39.2` mean regret, `sd = 41.5`, `6.59` s) at one-third the sample budget.
3. **If neither `(P, R)` nor a simulator exists (only live shop days):** Running `10,000–100,000` live days of model-free Q-learning (~27–274 years) is infeasible, and even `1,000` days leaves `749.4 ± 438.9` tenge regret. In that situation, the practical route is not raw model-free Q-learning or a sweep, but **estimating `demand_probs` from past sales records and then running value iteration** on the estimated model.

---

## 5. What this comparison cannot settle

### Limits of the measured evidence

- **Differences smaller than cross-seed spread (`sd`):** With only 10 seeds (`0..9`), several measured gaps are not statistically separated from noise:
  - At `K = 0` (`100,000` days), Q-learning's mean regret (`39.2`) is smaller than its cross-seed `sd` (`41.5`), and at `K = 300` (`100,000` days), its mean regret (`34.4`) is smaller than its `sd` (`51.1`). Because no policy can beat `optimum`, Q-learning's regret is non-negative, but the *size* of its remaining gap is imprecise over 10 runs.
  - Across Part 4c budgets at `K = 300`, the drop in Q-learning's mean regret from `3,000` days (`367.9`, `sd = 322.0`) to `10,000` days (`302.5`, `sd = 337.0`) is only `65.4` tenge—far smaller than `sd`—and the drop from `30,000` days (`79.2`, `sd = 60.1`) to `100,000` days (`34.4`, `sd = 51.1`) is `44.8` tenge, also smaller than `sd`. By contrast, Q-learning's lead over the sweep at `K = 300` (`1,223.7` tenge at `1,000` days up to `1,861.8` tenge at `100,000` days) is many multiples of `sd` and is not in doubt.
- **Single shop, single $\gamma$, single start stock:** We tested one synthetic 11-state shop, one demand distribution (`mean = 2.48`), one discount factor (`GAMMA = 0.95`), one `start_stock = 5`, and full comparisons at only two fees (`K = 0` and `K = 300`).
- **Untuned Q-learning hyperparameters:** Only one step-size and exploration setting was run (`alpha = 0.5`, `alpha_half_life = 50`, constant `epsilon = 0.2`). Decaying $\varepsilon$ or tuning `alpha_half_life` could improve small-budget performance; conversely, a constant $\alpha$ can make regret grow with more days.
- **Exact model handed to value iteration for free:** Value iteration received the exact ground-truth `(P, R)` with zero estimation error. Real managers face finite-sample demand estimation error and possible demand drift, neither of which was benchmarked here.
- **Sweep restricted to 1-parameter `order_up_to(S)`:** A 2-parameter `(s, S)` simulation sweep has only 66 legal pairs on this shop and was not tested; therefore our results settle the weakness of 1-parameter base-stock rules under `K = 300`, not of all direct policy search.
- **Hardware-specific timing:** `sec/run` values (`0.02–0.03` s VI, `0.86–1.16` s sweep, `4.88–6.59` s Q-learning) reflect one Python/NumPy machine and are indicative only.

### How this tempers §4 and what to run next

The ranking at `K = 300` (**value iteration > Q-learning >> order-up-to sweep** given exact `(P, R)` or large simulated budgets) is solid, while the fine-grained Q-learning budget curve (`3,000` vs. `10,000`, `30,000` vs. `100,000`) remains uncertain. Crucially, §4's endorsement of value iteration assumes the manager's `(P, R)` model is accurate; if `demand_probs` is poorly estimated or non-stationary, value iteration's `0.0`-regret result is an idealized upper bound rather than a guaranteed deployment win. To make the conclusion more reliable, the next three experiments should: (1) expand to 50–100 seeds for tight confidence intervals on Q-learning's budget curve; (2) test **model-estimated value iteration** (estimating `demand_probs` from `N = 30, 90, 365, 1,000` observed days before running VI) head-to-head against Q-learning at equal data budgets; and (3) vary Q-learning's `(alpha, alpha_half_life, epsilon)` schedule alongside a 2-parameter `(s, S)` sweep at `K = 300`.

---

## 6. AI-use declaration

I used Google Antigravity CLI (powered by Gemini) as an assistant across this lab, following the course AI use policy. Specifically, the assistant accessed the Canvas assignment page and AI use policy in my open Chrome browser, created my GitHub fork (`Bekw69/lab-07-AI-course`), and cloned it locally. Before opening `lab07_three_routes.ipynb`, I used the assistant to structure and draft `DECOMPOSITION.md` from `README.md` and `lab07_core.py`, and committed and pushed it first so the repository history reflects decomposition prior to coding.

For the notebook, the assistant helped write the three short student implementations—`bellman_backup` (vectorized with `np.einsum` and masked for legal orders), `epsilon_greedy`, and `q_update`—and previewed Part 4a's delivery-fee table (`K = 0..400`) to select `FIXED_COST = 300` as a clear `(s, S)` test case. The notebook `lab07_three_routes.ipynb` was executed locally from top to bottom via `jupyter nbconvert --execute` so all cell outputs, self-check passes (`check_bellman_backup`, `check_q_learning`), and `results.json` are genuine, reproducible computations from my own run. Finally, the assistant helped draft `JUSTIFICATION.md`, drawing every reported number strictly from my executed notebook outputs and `results.json`.

No measurement results were fabricated, altered, or copied from instructor files or other students. I remain fully responsible for verifying the written code, understanding the mathematical principles cited (Bellman contraction, `(s, S)` inventory structure, Monte Carlo variance, and Robbins–Monro TD(0) convergence), and explaining every line of my implementation and every reported result in an oral review.
