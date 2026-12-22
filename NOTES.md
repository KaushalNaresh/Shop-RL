# NOTES

Plain-language notes on the math, the design choices and the results. One section per phase.

---

## Phase 1: Learning a shopper's taste (contextual bandits)

### The problem in one paragraph

Each round, a shopper is shown a set of 20 products and we recommend one. The shopper reacts
(a score, or like/dislike), and we update what we believe about their taste. We never see the
taste directly. This is a **contextual bandit**: like reinforcement learning, but each decision
is one step long, so there's no delayed reward yet. Phase 1 isolates the first half of the
research question, *scarce* feedback: one noisy signal per round, only about the item we chose.

The central tension is **exploration vs exploitation**. Recommend what you currently think is
best (exploit), or try something you're unsure about so you learn faster (explore)?

### The catalog and the features

2,000 synthetic products, each with a category (6), color (8), style (5), fit (3), brand (12) and
price. Brands have a price tier and a "house style", so features are correlated, like in a real
store. A policy sees a product only as a vector x of length d = 35: one-hot encodings of the five
attributes, plus the standardized log price.

### The shoppers

Each simulated shopper has a hidden taste vector θ\*. Their utility for product x is
μ(x) = θ\*·x: a weight for each color, each style, and so on, summed up.

- **Shopper (a), linear:** reward = μ(x) + Gaussian noise (sd 1). This is exactly the model the
  policies assume, so it's the correctness check: if the policies don't work here, there's a bug.
- **Shopper (b), logistic:** the shopper likes the item with probability sigmoid(μ(x)); reward is
  1 or 0. This is more realistic, and our linear policies are slightly *wrong* about it
  (misspecified). An offset is set so a random item is liked about 28% of the time and the best
  of 20 about 77% of the time.

**The information boundary:** only the environment holds θ\*. A policy has exactly two methods,
`select(X)` (it gets candidate features) and `update(x, r)` (it gets the observed reward). Two
tests enforce this: one checks those signatures, and the other gives two environments
different hidden tastes but the same inputs and checks that the policy's choices are identical.

### The policies

All three learning policies share one model, **ridge regression**, which is the same thing as
Bayesian linear regression with a Gaussian prior. After t rounds:

```
A = λI + Σ x_s x_sᵀ          (how much evidence we have, in each direction of feature space)
b = Σ r_s x_s
θ̂ = A⁻¹ b                    (best guess of the taste)
```

The posterior belief about the taste is Normal(θ̂, σ² A⁻¹). A⁻¹ is the uncertainty: it shrinks
in directions we've seen a lot of, and stays large in directions we haven't.

| Policy | Rule | Intuition |
|---|---|---|
| Random | uniform pick | the floor: learns nothing |
| Greedy | argmax θ̂·x | always exploit the current best guess |
| LinUCB | argmax θ̂·x + α·√(xᵀA⁻¹x) | "optimism under uncertainty": give unfamiliar items a bonus |
| Thompson (LinTS) | sample θ̃ ~ N(θ̂, v²A⁻¹), then argmax θ̃·x | act on one plausible taste; uncertain items sometimes win the draw |

**Implementation notes.** We keep A and refactor it with a Cholesky decomposition each round
(A = LLᵀ). Then θ̂ comes from two triangular solves, √(xᵀA⁻¹x) = ‖L⁻¹x‖, and a Thompson sample
is θ̂ + v·L⁻ᵀz with z ~ N(0, I). The usual trick is a Sherman-Morrison update of A⁻¹, which is
faster but builds up round-off error. With d = 35 the Cholesky route is fast enough and simpler
to trust. Tests check these against the closed-form formulas, and check that the Thompson samples
have the right mean and covariance.

**Hyperparameters were fixed before running**, with one rule: the exploration scale (α, v)
equals the reward noise sd. That's 1.0 for the linear shopper, and 0.5 for the logistic shopper,
since a 0/1 reward has sd ≤ 0.5. We used λ = 1. A separate sweep shows how much this choice
matters.

### How we measure

- **Expected regret** per round = (true mean reward of the best candidate) − (true mean reward
  of the one we picked). It uses true means, not noisy rewards, so it measures decision quality,
  not luck. Cumulative regret is the running sum. A learner's curve bends flat; a non-learner's
  is a straight line.
- **Like rate:** the fraction of recommendations the shopper liked (for the linear shopper,
  "liked" means reward > 0).
- **Best-pick rate:** the fraction of rounds in which we picked the truly best of the 20.
- **30 seeds**, each with a new shopper, new candidate sets and new noise. We report the mean
  ± a 95% t-interval (a test checks that this interval really covers about 95% of the time).
- **Paired comparisons (common random numbers):** within a seed, every policy faces the same
  shopper, the same candidate sets in the same order and the same noise draws. So we can take
  the per-seed *difference* between two policies and put a CI on that. It's much tighter than
  comparing two separate CIs.

### Results (30 seeds, 2,000 rounds, 20 candidates; mean [95% CI])

**1. Done criterion met: Thompson and LinUCB clearly beat random on shopper (a).**

| Shopper (a), linear | cumulative regret | like rate, last 500 | best-pick rate, last 500 |
|---|---|---|---|
| Random | 5594 ± 303 | 0.48 | 0.05 |
| Greedy | 124 ± 8 | 0.97 | 0.89 |
| LinUCB (α=1) | 132 ± 9 | 0.97 | 0.89 |
| Thompson (v=1) | 229 ± 11 | 0.97 | 0.87 |

Paired against random, LinUCB saves 5463 [5156, 5769] regret and Thompson 5365 [5061, 5669].
Both learners pass the closed-form tests and recover the true taste (r > 0.98 on product
utilities in a test).

| Shopper (b), logistic | cumulative regret | like rate, last 500 | best-pick rate, last 500 |
|---|---|---|---|
| Random | 956 ± 52 | 0.25 | 0.05 |
| Greedy | 87 ± 7 | 0.71 | 0.75 |
| LinUCB (α=0.5) | 84 ± 6 | 0.72 | 0.77 |
| Thompson (v=0.5) | 152 ± 5 | 0.70 | 0.68 |

The linear model is misspecified for a like/dislike shopper, but it still works well. The best
possible like rate is about 0.77, and the learners reach about 0.71.

**2. Surprise: greedy, with no exploration at all, is as good as LinUCB, and Thompson is the
worst learner.** Paired, LinUCB − greedy = +8 [−1, +17] (no difference) and Thompson − greedy =
+106 [+96, +116] on shopper (a). The sweep shows this isn't a bad hyperparameter choice. LinUCB is
flat in α. Thompson only gets close to greedy when v is shrunk to 0.05–0.3, at which point it
hardly explores at all. With v = 3 its regret rises to 681.

*Why:* every round brings 20 fresh random products. Even a greedy policy ends up trying many
different colors, styles and brands, because the "best-looking" item keeps changing. The
environment explores for free. This is a known result (Bastani, Bayati & Khosravi, *Mostly
Exploration-Free Algorithms for Contextual Bandits*, 2021). Extra deliberate exploration then
costs reward and buys nothing.

**3. Bug check, and the most useful result: take away the free exploration and greedy fails.**
A result that good for greedy could have been a bug, so we tested what theory predicts: with the
*same* 20 products every round, greedy should lock onto an early favourite. It does.

| Same 20 candidates every round | Shopper (a) cum. regret | best-pick | Shopper (b) cum. regret | best-pick |
|---|---|---|---|---|
| Random | 5595 ± 742 | 0.05 | 942 ± 121 | 0.05 |
| Greedy | **2300 ± 872** | 0.17 | **486 ± 134** | 0.13 |
| LinUCB | 465 ± 257 | 0.53 | 88 ± 56 | 0.71 |
| Thompson | **131 ± 15** | 0.92 | 104 ± 12 | 0.76 |

Greedy's regret is roughly 17× Thompson's on shopper (a), and it varies hugely across seeds. On
some shoppers greedy is fine; on others it never recovers (see `per_seed_linear.png`). Thompson
is the most reliable. LinUCB sits in between and also has a few bad seeds.

So whether exploration matters depends on **where the diversity in your data comes from**. In a
real shop, the set of items shown is usually *not* a fresh random sample: it's what search or a
previous model surfaced, which is closer to the fixed-set case.

**4. Taste change at round 1000: every policy adapts slowly.** Before the change, learners had
about 0.03 regret per round. Right after it, they're at about 2.5 per round, close to random's
3.0. After 1,000 more rounds they're still at about 1.0 per round (shopper a). All three learners
behave the same (LinUCB is slightly better: −46 [−87, −5] vs greedy). The reason: A and b weigh
all 1,000 old observations equally against the new ones, so the old taste keeps pulling.
Exploration doesn't help here, because the model is *confidently wrong*: A⁻¹ is small, so the
uncertainty bonus is small too. The standard fixes are discounting old data or a sliding window.
They aren't built (scope), but they're an obvious next step.

### Honest caveats

- The catalog and shoppers are synthetic. Real tastes aren't linear in one-hot features, and
  real shoppers don't answer every round.
- The exploration scales were chosen by rule, not tuned. The sweep shows LinUCB is insensitive
  and Thompson is sensitive. Theory-backed settings for v are far *larger* and would do worse here.
- The greedy row in the sweep (136 ± 15) differs from the main run (124 ± 8). The only
  difference is the random tie-break at round 1, which comes from a different random stream.
  Both are within noise of each other, but it shows how early luck carries forward.
- The linear shopper's "like rate" (reward > 0) is a convenience definition. Regret is the
  primary metric there.
- We used linear models on the 0/1 logistic shopper. A logistic Thompson sampler would be the
  principled choice; we didn't build it, to stay in scope.
