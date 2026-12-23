# BLOG_NOTES

Raw material for the final post: surprises, failures, good plots, key numbers. Newest phase at the bottom.

## Phase 1: contextual bandits (2026-12-20)

### Surprises
- **Greedy, with zero exploration, tied LinUCB and beat Thompson sampling** in the "textbook"
  setup (a fresh random 20 items each round). Shopper (a): greedy 124 ± 8, LinUCB 132 ± 9,
  Thompson 229 ± 11 cumulative regret. The random candidate sets explore for free (Bastani,
  Bayati & Khosravi 2021).
- **We treated that as a possible bug and tested the prediction**: with the same 20 items every
  round, greedy should get stuck. It did: 2300 ± 872 vs Thompson's 131 ± 15, roughly 17× worse,
  with huge spread across shoppers. Possible blog line: "exploration matters exactly when your
  data stops exploring for you."
- **More exploration made Thompson worse, monotonically** (sweep). Shopper (a): v = 0.1 → 132,
  v = 1 → 221, v = 3 → 681. LinUCB barely cares about α.
- **Taste change:** right after the change, every learner is nearly as bad as random (about 2.5
  vs 3.0 regret per round), and 1,000 rounds later still at about 1.0. Old data never
  expires, and exploration doesn't help because the model is *confidently* wrong.

### Failures / gotchas
- The system Python's numpy was built for the wrong CPU (x86 vs arm64). We moved to a project venv.
- A linear model on 0/1 like/dislike feedback is technically misspecified, but it worked fine
  (like rate about 0.71 vs about 0.77 possible).
- Random tie-breaking at round 1 changed greedy's total regret from 124 to 136 between two runs
  with otherwise identical shoppers: early luck compounds.

### Good plots
- `figures/phase1/per_seed_linear.png`: one dot per shopper. Greedy's dots go from about 0 to
  8,300 when candidates are fixed. Best single image for "averages hide failures".
- `figures/phase1/regret_fixed_candidates.png` next to `regret_main.png`: same algorithms, opposite ranking.
- `figures/phase1/sweep_exploration.png`: "more exploration is not better here".
- `figures/phase1/drift_regret.png`: the spike at round 1000 and the slow recovery.

### Key numbers
- Catalog 2,000 products, d = 35 features, 20 candidates per round, 2,000 rounds, 30 seeds.
- Logistic shopper: random like rate ≈ 0.25, learners ≈ 0.71, best possible ≈ 0.77.
- All 8 experiments run in about 3 minutes on a laptop CPU.

### Ideas worth a sentence in the post
- Common random numbers (same shopper, same items, same noise for every policy) turned CIs of
  ±300 into paired differences of ±10. It's a cheap trick software engineers will appreciate.
- An "oracle" policy that cheats is a great test: its regret must be exactly 0.

## Phase 2: WebShop with a small language model (in progress, started 2026-12-21)

### Surprises
- WebShop's official data links (Google Drive) are dead (404). We used a Hugging Face mirror
  and checked its SHA-256 hashes against two other independent mirrors.
- Only 13 of WebShop's human-written instructions match products in the 1,000-product catalog,
  so we use the synthetic (template) goals: 6,910 tasks over 415 products.
- A hand-written 15-line "scripted" agent (search the instruction, click the first result, click
  the options named in the instruction, buy) succeeds on 57% of test tasks (reward 0.74). That's
  far above the paper's numbers, because template instructions are easy and the catalog is small.
- The prompted, untrained Qwen2.5-1.5B-Instruct never clicked "buy now" in 16 validation tasks,
  even with an explicit "this is your LAST step: only click[buy now] can earn any reward" line.
  It searches well and opens a sensible product, then re-clicks options until it runs out of steps.
  Reward 0 every time.

### Failures / gotchas
- WebShop's reward has quirks: "large" fuzzy-matches "x-large", and the colour normaliser maps
  "antique graywash" to "ash". A perfect purchase scores 1.0 on only 97.7% of tasks, so the
  success ceiling is about 98%.
- Six steps are needed for products with three options (search, click, 3 options, buy).
- Running a 1.5B model on a Mac (MPS) took 2 hours for 16 episodes on a busy machine. GPU work
  moved to Kaggle's free T4s.
- The first Kaggle job died within seconds: the uploaded zip was unpacked at the dataset root, not in a
  folder. Cost: nothing, but a good reason to print the input tree in every job.

### Key numbers (held-out test tasks unless stated)
- Random agent: success 0.2%, reward 0.03, buys anything in only 7% of episodes.
- Scripted agent: success 56.7% ± 7.0, reward 0.74 ± 0.05.
- Prompted Qwen2.5-1.5B (greedy): 0% success, 0.00 reward, buys in 0% of test episodes.
- Prompted Qwen2.5-0.5B (greedy): 1.0% success, reward 0.06, buys in 18% of test episodes.
  The SMALLER model does better, because it is more willing to click "buy now".
- Sampling at temperature 1 (val, 4 plays per task): 1.5B buys 4% of the time (reward 0.02);
  0.5B buys 29% (reward 0.07). That's the only reward signal RL gets at the start.
- Some 0.5B purchases score exactly 0: wrong product type (WebShop gives r_type = 0 when the title
  shares almost nothing with the goal). Checked: not a bug.
- Kaggle T4 throughput: 0.5B ≈ 1.6 episodes/s sampled, 1.5B ≈ 0.64 episodes/s.
- First training attempt crashed with CUDA out-of-memory on the first update. To score a 20-token
  reply, the code asked the model for its full 152k-word prediction at all ~1,800 prompt positions
  (≈ 8.7 GB per micro-batch). Fix: left-pad and keep only the last K+1 positions (`logits_to_keep`),
  ≈ 200 MB. Tests confirmed the numbers didn't change. Lesson: big vocabularies make "just compute
  logits everywhere" expensive.

### Phase 2 results (2026-12-22)
- Test: prompted 0.5B 1.0% / 0.06 → REINFORCE 7.7% / 0.52 → GRPO 10.8% / 0.53 (success / reward).
  Scripted rules: 56.7% / 0.74. RL multiplied the reward ~9× and still lost to 15 lines of if-statements.
- GRPO hit its plateau in ~25 iterations; REINFORCE took ~125. Final difference not significant
  (+3.1 ± 3.5 success points, paired).
- **Best story: the shortcut.** Both learned "search → click first result → buy", never picking a
  size or colour. Success: 45% on tasks with no options, exactly 0% on every task that has one.
  Partial credit (~0.5 for the right product type) made "skip the options" a comfortable local optimum.
- REINFORCE's queries drifted into `double-sided+easy-clean+mens-hair-extension`-speak. The reward
  never asked for English.
- GRPO's share of useful episodes fell from ~75% to ~25%: identical tries teach nothing.
- Good plots: `figures/phase2/success_by_options.png` (the shortcut in one image),
  `learning_curves.png` (GRPO fast vs REINFORCE slow), `grpo_signal_fraction.png`.
- Total GPU used in Phase 2: about 4 hours of Kaggle's free T4 quota (two runs at ~1–2 h, evals ~1 h).

### Phase 2 with 3 seeds per method (2026-12-22)
- Test success: REINFORCE 7.7 / 12.9 / 9.3% (mean 10.0 ± 6.6), GRPO 10.8 / 11.3 / 11.3% (11.2 ± 0.7).
  Reward 0.53 ± 0.11 vs 0.56 ± 0.06. Not significantly different (paired +1.2 ± 1.5 points of success).
- Training reward ≥ 0.4 after: GRPO 10 / 14 / 16 iterations, REINFORCE 66 / 89 / 80. The speed claim held up.
- **Surprise:** with one seed, the validation curve suggested "GRPO 5× faster everywhere". Seeds 1 and 2 of
  REINFORCE reached validation reward 0.45–0.47 by iteration 25 (seed 0: 0.33). The greedy (best-action)
  policy improves before the sampled policy does. Good lesson for the post: one seed can tell the wrong story.
- GRPO's real selling points here: **consistency** across seeds and **half the GPU time** (1.1 vs 2.5 h).
- Total Phase 2 GPU: about 11 hours of free Kaggle T4 quota.
- Correction while writing the explainer: I first wrote that "a wrong option click can cost reward". It
  can't. WebShop scores a wrong option like no option. The real reason is that the untrained model
  clicked an option in only 7% of episodes, and 86% of those timed out (reward 0). So option-picking
  was rarely tried and rarely rewarded, while "buy now" was rewarded constantly.
