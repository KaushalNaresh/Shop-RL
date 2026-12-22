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
