# Shop-RL
Teaching an AI agent to shop with RL: Thompson sampling, REINFORCE, GRPO, and what happens when it learns to cheat.

**Research question:** how should a shopping agent learn when feedback is scarce and rewards are delayed?
Full brief: [PROJECT.md](PROJECT.md). Math, design choices and results in plain language: [NOTES.md](NOTES.md).

| Phase | What | Status |
|---|---|---|
| 1 | Learn a shopper's taste: contextual bandits on a synthetic catalog (laptop CPU) | done |
| 2 | Train a multi-step shopping agent on WebShop (Kaggle T4) | not started |
| 3 | Study reward design and reward hacking | not started |
| 4 | MCP server for real shopping sessions | not started |

## Setup

```bash
make setup      # creates .venv with Python 3.11 and installs requirements.txt
make test       # 17 tests
```

## Phase 1: contextual bandits

```bash
make phase1        # reruns all 8 experiments x 30 seeds (~3 min on a laptop) and redraws every figure
make phase1-plots  # redraws figures from saved results only
```

- Code: [shoprl/bandits/](shoprl/bandits/) (catalog, shoppers, policies, simulation loop, stats, runner, plots)
- Config: [configs/phase1.yaml](configs/phase1.yaml). Every experiment, seed and hyperparameter is set here.
- Results: `results/phase1/<experiment>/`, with `config.json` (resolved config, seeds, git
  commit, versions), `runs.npz` (per-seed, per-round arrays) and `summary.json` (numbers with 95% CIs)
- Figures: [figures/phase1/](figures/phase1/)
- Beginner's explainer with a live demo: [docs/phase1/index.html](docs/phase1/index.html) (open it in a browser)

**Headline results** (30 seeds, mean ± 95% CI, cumulative expected regret over 2,000 rounds):

| | Random | Greedy | LinUCB | Thompson |
|---|---|---|---|---|
| Shopper (a) linear, fresh candidates | 5594 ± 303 | 124 ± 8 | 132 ± 9 | 229 ± 11 |
| Shopper (b) logistic, fresh candidates | 956 ± 52 | 87 ± 7 | 84 ± 6 | 152 ± 5 |
| Shopper (a), same 20 candidates every round | 5595 ± 742 | 2300 ± 872 | 465 ± 257 | 131 ± 15 |
| Shopper (b), same 20 candidates every round | 942 ± 121 | 486 ± 134 | 88 ± 56 | 104 ± 12 |

LinUCB and Thompson clearly beat random. Whether exploration beats greedy depends on whether
the candidate sets already supply variety. See [NOTES.md](NOTES.md) for the taste-change
experiment and the hyperparameter sweep.

![Regret with fresh candidates](figures/phase1/regret_main.png)
![Regret with a fixed candidate set](figures/phase1/regret_fixed_candidates.png)

## About the code
The code in this repository was written with an AI coding tool (Claude Code), directed and reviewed by the author.
