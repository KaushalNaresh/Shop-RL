# Shop-RL
Teaching an AI agent to shop with RL: Thompson sampling, REINFORCE, GRPO, and what happens when it learns to cheat.

**Research question:** how should a shopping agent learn when feedback is scarce and rewards are delayed?
Full brief: [PROJECT.md](PROJECT.md). Math, design choices and results in plain language: [NOTES.md](NOTES.md).

| Phase | What | Status |
|---|---|---|
| 1 | Learn a shopper's taste: contextual bandits on a synthetic catalog (laptop CPU) | done |
| 2 | Train a multi-step shopping agent on WebShop (Kaggle T4) | done |
| 3 | Study reward design and reward hacking | not started |
| 4 | MCP server for real shopping sessions | not started |

## Setup

```bash
make setup      # creates .venv with Python 3.11 and installs requirements.txt
make test       # 45 tests
make webshop-data  # Phase 2: downloads WebShop's small catalog (SHA-256 checked) into third_party/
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

## Phase 2: a shopping agent on WebShop

```bash
make phase2-baselines   # random + scripted agents on val/test (laptop CPU)
make phase2-plots       # redraws every figure from saved results
# GPU work runs on a free Kaggle T4 (private jobs, no money). One-time: a Kaggle API token in ~/.kaggle.
python scripts/kaggle.py push-code
python scripts/kaggle.py run shoprl-train-grpo -- shoprl.agent.train_pg --algo grpo --out {OUT}/grpo
python scripts/kaggle.py run shoprl-eval-grpo --resume-from shoprl-train-grpo -- shoprl.agent.eval_llm \
    --model Qwen/Qwen2.5-0.5B-Instruct --adapter {RESUME}/grpo/ckpt/adapter --out {OUT}/trained_grpo
python scripts/kaggle.py fetch shoprl-eval-grpo results/phase2/_download
```

- Environment: [shoprl/webshop/](shoprl/webshop/). It's a text version of WebShop's small (1,000-product)
  catalog, with WebShop's reward code copied verbatim and a pure-Python BM25 search.
- Agent and learning: [shoprl/agent/](shoprl/agent/). It has the prompt, a Qwen2.5-Instruct policy with
  LoRA, batched rollouts, REINFORCE and GRPO from scratch ([train_pg.py](shoprl/agent/train_pg.py)),
  evaluation and plots.
- Config: [configs/phase2.yaml](configs/phase2.yaml). Every run saves its config, seed and a code fingerprint.
- Beginner's explainer with a replay of real episodes and a toy simulator: [docs/phase2/index.html](docs/phase2/index.html) (open it in a browser)
- Trained LoRA adapters (the weights training produced, 34 MB each) are not in git. Logs, configs and eval results are, so every table and plot rebuilds without them. To re-evaluate a trained agent, download its adapter into `results/phase2/train_<algo>/ckpt/adapter/` from [huggingface.co/nkkaushal/shoprl-webshop-adapters](https://huggingface.co/nkkaushal/shoprl-webshop-adapters) (folders `grpo-seed0`, `reinforce-seed0`; private for now).

**Headline results** (194 held-out test tasks, max 6 steps per task; mean ± 95% CI, over tasks for
baselines and over 3 training seeds for RL):

| Agent | Success | Reward | Steps | Invalid actions |
|---|---|---|---|---|
| Random clicks (only valid ones) | 0.2% ± 0.3 | 0.03 ± 0.01 | 5.8 | 0.0 |
| Prompted Qwen2.5-1.5B (untrained) | 0% | 0.00 | 6.0 | 2.4 |
| Prompted Qwen2.5-0.5B (untrained) | 1.0% ± 1.4 | 0.06 ± 0.03 | 5.5 | 3.4 |
| **REINFORCE** (0.5B + LoRA, 4,000 episodes, 3 seeds) | 10.0% ± 6.6 | 0.53 ± 0.11 | 3.0 | 0.0 |
| **GRPO** (0.5B + LoRA, 4,000 episodes, 3 seeds) | 11.2% ± 0.7 | 0.56 ± 0.06 | 3.0 | 0.1 |
| Scripted rules (15 lines) | 56.7% ± 7.0 | 0.74 ± 0.05 | 4.0 | 0.0 |

RL raised the reward about ninefold. GRPO's training reward passed 0.4 after 10–16 iterations;
REINFORCE needed 66–89 (3 seeds each). GRPO also ended up much more consistent across seeds and
used half the GPU time. The final test scores aren't significantly different, though. Both agents
learned the same shortcut: *search, click the first result, buy*. They never pick sizes or
colours, so they only succeed on tasks without options and get 0% on every task that has one.
See [NOTES.md](NOTES.md).

![Test comparison](figures/phase2/test_comparison.png)
![Learning curves](figures/phase2/learning_curves.png)
![Success by number of options](figures/phase2/success_by_options.png)

## About the code
The code in this repository was written with an AI coding tool (Claude Code), directed and reviewed by the author.
