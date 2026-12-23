PY := .venv/bin/python

.PHONY: setup test phase1 phase1-plots webshop-data phase2-baselines phase2-plots

setup:
	/opt/homebrew/bin/python3.11 -m venv .venv
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q tests

# Rerun every Phase 1 experiment (30 seeds each) and redraw every figure.
phase1:
	$(PY) -m shoprl.bandits.run_phase1
	$(PY) -m shoprl.bandits.plot_phase1

# Redraw the figures from saved results only.
phase1-plots:
	$(PY) -m shoprl.bandits.plot_phase1

# ---- Phase 2 (WebShop). LLM evaluation and training run on Kaggle: see README.md.
webshop-data:
	bash scripts/get_webshop_data.sh

# Random and scripted agents on the val and test tasks (laptop CPU, a few minutes).
phase2-baselines:
	PYTHONPATH=. $(PY) -m shoprl.webshop.run_baselines

# Redraw every Phase 2 figure from saved results.
phase2-plots:
	PYTHONPATH=. $(PY) -m shoprl.agent.plot_phase2
