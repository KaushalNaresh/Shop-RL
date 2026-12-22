PY := .venv/bin/python

.PHONY: setup test phase1 phase1-plots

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
