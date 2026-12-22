# CLAUDE.md

The full project brief is in [PROJECT.md](PROJECT.md). Read it before starting work.

The user is a software engineer who is newer to RL. Claude writes all of the code, and the user
learns by asking questions, so explain the math and the choices in plain language.

## Rules
- Work on one phase at a time. At the end of each phase, summarize the results and stop until
  the user says continue.
- Results come only from real runs. Report negative results too. If a result looks too good,
  check for a bug first.
- Policies and agents never see hidden preferences or test answers.
- Save the config and seed with every run. Plots must be reproducible with one command.
- Keep the code simple and tested, with comments where it implements the math.
- Update README.md and NOTES.md each phase. NOTES.md explains the math, design choices and
  results in plain language.
- Keep BLOG_NOTES.md up to date with surprises, failures, good plots and key numbers.
- Ask before spending money or changing the scope.
- Phase 4: never buy anything. Check with the user and the store's terms before collecting data
  from any real store.

## Environment
- Use the project venv: `.venv/bin/python` (Python 3.11). The system Python's numpy is broken
  (wrong CPU architecture).
- `make test` runs the tests. `make phase1` reruns every Phase 1 experiment and plot.
