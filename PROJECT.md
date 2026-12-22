# Shop-RL: Project Brief

I'm building a project to learn reinforcement learning in depth and show it on
my resume. I'm a software engineer, newer to RL. You write all the code. I learn
by asking questions. At the end we'll publish a Medium or Substack post about it.

## RESEARCH QUESTION
How should a shopping agent learn when feedback is scarce and rewards are delayed?

## PHASE 1: LEARN A SHOPPER'S TASTE (laptop CPU)
- Synthetic catalog of ~2,000 products: category, color, style, fit, price, brand
- Simulated shoppers with hidden true preferences, two types:
  a) linear reward with Gaussian noise, to check correctness
  b) like/dislike from a logistic model, which is more realistic
- Each round: sample a candidate set, choose one product, observe reward, update
- Policies: random, greedy, linear Thompson sampling, LinUCB, written from
  scratch in numpy
- Metrics: cumulative expected regret and like rate, 20+ seeds, 95% confidence
  intervals
- Extra experiment: the shopper's taste changes halfway through
- Done when: Thompson sampling and LinUCB clearly beat random on shopper (a)

## PHASE 2: TRAIN A MULTI-STEP SHOPPING AGENT (free Kaggle T4 GPU)
- Environment: WebShop with its small product catalog, max ~5 steps per task
- Model: small open instruct model, 0.5-1.5B parameters, with LoRA if needed
- First measure baselines: random agent and the untrained model with a good prompt
- Then REINFORCE with a baseline, written from scratch, then GRPO (TRL is fine
  if it supports our multi-step setup)
- Metrics: task success, average reward, steps per task, invalid actions
- Save checkpoints often and resume cleanly, because sessions time out
- Done when: all methods are compared on the same held-out tasks

## PHASE 3: STUDY REWARD DESIGN
- Compare 3 rewards: end-only, partial credit along the way, and partial credit
  with penalties
- Keep model, tasks and training budget the same; use several seeds if compute
  allows
- Read agent transcripts and document reward hacking with real examples
- Done when: we can say which reward worked best, why, and how sure we are

## PHASE 4: MAKE IT USABLE
- MCP server with tools: search_products, record_feedback, get_taste_profile,
  compare_prices
- Use the Phase 1 taste model for ranking, and the Phase 2 agent if good enough
- Local and single-user. Never buys anything.
- Use official APIs or feeds where possible. Check with me and the store's terms
  before collecting data from any real store.
- Done when: I can run a real shopping session from an AI assistant

## FINAL: MEDIUM OR SUBSTACK POST
- For software engineers new to RL: the question, what we tried, what failed,
  what we learned, with plots and real transcripts
- From day one, keep BLOG_NOTES.md with surprises, failures, good plots and
  key numbers
- Say honestly that the code was written with an AI coding tool
- Draft an outline first. I'll add my own voice and opinions.

## RULES FOR ALL PHASES
- Work on one phase at a time. At the end of each, summarize the results and
  stop until I say continue.
- Results come only from real runs. Report negative results too. If one looks
  too good, check for a bug first.
- Policies and agents never see hidden preferences or test answers.
- Save config and seed with every run. Make plots reproducible with one command.
- Keep the code simple, tested and commented where it implements the math.
- Update README.md and NOTES.md each phase. NOTES.md explains the math, design
  choices and results in plain language.
- Ask before spending money, or before changing the scope.

## START
Save this brief as PROJECT.md, and create a short CLAUDE.md that points to it
and lists the rules. Give me a short plan for Phase 1, then build Phase 1 only.
