// A tiny 2-feature version of the Phase 1 bandit, for the explainer page.
// Same math as shoprl/bandits/policies.py, with d = 2 so it can be drawn.
// Feature 1: how formal a product is (-1 casual .. +1 formal)
// Feature 2: how bold its colour is   (-1 muted  .. +1 bold)
{
  const K = 8;          // candidates per round
  const NOISE = 1.0;    // sd of the shopper's noise
  const LAM = 1.0;      // ridge prior precision (lambda)
  const SCALE = 1.0;    // exploration scale: LinUCB alpha and Thompson v

  // Small seeded random number generator (mulberry32), so runs are reproducible.
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const n = () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
    return { u, n };
  }

  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  // Inverse of a symmetric 2x2 matrix [[p, q], [q, s]].
  const inv2 = ([[p, q], [, s]]) => {
    const det = p * s - q * q;
    return [[s / det, -q / det], [-q / det, p / det]];
  };
  const mv = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
  // Cholesky factor L of a 2x2 SPD matrix: M = L L^T.
  const chol2 = ([[p, q], [, s]]) => {
    const l11 = Math.sqrt(p), l21 = q / l11;
    return [[l11, 0], [l21, Math.sqrt(Math.max(s - l21 * l21, 1e-12))]];
  };

  // The environment for one seed: hidden taste + all random draws, made up front
  // so every policy sees exactly the same shopper, candidates and noise.
  function makeWorld(seed, T, fixed) {
    const r = rng(seed);
    const ang = r.u() * 2 * Math.PI;
    const theta = [1.6 * Math.cos(ang), 1.6 * Math.sin(ang)]; // hidden taste, never shown to policies
    const cand = [];
    for (let t = 0; t < T; t++) {
      if (fixed && t > 0) { cand.push(cand[0]); continue; }
      cand.push(Array.from({ length: K }, () => [r.u() * 2 - 1, r.u() * 2 - 1]));
    }
    const noise = Array.from({ length: T }, () => r.n());
    return { theta, cand, noise, T };
  }

  function makeLearner(kind, seed) {
    const r = rng(seed * 7919 + 17);
    const s = {
      kind, A: [[LAM, 0], [0, LAM]], b: [0, 0], th: [0, 0], sample: null, scores: [], bonus: [],
    };
    s.select = (X) => {
      const Ainv = inv2(s.A);
      s.th = mv(Ainv, s.b);                      // theta_hat = A^{-1} b
      s.bonus = X.map(() => 0);
      s.sample = null;
      if (kind === 'random') {
        s.scores = X.map(() => 0);
        return Math.floor(r.u() * X.length);
      }
      let w = s.th;
      if (kind === 'thompson') {                 // theta_tilde ~ N(theta_hat, v^2 A^{-1})
        const L = chol2(Ainv), z = [r.n(), r.n()];
        w = [s.th[0] + SCALE * L[0][0] * z[0], s.th[1] + SCALE * (L[1][0] * z[0] + L[1][1] * z[1])];
        s.sample = w;
      }
      s.scores = X.map((x) => dot(w, x));
      if (kind === 'linucb') {                   // bonus = alpha * sqrt(x^T A^{-1} x)
        s.bonus = X.map((x) => SCALE * Math.sqrt(dot(x, mv(Ainv, x))));
      }
      const tot = s.scores.map((v, i) => v + s.bonus[i]);
      return tot.indexOf(Math.max(...tot));
    };
    s.update = (x, rew) => {                     // A += x x^T ; b += r x
      s.A = [[s.A[0][0] + x[0] * x[0], s.A[0][1] + x[0] * x[1]], [s.A[1][0] + x[1] * x[0], s.A[1][1] + x[1] * x[1]]];
      s.b = [s.b[0] + rew * x[0], s.b[1] + rew * x[1]];
      s.th = mv(inv2(s.A), s.b);
    };
    return s;
  }

  // One round: the learner sees only X (features) and the reward it gets back.
  function step(world, learner, t) {
    const X = world.cand[t];
    const i = learner.select(X);
    const means = X.map((x) => dot(world.theta, x));   // environment side only
    const best = Math.max(...means);
    const reward = means[i] + NOISE * world.noise[t];
    learner.update(X[i], reward);
    return { i, means, best: means.indexOf(best), regret: best - means[i], reward };
  }

  // Run every policy on the same worlds; return mean cumulative regret curves.
  function race(nSeeds, T, fixed) {
    const kinds = ['random', 'greedy', 'linucb', 'thompson'];
    const out = Object.fromEntries(kinds.map((k) => [k, new Float64Array(T)]));
    const finals = Object.fromEntries(kinds.map((k) => [k, []]));
    for (let s = 0; s < nSeeds; s++) {
      const world = makeWorld(1000 + s, T, fixed);
      for (const k of kinds) {
        const L = makeLearner(k, s);
        let c = 0;
        for (let t = 0; t < T; t++) { c += step(world, L, t).regret; out[k][t] += c / nSeeds; }
        finals[k].push(c);
      }
    }
    return { curves: out, finals };
  }

  const api = { K, NOISE, SCALE, rng, makeWorld, makeLearner, step, race, inv2 };
  if (typeof module !== 'undefined') module.exports = api; else globalThis.Sim = api;
}
