import numpy as np

from linalg_utils import residual_sq


class Game:
    def __init__(self, W, target, delta=1e-4, noise=0.0, rng=None):
        self.W, self.t, self.delta, self.noise = W, target, delta, noise
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def score(self, g):
        c = float(self.W[g] @ self.W[self.t])
        if self.noise > 0:
            c += self.rng.normal(0.0, self.noise)
        return np.round(c / self.delta) * self.delta if self.delta > 0 else c


class Solver:

    def __init__(self, W, eps, pool=None):
        self.W, self.eps = W, eps
        self.C = np.arange(len(W)) if pool is None else np.asarray(pool)
        self.G, self.s, self.guessed = [], [], set()
        self.Q = None

    def update(self, g, s):
        self.G.append(g)
        self.s.append(s)
        self.guessed.add(g)
        sims = self.W[self.C] @ self.W[g]
        keep = np.abs(sims - s) <= self.eps
        keep &= self.C != g
        self.C = self.C[keep]
        self.Q, _ = np.linalg.qr(self.W[self.G].T)

    def ls_rank(self):
        R = self.W @ self.W[self.G].T - np.asarray(self.s)
        r = np.einsum("ij,ij->i", R, R)
        r[list(self.guessed)] = np.inf
        return r


def pick_random(solver, rng, **_):
    return int(rng.choice(solver.C))


def pick_maxdet(solver, rng, log=None, **_):
    C = solver.C
    res = residual_sq(solver.Q, solver.W[C])
    if log is not None and len(C) > 1:
        log.append(float(res.max() - res.min()))
    best = np.flatnonzero(res >= res.max() - 1e-12)
    return int(C[rng.choice(best)])


def pick_maxvar(solver, rng, **_):
    C = solver.C
    X = solver.W[C]
    if len(C) <= 2:
        return int(C[0])
    Xc = X - X.mean(axis=0)
    M = Xc.T @ Xc / len(C)
    v = np.einsum("ij,ij->i", X @ M, X)
    return int(C[int(np.argmax(v))])


def pick_minbucket(solver, rng, delta=1e-4, max_eval=400, **_):
    C = solver.C
    if len(C) <= 2:
        return int(C[0])
    cand = C if len(C) <= max_eval else rng.choice(C, max_eval, replace=False)
    S = np.round((solver.W[cand] @ solver.W[C].T) / delta).astype(np.int64)
    best, best_val = None, np.inf
    for i in range(len(cand)):
        _, cnt = np.unique(S[i], return_counts=True)
        val = (cnt.astype(np.float64) ** 2).sum() / len(C)

        val -= 1.0 / len(C)
        if val < best_val:
            best, best_val = int(cand[i]), val
    return best


ADAPTIVE = {
    "S1_random": pick_random,
    "S3_maxdet": pick_maxdet,
    "S4_maxvar": pick_maxvar,
    "S5_minbucket": pick_minbucket,
}


def play(W, target, first, picker, delta=1e-4, noise=0.0, eps=None,
         max_guesses=100, rng=None, probes=None, ls=False, log=None):
    rng = rng if rng is not None else np.random.default_rng(0)
    game = Game(W, target, delta, noise, np.random.default_rng(rng.integers(1 << 31)))
    eps = delta / 2 + 1e-9 if eps is None else eps
    solver = Solver(W, eps)
    sizes = []
    opening = list(probes) if probes is not None else [first]
    for n in range(1, max_guesses + 1):
        if opening:
            g = opening.pop(0)
        elif ls:
            g = int(np.argmin(solver.ls_rank()))
        else:
            if len(solver.C) == 0:
                return None, sizes
            g = picker(solver, rng, delta=delta, log=log)
        if g == target:
            sizes.append(0)
            return n, sizes
        solver.update(g, game.score(g))
        sizes.append(len(solver.C))
    return None, sizes
