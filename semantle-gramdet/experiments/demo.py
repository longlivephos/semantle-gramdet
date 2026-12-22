import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from embeddings import load_vocab
from game import ADAPTIVE, Game, Solver
from linalg_utils import cond, gram_det, greedy_maxdet, residual_sq


def play_game(words, W, target, first, name, delta, noise, seed, use_ls):
    rng = np.random.default_rng(seed)
    game = Game(W, target, delta, noise, np.random.default_rng(seed + 1))
    solver = Solver(W, delta / 2 + 1e-9)
    mode = "least squares" if use_ls else name
    print(f"\nhidden target: {words[target]}   strategy: {mode}   delta: {delta:g}   noise: {noise:g}")
    print(f"{'turn':>4}  {'guess':<16}{'score':>8}{'feasible':>10}{'det(GG^T)':>12}")
    g = first
    for turn in range(1, 31):
        s = game.score(g)
        if g == target:
            print(f"{turn:>4}  {words[g]:<16}{100 * s:>8.2f}   FOUND")
            return
        solver.update(g, s)
        left = "-" if use_ls else str(len(solver.C))
        print(f"{turn:>4}  {words[g]:<16}{100 * s:>8.2f}{left:>10}{gram_det(W[solver.G]):>12.4f}")
        if use_ls:
            g = int(np.argmin(solver.ls_rank()))
            continue
        if len(solver.C) == 0:
            print("feasible set is empty: the hard filter threw the target away")
            return
        if len(solver.C) <= 5:
            print("      left:", ", ".join(words[i] for i in solver.C))
        elif turn == 1:
            res = residual_sq(solver.Q, W[solver.C])
            print(f"      residual^2 of feasible words: min {res.min():.6f}  max {res.max():.6f}")
        g = ADAPTIVE[name](solver, rng, delta=delta)


def linear_only(words, W, target, delta, seed):
    pool = np.arange(5000)
    first = int(np.random.default_rng(seed).integers(5000))
    rest = np.random.default_rng(seed + 1).choice(np.setdiff1d(pool, [first]), 299, replace=False)
    designs = {"random": [first] + [int(x) for x in rest],
               "max-det": greedy_maxdet(W[pool], 300, first)}
    print(f"\nhidden target: {words[target]}   solve t_hat = pinv(G) s, no filtering")
    print(f"{'design':<9}{'k':>5}{'kappa(G)':>10}{'error':>11}{'rank':>7}  nearest words to t_hat")
    for name, seq in designs.items():
        for k in (10, 50, 100, 300):
            G = W[seq[:k]]
            s = np.round(G @ W[target] / delta) * delta
            th = np.linalg.pinv(G) @ s
            sims = W @ th
            rank = int((sims > sims[target]).sum()) + 1
            near = ", ".join(words[i] for i in np.argsort(-sims)[:3])
            err = float(np.sum((W[target] - th) ** 2))
            print(f"{name:<9}{k:>5}{cond(G):>10.1f}{err:>11.2e}{rank:>7}  {near}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default=None)
    ap.add_argument("--first", default=None)
    ap.add_argument("--strategy", default="S4_maxvar", choices=list(ADAPTIVE))
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--ls", action="store_true")
    ap.add_argument("--linear", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    words, W = load_vocab(os.path.join(ROOT, "data"))
    index = {w: i for i, w in enumerate(words)}
    for w in (args.target, args.first):
        if w is not None and w not in index:
            sys.exit(f"'{w}' is not in the vocabulary")
    rng = np.random.default_rng()
    target = index[args.target] if args.target else int(rng.integers(20000))
    first = index[args.first] if args.first else int(rng.integers(20000))

    if args.linear:
        linear_only(words, W, target, args.delta, args.seed)
    else:
        play_game(words, W, target, first, args.strategy, args.delta, args.noise, args.seed, args.ls)


if __name__ == "__main__":
    main()
