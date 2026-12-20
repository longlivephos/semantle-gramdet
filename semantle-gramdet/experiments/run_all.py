import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from embeddings import load_vocab, pca_reduce
from game import ADAPTIVE, Solver, Game, play, pick_random
from linalg_utils import gram_det, cond, greedy_maxdet, min_norm_solution

SEED = 2026
TARGET_POOL = 20_000
PROBE_POOL = 5_000
RES = os.path.join(ROOT, "results")


def summarize(ns, cap):
    a = np.array([n if n is not None else np.nan for n in ns], dtype=float)
    ok = a[~np.isnan(a)]
    return {
        "solved_%": 100 * len(ok) / len(a),
        "mean": ok.mean() if len(ok) else np.nan,
        "median": np.median(ok) if len(ok) else np.nan,
        "std": ok.std(ddof=1) if len(ok) > 1 else np.nan,
        "win<=3_%": 100 * np.mean(a <= 3),
        "win<=5_%": 100 * np.mean(a <= 5),
        "win<=10_%": 100 * np.mean(a <= 10),
    }


def paired_tests(raw, base="S1_random"):
    out = []
    for k, v in raw.items():
        if k == base:
            continue
        x = np.array(raw[base], float)
        y = np.array(v, float)
        m = ~(np.isnan(x) | np.isnan(y))
        d = x[m] - y[m]
        if np.all(d == 0):
            out.append({"vs": k, "mean_diff": 0.0, "p": 1.0})
            continue
        p = stats.wilcoxon(x[m], y[m], zero_method="wilcox").pvalue
        out.append({"vs": k, "mean_diff": d.mean(), "p": p})
    return out


def run_adaptive(W, targets, delta, strategies, max_guesses, tag, log_det=False):
    rows, raw, sizes_all, ties = [], {}, {}, []
    for name in strategies:
        ns, sizes = [], []
        for t in targets:
            r = np.random.default_rng(SEED + int(t))
            first = int(r.integers(TARGET_POOL))
            n, sz = play(W, int(t), first, ADAPTIVE[name], delta=delta,
                         max_guesses=max_guesses, rng=r,
                         log=ties if name == "S3_maxdet" else None)
            ns.append(n)
            sizes.append(sz)
        raw[name] = [np.nan if n is None else n for n in ns]
        sizes_all[name] = sizes
        row = {"setting": tag, "delta": delta, "strategy": name}
        row.update(summarize(ns, max_guesses))
        for k in range(1, 6):
            row[f"medC{k}"] = np.median([s[k - 1] if len(s) >= k else 0 for s in sizes])
        rows.append(row)
        print(f"  {tag:>10} {name:>13}: {row['mean']:.3f} guesses, solved {row['solved_%']:.0f}%")
    return rows, raw, ties


def nonadaptive_probes(W, Sigma, rng_first):
    pool = np.arange(PROBE_POOL)
    first = int(rng_first)
    designs = {}
    designs["D_euclid"] = greedy_maxdet(W[pool], 5, first)
    designs["D_sigma"] = greedy_maxdet(W[pool], 5, first, M=Sigma)
    sims = W[pool] @ W[first]
    designs["clustered"] = [first] + [int(i) for i in np.argsort(-sims)[1:5]]
    return designs


def exp_nonadaptive(W, targets, delta, tag):
    mu = W.mean(axis=0)
    Sigma = (W - mu).T @ (W - mu) / len(W)
    first = int(np.random.default_rng(SEED).integers(PROBE_POOL))
    designs = nonadaptive_probes(W, Sigma, first)
    rows, pairs = [], []
    for dname in ["random", "clustered", "D_euclid", "D_sigma"]:
        Cs = np.zeros((len(targets), 5))
        dets, dsig, conds = [], [], []
        for i, t in enumerate(targets):
            r = np.random.default_rng(SEED + 7 * int(t))
            if dname == "random":
                probes = [first] + [int(x) for x in r.choice(PROBE_POOL, 4, replace=False)]
            else:
                probes = designs[dname]
            game = Game(W, int(t), delta)
            sol = Solver(W, delta / 2 + 1e-9)
            for k, g in enumerate(probes):
                sol.update(g, game.score(g))
                Cs[i, k] = len(sol.C) + (1 if g == t else 0)
            G = W[probes]
            dets.append(gram_det(G[:3]))
            dsig.append(float(np.linalg.det(G[:3] @ Sigma @ G[:3].T)))
            conds.append(cond(G[:3]))
            pairs.append({"design": dname, "logdet2": np.log(gram_det(G[:2])),
                          "logdetS2": np.log(np.linalg.det(G[:2] @ Sigma @ G[:2].T)),
                          "C2": Cs[i, 1]})
        row = {"setting": tag, "design": dname,
               "det3": np.mean(dets), "detSigma3": np.mean(dsig), "cond3": np.mean(conds)}
        for k in range(5):
            row[f"medC{k+1}"] = np.median(Cs[:, k])
            row[f"meanC{k+1}"] = Cs[:, k].mean()
        rows.append(row)
        print(f"  {tag} {dname:>10}: medC = {[row[f'medC{k+1}'] for k in range(5)]}")
    words_probe = {k: v for k, v in designs.items()}
    return rows, pairs, words_probe


def exp_noise(W, targets, sigmas, max_guesses=60):
    rows = []
    delta = 1e-4
    for sg in sigmas:
        for solver_name, kw in [("hard_eps", {}),
                                ("wide_eps", {"eps": delta / 2 + 3 * sg + 1e-9}),
                                ("least_squares", {"ls": True})]:
            ns = []
            for t in targets:
                r = np.random.default_rng(SEED + int(t))
                first = int(r.integers(TARGET_POOL))
                n, _ = play(W, int(t), first, pick_random, delta=delta, noise=sg,
                            max_guesses=max_guesses, rng=r, **kw)
                ns.append(n)
            row = {"sigma": sg, "solver": solver_name}
            row.update(summarize(ns, max_guesses))
            rows.append(row)
            print(f"  sigma={sg} {solver_name:>13}: solved {row['solved_%']:.0f}% mean {row['mean']:.2f}")
    return rows


def exp_linear_only(W, targets, ks, delta):
    mu = W.mean(axis=0)
    Sigma = (W - mu).T @ (W - mu) / len(W)
    pool = np.arange(PROBE_POOL)
    first = int(np.random.default_rng(SEED).integers(PROBE_POOL))
    K = max(ks)
    seqs = {"random": [first] + [int(x) for x in np.random.default_rng(SEED + 1).choice(
                np.setdiff1d(pool, [first]), K - 1, replace=False)],
            "D_euclid": greedy_maxdet(W[pool], K, first),
            "D_sigma": greedy_maxdet(W[pool], K, first, M=Sigma)}
    rows = []
    for dname, seq in seqs.items():
        for k in ks:
            G = W[seq[:k]]
            Gp = np.linalg.pinv(G)
            c = cond(G)
            unexpl, ranks, err = [], [], []
            for t in targets:
                s_exact = G @ W[t]
                s = np.round(s_exact / delta) * delta if delta > 0 else s_exact
                th = Gp @ s
                unexpl.append(1 - float(np.linalg.norm(Gp @ s_exact) ** 2))
                err.append(float(np.linalg.norm(W[t] - th) ** 2))
                sims = W @ th
                ranks.append(int((sims > sims[t]).sum()) + 1)
            rows.append({"design": dname, "k": k, "cond": c,
                         "unexplained_exact": np.mean(unexpl),
                         "err_rounded": np.mean(err),
                         "median_rank": np.median(ranks),
                         "top1_%": 100 * np.mean(np.array(ranks) == 1)})
        print(f"  linear {dname:>9} done")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, default=300)
    ap.add_argument("--quick", action="store_true", help="small run for testing")
    args = ap.parse_args()
    nT = 30 if args.quick else args.targets
    os.makedirs(RES, exist_ok=True)
    words, W = load_vocab(os.path.join(ROOT, "data"))
    targets = np.random.default_rng(SEED).choice(TARGET_POOL, nT, replace=False)
    meta = {"n_vocab": len(words), "dim": W.shape[1], "n_targets": nT, "seed": SEED,
            "example_targets": [words[t] for t in targets[:10]]}
    t0 = time.time()

    print("E1/E2: adaptive strategies under different rounding steps")
    rows, tests, tie_spread = [], [], {}
    for delta, cap in [(1e-4, 50), (1e-3, 50), (1e-2, 100)]:
        r, raw, ties = run_adaptive(W, targets, delta, list(ADAPTIVE), cap, f"d={delta:g}")
        rows += r
        tie_spread[f"{delta:g}"] = float(np.max(ties)) if ties else 0.0
        for row in paired_tests(raw):
            row["delta"] = delta
            tests.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "E1_E2_adaptive.csv"), index=False)
    pd.DataFrame(tests).to_csv(os.path.join(RES, "E1_E2_wilcoxon.csv"), index=False)
    meta["S3_max_residual_spread_over_feasible_set"] = tie_spread

    print("E1b: non-adaptive probe designs")
    nrows, pairs = [], []
    for delta in [1e-4, 1e-3, 1e-2]:
        r, p, probes = exp_nonadaptive(W, targets, delta, f"d={delta:g}")
        nrows += r
        for q in p:
            q["delta"] = delta
        pairs += p
    meta["probe_words"] = {k: [words[i] for i in v] for k, v in probes.items()}
    pd.DataFrame(nrows).to_csv(os.path.join(RES, "E1b_nonadaptive.csv"), index=False)
    pdf = pd.DataFrame(pairs)
    pdf.to_csv(os.path.join(RES, "E1b_pairs.csv"), index=False)
    corr = []
    for delta in [1e-4, 1e-3, 1e-2]:
        sub = pdf[(pdf.delta == delta) & (pdf.design.isin(["random", "clustered"]))]
        for col in ["logdet2", "logdetS2"]:
            rho, p = stats.spearmanr(sub[col], np.log(sub.C2 + 1))
            corr.append({"delta": delta, "criterion": col, "spearman_rho": rho, "p": p,
                         "n": len(sub)})
    pd.DataFrame(corr).to_csv(os.path.join(RES, "E1b_det_vs_C2_spearman.csv"), index=False)

    print("E3: noise")
    pd.DataFrame(exp_noise(W, targets, [0.0, 0.002, 0.01])).to_csv(
        os.path.join(RES, "E3_noise.csv"), index=False)

    print("E4: PCA/SVD dimension")
    drows = []
    for r_ in [5, 10, 20, 50, 100, 300]:
        Wr, energy = pca_reduce(W, r_)
        rr, raw, _ = run_adaptive(Wr, targets, 1e-4, ["S1_random", "S4_maxvar"], 50, f"r={r_}")
        for row in rr:
            row["r"] = r_
            row["energy_%"] = 100 * energy
        drows += rr
    pd.DataFrame(drows).to_csv(os.path.join(RES, "E4_dimension.csv"), index=False)

    print("E5: linear system only")
    ks = [1, 2, 3, 5, 10, 25, 50, 100, 150, 200, 250, 299, 300]
    lt = targets[:100]
    pd.DataFrame(exp_linear_only(W, lt, ks, 1e-4)).to_csv(
        os.path.join(RES, "E5_linear_only.csv"), index=False)

    meta["runtime_s"] = time.time() - t0
    with open(os.path.join(RES, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done in {meta['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
