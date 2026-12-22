# semantle-gramdet

Code and data pipeline for the paper *Gram-Determinant-Based Guess Selection for
Target Localization in Word Embedding Space: A Case Study on Semantle*
(IF2123 Aljabar Linier dan Geometri, ITB, 2026/2027).

Each Semantle guess `g` returns `round(100 * cos(g, t), 2)`. With unit vectors
this is one linear equation `g . t = s`, so the guesses form a system `G t = s`.
The scripts compare guess-selection rules built on `det(G G^T)` (Gram
determinant), Gram-Schmidt/QR, least squares and the SVD.

## Folder layout

```
src/
  embeddings.py     load word2vec, filter vocabulary, PCA/SVD reduction
  linalg_utils.py   Gram determinant, condition number, pseudoinverse, greedy max-det
  game.py           Semantle simulator, feasible-set solver, strategies S1, S3, S4, S5
experiments/
  prepare_data.py   build data/W.npy + data/words.txt from the word2vec file
  run_all.py        experiments E1-E5 -> results/*.csv, results/meta.json
  make_figures.py   figures/*.pdf and *.png from the CSV files
data/               (generated, not committed) filtered vectors
results/            CSV output of run_all.py
figures/            figures used in the paper
```

## How to reproduce

```bash
pip install -r requirements.txt
# 1. download word2vec-google-news-300 (about 1.7 GB) through gensim-data
python -c "import gensim.downloader as api; print(api.load('word2vec-google-news-300', return_path=True))"
# 2. build the 100k-word vocabulary (prints where it saved it)
python experiments/prepare_data.py --w2v <path printed in step 1>
# 3. run all experiments (300 targets, seed 2026; about 32 min on an Intel Core i7-13650HX laptop CPU)
python experiments/run_all.py --targets 300
#    quick smoke test with 30 targets:  python experiments/run_all.py --quick
# 4. figures
python experiments/make_figures.py
```

All randomness comes from `numpy.random.default_rng` with seed 2026 (plus the
target index), so the same machine gives the same numbers. Different BLAS
libraries can change the last digits of cosines, which can flip a rounding
boundary in rare cases.

## Demo

Needs `data/W.npy` and `data/words.txt` (steps 1 and 2 above). Run from this
folder; nothing is written to disk.

```bash
# exact scores, max-variance strategy
python experiments/demo.py --target coffee --first word --strategy S4_maxvar
# coarser scores (delta 1e-2), max-variance vs random
python experiments/demo.py --target coffee --first word --delta 1e-2 --strategy S4_maxvar
python experiments/demo.py --target coffee --first word --delta 1e-2 --strategy S1_random
# noisy scores, hard filter vs least squares
python experiments/demo.py --target coffee --first word --noise 0.002 --strategy S1_random
python experiments/demo.py --target coffee --first word --noise 0.002 --ls
# linear solve only, random vs max-det probes
python experiments/demo.py --target coffee --linear
```

## Strategy names

| name | type | rule |
|---|---|---|
| random / clustered / D_euclid / D_sigma | non-adaptive probes | random, nearest neighbours, greedy max det(GG^T), greedy max det(G Sigma G^T) |
| S1_random | adaptive | random feasible word |
| S3_maxdet | adaptive | feasible word with largest Gram-Schmidt residual |
| S4_maxvar | adaptive | feasible word maximising g^T Sigma_C g |
| S5_minbucket | adaptive | feasible word minimising expected next feasible-set size |

## License

MIT
