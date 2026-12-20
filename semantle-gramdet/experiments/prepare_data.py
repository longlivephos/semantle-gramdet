import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from embeddings import build_vocab

ap = argparse.ArgumentParser()
ap.add_argument("--w2v", required=True)
ap.add_argument("--n_vocab", type=int, default=100_000)
args = ap.parse_args()
words, W = build_vocab(args.w2v, os.path.join(ROOT, "data"), n_vocab=args.n_vocab)
print(f"saved {len(words)} words x {W.shape[1]} dims to data/")
