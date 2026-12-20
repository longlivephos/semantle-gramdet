import os
import re
import numpy as np

ALPHA = re.compile(r"^[a-z]+$")


def build_vocab(w2v_path, out_dir, n_vocab=100_000, scan_limit=1_000_000):
    from gensim.models import KeyedVectors
    kv = KeyedVectors.load_word2vec_format(w2v_path, binary=True, limit=scan_limit)
    words, vecs = [], []
    for w in kv.index_to_key:
        if len(w) >= 2 and ALPHA.match(w):
            words.append(w)
            vecs.append(kv[w])
            if len(words) == n_vocab:
                break
    W = np.asarray(vecs, dtype=np.float64)
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "W.npy"), W.astype(np.float32))
    with open(os.path.join(out_dir, "words.txt"), "w") as f:
        f.write("\n".join(words))
    return words, W


def load_vocab(out_dir):
    W = np.load(os.path.join(out_dir, "W.npy")).astype(np.float64)
    with open(os.path.join(out_dir, "words.txt")) as f:
        words = f.read().split("\n")
    return words, W


def pca_reduce(W, r):
    mu = W.mean(axis=0)
    _, S, Vt = np.linalg.svd(W - mu, full_matrices=False)
    Wr = (W - mu) @ Vt[:r].T
    Wr /= np.linalg.norm(Wr, axis=1, keepdims=True)
    energy = (S[:r] ** 2).sum() / (S ** 2).sum()
    return Wr, energy
