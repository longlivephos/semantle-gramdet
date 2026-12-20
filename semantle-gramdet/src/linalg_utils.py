import numpy as np


def gram_det(G):
    return float(np.linalg.det(G @ G.T))


def cond(G):
    s = np.linalg.svd(G, compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 0 else np.inf


def min_norm_solution(G, s):
    return np.linalg.pinv(G) @ s


def residual_sq(Q, X):
    if Q is None:
        return np.einsum("ij,ij->i", X, X)
    P = X @ Q
    return np.einsum("ij,ij->i", X, X) - np.einsum("ij,ij->i", P, P)


def greedy_maxdet(X, k, first, M=None):
    if M is None:
        Y = X
    else:
        evals, evecs = np.linalg.eigh(M)
        L = evecs * np.sqrt(np.clip(evals, 0, None))
        Y = X @ L
    chosen = [first]
    basis = [Y[first] / np.linalg.norm(Y[first])]
    res = np.einsum("ij,ij->i", Y, Y) - (Y @ basis[0]) ** 2
    for _ in range(k - 1):
        res[chosen] = -np.inf
        j = int(np.argmax(res))
        v = Y[j] - sum((Y[j] @ b) * b for b in basis)
        v /= np.linalg.norm(v)
        basis.append(v)
        chosen.append(j)
        res = res - (Y @ v) ** 2
    return chosen
