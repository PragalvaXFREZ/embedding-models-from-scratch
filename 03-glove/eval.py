"""Compare GloVe vectors with word2vec vectors: nearest neighbours and analogies.

Run glove.py first (writes data/W.npy, data/W_plus_Wc.npy, data/vocab.txt).
Needs 02-word2vec/data/C.npy from the word2vec run.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

def load(folder, name):
    # Load a vector table and its word list, and scale every row to length 1 so dot = cosine.
    vecs = np.load(os.path.join(HERE, folder, name))
    with open(os.path.join(HERE, folder, "vocab.txt")) as f:
        vocab = f.read().split("\n")
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True), vocab

models = {
    "glove W     ": load("data", "W.npy"),
    "glove W+Wc  ": load("data", "W_plus_Wc.npy"),
    "word2vec C  ": load(os.path.join("..", "02-word2vec", "data"), "C.npy"),
}

def nearest(vecs, vocab, word, k=6):
    sims = vecs @ vecs[vocab.index(word)]          # cosine with every word
    best = np.argsort(-sims)[1:k + 1]              # top k, skipping the word itself
    return [vocab[j] for j in best]

def analogy(vecs, vocab, a, b, c, k=3):
    # "a is to b as c is to ?"  ->  b - a + c, then the closest word
    idx = [vocab.index(w) for w in (a, b, c)]
    x = vecs[idx[1]] - vecs[idx[0]] + vecs[idx[2]]
    sims = vecs @ (x / np.linalg.norm(x))
    sims[idx] = -1                                 # don't let it answer with one of the input words
    return [vocab[j] for j in np.argsort(-sims)[:k]]

for w in ["france", "king", "three", "computer"]:
    print(f"\n{w}")
    for name, (vecs, vocab) in models.items():
        print("  ", name, nearest(vecs, vocab, w))

for a, b, c in [("man", "king", "woman"), ("france", "paris", "italy"), ("big", "bigger", "small")]:
    print(f"\n{a} : {b} :: {c} : ?")
    for name, (vecs, vocab) in models.items():
        print("  ", name, analogy(vecs, vocab, a, b, c))