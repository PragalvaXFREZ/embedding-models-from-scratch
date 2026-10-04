"""GloVe in NumPy, following Pennington, Socher and Manning (2014).

Read top to bottom: load words, count neighbours, initialise vectors, train.
Importing this file does not train or overwrite any saved vectors.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
TEXT8 = HERE.parent / "02-word2vec/data/text8"
DATA_DIR = HERE / "data"


def load_corpus(path=TEXT8, max_words=2_000_000, min_count=5):
    """Give frequent words IDs, then remove rare words before windowing."""
    if max_words < 1 or min_count < 1:
        raise ValueError("max_words and min_count must be positive")
    # text8 is one long line. Read chunks so a short experiment does not load
    # the entire corpus. Keep the unfinished word for the next chunk.
    words, tail = [], ""
    with Path(path).open() as source:
        while len(words) < max_words:
            chunk = source.read(65536)
            if not chunk:
                words.extend(tail.split())
                break
            text = tail + chunk
            parts = text.split()
            tail = parts.pop() if text and not text[-1].isspace() else ""
            words.extend(parts)
    words = words[:max_words]
    counts = Counter(words)
    vocab = [word for word, count in counts.most_common() if count >= min_count]
    if len(vocab) < 2:
        raise ValueError("Need at least two retained words; use more text or a lower min_count")
    word2id = {word: i for i, word in enumerate(vocab)}
    corpus = [word2id[word] for word in words if word in word2id]
    frequencies = np.array([counts[word] for word in vocab])
    return corpus, vocab, frequencies


def cooccurrences(corpus, window=10):
    """Store only observed pairs, adding 1 / distance in both directions."""
    if window < 1:
        raise ValueError("window must be positive")
    counts = defaultdict(float)
    for pos, i in enumerate(corpus):
        for distance in range(1, min(window, pos) + 1):
            j = corpus[pos - distance]
            counts[i, j] += 1.0 / distance
            counts[j, i] += 1.0 / distance
    # Dictionary insertion order preserves the scratchpad's training order.
    rows = np.fromiter((i for i, j in counts), dtype=np.int32)
    cols = np.fromiter((j for i, j in counts), dtype=np.int32)
    values = np.fromiter(counts.values(), dtype=np.float64)
    return rows, cols, values


def weighting(values, x_max=10.0, alpha=0.75):
    """Reduce the influence of small counts; cap the weight at one."""
    if x_max <= 0 or not 0 < alpha <= 1:
        raise ValueError("x_max must be positive and alpha must be in (0, 1]")
    # x_max=10 is this experiment's setting, not the paper's x_max=100.
    return np.minimum((np.asarray(values) / x_max) ** alpha, 1.0)


class GloVe:
    """Two vector tables and two biases, with a running gradient total each."""

    def __init__(self, vocab_size, dimensions=100, seed=0):
        if vocab_size < 2 or dimensions < 1:
            raise ValueError("Need at least two words and one dimension")
        self.rng = np.random.default_rng(seed)
        self.W = (self.rng.random((vocab_size, dimensions)) - 0.5) / dimensions
        self.Wc = (self.rng.random((vocab_size, dimensions)) - 0.5) / dimensions
        self.b = np.zeros(vocab_size)
        self.bc = np.zeros(vocab_size)
        self.gW = np.ones_like(self.W)
        self.gWc = np.ones_like(self.Wc)
        self.gb = np.ones(vocab_size)
        self.gbc = np.ones(vocab_size)

    def predict(self, rows, cols):
        return np.sum(self.W[rows] * self.Wc[cols], axis=1) + self.b[rows] + self.bc[cols]

    def train_epoch(self, rows, cols, log_values, weights, learning_rate=0.05):
        """Visit every observed cell once in a newly shuffled order."""
        if not len(rows) or learning_rate <= 0:
            raise ValueError("Need observed cells and a positive learning rate")
        W, Wc, b, bc = self.W, self.Wc, self.b, self.bc
        gW, gWc, gb, gbc = self.gW, self.gWc, self.gb, self.gbc
        total = 0.0
        for k in self.rng.permutation(len(rows)):
            i, j = rows[k], cols[k]
            diff = W[i] @ Wc[j] + b[i] + bc[j] - log_values[k]
            total += weights[k] * diff * diff
            fdiff = weights[k] * diff
            # Both gradients use the OLD vectors. Updating W first and then
            # calculating grad_wj would change the method.
            grad_wi = fdiff * Wc[j]
            grad_wj = fdiff * W[i]
            # These are gradients of HALF the weighted squared error. The
            # displayed loss omits that half, exactly as in the scratchpad.
            W[i] -= learning_rate * grad_wi / np.sqrt(gW[i])
            Wc[j] -= learning_rate * grad_wj / np.sqrt(gWc[j])
            b[i] -= learning_rate * fdiff / np.sqrt(gb[i])
            bc[j] -= learning_rate * fdiff / np.sqrt(gbc[j])
            # The current gradient enters the totals AFTER the update.
            gW[i] += grad_wi ** 2
            gWc[j] += grad_wj ** 2
            gb[i] += fdiff ** 2
            gbc[j] += fdiff ** 2
        # This averages errors encountered DURING training, not a fresh
        # evaluation of the final parameters on all cells.
        return total / len(rows)

    def save(self, folder, vocab):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "W.npy", self.W)
        np.save(folder / "W_plus_Wc.npy", self.W + self.Wc)
        (folder / "vocab.txt").write_text("\n".join(vocab))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=int, default=2_000_000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--dimensions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--x-max", type=float, default=10)
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    start = perf_counter()
    corpus, vocab, _ = load_corpus(max_words=args.words)
    rows, cols, values = cooccurrences(corpus, args.window)
    weights, targets = weighting(values, args.x_max), np.log(values)
    model = GloVe(len(vocab), args.dimensions, args.seed)
    print(f"{len(vocab):,} words; {len(corpus):,} retained positions; {len(rows):,} observed cells")
    print(f"Preparation: {perf_counter() - start:.2f} seconds")
    for epoch in range(1, args.epochs + 1):
        start = perf_counter()
        loss = model.train_epoch(rows, cols, targets, weights)
        print(f"Epoch {epoch}: loss {loss:.5f}; {perf_counter() - start:.2f} seconds", flush=True)
    model.save(args.output, vocab)


if __name__ == "__main__":
    main()
