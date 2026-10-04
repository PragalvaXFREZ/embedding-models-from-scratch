"""Reproducible timing, quality measurements, and blog figures.

Examples:
  python evaluate.py run --words 30000 --epochs 1 5 10 --seeds 0 1 2
  python evaluate.py saved
  python evaluate.py plot results/pilot

Run sequentially with one numerical-library thread for comparable CPU timings.
Existing vectors in data/ are never overwritten by this script.
"""

import os
# Set before NumPy is imported. A caller can deliberately override these.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import csv
import hashlib
import heapq
import json
import platform
import random
import shutil
import sys
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from glove import GloVe, HERE, TEXT8, cooccurrences, load_corpus, weighting

SOURCES = {
    "questions-words.txt": "https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt",
    "wordsim353.zip": "https://www.gabrilovich.com/resources/data/wordsim353/wordsim353.zip",
}
PROBES = ["france", "king", "three", "computer", "woman", "water"]
COLORS = {"GloVe W": "#287D8E", "GloVe W+Wc": "#D17835", "Word2Vec": "#7662A5"}
CATEGORY_LABELS = {
    "capital-common-countries": "Common capitals",
    "capital-world": "World capitals",
    "currency": "Currencies",
    "city-in-state": "Cities and states",
    "family": "Family",
    "gram1-adjective-to-adverb": "Adjective to adverb",
    "gram2-opposite": "Opposites",
    "gram3-comparative": "Comparatives",
    "gram4-superlative": "Superlatives",
    "gram5-present-participle": "-ing forms",
    "gram6-nationality-adjective": "Nationalities",
    "gram7-past-tense": "Past tense",
    "gram8-plural": "Plurals",
    "gram9-plural-verbs": "Plural verbs",
}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def datasets(folder=HERE / "benchmarks"):
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if not (folder / name).exists():
            urllib.request.urlretrieve(url, folder / name)
    analogies, group = [], None
    for line in (folder / "questions-words.txt").read_text().splitlines():
        if line.startswith(":"):
            group = line[2:]
        elif line.strip():
            analogies.append((group, *line.lower().split()))
    with zipfile.ZipFile(folder / "wordsim353.zip") as archive:
        name = next(n for n in archive.namelist() if n.endswith("combined.csv"))
        lines = archive.read(name).decode("utf-8-sig").splitlines()
        similarity = [(a.lower(), b.lower(), float(score)) for a, b, score in list(csv.reader(lines))[1:]]
    return analogies, similarity


def unit_vectors(vectors):
    vectors = np.asarray(vectors, dtype=float)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Expected a finite matrix of word vectors")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)


def average_ranks(values):
    """Equal values receive the average of their positions in sorted order."""
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + stop - 1) / 2
        start = stop
    return ranks


def correlation(a, b):
    if len(a) < 3:
        return None
    a, b = average_ranks(a), average_ranks(b)
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def quality(vectors, vocab, analogies, similarity):
    """Score all covered questions, searching the entire supplied vocabulary."""
    if len(vectors) != len(vocab) or len(set(vocab)) != len(vocab):
        raise ValueError("Vector rows must match a unique vocabulary")
    unit = unit_vectors(vectors)
    ids = {word: i for i, word in enumerate(vocab)}
    covered = [(group, *(ids[w] for w in words)) for group, *words in analogies if all(w in ids for w in words)]
    categories = {g: {"total": 0, "covered": 0, "correct": 0, "top5": 0} for g, *_ in analogies}
    for group, *_ in analogies:
        categories[group]["total"] += 1
    reciprocal = 0.0
    # Limit the score matrix to 64 questions to bound memory use.
    for offset in range(0, len(covered), 64):
        batch = covered[offset:offset + 64]
        indices = np.array([row[1:] for row in batch])
        a, b, c, answer = indices.T
        queries = unit[b] - unit[a] + unit[c]
        valid = np.linalg.norm(queries, axis=1) > 0
        scores = unit_vectors(queries) @ unit.T
        for row, (group, *_) in enumerate(batch):
            scores[row, [a[row], b[row], c[row]]] = -np.inf
            # Pessimistic rank for ties: zero vectors cannot win by row order.
            target = scores[row, answer[row]]
            rank = int(np.count_nonzero(scores[row] >= target)) if valid[row] else len(vocab)
            record = categories[group]
            record["covered"] += 1
            record["correct"] += int(rank == 1)
            record["top5"] += int(rank <= 5)
            reciprocal += 1.0 / rank
    human, predicted = [], []
    for a, b, score in similarity:
        if a in ids and b in ids:
            human.append(score)
            predicted.append(float(unit[ids[a]] @ unit[ids[b]]))
    neighbours = {}
    for word in PROBES:
        if word not in ids:
            neighbours[word] = None
            continue
        scores = unit @ unit[ids[word]]
        scores[ids[word]] = -np.inf
        top = np.argsort(-scores, kind="stable")[:min(6, len(vocab) - 1)]
        neighbours[word] = [{"word": vocab[i], "cosine": float(scores[i])} for i in top]
    count = len(covered)
    return {
        "analogy_total": len(analogies), "analogy_covered": count,
        "analogy_accuracy": sum(x["correct"] for x in categories.values()) / count if count else None,
        "analogy_top5": sum(x["top5"] for x in categories.values()) / count if count else None,
        "analogy_mrr": reciprocal / count if count else None,
        "categories": categories,
        "similarity_total": len(similarity), "similarity_covered": len(human),
        "similarity_spearman": correlation(human, predicted),
        "neighbours": neighbours,
        "zero_vectors": int(np.sum(np.linalg.norm(vectors, axis=1) == 0)),
    }


class Word2Vec:
    """The existing skip-gram model with hierarchical softmax, instrumented.

A path through a binary tree replaces scoring every possible context word.
The initial unused random draw matches 02-word2vec/word2vec.py exactly.
"""

    @staticmethod
    def prepare(corpus, frequencies, window=5, seed=0):
        rng = random.Random(seed)
        pairs = []
        for pos, center in enumerate(corpus):
            radius = rng.randint(1, window)
            for j in range(max(0, pos - radius), min(len(corpus), pos + radius + 1)):
                if j != pos:
                    pairs.append((center, corpus[j]))
        size = len(frequencies)
        heap = [(int(count), i) for i, count in enumerate(frequencies)]
        heapq.heapify(heap)
        parent, turn = {}, {}
        next_id = size
        while len(heap) > 1:
            c1, a = heapq.heappop(heap)
            c2, b = heapq.heappop(heap)
            parent[a] = parent[b] = next_id
            turn[a], turn[b] = 0, 1
            heapq.heappush(heap, (c1 + c2, next_id))
            next_id += 1
        paths = []
        for word in range(size):
            nodes, turns = [], []
            while word != next_id - 1:
                nodes.append(parent[word] - size)
                turns.append(turn[word])
                word = parent[word]
            paths.append((np.array(nodes[::-1]), np.array(turns[::-1])))
        return pairs, paths

    def __init__(self, size, dimensions, seed):
        rng = np.random.default_rng(seed)
        rng.random((size, dimensions))  # Preserve the scratchpad's first draw.
        self.C = (rng.random((size, dimensions)) - 0.5) / dimensions
        self.forks = np.zeros((size - 1, dimensions))

    def train_epoch(self, pairs, paths, epoch, total_epochs):
        total = 0.0
        for i, (center, context) in enumerate(pairs):
            progress = ((epoch - 1) * len(pairs) + i) / (total_epochs * len(pairs))
            lr = max(0.025 * (1 - progress), 0.025 * 0.0001)
            rows, turns = paths[context]
            h = self.C[center]
            scores = self.forks[rows] @ h
            p = 1 / (1 + np.exp(-scores))
            # Same binary cross-entropy, calculated without log(0).
            total += np.sum(np.logaddexp(0, scores) - turns * scores)
            error = p - turns
            grad_h = error @ self.forks[rows]
            self.forks[rows] -= lr * np.outer(error, h)
            self.C[center] -= lr * grad_h
        return total / len(pairs)


def write_results(folder, data):
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / "results.tmp"
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(folder / "results.json")
    rows = [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in data["measurements"]]
    if rows:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with (folder / "metrics.csv").open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


def metadata(args):
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
        "cpu": next((line.split(":", 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')), platform.processor()) if Path('/proc/cpuinfo').exists() else platform.processor(),
        "threads": {v: os.environ.get(v) for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "sources": {name: {"url": url, "sha256": digest(HERE / "benchmarks" / name)} for name, url in SOURCES.items()},
        "code_sha256": {name: digest(HERE / name) for name in ("glove.py", "evaluate.py")},
    }


def run(args):
    analogies, similarity = datasets()
    start = perf_counter()
    corpus, vocab, frequencies = load_corpus(max_words=args.words)
    corpus_seconds = perf_counter() - start
    data = {"metadata": metadata(args), "measurements": [], "epochs": []}
    data["metadata"].update({"corpus_sha256": digest(TEXT8), "vocabulary_size": len(vocab), "retained_positions": len(corpus), "corpus_seconds": corpus_seconds,
        "note": "Independent completed Word2Vec budgets with decay across each whole run; GloVe fixed-rate checkpoints share a trajectory. Timing excludes evaluation, saving and dataset downloads. Reused preparation is charged to each run. Windows: GloVe 10, Word2Vec 5. Float64, no subsampling."})
    (args.output / "vocab.txt").write_text("\n".join(vocab))
    start = perf_counter()
    rows, cols, values = cooccurrences(corpus)
    weights, targets = weighting(values, args.x_max), np.log(values)
    glove_prep = perf_counter() - start
    data["metadata"]["glove_cells"] = len(rows)
    for seed in args.seeds:
        start = perf_counter()
        model = GloVe(len(vocab), args.dimensions, seed)
        initialization = perf_counter() - start
        training = 0.0
        # Epoch 0 records the untrained baseline, including the bias of the tests.
        for epoch in range(max(args.epochs) + 1):
            if epoch:
                start = perf_counter()
                loss = model.train_epoch(rows, cols, targets, weights)
                seconds = perf_counter() - start
                training += seconds
                data["epochs"].append(dict(model="GloVe", seed=seed, budget=max(args.epochs), epoch=epoch, seconds=seconds, loss=loss))
                print(f"GloVe seed {seed} epoch {epoch}: {seconds:.2f}s, loss {loss:.5f}", flush=True)
            if epoch in [0, *args.epochs]:
                for name, vectors in (("GloVe W", model.W), ("GloVe W+Wc", model.W + model.Wc)):
                    start = perf_counter()
                    scores = quality(vectors, vocab, analogies, similarity)
                    data["measurements"].append(dict(model=name, seed=seed, epoch=epoch, training_seconds=training, preparation_seconds=corpus_seconds + glove_prep, initialization_seconds=initialization, total_seconds=corpus_seconds + glove_prep + initialization + training, evaluation_seconds=perf_counter() - start, **scores))
                write_results(args.output, data)
        del model
    del rows, cols, values, weights, targets
    for seed in args.seeds:
        start = perf_counter()
        pairs, paths = Word2Vec.prepare(corpus, frequencies, seed=seed)
        preparation = corpus_seconds + perf_counter() - start
        for budget in [0, *args.epochs]:
            start = perf_counter()
            model = Word2Vec(len(vocab), args.dimensions, seed)
            initialization = perf_counter() - start
            training = 0.0
            for epoch in range(1, budget + 1):
                start = perf_counter()
                loss = model.train_epoch(pairs, paths, epoch, budget)
                seconds = perf_counter() - start
                training += seconds
                data["epochs"].append(dict(model="Word2Vec", seed=seed, budget=budget, epoch=epoch, seconds=seconds, loss=loss))
                print(f"Word2Vec seed {seed} budget {budget} epoch {epoch}: {seconds:.2f}s, loss {loss:.5f}", flush=True)
            start = perf_counter()
            scores = quality(model.C, vocab, analogies, similarity)
            data["measurements"].append(dict(model="Word2Vec", seed=seed, epoch=budget, training_seconds=training, preparation_seconds=preparation, initialization_seconds=initialization, total_seconds=preparation + initialization + training, evaluation_seconds=perf_counter() - start, pairs=len(pairs), **scores))
            write_results(args.output, data)
        del pairs, paths, model
    data["metadata"]["complete"] = True
    write_results(args.output, data)
    plot(args.output)


def saved(args):
    analogies, similarity = datasets()
    data = {"metadata": metadata(args), "measurements": [], "epochs": []}
    specs = [("GloVe W", HERE / "data", "W.npy"), ("GloVe W+Wc", HERE / "data", "W_plus_Wc.npy"), ("Word2Vec", HERE.parent / "02-word2vec/data", "C.npy")]
    loaded = [(name, folder, file, (folder / "vocab.txt").read_text().splitlines()) for name, folder, file in specs]
    shared = set.intersection(*(set(vocab) for _, _, _, vocab in loaded))
    vocab = [w for w in loaded[0][3] if w in shared]
    data["metadata"].update({"vocabulary_size": len(vocab), "note": "Existing artifacts, evaluated over a shared vocabulary. Training provenance, epochs and timing are unverified; no timing inferred from file timestamps."})
    for name, folder, filename, original_vocab in loaded:
        vectors = np.load(folder / filename)
        if len(vectors) != len(original_vocab):
            raise ValueError(f"Vocabulary mismatch: {folder / filename}")
        ids = {w: i for i, w in enumerate(original_vocab)}
        vectors = vectors[[ids[w] for w in vocab]]
        start = perf_counter()
        result = quality(vectors, vocab, analogies, similarity)
        data["measurements"].append(dict(model=name, seed=None, epoch=None, evaluation_seconds=perf_counter() - start, embedding_sha256=digest(folder / filename), vocabulary_sha256=digest(folder / "vocab.txt"), **result))
        print(name, 'analogy accuracy:', result['analogy_accuracy'], 'similarity:', result['similarity_spearman'], flush=True)
        write_results(args.output, data)
    data["metadata"]["complete"] = True
    write_results(args.output, data)
    plot(args.output)


def plot(folder):
    data = json.loads((folder / "results.json").read_text())
    rows = data["measurements"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "figure.facecolor": "white", "savefig.facecolor": "white", "svg.fonttype": "none"})
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    is_run = bool(rows and rows[0]["epoch"] is not None)
    subtitle = (f"{data['metadata']['arguments']['words']:,} input words | {data['metadata']['vocabulary_size']:,} vocabulary entries | {len(data['metadata']['arguments']['seeds'])} seeds" if is_run else f"Existing saved vectors | {data['metadata']['vocabulary_size']:,} shared words | training history unverified")

    coverage = rows[0]
    coverage_note = (f"Coverage: {coverage['analogy_covered']:,}/{coverage['analogy_total']:,} analogies; "
                     f"{coverage['similarity_covered']}/{coverage['similarity_total']} word pairs. "
                     "Scores describe covered examples only.")

    def finish(fig, name, detail=""):
        fig.text(0.01, 0.038, subtitle + (" | " + detail if detail else ""), fontsize=8, color="#59636E")
        fig.text(0.01, 0.012, coverage_note, fontsize=8, color="#59636E")
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        for suffix in ("png", "svg"):
            fig.savefig(figures / f"{name}.{suffix}", dpi=180)
        plt.close(fig)

    def curves(ax, key, xkey="epoch"):
        for name, color in COLORS.items():
            subset = [r for r in rows if r["model"] == name and r.get(key) is not None]
            points = []
            for epoch in sorted({r["epoch"] for r in subset}):
                selected = [r for r in subset if r["epoch"] == epoch]
                y = [r[key] for r in selected]
                points.append((np.mean([r[xkey] for r in selected]), np.mean(y), min(y), max(y)))
            if points:
                x, y, low, high = np.array(points).T
                ax.plot(x, y, "o-", label=name, color=color, markersize=5)
                ax.fill_between(x, low, high, color=color, alpha=.12)
        ax.grid(axis="y", alpha=.18)
        ax.legend(frameon=False, fontsize=9)

    if is_run:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        for ax, key, title in zip(axes, ("similarity_spearman", "analogy_accuracy"), ("Agreement with human word ratings", "Correct analogy answers")):
            curves(ax, key)
            ax.set(xlabel="Completed epochs", ylabel="Rank correlation" if key.startswith("similarity") else "Fraction correct", title=title)
        finish(fig, "quality_by_epoch", "Lines: means; shading: seed ranges")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        for ax, key, title in zip(axes, ("similarity_spearman", "analogy_accuracy"), ("Word ratings versus elapsed time", "Analogies versus elapsed time")):
            curves(ax, key, "total_seconds")
            ax.set(xlabel="Preparation + initialisation + training (seconds)", ylabel="Rank correlation" if key.startswith("similarity") else "Fraction correct", title=title)
        finish(fig, "quality_by_time", "Lines: means; shading: seed ranges")
        fig, ax = plt.subplots(figsize=(8, 4.6))
        labels, prepare, train, colors = [], [], [], []
        for name in ("GloVe W", "Word2Vec"):
            for epoch in sorted({r["epoch"] for r in rows if r["epoch"] > 0}):
                selected = [r for r in rows if r["model"] == name and r["epoch"] == epoch]
                if not selected:
                    continue
                labels.append(f"{'GloVe' if name.startswith('GloVe') else name}\n{epoch} {'epoch' if epoch == 1 else 'epochs'}")
                prepare.append(np.mean([r["preparation_seconds"] + r["initialization_seconds"] for r in selected]))
                train.append(np.mean([r["training_seconds"] for r in selected]))
                colors.append(COLORS[name])
        x = np.arange(len(labels))
        ax.bar(x, prepare, color="#CFD6DC", label="Preparation + initialisation")
        bars = ax.bar(x, train, bottom=prepare, color=colors)
        ax.bar_label(bars, labels=[f"{p + t:.1f}" for p, t in zip(prepare, train)], padding=3, fontsize=9)
        ax.margins(y=.12)
        ax.set(xticks=x, xticklabels=labels, ylabel="Seconds (mean across seeds)", title="The cost of a completed run")
        ax.legend(handles=[Patch(color="#CFD6DC", label="Preparation + initialisation"),
                           Patch(color=COLORS["GloVe W"], label="GloVe training"),
                           Patch(color=COLORS["Word2Vec"], label="Word2Vec training")], frameon=False)
        finish(fig, "time_breakdown")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        for ax, name in zip(axes, ("GloVe", "Word2Vec")):
            subset = [r for r in data["epochs"] if r["model"] == name]
            for budget in sorted({r["budget"] for r in subset}):
                selected = [r for r in subset if r["budget"] == budget]
                epochs = sorted({r["epoch"] for r in selected})
                ax.plot(epochs, [np.mean([r["loss"] for r in selected if r["epoch"] == e]) for e in epochs], "o-", label=f"{budget}-epoch schedule")
            ax.set(xlabel="Epoch", ylabel="Mean error during training", title=name)
            ax.legend(frameon=False, fontsize=9)
            ax.grid(axis="y", alpha=.18)
        finish(fig, "training_losses_separate_scales")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        for ax, key, title in zip(axes, ("similarity_spearman", "analogy_accuracy"), ("Agreement with human word ratings", "Correct analogy answers")):
            valid = [r for r in rows if r.get(key) is not None]
            ax.bar([r["model"] for r in valid], [r[key] for r in valid], color=[COLORS[r["model"]] for r in valid])
            ax.set(title=title, ylabel="Rank correlation" if key.startswith("similarity") else "Fraction correct")
        finish(fig, "saved_quality")
    final_epoch = max(r["epoch"] for r in rows) if is_run else None
    selected = [r for r in rows if r["epoch"] == final_epoch]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    categories = list(selected[0]["categories"])
    matrix = []
    for name in COLORS:
        group = [r for r in selected if r["model"] == name]
        matrix.append([np.mean([r["categories"][c]["correct"] / r["categories"][c]["covered"] for r in group if r["categories"][c]["covered"]]) if any(r["categories"][c]["covered"] for r in group) else np.nan for c in categories])
    picture = ax.imshow(np.ma.masked_invalid(matrix), cmap="YlGnBu", vmin=0, vmax=max(.1, float(np.nanmax(matrix))) if np.isfinite(matrix).any() else 1, aspect="auto")
    category_labels = [f"{CATEGORY_LABELS.get(c, c)}\n({selected[0]['categories'][c]['covered']} covered)" for c in categories]
    ax.set(xticks=range(len(categories)), xticklabels=category_labels, yticks=range(3), yticklabels=list(COLORS), title=f"Analogy accuracy by category{' at epoch ' + str(final_epoch) if is_run else ''}")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, "N/A" if np.isnan(value) else f"{value:.1%}", ha="center", va="center", fontsize=8, color="black" if np.isnan(value) or value < picture.norm.vmax*.6 else "white")
    fig.colorbar(picture, ax=ax, label="Fraction correct among covered questions")
    finish(fig, "analogy_categories")
    # A fixed set of queries makes successes and failures equally visible.
    fig, axes = plt.subplots(4, 3, figsize=(11, 10))
    for column, name in enumerate(COLORS):
        record = next(r for r in selected if r["model"] == name)
        for row_index, query in enumerate(PROBES[:4]):
            ax = axes[row_index, column]
            neighbours = record["neighbours"][query]
            ax.set_title(f"{query} / {name}", fontsize=10, loc="left")
            if neighbours:
                labels = [n["word"] for n in neighbours]
                scores = [n["cosine"] for n in neighbours]
                ax.barh(range(len(labels)), scores, color=COLORS[name], alpha=.85)
                ax.set(yticks=range(len(labels)), yticklabels=labels, xlim=(-.1, 1.05))
                ax.invert_yaxis()
                ax.tick_params(axis="both", labelsize=8)
                ax.set_xlabel("Cosine similarity", fontsize=8)
            else:
                ax.text(.5, .5, "Word absent from vocabulary", ha="center", va="center", fontsize=9)
                ax.set_axis_off()
    finish(fig, "neighbour_comparison", f"Examples: seed {selected[0]['seed']}, epoch {final_epoch}" if is_run else "Illustrative neighbours")
    lines = ["# Evaluation results", "", subtitle, "", data["metadata"].get("note", ""), "", "Scores use covered examples only. Missing words are excluded and coverage is reported below. WordSim-353 measures relatedness as well as similarity. Analogy answers search the full evaluation vocabulary and exclude the three input words. Tied answers receive the worst tied rank. Seed ranges are not confidence intervals.", "", "| Model | Epoch | Seed | Analogy coverage | Correct | Top 5 | Word-pair coverage | Rank correlation |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return "N/A" if value is None else f"{value:.4f}"
    for row in rows:
        epoch_label = row['epoch'] if row['epoch'] is not None else "Unknown"
        seed_label = row['seed'] if row['seed'] is not None else "Unknown"
        lines.append(f"| {row['model']} | {epoch_label} | {seed_label} | {row['analogy_covered']}/{row['analogy_total']} | {fmt(row['analogy_accuracy'])} | {fmt(row['analogy_top5'])} | {row['similarity_covered']}/{row['similarity_total']} | {fmt(row['similarity_spearman'])} |")
    if is_run:
        lines += ["", "## Mean time across seeds", "", "Model-building time excludes evaluation and file writes. Both GloVe representations share the same training run.", "", "| Model | Epochs | Preparation (s) | Initialisation (s) | Training (s) | Total (s) |", "|---|---:|---:|---:|---:|---:|"]
        for name in ("GloVe W", "Word2Vec"):
            for epoch in sorted({r['epoch'] for r in rows if r['epoch'] > 0}):
                group = [r for r in rows if r['model'] == name and r['epoch'] == epoch]
                times = [np.mean([r[key] for r in group]) for key in ("preparation_seconds", "initialization_seconds", "training_seconds", "total_seconds")]
                lines.append(f"| {'GloVe' if name == 'GloVe W' else name} | {epoch} | " + " | ".join(f"{t:.2f}" for t in times) + " |")
    lines += ["", "## Neighbour examples", "", "Examples use the final evaluated epoch and first recorded seed for new runs, or the existing vectors for saved evaluations. They are illustrations, not an aggregate score.", "", "| Query | Model | Neighbours, closest first |", "|---|---|---|"]
    for name in COLORS:
        row = next(r for r in selected if r["model"] == name)
        for word, neighbours in row["neighbours"].items():
            rendered = ", ".join(f"{n['word']} ({n['cosine']:.2f})" for n in neighbours) if neighbours else "Word absent"
            lines.append(f"| {word} | {name} | {rendered} |")
    lines += ["", "## Sources", "", *[f"- [{name}]({url})" for name, url in SOURCES.items()], "", "The JSON includes file hashes, settings, per-category coverage, timings and individual seed results. Figures can be regenerated without training."]
    (folder / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--words", type=int, default=30_000)
    runner.add_argument("--epochs", type=int, nargs="+", default=[1, 5, 10])
    runner.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    runner.add_argument("--dimensions", type=int, default=100)
    runner.add_argument("--x-max", type=float, default=10)
    runner.add_argument("--output", type=Path, default=HERE / "results/pilot")
    existing = sub.add_parser("saved")
    existing.add_argument("--output", type=Path, default=HERE / "results/saved")
    plotting = sub.add_parser("plot")
    plotting.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "plot":
        plot(args.folder)
        return
    if args.command == "run":
        if min(args.epochs) < 1 or args.dimensions < 1 or args.x_max <= 0 or min(args.seeds) < 0 or args.words < 1:
            parser.error("epochs, dimensions, words and x-max must be positive; seeds must be nonnegative")
        args.epochs = sorted(set(args.epochs))
        args.seeds = list(dict.fromkeys(args.seeds))
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "results.json").exists():
        parser.error("This output already contains results; choose a new --output directory")
    source = args.output / "source"
    source.mkdir(exist_ok=True)
    for filename in ("glove.py", "evaluate.py"):
        shutil.copyfile(HERE / filename, source / filename)
    (run if args.command == "run" else saved)(args)


if __name__ == "__main__":
    main()
