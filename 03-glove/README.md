# GloVe from scratch

Start with [glove.ipynb](glove.ipynb) to work through the calculations. Read
[glove.py](glove.py) for the commented NumPy implementation. Use
[evaluate.py](evaluate.py) for experiments and publication figures.
See [RESULTS.md](RESULTS.md) for the completed runs and a guide to the figures.

The architecture and updates match the original scratchpad: two vector tables,
two biases, distance-weighted counts, and the same adaptive step sizes. The
scratchpad's `x_max=10` remains the default. The
[paper](https://nlp.stanford.edu/pubs/glove.pdf) uses `100`; this is a setting to
investigate, not an architecture change.

## Run the lesson

Select this repository's Python environment as the notebook kernel and run all
cells. It uses 10,000 input words, trains for three epochs, and does not save over
the existing embeddings. The last section only reads benchmark results.

From the repository root, train the original two-million-word configuration:

```bash
.venv/bin/python 03-glove/glove.py --output 03-glove/data/new-run
```

`glove.py` defaults to `data/` when no output is supplied, matching the old
script. Use a separate output directory to preserve existing vectors.

## Run evaluations

```bash
# A quick study: three seeds, completed 1-, 5-, and 10-epoch budgets.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python 03-glove/evaluate.py run \
  --words 30000 --epochs 1 5 10 --seeds 0 1 2 \
  --output 03-glove/results/my-pilot

# A larger comparison, using the same architecture and dimensions.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python 03-glove/evaluate.py run \
  --words 100000 --epochs 1 5 --seeds 0 1 2 \
  --output 03-glove/results/my-comparison

# Score the vectors already saved by the original scripts.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python 03-glove/evaluate.py saved \
  --output 03-glove/results/my-saved-evaluation

# Redraw figures without training or downloading anything.
.venv/bin/python 03-glove/evaluate.py plot 03-glove/results/my-pilot

# Investigate the threshold separately, keeping all other settings fixed.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python 03-glove/evaluate.py run \
  --words 30000 --epochs 1 5 10 --seeds 0 1 2 --x-max 100 \
  --output 03-glove/results/threshold-100
```

A run refuses to replace an existing `results.json`. Each experiment writes:

- `results.json`: settings, hashes, machine information, per-epoch timing and
  losses, coverage, scores by category, and neighbours for every evaluated point.
- `metrics.csv`: one row per representation, seed, and evaluated epoch.
- `source/`: the exact training and evaluation code used for that run.
- `report.md`: a readable score table and neighbour examples.
- `figures/`: SVG and high-resolution PNG exports.

Benchmark data downloads on first use. Its source URLs and SHA-256 hashes are
recorded with each run. The existing `eval.py` remains a quick terminal inspection
of the original saved vectors; use `evaluate.py` for recorded comparisons.

## Read the comparison carefully

Both models receive exactly the same retained corpus, vocabulary, and 100 vector
dimensions by default. GloVe uses a symmetric window of ten with inverse-distance
counts. Word2Vec keeps its randomly selected window of one to five, hierarchical
softmax, and no frequent-word subsampling. These are comparisons of the repository's
implementations, not optimised libraries or all possible configurations.

GloVe visits each observed count cell once per epoch. Word2Vec visits each stored
centre/context occurrence pair. Their epoch counts and loss values do not measure
the same work. Loss plots therefore have separate scales. The loss is an average
of errors encountered during an epoch, not a held-out evaluation.

GloVe has a fixed base learning rate, so checkpoints from one trajectory represent
its shorter completed budgets. Word2Vec is restarted for each budget, and its
learning rate decays across the whole requested run. Its sampled pairs are built
once per seed and reused across epochs and budgets. The one-epoch run preserves
the original Word2Vec updates and random draws.

Preparation includes corpus loading/filtering and construction of counts or pairs
and tree paths. Initialisation and training are timed separately. Reused
preparation is charged once to each completed run. Evaluation, downloads, hashing,
plotting and file writes are excluded from training and total model-building time.
The two GloVe representations share one training run; their times must not be added.
Timing is measured sequentially with `perf_counter`, not extrapolated. It can still
vary with other activity on the machine. Seed ranges are not confidence intervals.

The quality tests are the complete [Word2Vec analogy set](https://github.com/tmikolov/word2vec/blob/master/questions-words.txt)
and [WordSim-353](https://www.gabrilovich.com/resources/data/wordsim353/wordsim353.html).
Only questions whose words are present are scored. Every report includes coverage.
The analogy search includes the full evaluation vocabulary and excludes the three
question words. Top-one, top-five and mean reciprocal rank are recorded. Ties use
the worst tied rank. Word-rating agreement uses Spearman correlation with averaged
tied ranks; WordSim-353 includes relatedness as well as strict similarity.

The untrained baseline helps reveal accidental successes. No benchmark examples
are used to update the vectors. Repeatedly selecting settings using these scores
would make them development measurements rather than an untouched final test.
Smaller corpora are useful for checking trends and runtime, but cannot establish
which model is generally better. Existing saved vectors have no verified training
metadata, so their timing and epoch counts are reported as unknown.

## Checks

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s 03-glove -p 'test_*.py'
```

The tests cover distance weighting, an individual update, numerical gradients,
tree paths, ranking ties, input-word exclusion, missing words and zero vectors.
The cleanup was also checked against the original scripts on the same 2,000-word
prefix: every GloVe parameter and running total matched exactly after two epochs;
both Word2Vec parameter tables matched exactly after one epoch.
