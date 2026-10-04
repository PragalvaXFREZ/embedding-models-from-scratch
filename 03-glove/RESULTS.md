# Results from the local experiments

The runs below use the NumPy implementations in this repository. They preserve the original model architectures and use 100-dimensional vectors.

## What was run

| Experiment | Input words | Epoch budgets | Seeds | Analogy coverage | Word-pair coverage |
|---|---:|---|---|---:|---:|
| [Timing pilot](results/pilot/report.md) | 30,000 | 1, 5, 10 | 0, 1, 2 | 34/19,544 | 15/353 |
| [Larger comparison](results/comparison/report.md) | 100,000 | 1, 5 | 0, 1, 2 | 479/19,544 | 81/353 |
| [Existing saved vectors](results/saved/report.md) | Not verified | Unknown | Unknown | 8,995/19,544 | 303/353 |

New runs also include an untrained baseline. Saved-vector evaluation uses the shared vocabulary of 21,681 words. It does not infer training time or epochs from existing filenames.

## Timing on 100,000 input words

Means across three seeds, in seconds. Total includes corpus preparation, model initialisation and training; it excludes evaluation and output writing.

| Model | Epochs | Training | Total | Total range across seeds |
|---|---:|---:|---:|---:|
| GloVe | 1 | 6.12 | 6.70 | 6.66 to 6.77 |
| GloVe | 5 | 30.57 | 31.15 | 31.05 to 31.23 |
| Word2Vec | 1 | 14.27 | 14.40 | 13.89 to 14.72 |
| Word2Vec | 5 | 70.21 | 70.35 | 67.00 to 74.53 |

GloVe was faster at both completed budgets in this run. That does not make an epoch equivalent between models: GloVe visits distinct observed count cells, while Word2Vec visits individual word-pair occurrences. The original context-window settings also differ. These timings have not been measured on the full two-million-word training configuration.

## Quality of the existing saved vectors

All three representations answer the same 8,995 covered analogy questions and use the same 303 covered word pairs.

| Representation | Analogy accuracy | Word-rating rank correlation |
|---|---:|---:|
| GloVe W | 1.45% | 0.250 |
| GloVe W+Wc | 1.23% | 0.243 |
| Word2Vec | 3.36% | 0.407 |

Word2Vec scored higher on both tests for these files. Adding the two GloVe tables did not improve these aggregate scores. The saved training histories are not recorded, so this is a comparison of the existing artifacts, not a controlled comparison at equal epochs.

## What the smaller runs tell us

The 30,000-word pilot covers just 15 word pairs and 34 analogy questions. Use it primarily to check the experiment workflow and timing. The 100,000-word run improves coverage to 81 word pairs and 479 analogy questions, but remains a small sample.

In the 100,000-word run, GloVe training loss fell while agreement with word ratings remained below its untrained baseline. This illustrates why fitting counts and measuring useful word relationships are separate checks. It does not establish that training generally harms GloVe embeddings.

## Figures for the blog

- [Preparation and training time](results/comparison/figures/time_breakdown.svg)
- [Quality by completed epoch](results/comparison/figures/quality_by_epoch.svg)
- [Quality by elapsed time](results/comparison/figures/quality_by_time.svg)
- [Separate training-loss plots](results/comparison/figures/training_losses_separate_scales.svg)
- [Saved-vector quality](results/saved/figures/saved_quality.svg)
- [Saved-vector analogy categories](results/saved/figures/analogy_categories.svg)
- [Saved-vector neighbours](results/saved/figures/neighbour_comparison.svg)

Every SVG has a PNG beside it. Coverage is printed on each figure. Shading on quality curves shows the range across seeds, not a confidence interval. The neighbour panels are illustrative examples.

See [README.md](README.md) for rerun commands, test definitions and timing boundaries. Raw JSON and CSV files sit beside each report.
