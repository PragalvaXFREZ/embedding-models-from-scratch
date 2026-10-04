# Evaluation results

100,000 input words | 2,629 vocabulary entries | 3 seeds

Independent completed Word2Vec budgets with decay across each whole run; GloVe fixed-rate checkpoints share a trajectory. Timing excludes evaluation, saving and dataset downloads. Reused preparation is charged to each run. Windows: GloVe 10, Word2Vec 5. Float64, no subsampling.

Scores use covered examples only. Missing words are excluded and coverage is reported below. WordSim-353 measures relatedness as well as similarity. Analogy answers search the full evaluation vocabulary and exclude the three input words. Tied answers receive the worst tied rank. Seed ranges are not confidence intervals.

| Model | Epoch | Seed | Analogy coverage | Correct | Top 5 | Word-pair coverage | Rank correlation |
|---|---:|---:|---:|---:|---:|---:|---:|
| GloVe W | 0 | 0 | 479/19544 | 0.0000 | 0.0063 | 81/353 | 0.2819 |
| GloVe W+Wc | 0 | 0 | 479/19544 | 0.0021 | 0.0021 | 81/353 | 0.1873 |
| GloVe W | 1 | 0 | 479/19544 | 0.0021 | 0.0021 | 81/353 | 0.0280 |
| GloVe W+Wc | 1 | 0 | 479/19544 | 0.0000 | 0.0042 | 81/353 | 0.0186 |
| GloVe W | 5 | 0 | 479/19544 | 0.0084 | 0.0167 | 81/353 | -0.0764 |
| GloVe W+Wc | 5 | 0 | 479/19544 | 0.0063 | 0.0167 | 81/353 | -0.0678 |
| GloVe W | 0 | 1 | 479/19544 | 0.0000 | 0.0000 | 81/353 | 0.0837 |
| GloVe W+Wc | 0 | 1 | 479/19544 | 0.0000 | 0.0000 | 81/353 | 0.0808 |
| GloVe W | 1 | 1 | 479/19544 | 0.0021 | 0.0021 | 81/353 | -0.1133 |
| GloVe W+Wc | 1 | 1 | 479/19544 | 0.0000 | 0.0000 | 81/353 | -0.1412 |
| GloVe W | 5 | 1 | 479/19544 | 0.0063 | 0.0230 | 81/353 | -0.0708 |
| GloVe W+Wc | 5 | 1 | 479/19544 | 0.0084 | 0.0167 | 81/353 | -0.0565 |
| GloVe W | 0 | 2 | 479/19544 | 0.0000 | 0.0000 | 81/353 | 0.1425 |
| GloVe W+Wc | 0 | 2 | 479/19544 | 0.0000 | 0.0021 | 81/353 | 0.0730 |
| GloVe W | 1 | 2 | 479/19544 | 0.0000 | 0.0042 | 81/353 | -0.1035 |
| GloVe W+Wc | 1 | 2 | 479/19544 | 0.0021 | 0.0063 | 81/353 | -0.1529 |
| GloVe W | 5 | 2 | 479/19544 | 0.0104 | 0.0230 | 81/353 | -0.0824 |
| GloVe W+Wc | 5 | 2 | 479/19544 | 0.0104 | 0.0188 | 81/353 | -0.0526 |
| Word2Vec | 0 | 0 | 479/19544 | 0.0000 | 0.0000 | 81/353 | 0.2234 |
| Word2Vec | 1 | 0 | 479/19544 | 0.0063 | 0.0188 | 81/353 | 0.2725 |
| Word2Vec | 5 | 0 | 479/19544 | 0.0125 | 0.0292 | 81/353 | 0.2290 |
| Word2Vec | 0 | 1 | 479/19544 | 0.0000 | 0.0000 | 81/353 | 0.1226 |
| Word2Vec | 1 | 1 | 479/19544 | 0.0063 | 0.0230 | 81/353 | 0.1328 |
| Word2Vec | 5 | 1 | 479/19544 | 0.0167 | 0.0459 | 81/353 | 0.2388 |
| Word2Vec | 0 | 2 | 479/19544 | 0.0000 | 0.0021 | 81/353 | 0.0145 |
| Word2Vec | 1 | 2 | 479/19544 | 0.0063 | 0.0125 | 81/353 | 0.2046 |
| Word2Vec | 5 | 2 | 479/19544 | 0.0063 | 0.0355 | 81/353 | 0.3315 |

## Mean time across seeds

Model-building time excludes evaluation and file writes. Both GloVe representations share the same training run.

| Model | Epochs | Preparation (s) | Initialisation (s) | Training (s) | Total (s) |
|---|---:|---:|---:|---:|---:|
| GloVe | 1 | 0.58 | 0.00 | 6.12 | 6.70 |
| GloVe | 5 | 0.58 | 0.00 | 30.57 | 31.15 |
| Word2Vec | 1 | 0.13 | 0.00 | 14.27 | 14.40 |
| Word2Vec | 5 | 0.13 | 0.00 | 70.21 | 70.35 |

## Neighbour examples

Examples use the final evaluated epoch and first recorded seed for new runs, or the existing vectors for saved evaluations. They are illustrations, not an aggregate score.

| Query | Model | Neighbours, closest first |
|---|---|---|
| france | GloVe W | terms (0.97), european (0.97), art (0.97), field (0.96), british (0.96), area (0.96) |
| king | GloVe W | story (0.98), house (0.97), mind (0.97), law (0.97), member (0.97), past (0.97) |
| three | GloVe W | four (1.00), five (1.00), two (1.00), six (1.00), seven (1.00), eight (1.00) |
| computer | GloVe W | Word absent |
| woman | GloVe W | tv (0.99), pulitzer (0.99), dragon (0.99), italian (0.98), fine (0.98), victoria (0.98) |
| water | GloVe W | gulf (0.96), sovereignty (0.96), rock (0.96), holy (0.96), choice (0.96), upper (0.96) |
| france | GloVe W+Wc | terms (0.98), art (0.98), major (0.97), s (0.97), english (0.97), british (0.97) |
| king | GloVe W+Wc | house (0.96), economy (0.96), mind (0.96), constitution (0.96), member (0.96), territory (0.95) |
| three | GloVe W+Wc | four (1.00), seven (1.00), five (1.00), eight (1.00), six (1.00), two (1.00) |
| computer | GloVe W+Wc | Word absent |
| woman | GloVe W+Wc | tv (0.99), victoria (0.99), dragon (0.99), italian (0.99), fine (0.99), dwan (0.99) |
| water | GloVe W+Wc | affairs (0.98), minister (0.98), prime (0.98), astrology (0.97), radar (0.97), indian (0.97) |
| france | Word2Vec | spain (0.79), exchange (0.68), international (0.66), anarchism (0.66), syndicalist (0.66), article (0.65) |
| king | Word2Vec | blood (0.73), letters (0.70), series (0.69), sir (0.69), star (0.67), chief (0.67) |
| three | Word2Vec | four (0.93), five (0.93), seven (0.88), two (0.87), eight (0.87), six (0.83) |
| computer | Word2Vec | Word absent |
| woman | Word2Vec | writer (0.85), anthem (0.81), hands (0.80), producer (0.80), young (0.74), scott (0.74) |
| water | Word2Vec | agriculture (0.81), technologies (0.77), mostly (0.76), plant (0.76), folk (0.75), directory (0.73) |

## Sources

- [questions-words.txt](https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt)
- [wordsim353.zip](https://www.gabrilovich.com/resources/data/wordsim353/wordsim353.zip)

The JSON includes file hashes, settings, per-category coverage, timings and individual seed results. Figures can be regenerated without training.
