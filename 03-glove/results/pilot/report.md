# Evaluation results

30,000 input words | 920 vocabulary entries | 3 seeds

Independent completed Word2Vec budgets with decay across each whole run; GloVe fixed-rate checkpoints share a trajectory. Timing excludes evaluation, saving and dataset downloads. Reused preparation is charged to each run. Windows: GloVe 10, Word2Vec 5. Float64, no subsampling.

Scores use covered examples only. Missing words are excluded and coverage is reported below. WordSim-353 measures relatedness as well as similarity. Analogy answers search the full evaluation vocabulary and exclude the three input words. Tied answers receive the worst tied rank. Seed ranges are not confidence intervals.

| Model | Epoch | Seed | Analogy coverage | Correct | Top 5 | Word-pair coverage | Rank correlation |
|---|---:|---:|---:|---:|---:|---:|---:|
| GloVe W | 0 | 0 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.1607 |
| GloVe W+Wc | 0 | 0 | 34/19544 | 0.0000 | 0.0000 | 15/353 | 0.0071 |
| GloVe W | 1 | 0 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.1429 |
| GloVe W+Wc | 1 | 0 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.0393 |
| GloVe W | 5 | 0 | 34/19544 | 0.0000 | 0.0294 | 15/353 | -0.4250 |
| GloVe W+Wc | 5 | 0 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.3714 |
| GloVe W | 10 | 0 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.1357 |
| GloVe W+Wc | 10 | 0 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.1464 |
| GloVe W | 0 | 1 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.1143 |
| GloVe W+Wc | 0 | 1 | 34/19544 | 0.0000 | 0.0294 | 15/353 | 0.2821 |
| GloVe W | 1 | 1 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.1821 |
| GloVe W+Wc | 1 | 1 | 34/19544 | 0.0000 | 0.0294 | 15/353 | 0.1429 |
| GloVe W | 5 | 1 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.3536 |
| GloVe W+Wc | 5 | 1 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.3714 |
| GloVe W | 10 | 1 | 34/19544 | 0.0000 | 0.0294 | 15/353 | -0.1821 |
| GloVe W+Wc | 10 | 1 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.1571 |
| GloVe W | 0 | 2 | 34/19544 | 0.0000 | 0.0000 | 15/353 | 0.3179 |
| GloVe W+Wc | 0 | 2 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.2321 |
| GloVe W | 1 | 2 | 34/19544 | 0.0000 | 0.0000 | 15/353 | 0.0321 |
| GloVe W+Wc | 1 | 2 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.2429 |
| GloVe W | 5 | 2 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.3286 |
| GloVe W+Wc | 5 | 2 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.3179 |
| GloVe W | 10 | 2 | 34/19544 | 0.0000 | 0.0294 | 15/353 | -0.1357 |
| GloVe W+Wc | 10 | 2 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.1750 |
| Word2Vec | 0 | 0 | 34/19544 | 0.0000 | 0.0000 | 15/353 | 0.0286 |
| Word2Vec | 1 | 0 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.0071 |
| Word2Vec | 5 | 0 | 34/19544 | 0.0000 | 0.0000 | 15/353 | 0.4000 |
| Word2Vec | 10 | 0 | 34/19544 | 0.0294 | 0.0588 | 15/353 | 0.4393 |
| Word2Vec | 0 | 1 | 34/19544 | 0.0000 | 0.0000 | 15/353 | 0.0821 |
| Word2Vec | 1 | 1 | 34/19544 | 0.0000 | 0.0000 | 15/353 | -0.1893 |
| Word2Vec | 5 | 1 | 34/19544 | 0.0000 | 0.0294 | 15/353 | 0.2286 |
| Word2Vec | 10 | 1 | 34/19544 | 0.0588 | 0.0882 | 15/353 | 0.2286 |
| Word2Vec | 0 | 2 | 34/19544 | 0.0000 | 0.0294 | 15/353 | -0.0500 |
| Word2Vec | 1 | 2 | 34/19544 | 0.0000 | 0.0294 | 15/353 | -0.0500 |
| Word2Vec | 5 | 2 | 34/19544 | 0.0294 | 0.0588 | 15/353 | 0.2000 |
| Word2Vec | 10 | 2 | 34/19544 | 0.0588 | 0.0882 | 15/353 | 0.3000 |

## Mean time across seeds

Model-building time excludes evaluation and file writes. Both GloVe representations share the same training run.

| Model | Epochs | Preparation (s) | Initialisation (s) | Training (s) | Total (s) |
|---|---:|---:|---:|---:|---:|
| GloVe | 1 | 0.13 | 0.00 | 1.53 | 1.66 |
| GloVe | 5 | 0.13 | 0.00 | 7.65 | 7.79 |
| GloVe | 10 | 0.13 | 0.00 | 15.35 | 15.48 |
| Word2Vec | 1 | 0.04 | 0.00 | 3.58 | 3.62 |
| Word2Vec | 5 | 0.04 | 0.00 | 17.69 | 17.73 |
| Word2Vec | 10 | 0.04 | 0.00 | 35.64 | 35.68 |

## Neighbour examples

Examples use the final evaluated epoch and first recorded seed for new runs, or the existing vectors for saved evaluations. They are illustrations, not an aggregate score.

| Query | Model | Neighbours, closest first |
|---|---|---|
| france | GloVe W | electoral (0.98), presidential (0.97), d (0.97), springfield (0.97), september (0.96), politics (0.96) |
| king | GloVe W | official (0.94), expansion (0.93), peleus (0.92), author (0.92), hero (0.91), largest (0.91) |
| three | GloVe W | nine (1.00), five (1.00), six (1.00), eight (1.00), two (0.99), four (0.99) |
| computer | GloVe W | Word absent |
| woman | GloVe W | Word absent |
| water | GloVe W | Word absent |
| france | GloVe W+Wc | presidential (0.99), springfield (0.99), d (0.99), electoral (0.99), politics (0.98), september (0.98) |
| king | GloVe W+Wc | main (0.96), official (0.95), mental (0.95), abolition (0.94), largest (0.94), hero (0.94) |
| three | GloVe W+Wc | nine (1.00), six (1.00), five (1.00), eight (1.00), four (1.00), two (0.99) |
| computer | GloVe W+Wc | Word absent |
| woman | GloVe W+Wc | Word absent |
| water | GloVe W+Wc | Word absent |
| france | Word2Vec | revolution (0.84), october (0.81), fascist (0.80), spain (0.80), europe (0.80), french (0.79) |
| king | Word2Vec | version (0.84), resulting (0.76), rock (0.75), music (0.70), greeks (0.70), mississippi (0.70) |
| three | Word2Vec | seven (0.80), two (0.78), six (0.76), nine (0.75), five (0.75), f (0.75) |
| computer | Word2Vec | Word absent |
| woman | Word2Vec | Word absent |
| water | Word2Vec | Word absent |

## Sources

- [questions-words.txt](https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt)
- [wordsim353.zip](https://www.gabrilovich.com/resources/data/wordsim353/wordsim353.zip)

The JSON includes file hashes, settings, per-category coverage, timings and individual seed results. Figures can be regenerated without training.
