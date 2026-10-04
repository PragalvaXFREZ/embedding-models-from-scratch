# Evaluation results

Existing saved vectors | 21,681 shared words | training history unverified

Existing artifacts, evaluated over a shared vocabulary. Training provenance, epochs and timing are unverified; no timing inferred from file timestamps.

Scores use covered examples only. Missing words are excluded and coverage is reported below. WordSim-353 measures relatedness as well as similarity. Analogy answers search the full evaluation vocabulary and exclude the three input words. Tied answers receive the worst tied rank. Seed ranges are not confidence intervals.

| Model | Epoch | Seed | Analogy coverage | Correct | Top 5 | Word-pair coverage | Rank correlation |
|---|---:|---:|---:|---:|---:|---:|---:|
| GloVe W | Unknown | Unknown | 8995/19544 | 0.0145 | 0.0454 | 303/353 | 0.2496 |
| GloVe W+Wc | Unknown | Unknown | 8995/19544 | 0.0123 | 0.0405 | 303/353 | 0.2432 |
| Word2Vec | Unknown | Unknown | 8995/19544 | 0.0336 | 0.0850 | 303/353 | 0.4074 |

## Neighbour examples

Examples use the final evaluated epoch and first recorded seed for new runs, or the existing vectors for saved evaluations. They are illustrations, not an aggregate score.

| Query | Model | Neighbours, closest first |
|---|---|---|
| france | GloVe W | russia (0.96), spain (0.95), england (0.95), germany (0.93), austria (0.93), london (0.92) |
| king | GloVe W | emperor (0.96), alexander (0.96), ii (0.96), iii (0.93), albert (0.91), darwin (0.91) |
| three | GloVe W | four (0.99), five (0.99), two (0.98), six (0.98), seven (0.96), eight (0.95) |
| computer | GloVe W | software (0.94), video (0.92), operating (0.91), design (0.90), system (0.89), market (0.88) |
| woman | GloVe W | child (0.97), love (0.91), man (0.89), birth (0.89), marriage (0.88), mother (0.88) |
| water | GloVe W | weight (0.90), level (0.90), lower (0.90), range (0.90), low (0.89), higher (0.89) |
| france | GloVe W+Wc | russia (0.97), spain (0.97), england (0.94), austria (0.93), japan (0.93), germany (0.92) |
| king | GloVe W+Wc | alexander (0.97), emperor (0.97), aaron (0.96), ii (0.95), albert (0.95), peter (0.94) |
| three | GloVe W+Wc | four (0.99), five (0.99), two (0.98), six (0.98), seven (0.97), eight (0.95) |
| computer | GloVe W+Wc | software (0.95), video (0.93), operating (0.92), design (0.92), industry (0.91), system (0.90) |
| woman | GloVe W+Wc | child (0.96), man (0.91), love (0.89), doctor (0.89), she (0.88), death (0.88) |
| water | GloVe W+Wc | deep (0.94), level (0.92), weight (0.91), range (0.90), block (0.90), base (0.89) |
| france | Word2Vec | spain (0.76), italy (0.76), provence (0.72), portugal (0.72), toulouse (0.71), cologne (0.71) |
| king | Word2Vec | castile (0.83), alfonso (0.81), prince (0.81), trebizond (0.81), afonso (0.81), aragon (0.79) |
| three | Word2Vec | four (0.94), five (0.93), six (0.93), seven (0.88), eight (0.86), two (0.85) |
| computer | Word2Vec | iigs (0.77), design (0.77), computers (0.76), software (0.73), cpu (0.73), hardware (0.73) |
| woman | Word2Vec | child (0.76), bride (0.74), marriage (0.71), lover (0.71), marry (0.68), estranged (0.67) |
| water | Word2Vec | lower (0.67), weight (0.66), sheep (0.66), fleshy (0.66), oxygen (0.66), light (0.65) |

## Sources

- [questions-words.txt](https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt)
- [wordsim353.zip](https://www.gabrilovich.com/resources/data/wordsim353/wordsim353.zip)

The JSON includes file hashes, settings, per-category coverage, timings and individual seed results. Figures can be regenerated without training.
