# ELMo: contextual word representations

Start with [elmo.py](elmo.py) for a small example of **learning the layer mixture**.
It uses fixed random features and a made-up target so the calculation is easy to
follow. It does not train a character CNN, an LSTM, or a task classifier. The full
notebook also normalizes layers before mixing; this toy example leaves that out.

Read [elmo_bilm.ipynb](elmo_bilm.ipynb) for the full model and experiment. It keeps
the saved A100 outputs, so you can read the results without running anything.
The former `elmo-run/elmo_bilm_output.ipynb` had identical cell sources; its outputs
are now in this single notebook.

## Follow the model

1. Character embeddings and filters produce scores inside each word.
2. Max-pooling keeps one score per filter; highway layers and a projection turn
   those scores into one 256-feature word vector.
3. Two forward LSTM layers predict the next word; two backward layers predict the
   previous word. Both directions share the character CNN and prediction head.
4. At each LSTM level, join the directional outputs. Together with the character
   representation, this gives three 512-feature levels per word (the character
   vector is duplicated to match that size).
5. Freeze the biLM and extract its features. Train a new layer mixture and small
   classifier on labelled sentiment or part-of-speech examples. The pretrained
   network is not fine-tuned.

## Saved run

The full run used 101,425,671 WikiText-103 words, about 26.9 million parameters,
and an A100 GPU. It completed 123,810 steps over 10 epochs, recording 2.58 hours
of training-step time (excluding setup and evaluation).

- [results.json](elmo-run/results.json): configuration and all evaluation scores.
- [training_curve.png](elmo-run/training_curve.png): training and validation curves.
- Notebook sections 5, 6, and 7: word prediction, the meaning test, and task mixtures.

Test perplexity was about 51.5 in both directions, versus 1211.1 for the
word-frequency baseline. The top layer matched meanings in 21 of 24 examples.
With trained representations, the learned mixtures reached 78.7% sentiment
accuracy and 96.5% part-of-speech accuracy. The corresponding untrained-biLM
controls reached 62.0% and 78.2%; their task classifiers were still trained.
These are small illustrative evaluations, not a reproduction of the paper's
benchmark. The mixture's advantage over the best single layer was only about
0.2 percentage points on each task.

## Run it

From the repository root, install the notebook dependencies and run the toy:

```sh
python -m pip install -r 04-ELMo/requirements.txt
python 04-ELMo/elmo.py
```

For training, open the notebook on a CUDA GPU with those dependencies installed.
Set `QUICK_RUN = True` for the reduced-data check; `False` uses the full corpus.
Both modes download datasets and train models. CPU execution is supported but
will be much slower. Open a copy if you want to preserve the displayed results.

The notebook tries Google Drive for its run folder and otherwise uses the
kernel's working directory. Check the printed save path before training.
`checkpoint.pt` resumes a compatible run, and `bilm_final.pt` holds final weights.
Neither checkpoint is included here; saved outputs let you inspect results,
but cannot recreate trained embeddings without those weights or a new run.

[Paper: Deep Contextualized Word Representations (2018)](https://aclanthology.org/N18-1202/)
