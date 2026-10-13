"""Learn ELMo's layer mixture using small, fixed example vectors.

The character CNN and LSTMs are not implemented here. In the full model,
characters become word vectors, then two LSTM layers in each direction add
sentence context. Their outputs supply three representation levels per word.
See elmo_bilm.ipynb for that model and the saved GPU experiment.
"""

import torch

torch.manual_seed(0)

# 1. Fixed features: three representation levels for each word.
# Layer 0 is character-based; layers 1 and 2 join the two LSTM directions.
num_layers = 3
num_words = 3    # "the bank closed"
dim = 4         # four features per vector, kept small for this example

# Shape: (layers, words, features). layers[:, 1, :] selects all levels for "bank".
# These random tensors stand in for saved biLM outputs and have no gradients.
layers = torch.randn(num_layers, num_words, dim)

# 2. New trainable parameters decide how to combine the fixed features.
# Softmax makes three nonnegative weights that sum to 1. Zero scores start at 1/3.
raw_scores = torch.nn.Parameter(torch.zeros(num_layers))
gamma = torch.nn.Parameter(torch.ones(1))    # learned overall scale
s = torch.softmax(raw_scores, dim=0)

# Mixing across layers keeps one four-feature vector per word: shape (3, 4).
blended = s[0] * layers[0] + s[1] * layers[1] + s[2] * layers[2]
elmo = gamma * blended

# 3. A task model can append ELMo features to its existing word embeddings.
# These random three-feature vectors stand in for embeddings such as GloVe.
x_dim = 3
x = torch.randn(num_words, x_dim)

# Concatenate features, not words: (3, 3) + (3, 4) -> (3, 7).
task_input = torch.cat([x, elmo], dim=1)

print(task_input.shape)
print(task_input[1])   # the combined features for "bank"

# 4. Use a known target to watch the mixture learn.
# This synthetic target asks for layer 2 scaled by 2. No classifier is trained.
# Real task training uses labels; the preferred mixture is not known beforehand.
target = 2 * layers[2]

# Mean squared error measures the difference from our target vectors.
loss = ((elmo - target) ** 2).mean()
print("starting loss:", loss.item())

# Only mixture scores and scale are updated. The fixed features stay unchanged.
optimizer = torch.optim.Adam([raw_scores, gamma], lr=0.1)

for step in range(201):
    s = torch.softmax(raw_scores, dim=0)
    elmo = gamma * (s[0] * layers[0] + s[1] * layers[1] + s[2] * layers[2])
    loss = ((elmo - target) ** 2).mean()

    optimizer.zero_grad()   # clear gradients from the previous step
    loss.backward()         # compute gradients for raw_scores and gamma
    optimizer.step()        # update those parameters to reduce the error

    # Watch s approach [0, 0, 1] and gamma approach 2.
    if step % 50 == 0:
        print(step, "loss:", round(loss.item(), 4),
              "s:", [round(v, 3) for v in s.tolist()],
              "gamma:", round(gamma.item(), 3))
