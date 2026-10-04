"""Small checks for the mathematics and evaluation, without downloading data."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from glove import GloVe, cooccurrences, load_corpus, weighting
from evaluate import Word2Vec, average_ranks, correlation, quality


class TrainingChecks(unittest.TestCase):
    def test_corpus_prefix_filter_and_whitespace(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "text"
            path.write_text("cat\tdog\ncat  rare dog ignored")
            corpus, vocab, frequencies = load_corpus(path, max_words=5, min_count=2)
        self.assertEqual(vocab, ["cat", "dog"])
        self.assertEqual(corpus, [0, 1, 0, 1])
        np.testing.assert_equal(frequencies, [2, 2])

    def test_distance_counts_and_repeated_words(self):
        rows, cols, values = cooccurrences([0, 1, 0], window=2)
        self.assertEqual(dict(zip(zip(rows, cols), values)), {(1, 0): 2, (0, 1): 2, (0, 0): 1})

    def test_weighting(self):
        np.testing.assert_allclose(weighting([0, 1, 10, 100]), [0, .1 ** .75, 1, 1])

    def test_update_uses_old_vectors_and_previous_totals(self):
        model = GloVe(2, 3)
        old_w, old_wc = model.W.copy(), model.Wc.copy()
        diff = old_w[0] @ old_wc[1] - np.log(2)
        weighted = .4 * diff
        grad_w, grad_wc = weighted * old_wc[1], weighted * old_w[0]
        loss = model.train_epoch(np.array([0]), np.array([1]), np.log([2]), np.array([.4]))
        np.testing.assert_allclose(model.W[0], old_w[0] - .05 * grad_w)
        np.testing.assert_allclose(model.Wc[1], old_wc[1] - .05 * grad_wc)
        np.testing.assert_allclose(model.gW[0], 1 + grad_w ** 2)
        self.assertAlmostEqual(model.b[0], -.05 * weighted)
        self.assertAlmostEqual(loss, .4 * diff ** 2)

    def test_gradient_matches_half_objective(self):
        model = GloVe(2, 3)
        target, weight = .7, .4
        diff = model.predict(np.array([0]), np.array([1]))[0] - target
        expected = weight * diff * model.Wc[1, 0]
        original, eps = model.W[0, 0], 1e-6
        def loss():
            error = model.predict(np.array([0]), np.array([1]))[0] - target
            return .5 * weight * error ** 2
        model.W[0, 0] = original + eps
        plus = loss()
        model.W[0, 0] = original - eps
        minus = loss()
        self.assertAlmostEqual((plus - minus) / (2 * eps), expected, places=9)

    def test_huffman_paths_have_distinct_leaves(self):
        _, paths = Word2Vec.prepare([0, 1, 2, 0], [5, 3, 1])
        turns = [tuple(turn) for _, turn in paths]
        for i, a in enumerate(turns):
            for j, b in enumerate(turns):
                if i != j:
                    self.assertNotEqual(a, b[:len(a)])


class EvaluationChecks(unittest.TestCase):
    def test_rank_correlation_with_ties(self):
        np.testing.assert_equal(average_ranks([4, 1, 1, 2]), [3, .5, .5, 2])
        self.assertAlmostEqual(correlation([1, 2, 3], [6, 4, 2]), -1)
        self.assertIsNone(correlation([1, 1, 1], [1, 2, 3]))

    def test_coverage_and_input_exclusion(self):
        vectors = np.array([[1, 0], [0, 1], [1, 0], [-1, 1]])
        result = quality(vectors, ['a', 'b', 'c', 'd'],
                         [('test', 'a', 'b', 'c', 'd'), ('test', 'a', 'b', 'c', 'missing')],
                         [('a', 'b', 0), ('a', 'missing', 1)])
        self.assertEqual(result['analogy_covered'], 1)
        self.assertEqual(result['analogy_total'], 2)
        self.assertEqual(result['analogy_accuracy'], 1)
        self.assertEqual(result['similarity_covered'], 1)

    def test_missing_coverage_and_zero_vectors(self):
        result = quality(np.zeros((6, 2)), list('abcdef'),
                         [('test', 'a', 'b', 'c', 'd')], [])
        self.assertEqual(result['analogy_accuracy'], 0)
        self.assertEqual(result['analogy_top5'], 0)
        self.assertEqual(result['zero_vectors'], 6)
        empty = quality(np.eye(2), ['a', 'b'], [('test', 'c', 'd', 'e', 'f')], [])
        self.assertIsNone(empty['analogy_accuracy'])
        self.assertIsNone(empty['similarity_spearman'])


if __name__ == '__main__':
    unittest.main()
