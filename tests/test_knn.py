import unittest

import numpy as np

from src.knn import KNNConfig, KNNScratch


class KNNTests(unittest.TestCase):
    def test_zero_distance_and_boundary_tie(self):
        for voting in ("uniform", "inverse", "gaussian"):
            with self.subTest(voting=voting):
                model = KNNScratch(KNNConfig(k=2, voting=voting)).fit([[1], [1], [1], [2]], [0, 1, 1, 1])
                np.testing.assert_array_equal(model.kneighbors([[1]])[1], [[0, 1]])
                np.testing.assert_allclose(model.predict_proba([[1]]), [[0.5, 0.5]])
        model = KNNScratch(KNNConfig(k=3, voting="inverse")).fit([[1], [1], [2]], [0, 1, 1])
        np.testing.assert_allclose(model.predict_proba([[1]]), [[0.5, 0.5]])

    def test_query_batch_does_not_change_scaling_or_votes(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(64, 5))
        model = KNNScratch(KNNConfig(k=5, scaling="quantile", learned=True)).fit(x, x[:, 0] > 0)
        p = model.predict_proba([[0] * 5])
        combined = model.predict_proba([[0] * 5, [1e6] * 5])
        np.testing.assert_allclose(combined[:1], p)
        self.assertGreater(model.feature_weights_[0], np.median(model.feature_weights_))
