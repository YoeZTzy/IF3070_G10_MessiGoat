from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.knn import HardNCALocalScaleKNN, KNNConfig, KNNScratch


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

    def test_hard_nca_localscale_inductive_and_informative(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(160, 6))
        y = (x[:, 0] + 0.25 * rng.normal(size=160) > 0).astype(int)
        model = HardNCALocalScaleKNN(
            k=25, local_m=15, nca_steps=60, refresh_every=30, m_hard=40, n_rand=16, n_query=32, seed=42
        ).fit(x[:120], y[:120])
        p = model.predict_proba(x[120:])
        self.assertTrue(np.all((p >= 0.0) & (p <= 1.0)))
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        np.testing.assert_allclose(model.predict_proba(x[120:121]), p[:1], rtol=0.0, atol=0.0)
        self.assertGreater(np.mean(model.predict(x[120:]) == y[120:]), 0.80)
        self.assertEqual(int(np.argmax(model.feature_weights_)), 0)

    def test_hard_nca_localscale_save_load_npz_exact(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(90, 5))
        y = (x[:, 1] > 0).astype(int)
        model = HardNCALocalScaleKNN(
            k=15, local_m=10, nca_steps=40, refresh_every=20, m_hard=30, n_rand=10, n_query=24, seed=42
        ).fit(x[:70], y[:70])
        p_orig = model.predict_proba(x[70:])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "knn_localscale.npz"
            model.save(path)
            with np.load(path, allow_pickle=False) as z:
                self.assertIn("meta_json", z.files)
            loaded = HardNCALocalScaleKNN.load(path)
            np.testing.assert_allclose(loaded.predict_proba(x[70:]), p_orig, rtol=0.0, atol=0.0)

    def test_hard_nca_localscale_deterministic(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(80, 4))
        y = (x[:, 0] - x[:, 1] > 0).astype(int)
        kw = dict(k=15, local_m=10, nca_steps=30, refresh_every=15, m_hard=25, n_rand=8, n_query=20, seed=42)
        p1 = HardNCALocalScaleKNN(**kw).fit(x[:60], y[:60]).predict_proba(x[60:])
        p2 = HardNCALocalScaleKNN(**kw).fit(x[:60], y[:60]).predict_proba(x[60:])
        np.testing.assert_allclose(p1, p2, rtol=0.0, atol=0.0)
