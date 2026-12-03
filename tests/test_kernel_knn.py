import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.kernel_knn import KernelKNNScratch, RankEncoder, WoEEncoder, _l1_knn


def _data(n=160, d=6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    y = (x[:, 0] + 0.3 * rng.normal(size=n) > 0).astype(int)
    return x, y


class KernelKNNTests(unittest.TestCase):
    def test_l1_knn_matches_brute_force_and_leave_one_out(self):
        x, _ = _data(40, 3)
        dist, idx = _l1_knn(x, x[:7], 4, chunk=3)
        full = np.abs(x[:7, None] - x[None]).sum(axis=2)
        np.testing.assert_allclose(dist, np.sort(full, axis=1)[:, :4])
        loo, loo_idx = _l1_knn(x, x[:7], 4, chunk=3, self_index=np.arange(7))
        self.assertFalse((loo_idx == np.arange(7)[:, None]).any())
        np.testing.assert_allclose(loo, np.sort(full, axis=1)[:, 1:5])

    def test_encoders_use_train_statistics_only(self):
        x, y = _data()
        rank = RankEncoder().fit(x)
        woe = WoEEncoder().fit(x, y)
        single = np.vstack([rank.transform(x[:1]), rank.transform(np.vstack([x[:1], x[1:] * 1e6]))[:1]])
        np.testing.assert_allclose(single[0], single[1])
        self.assertTrue(np.isfinite(woe.transform(x * 10)).all())
        # Fitur informatif harus memiliki rentang WoE paling lebar
        spread = np.ptp(woe.transform(x), axis=0)
        self.assertEqual(spread.argmax(), 0)

    def test_predictions_are_batch_independent_and_informative(self):
        x, y = _data()
        model = KernelKNNScratch(k=40, bandwidth_k=20, bandwidth_sample=100).fit(x[:120], y[:120])
        p = model.predict_proba(x[120:])
        self.assertTrue(np.all((p >= 0) & (p <= 1)))
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        np.testing.assert_allclose(model.predict_proba(x[120:121]), p[:1])
        self.assertGreater(np.mean(model.predict(x[120:]) == y[120:]), 0.75)
        self.assertEqual(model.weights_.argmax() % x.shape[1], 0)

    def test_save_load_roundtrip(self):
        x, y = _data()
        model = KernelKNNScratch(k=30, bandwidth_k=10, bandwidth_sample=80).fit(x, y)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "knn.pkl"
            model.save(path)
            np.testing.assert_array_equal(KernelKNNScratch.load(path).predict_proba(x[:10]), model.predict_proba(x[:10]))


if __name__ == "__main__":
    unittest.main()
