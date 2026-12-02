"""KNN biner berbobot dengan jarak dan pembelajaran metrik berbasis NumPy."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KNNConfig:
    scaling: str = "standard"
    metric: str = "manhattan"
    learned: bool = False
    k: int = 41
    voting: str = "gaussian"
    bandwidth: float = 0.25


def gaussian_weights(distances, bandwidth):
    """Lebar kernel setiap kueri relatif terhadap jarak tetangga ke-k."""
    radius = distances[:, -1:]
    relative = np.divide(distances, radius, out=np.zeros_like(distances), where=radius > 0)
    logits = -0.5 * (relative / bandwidth) ** 2
    return np.exp(logits - logits.max(axis=1, keepdims=True))


def vote(distances, labels, config):
    if config.voting == "uniform":
        return labels.mean(axis=1)
    if config.voting == "inverse":
        zero = distances == 0
        weights = np.divide(1, distances, out=np.zeros_like(distances), where=~zero)
        weights = np.where(zero.any(axis=1, keepdims=True), zero, weights)
    elif config.voting == "gaussian":
        weights = gaussian_weights(distances, config.bandwidth)
    else:
        raise ValueError("Voting harus uniform, inverse, atau gaussian.")
    return (weights * labels).sum(axis=1) / weights.sum(axis=1)


def _softmax_rows(logits):
    mass = np.exp(logits - logits.max(axis=1, keepdims=True))
    return mass / mass.sum(axis=1, keepdims=True)


def learn_feature_weights(x, y, seed):
    """Optimalkan log-probabilitas kelas dari tetangga lunak (jarak L1).

    Acak kueri dan referensi latih yang saling lepas pada setiap langkah.
    Penalti kuadratik menarik log-bobot ke nol agar bobot tetap dekat satu.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    if n < 4 or np.unique(y).size == 1:
        return np.ones(x.shape[1])
    first, second = rng.integers(n, size=(2, 1024))
    temperature = max(np.median(np.abs(x[first] - x[second]).sum(axis=1)) / 12, 1e-8)
    log_w = np.zeros(x.shape[1])
    moment = np.zeros_like(log_w)
    variance = np.zeros_like(log_w)
    n_query = min(48, n // 3)
    for step in range(1, 241):
        batch = rng.choice(n, min(n, n_query + 320), replace=False)
        queries, refs = batch[:n_query], batch[n_query:]
        same = y[queries, None] == y[refs]
        valid = same.any(axis=1)
        if not valid.any():
            continue
        delta = x[queries[valid], None, :] - x[refs]
        np.abs(delta, out=delta)
        same = same[valid]
        weights = np.exp(log_w)
        scores = -np.einsum("qrf,f->qr", delta, weights) / temperature
        # Gradien -log(sum_softmax_kelas), dihitung stabil untuk kedua distribusi.
        diff = _softmax_rows(np.where(same, scores, -np.inf)) - _softmax_rows(scores)
        grad = np.einsum("qr,qrf->f", diff, delta) * weights / (len(diff) * temperature)
        grad += 0.001 * log_w
        moment = 0.9 * moment + 0.1 * grad
        variance = 0.999 * variance + 0.001 * grad**2
        log_w -= 0.035 * (moment / (1 - 0.9**step)) / (np.sqrt(variance / (1 - 0.999**step)) + 1e-8)
        log_w = np.clip(log_w, -5, 5)
    return np.exp(log_w)


class KNNScratch:
    """Menerima matriks numerik keluaran ClassificationPreprocessor tim."""

    def __init__(self, config=KNNConfig(), seed=42):
        self.config = config
        self.seed = seed

    def fit(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)
        if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Matriks fitur harus memiliki kolom dan nilai berhingga.")
        if y.shape != (len(x),) or not np.isin(y, [0, 1]).all():
            raise ValueError("KNN memerlukan satu label 0/1 per baris latih.")
        cfg = self.config
        if not isinstance(cfg.k, (int, np.integer)) or not 1 <= cfg.k <= len(x):
            raise ValueError("k harus bilangan bulat antara 1 dan jumlah baris latih.")
        if cfg.metric not in ("manhattan", "euclidean") or (cfg.learned and cfg.metric != "manhattan"):
            raise ValueError("Pilih Manhattan atau Euclidean. Pembelajaran bobot menggunakan Manhattan.")
        if cfg.voting not in ("uniform", "inverse", "gaussian") or not np.isfinite(cfg.bandwidth) or cfg.bandwidth <= 0:
            raise ValueError("Periksa jenis voting dan bandwidth positif.")
        if cfg.scaling not in ("standard", "quantile", "robust"):
            raise ValueError("Pilih scaling standard, quantile, atau robust.")
        self.n_features_ = x.shape[1]
        if cfg.scaling == "quantile":
            self.sorted_ = np.sort(x, axis=0).T.copy(order="C")
        if cfg.scaling == "robust":
            q1, self.center_, q3 = np.percentile(x, [25, 50, 75], axis=0)
            self.scale_ = np.where(q3 - q1 > 1e-8, q3 - q1, 1.0)
        scaled = self._scale(x)
        self.feature_weights_ = learn_feature_weights(scaled, y, self.seed) if cfg.learned else np.ones(x.shape[1])
        self.x_ = np.ascontiguousarray(scaled * self.feature_weights_)
        self.y_ = y.astype(int, copy=True)
        return self

    def _scale(self, x):
        if self.config.scaling == "robust":
            return np.clip((x - self.center_) / self.scale_, -6, 6)
        if self.config.scaling == "quantile":
            ranked = np.empty_like(x)
            for j, column in enumerate(self.sorted_):
                left = column.searchsorted(x[:, j], side="left")
                right = column.searchsorted(x[:, j], side="right")
                ranked[:, j] = (left + right) / (2 * len(column))
            return ranked
        return x

    def transform(self, x):
        x = np.asarray(x, dtype=float)
        if not hasattr(self, "x_"):
            raise RuntimeError("Latih model sebelum melakukan prediksi.")
        if x.ndim != 2 or x.shape[1] != self.n_features_ or not np.isfinite(x).all():
            raise ValueError("Matriks prediksi harus berhingga dan memiliki kolom yang sama dengan data latih.")
        return self._scale(x) * self.feature_weights_

    def kneighbors(self, x, k=None):
        query = self.transform(x)
        k = self.config.k if k is None else k
        if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(self.y_):
            raise ValueError("Jumlah tetangga harus berada dalam rentang data latih.")
        indices = np.empty((len(query), k), dtype=int)
        distances = np.empty((len(query), k))
        # Satu kueri per iterasi membatasi memori pada ukuran matriks latih.
        diff = np.empty_like(self.x_)
        for i, row in enumerate(query):
            np.subtract(self.x_, row, out=diff)
            if self.config.metric == "manhattan":
                d = np.abs(diff, out=diff).sum(axis=1)
            else:
                d = np.sqrt(np.einsum("ij,ij->i", diff, diff))
            indices[i] = np.argsort(d, kind="stable")[:k]
            distances[i] = d[indices[i]]
        return distances, indices

    def predict_proba(self, x):
        distances, neighbors = self.kneighbors(x)
        p = vote(distances, self.y_[neighbors], self.config)
        return np.column_stack((1 - p, p))

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)
