"""
Kernel KNN (from scratch, NumPy) untuk klasifikasi biner phishing.

Ide:
1. Metrik jarak L1 berbobot per fitur. Bobot dipelajari dengan Neighbourhood Components Analysis (NCA)
   versi diagonal + jarak L1: memaksimalkan peluang sebuah titik "memilih" tetangga sekelas.
   Ref: J. Goldberger, G. Hinton, S. Roweis, R. Salakhutdinov (2004), "Neighbourhood Components Analysis", NIPS.
   Implementasi pembelajaran bobot mengikuti learn_feature_weights pada src/knn.py (Rafif).
2. Voting kernel Laplace (Nadaraya-Watson) atas k tetangga terdekat:
       p(phishing | x) = Σ_j w_j y_j / Σ_j w_j,   w_j = exp(-gamma * (d_j - d_1) / h)
   h = median jarak ke 50 tetangga terdekat pada data latih (dihitung SAAT fit agar prediksi setiap baris
   independen dari batch). Pengurangan d_1 hanya untuk stabilitas numerik (konstanta per baris, hasil tetap).
   Ref: E. A. Nadaraya (1964); G. S. Watson (1964), kernel regression.
3. Fitur tambahan Weight of Evidence (WoE): setiap fitur dibagi ke kuantil (dihitung dari data latih), lalu
   setiap bin diganti log-odds phishing-nya: log[(pos_bin + a)/(P + a)] - log[(neg_bin + a)/(N + a)].
   Fitur WoE digabung dengan fitur asli sebelum NCA, sehingga jarak juga mengukur kemiripan risiko.
   Ref: N. Siddiqi (2006), Credit Risk Scorecards, Wiley (Weight of Evidence).
4. Representasi dasar "rank": setiap fitur diubah ke peringkat kuantilnya pada data latih (skala seragam),
   sehingga jarak tidak didominasi nilai ekstrem. Parameter kuantil hanya dari data latih.
"""
import pickle

import numpy as np


def _softmax_rows(logits):
    mass = np.exp(logits - logits.max(axis=1, keepdims=True))
    return mass / mass.sum(axis=1, keepdims=True)


def learn_nca_l1_weights(x, y, seed=42, steps=240, lr=0.035, n_query=48, n_ref=320, reg=0.001):
    """NCA diagonal dengan jarak L1, dioptimasi Adam pada mini-batch query/referensi yang saling lepas."""
    rng = np.random.default_rng(seed)
    n, d = x.shape
    if n < 4 or np.unique(y).size == 1:
        return np.ones(d)
    first, second = rng.integers(n, size=(2, 1024))
    temperature = max(np.median(np.abs(x[first] - x[second]).sum(axis=1)) / 12, 1e-8)
    log_w, moment, variance = np.zeros(d), np.zeros(d), np.zeros(d)
    n_q = min(n_query, n // 3)
    for step in range(1, steps + 1):
        batch = rng.choice(n, min(n, n_q + n_ref), replace=False)
        queries, refs = batch[:n_q], batch[n_q:]
        same = y[queries, None] == y[refs]
        valid = same.any(axis=1)
        if not valid.any():
            continue
        delta = np.abs(x[queries[valid], None, :] - x[refs])
        same = same[valid]
        w = np.exp(log_w)
        scores = -np.einsum("qrf,f->qr", delta, w) / temperature
        diff = _softmax_rows(np.where(same, scores, -np.inf)) - _softmax_rows(scores)
        grad = np.einsum("qr,qrf->f", diff, delta) * w / (len(diff) * temperature) + reg * log_w
        moment = 0.9 * moment + 0.1 * grad
        variance = 0.999 * variance + 0.001 * grad ** 2
        log_w -= lr * (moment / (1 - 0.9 ** step)) / (np.sqrt(variance / (1 - 0.999 ** step)) + 1e-8)
        log_w = np.clip(log_w, -5, 5)
    return np.exp(log_w)


def _l1_knn(train, query, k, chunk=48, self_index=None):
    """k tetangga terdekat (jarak L1) secara brute force per potongan agar hemat memori.
    self_index: indeks baris query di dalam train (untuk leave-one-out), atau None."""
    dists = np.empty((len(query), k))
    idxs = np.empty((len(query), k), dtype=np.int64)
    for s in range(0, len(query), chunk):
        q = query[s:s + chunk]
        d = np.abs(q[:, None, :] - train[None, :, :]).sum(axis=2)
        if self_index is not None:
            d[np.arange(len(q)), self_index[s:s + chunk]] = np.inf
        part = np.argpartition(d, k - 1, axis=1)[:, :k]
        pd_ = np.take_along_axis(d, part, axis=1)
        order = np.argsort(pd_, axis=1, kind="stable")
        dists[s:s + chunk] = np.take_along_axis(pd_, order, axis=1)
        idxs[s:s + chunk] = np.take_along_axis(part, order, axis=1)
    return dists, idxs


class WoEEncoder:
    """Weight of Evidence per fitur berbasis kuantil; parameter dihitung hanya dari data latih."""

    def __init__(self, n_bins=10, alpha=1.0):
        self.n_bins = n_bins
        self.alpha = alpha

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        P, N = y.sum(), (1 - y).sum()
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_, self.tables_ = [], []
        for j in range(X.shape[1]):
            edges = np.unique(np.quantile(X[:, j], qs))
            b = np.digitize(X[:, j], edges)
            pos = np.bincount(b, weights=y, minlength=len(edges) + 1)
            tot = np.bincount(b, minlength=len(edges) + 1)
            woe = np.log((pos + self.alpha) / (P + self.alpha)) - np.log((tot - pos + self.alpha) / (N + self.alpha))
            self.edges_.append(edges)
            self.tables_.append(woe)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.column_stack([t[np.digitize(X[:, j], e)] for j, (e, t) in enumerate(zip(self.edges_, self.tables_))])


class RankEncoder:
    """Transformasi kuantil empiris (mid-rank) per fitur, diskalakan ke variansi ~1."""

    def fit(self, X):
        self.sorted_ = [np.sort(col) for col in np.asarray(X, dtype=float).T]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        cols = []
        for j, srt in enumerate(self.sorted_):
            r = (np.searchsorted(srt, X[:, j], "left") + np.searchsorted(srt, X[:, j], "right")) / (2 * len(srt))
            cols.append((r - 0.5) * np.sqrt(12))
        return np.column_stack(cols)


class KernelKNNScratch:
    def __init__(self, k=400, gamma=10.0, learn_weights=True, woe_bins=10, base="rank", nca_reg=1e-4,
                 random_state=42, bandwidth_k=50, bandwidth_sample=1000):
        self.k = k
        self.base = base
        self.nca_reg = nca_reg
        self.gamma = gamma
        self.learn_weights = learn_weights
        self.woe_bins = woe_bins
        self.random_state = random_state
        self.bandwidth_k = bandwidth_k
        self.bandwidth_sample = bandwidth_sample

    def _features(self, X):
        X = np.asarray(X, dtype=float)
        B = self.rank_.transform(X) if self.rank_ is not None else X
        return np.hstack([B, self.woe_.transform(X)]) if self.woe_ is not None else B

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y).astype(float)
        self.woe_ = WoEEncoder(self.woe_bins).fit(X, self.y_) if self.woe_bins else None
        self.rank_ = RankEncoder().fit(X) if self.base == "rank" else None
        X = self._features(X)
        self.weights_ = learn_nca_l1_weights(X, self.y_.astype(int), self.random_state, reg=self.nca_reg) if self.learn_weights else np.ones(X.shape[1])
        self.X_ = X * self.weights_
        # Bandwidth h: median jarak ke bandwidth_k tetangga terdekat (leave-one-out) pada sampel data latih
        rng = np.random.default_rng(self.random_state)
        n = len(self.X_)
        sample = np.sort(rng.choice(n, size=min(self.bandwidth_sample, n), replace=False))
        nearest, _ = _l1_knn(self.X_, self.X_[sample], self.bandwidth_k, self_index=sample)
        self.bandwidth_ = float(np.median(nearest))
        return self

    def transform(self, X):
        """Ruang fitur berbobot NCA (rank + WoE) tempat jarak L1 dihitung."""
        return self._features(X) * self.weights_

    def predict_proba(self, X):
        Q = self.transform(X)
        k = min(self.k, len(self.X_))
        dist, idx = _l1_knn(self.X_, Q, k)
        w = np.exp(-self.gamma * (dist - dist[:, :1]) / self.bandwidth_)
        p1 = (w * self.y_[idx]).sum(axis=1) / w.sum(axis=1)
        return np.column_stack([1 - p1, p1])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
