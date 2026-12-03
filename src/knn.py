"""KNN biner berbobot dengan jarak dan pembelajaran metrik berbasis NumPy."""

from dataclasses import dataclass
import json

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


# Ref: Goldberger et al. (2004), Neighbourhood Components Analysis (NeurIPS)
# Ref: Zelnik-Manor & Perona (2004), Self-Tuning Spectral Clustering (NeurIPS)
# Ref: Schnitzer et al. (2012), Local and Global Scaling Reduce Hubs in Space (JMLR)
# Ref: Nadaraya (1964) / Watson (1964), Kernel Weighted Classification
class HardNCALocalScaleKNN:
    def __init__(
        self,
        k=121,
        local_m=80,
        local_beta=0.85,
        temp_mult=0.45,
        nca_steps=450,
        refresh_every=150,
        m_hard=256,
        n_rand=64,
        n_query=128,
        nca_lr=0.05,
        nca_l2=1e-3,
        temp_div=15.0,
        seed=42,
    ):
        self.k = int(k)
        self.local_m = int(local_m)
        self.local_beta = float(local_beta)
        self.temp_mult = float(temp_mult)
        self.nca_steps = int(nca_steps)
        self.refresh_every = int(refresh_every)
        self.m_hard = int(m_hard)
        self.n_rand = int(n_rand)
        self.n_query = int(n_query)
        self.nca_lr = float(nca_lr)
        self.nca_l2 = float(nca_l2)
        self.temp_div = float(temp_div)
        self.seed = int(seed)

    def _quantile_transform(self, x):
        n_tr = self.sorted_cols_.shape[1]
        out = np.empty_like(x, dtype=np.float64)
        for j, col in enumerate(self.sorted_cols_):
            left = col.searchsorted(x[:, j], side="left")
            right = col.searchsorted(x[:, j], side="right")
            out[:, j] = (left + right) / (2.0 * n_tr)
        return out

    def _learn_hard_nca_l1(self, xq, y):
        n, d = xq.shape
        if n < 4 or np.unique(y).size == 1 or self.nca_steps <= 0:
            return np.ones(d, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        x32 = xq.astype(np.float32)
        first, second = rng.integers(n, size=(2, 2048))
        temp0 = max(float(np.median(np.abs(x32[first] - x32[second]).sum(axis=1))) / self.temp_div, 1e-6)

        log_w = np.zeros(d, dtype=np.float64)
        m_v = np.zeros(d, dtype=np.float64)
        v_v = np.zeros(d, dtype=np.float64)
        log_t = np.log(temp0)
        m_t = 0.0
        v_t = 0.0
        hard_nbrs = None

        def _refresh(w_cur):
            xw = x32 * w_cur.astype(np.float32)
            m_use = min(self.m_hard, n - 1)
            nbrs = np.empty((n, m_use), dtype=np.int32)
            for i in range(n):
                dist = np.abs(xw - xw[i]).sum(axis=1)
                dist[i] = np.float32(1e30)
                nbrs[i] = np.argpartition(dist, m_use)[:m_use]
            return nbrs

        for step in range(1, self.nca_steps + 1):
            if step == 1 or (step - 1) % self.refresh_every == 0:
                hard_nbrs = _refresh(np.exp(log_w))
            lr_t = self.nca_lr * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / self.nca_steps))
            q_idx = rng.choice(n, min(n, self.n_query), replace=False)
            cand_hard = hard_nbrs[q_idx]
            if self.n_rand > 0:
                cand_rand = rng.integers(0, n, size=(len(q_idx), self.n_rand), dtype=np.int32)
                cands = np.hstack([cand_hard, cand_rand])
            else:
                cands = cand_hard
            not_self = cands != q_idx[:, None]
            same = (y[q_idx, None] == y[cands]) & not_self
            valid = same.any(axis=1)
            if not valid.any():
                continue
            q_idx, cands, same, not_self = q_idx[valid], cands[valid], same[valid], not_self[valid]

            delta = np.abs(x32[q_idx, None, :] - x32[cands])
            w_cur = np.exp(log_w)
            temp = float(np.exp(log_t))
            dists = np.einsum("qrf,f->qr", delta, w_cur.astype(np.float32), optimize=True).astype(np.float64)
            scores = np.where(not_self, -dists / temp, -np.inf)
            p_same = _softmax_rows(np.where(same, scores, -np.inf))
            p_all = _softmax_rows(scores)
            w_diff = (p_same - p_all).astype(np.float32)

            grad = np.einsum("qr,qrf->f", w_diff, delta, optimize=True).astype(np.float64) * w_cur / (len(w_diff) * temp)
            grad += self.nca_l2 * log_w
            grad_t = -float(np.sum((p_same - p_all) * np.where(not_self, dists, 0.0))) / (len(w_diff) * temp)
            grad_t += 1e-3 * (log_t - np.log(temp0))

            m_v = 0.9 * m_v + 0.1 * grad
            v_v = 0.999 * v_v + 0.001 * grad ** 2
            log_w -= lr_t * (m_v / (1.0 - 0.9 ** step)) / (np.sqrt(v_v / (1.0 - 0.999 ** step)) + 1e-8)
            log_w = np.clip(log_w, -6.5, 6.5)

            m_t = 0.9 * m_t + 0.1 * grad_t
            v_t = 0.999 * v_t + 0.001 * grad_t ** 2
            log_t -= (0.25 * lr_t) * (m_t / (1.0 - 0.9 ** step)) / (np.sqrt(v_t / (1.0 - 0.999 ** step)) + 1e-8)
            log_t = float(np.clip(log_t, np.log(temp0) - 3.5, np.log(temp0) + 3.5))

        return np.exp(log_w)

    def fit(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Matriks fitur harus 2D, memiliki kolom, dan bernilai berhingga.")
        if y.shape != (len(x),) or not np.isin(y, [0, 1]).all():
            raise ValueError("Target harus vektor biner 0/1 dengan panjang sama dengan jumlah baris fitur.")
        if len(x) < 2:
            raise ValueError("Jumlah data latih minimal 2 baris.")

        self.n_features_ = x.shape[1]
        self.sorted_cols_ = np.sort(x, axis=0).T.copy(order="C")
        xq = self._quantile_transform(x)

        self.feature_weights_ = self._learn_hard_nca_l1(xq, y)
        self.x_weighted_ = np.ascontiguousarray((xq * self.feature_weights_).astype(np.float32))
        self.y_ = y.copy()

        # Radius lokal r_j dihitung murni pada data latih untuk mereduksi efek hubness
        n = len(self.x_weighted_)
        m_use = min(self.local_m, n - 1)
        r_tr = np.empty(n, dtype=np.float32)
        for i in range(n):
            d = np.abs(self.x_weighted_ - self.x_weighted_[i]).sum(axis=1)
            d[i] = np.float32(1e30)
            part = np.argpartition(d, m_use)[:m_use]
            r_tr[i] = max(float(d[part].mean()), 1e-6)
        self.inv_local_scale_ = (1.0 / np.power(r_tr, np.float32(self.local_beta))).astype(np.float32)

        # Kalibrasi suhu kernel eksponensial murni pada sampel data latih agar prediksi induktif
        rng = np.random.default_rng(self.seed)
        samp = rng.choice(n, min(n, 600), replace=False)
        k_span = min(16, n - 1)
        spans = []
        for i in samp:
            d = np.abs(self.x_weighted_ - self.x_weighted_[i]).sum(axis=1) * self.inv_local_scale_
            d[i] = np.float32(1e30)
            part = np.argpartition(d, k_span)[:k_span]
            ds = np.sort(d[part])
            spans.append(float(ds[k_span - 1] - ds[0]))
        self.train_span15_ = float(np.median(spans))
        self.temperature_ = max(self.train_span15_ * self.temp_mult, 1e-8)
        return self

    def transform(self, x):
        x = np.asarray(x, dtype=np.float64)
        if not hasattr(self, "x_weighted_"):
            raise RuntimeError("Latih model sebelum memanggil transform atau predict.")
        if x.ndim != 2 or x.shape[1] != self.n_features_ or not np.isfinite(x).all():
            raise ValueError("Matriks fitur uji harus berhingga dan berdimensi sama dengan data latih.")
        return self._quantile_transform(x) * self.feature_weights_

    def predict_proba(self, x):
        xw_q = self.transform(x).astype(np.float32)
        n_q = len(xw_q)
        k_use = min(self.k, len(self.y_))
        p1 = np.empty(n_q, dtype=np.float64)
        for i in range(n_q):
            d_ls = np.abs(self.x_weighted_ - xw_q[i]).sum(axis=1) * self.inv_local_scale_
            part = np.argpartition(d_ls, k_use - 1)[:k_use]
            d_sub = d_ls[part].astype(np.float64)
            ord_sub = np.argsort(d_sub, kind="stable")
            dk = d_sub[ord_sub]
            yn = self.y_[part[ord_sub]]
            w = np.exp(-(dk - dk[0]) / self.temperature_)
            p1[i] = float((w * yn).sum() / np.maximum(w.sum(), 1e-30))
        return np.column_stack((1.0 - p1, p1))

    def predict(self, x, threshold=0.5):
        return (self.predict_proba(x)[:, 1] >= threshold).astype(int)

    def save(self, path):
        meta = {
            "k": self.k,
            "local_m": self.local_m,
            "local_beta": self.local_beta,
            "temp_mult": self.temp_mult,
            "nca_steps": self.nca_steps,
            "refresh_every": self.refresh_every,
            "m_hard": self.m_hard,
            "n_rand": self.n_rand,
            "n_query": self.n_query,
            "nca_lr": self.nca_lr,
            "nca_l2": self.nca_l2,
            "temp_div": self.temp_div,
            "seed": self.seed,
            "n_features_": self.n_features_,
            "train_span15_": self.train_span15_,
            "temperature_": self.temperature_,
        }
        np.savez_compressed(
            path,
            meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
            sorted_cols=self.sorted_cols_,
            feature_weights=self.feature_weights_,
            x_weighted=self.x_weighted_,
            y=self.y_,
            inv_local_scale=self.inv_local_scale_,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
            obj = cls(
                k=meta["k"],
                local_m=meta["local_m"],
                local_beta=meta["local_beta"],
                temp_mult=meta["temp_mult"],
                nca_steps=meta["nca_steps"],
                refresh_every=meta["refresh_every"],
                m_hard=meta["m_hard"],
                n_rand=meta["n_rand"],
                n_query=meta["n_query"],
                nca_lr=meta["nca_lr"],
                nca_l2=meta["nca_l2"],
                temp_div=meta["temp_div"],
                seed=meta["seed"],
            )
            obj.n_features_ = int(meta["n_features_"])
            obj.train_span15_ = float(meta["train_span15_"])
            obj.temperature_ = float(meta["temperature_"])
            obj.sorted_cols_ = z["sorted_cols"].copy()
            obj.feature_weights_ = z["feature_weights"].copy()
            obj.x_weighted_ = z["x_weighted"].copy()
            obj.y_ = z["y"].copy()
            obj.inv_local_scale_ = z["inv_local_scale"].copy()
        return obj
