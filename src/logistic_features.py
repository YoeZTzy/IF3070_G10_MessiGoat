"""Fitur kuantil dan radial untuk satu Logistic Regression pada data phishing."""

import numpy as np

from .preprocessing import ClassificationPreprocessor


# Setiap jarak dihitung di dalam kelompok agar fitur yang tidak berkaitan
# (misalnya panjang URL dan isi halaman) tidak saling menutupi.
FEATURE_GROUPS = (
    ("indeks_google", "peringkat_halaman", "lalu_lintas_web", "usia_domain",
     "durasi_registrasi_domain", "catatan_dns", "domain_terdaftar_whois"),
    ("panjang_hostname", "jumlah_titik", "jumlah_subdomain", "jumlah_www",
     "kata_terpanjang_host", "kata_terpendek_host", "rata_kata_host",
     "rasio_digit_host", "awalan_akhiran"),
    ("panjang_url", "panjang_hostname", "jumlah_garis_miring", "panjang_kata_mentah",
     "kata_terpanjang_path", "kata_terpendek_path", "rasio_digit_url",
     "jumlah_sama_dengan", "pengulangan_karakter"),
    ("jumlah_hyperlink", "jumlah_css_eksternal", "rasio_hyperlink_internal",
     "rasio_hyperlink_eksternal", "rasio_redirect_eksternal", "rasio_error_eksternal",
     "tautan_dalam_tag", "anchor_aman"),
    ("jumlah_hyperlink", "rasio_media_internal", "rasio_media_eksternal",
     "favicon_eksternal", "judul_kosong", "domain_di_judul", "formulir_login",
     "domain_dengan_copyright"),
    ("jumlah_hyperlink", "indeks_google", "jumlah_www", "peringkat_halaman",
     "panjang_url", "lalu_lintas_web", "usia_domain", "domain_di_judul"),
)
DEFAULT_GROUP_SCALES = (2.0,) * len(FEATURE_GROUPS)


class LogisticBasisPreprocessor:
    """Fit seluruh statistik dan pusat RBF hanya pada fitur baris latih."""

    def __init__(self, random_state=42, *, n_centers=256, group_scales=DEFAULT_GROUP_SCALES):
        if not isinstance(n_centers, (int, np.integer)) or n_centers < 1:
            raise ValueError("n_centers harus berupa bilangan bulat positif.")
        scales = np.asarray(group_scales, dtype=float)
        if scales.shape != (len(FEATURE_GROUPS),) or not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Berikan satu skala positif berhingga untuk setiap kelompok fitur.")
        self.n_centers = n_centers
        self.group_scales = tuple(scales.tolist())
        self.random_state = random_state
        self.pipeline = ClassificationPreprocessor(mode="linear", random_state=random_state)

    @staticmethod
    def _cutpoints(column):
        unique = np.unique(column)
        if len(unique) <= 13:
            return unique[:-1]
        levels = np.r_[0.0, 0.02, np.arange(1, 12) / 12, 0.98]
        cuts = np.unique(np.quantile(column, levels))
        return cuts[cuts < unique[-1]]

    def _indicators_and_ranks(self, matrix):
        indicators = []
        ranks = np.zeros(matrix.shape, dtype=np.float32)
        for i, cuts in enumerate(self.cuts_):
            if cuts.size:
                block = (matrix[:, i, None] > cuts).astype(np.float32)
                ranks[:, i] = block.mean(axis=1)
                indicators.append(block)
        return np.column_stack(indicators), ranks

    def fit(self, frame):
        matrix = self.pipeline.fit_transform(frame)
        names = self.pipeline.feature_names_
        self.groups_ = [[names.index(k) for k in group if k in names] for group in FEATURE_GROUPS]
        self.cuts_ = [self._cutpoints(column) for column in matrix.T]
        indicators, ranks = self._indicators_and_ranks(matrix)
        self.indicator_mean_ = indicators.mean(axis=0)
        self.indicator_scale_ = np.maximum(indicators.std(axis=0), 0.18)
        self.rank_mean_ = ranks.mean(axis=0)
        self.rank_scale_ = np.maximum(ranks.std(axis=0), 0.18)
        # Model joblib sebelum eksperimen radial memakai 256 pusat dan skala 2.
        n_centers = getattr(self, "n_centers", 256)
        chosen = np.random.default_rng(self.random_state).permutation(len(frame))[:n_centers]
        self.centers_ = (ranks[chosen] - self.rank_mean_) / self.rank_scale_
        return self

    def transform(self, frame):
        matrix = self.pipeline.transform(frame)
        indicators, ranks = self._indicators_and_ranks(matrix)
        ranks = (ranks - self.rank_mean_) / self.rank_scale_
        blocks = [
            (indicators - self.indicator_mean_) / self.indicator_scale_,
            np.clip(matrix, -4.0, 4.0).astype(np.float32),
        ]
        scales = getattr(self, "group_scales", DEFAULT_GROUP_SCALES)
        for group, scale in zip(self.groups_, scales):
            if group:
                values = np.ascontiguousarray(ranks[:, group])
                centers = np.ascontiguousarray(self.centers_[:, group])
                dist_sq = ((values * values).sum(axis=1)[:, None]
                           + (centers * centers).sum(axis=1) - 2 * values @ centers.T)
                blocks.append(2 * np.exp(-scale * np.maximum(dist_sq, 0) / len(group)))
        return np.ascontiguousarray(np.column_stack(blocks), dtype=np.float32)
