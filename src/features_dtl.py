import numpy as np
import pandas as pd

SENTINEL_COLS = ("usia_domain", "durasi_registrasi_domain")

SPECIAL_CHAR_COLS = (
    "jumlah_tanda_hubung",
    "jumlah_at",
    "jumlah_tanda_tanya",
    "jumlah_dan",
    "jumlah_sama_dengan",
    "jumlah_garis_bawah",
    "jumlah_tilde",
    "jumlah_persen",
    "jumlah_bintang",
    "jumlah_titik_dua",
    "jumlah_koma",
    "jumlah_titik_koma",
    "jumlah_dolar",
    "jumlah_spasi",
)

RISK_FLAG_COLS = (
    "alamat_ip",
    "token_https",
    "tld_di_path",
    "tld_di_subdomain",
    "subdomain_abnormal",
    "awalan_akhiran",
    "domain_acak",
    "layanan_pemendek",
    "merek_di_subdomain",
    "merek_di_path",
    "tld_mencurigakan",
    "judul_kosong",
    "domain_di_judul",
    "domain_terdaftar_whois",
    "catatan_dns",
    "indeks_google",
    "jumlah_garis_miring_ganda",
    "jumlah_tilde",
    "penggunaan_iframe",
    "ekstensi_path",
)

LOG_TRANSFORM_COLS = (
    "lalu_lintas_web",
    "usia_domain",
    "durasi_registrasi_domain",
    "jumlah_hyperlink",
    "panjang_url",
    "panjang_hostname",
    "panjang_kata_mentah",
    "kata_terpanjang_mentah",
    "kata_terpanjang_path",
    "jumlah_css_eksternal",
)

RANK_TRANSFORM_COLS = (
    "jumlah_hyperlink",
    "usia_domain",
    "lalu_lintas_web",
    "panjang_url",
    "panjang_hostname",
    "rasio_digit_url",
    "kata_terpanjang_mentah",
    "kata_terpanjang_path",
    "durasi_registrasi_domain",
    "rasio_hyperlink_internal",
    "rasio_hyperlink_eksternal",
    "rasio_redirect_eksternal",
)


def _safe_log1p(series):
    vals = series.to_numpy(dtype=np.float64, copy=True)
    mask = ~np.isnan(vals)
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    out[mask] = np.log1p(np.clip(vals[mask], 0.0, None))
    return out


def _safe_binary_flag(series, cond):
    vals = series.to_numpy(dtype=np.float64, copy=False)
    out = cond.astype(np.float64)
    if np.isnan(vals).any():
        out = np.where(np.isnan(vals), np.nan, out)
    return out


class DTLFeatureEngineer:
    def __init__(
        self,
        add_missing_flags=True,
        convert_sentinels=True,
        add_domain_features=True,
        add_log_transforms=True,
        add_interactions=True,
        add_rank_features=False,
        n_pca_components=0,
    ):
        self.add_missing_flags = bool(add_missing_flags)
        self.convert_sentinels = bool(convert_sentinels)
        self.add_domain_features = bool(add_domain_features)
        self.add_log_transforms = bool(add_log_transforms)
        self.add_interactions = bool(add_interactions)
        self.add_rank_features = bool(add_rank_features)
        self.n_pca_components = int(n_pca_components)

        self.is_fitted_ = False
        self.raw_cols_ = []
        self.missing_cols_ = []
        self.sentinel_cols_ = []
        self.rank_grids_ = {}
        self.pca_cols_ = []
        self.pca_medians_ = None
        self.pca_means_ = None
        self.pca_stds_ = None
        self.pca_components_ = None
        self.feature_names_ = []
        self.categorical_features_ = []
        self.numeric_features_ = []

    def _clean_input(self, df, fitting):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")
        drop_cols = [c for c in ("id", "target") if c in df.columns]
        frame = df.drop(columns=drop_cols).copy()
        if fitting:
            self.raw_cols_ = list(frame.columns)
        else:
            missing = [c for c in self.raw_cols_ if c not in frame.columns]
            if missing:
                raise ValueError(f"Kolom berikut tidak ditemukan: {missing}")
            frame = frame[self.raw_cols_].copy()
        return frame

    def _build_base_features(self, raw_df, fitting):
        df = raw_df.copy()
        extra = {}

        if fitting:
            self.missing_cols_ = [c for c in df.columns if df[c].isna().any()]
            self.sentinel_cols_ = [c for c in SENTINEL_COLS if c in df.columns]

        neg_total = np.zeros(len(df), dtype=np.float64)
        for col in self.sentinel_cols_:
            neg_mask = (df[col].to_numpy(dtype=np.float64) < 0.0)
            neg_total += neg_mask.astype(np.float64)
            if self.add_missing_flags:
                extra[f"{col}__unknown"] = neg_mask.astype(np.float64)

        if self.add_missing_flags:
            for col in self.missing_cols_:
                extra[f"{col}__isna"] = df[col].isna().to_numpy(dtype=np.float64)
            raw_na_count = df.isna().sum(axis=1).to_numpy(dtype=np.float64)
            extra["total_missing_count"] = raw_na_count + neg_total

        if self.convert_sentinels:
            for col in self.sentinel_cols_:
                s = df[col].astype(np.float64)
                df[col] = s.mask(s < 0.0, np.nan)

        if self.add_domain_features:
            if {"panjang_hostname", "panjang_url"}.issubset(df.columns):
                len_url_pos = df["panjang_url"].astype(np.float64).clip(lower=0.0)
                extra["ratio_host_url"] = df["panjang_hostname"].astype(np.float64) / (len_url_pos + 1.0)

            avail_special = [c for c in SPECIAL_CHAR_COLS if c in df.columns]
            if avail_special:
                spec_sum = df[avail_special].astype(np.float64).sum(axis=1, min_count=1)
                extra["special_char_sum"] = spec_sum
                if "panjang_url" in df.columns:
                    len_url_pos = df["panjang_url"].astype(np.float64).clip(lower=0.0)
                    extra["special_char_ratio"] = spec_sum / (len_url_pos + 1.0)

            if "panjang_url" in df.columns:
                len_url_pos = df["panjang_url"].astype(np.float64).clip(lower=0.0)
                if "jumlah_titik" in df.columns:
                    extra["dots_per_len"] = df["jumlah_titik"].astype(np.float64) / (len_url_pos + 1.0)
                if "jumlah_garis_miring" in df.columns:
                    extra["slashes_per_len"] = df["jumlah_garis_miring"].astype(np.float64) / (len_url_pos + 1.0)
                if "jumlah_tanda_hubung" in df.columns:
                    extra["hyphens_per_len"] = df["jumlah_tanda_hubung"].astype(np.float64) / (len_url_pos + 1.0)

            if {"jumlah_subdomain", "jumlah_titik"}.issubset(df.columns):
                extra["subdomains_per_dot"] = df["jumlah_subdomain"].astype(np.float64) / (
                    df["jumlah_titik"].astype(np.float64).clip(lower=0.0) + 1.0
                )

            if {"kata_terpanjang_mentah", "kata_terpendek_mentah"}.issubset(df.columns):
                max_w = df["kata_terpanjang_mentah"].astype(np.float64)
                min_w = df["kata_terpendek_mentah"].astype(np.float64)
                extra["word_range_raw"] = max_w - min_w
                extra["word_ratio_raw"] = max_w / (min_w.clip(lower=0.0) + 1.0)

            if {"kata_terpanjang_host", "rata_kata_host"}.issubset(df.columns):
                extra["word_ratio_host"] = df["kata_terpanjang_host"].astype(np.float64) / (
                    df["rata_kata_host"].astype(np.float64).clip(lower=0.0) + 1e-5
                )

            if {"rata_kata_path", "rata_kata_host"}.issubset(df.columns):
                extra["diff_avg_word_path_host"] = (
                    df["rata_kata_path"].astype(np.float64) - df["rata_kata_host"].astype(np.float64)
                )

            if {"kata_terpanjang_path", "kata_terpanjang_host"}.issubset(df.columns):
                extra["ratio_word_path_host"] = df["kata_terpanjang_path"].astype(np.float64) / (
                    df["kata_terpanjang_host"].astype(np.float64).clip(lower=0.0) + 1.0
                )

            if {"rasio_hyperlink_internal", "rasio_hyperlink_eksternal"}.issubset(df.columns):
                h_int = df["rasio_hyperlink_internal"].astype(np.float64)
                h_ext = df["rasio_hyperlink_eksternal"].astype(np.float64)
                extra["hyperlink_int_vs_ext"] = h_int - h_ext
                extra["hyperlink_ratio_ext_to_int"] = h_ext / (h_int.clip(lower=0.0) + 1e-4)

            if {"rasio_media_internal", "rasio_media_eksternal"}.issubset(df.columns):
                extra["media_int_vs_ext"] = (
                    df["rasio_media_internal"].astype(np.float64)
                    - df["rasio_media_eksternal"].astype(np.float64)
                )

            if "lalu_lintas_web" in df.columns:
                extra["lalu_lintas_unranked"] = _safe_binary_flag(
                    df["lalu_lintas_web"], df["lalu_lintas_web"] == 0
                )
            if "peringkat_halaman" in df.columns:
                extra["peringkat_halaman_nol"] = _safe_binary_flag(
                    df["peringkat_halaman"], df["peringkat_halaman"] == 0
                )
                extra["peringkat_halaman_tinggi"] = _safe_binary_flag(
                    df["peringkat_halaman"], df["peringkat_halaman"] >= 10
                )
            if "jumlah_hyperlink" in df.columns:
                extra["jumlah_hyperlink_nol"] = _safe_binary_flag(
                    df["jumlah_hyperlink"], df["jumlah_hyperlink"] == 0
                )

            if {"indeks_google", "peringkat_halaman", "lalu_lintas_web", "usia_domain"}.issubset(df.columns):
                extra["domain_trust_score"] = (
                    (1.0 - df["indeks_google"].astype(np.float64))
                    + (df["peringkat_halaman"].astype(np.float64) > 0.0).astype(np.float64)
                    + (df["lalu_lintas_web"].astype(np.float64) > 0.0).astype(np.float64)
                    + (df["usia_domain"].fillna(-1.0).astype(np.float64) > 365.0).astype(np.float64)
                )

            avail_risk = [c for c in RISK_FLAG_COLS if c in df.columns]
            if avail_risk:
                extra["risk_flag_sum"] = df[avail_risk].astype(np.float64).sum(axis=1)

        if self.add_log_transforms:
            for col in LOG_TRANSFORM_COLS:
                if col in df.columns:
                    extra[f"log_{col}"] = _safe_log1p(df[col])

        if self.add_interactions:
            log_hyp = _safe_log1p(df["jumlah_hyperlink"]) if "jumlah_hyperlink" in df.columns else None
            log_usia = _safe_log1p(df["usia_domain"]) if "usia_domain" in df.columns else None
            log_traffic = _safe_log1p(df["lalu_lintas_web"]) if "lalu_lintas_web" in df.columns else None

            if log_hyp is not None and "peringkat_halaman" in df.columns:
                pr = df["peringkat_halaman"].to_numpy(dtype=np.float64)
                extra["inter_log_hyp_x_pagerank"] = log_hyp * (pr + 1.0)
            if log_usia is not None and "peringkat_halaman" in df.columns:
                pr = df["peringkat_halaman"].to_numpy(dtype=np.float64)
                extra["inter_log_usia_x_pagerank"] = log_usia * (pr + 1.0)
            if {"indeks_google", "rasio_digit_url"}.issubset(df.columns):
                extra["inter_gidx_x_digit_url"] = (
                    df["indeks_google"].to_numpy(dtype=np.float64)
                    * df["rasio_digit_url"].to_numpy(dtype=np.float64)
                )
            if log_hyp is not None and "indeks_google" in df.columns:
                extra["inter_not_gidx_x_log_hyp"] = (
                    (1.0 - df["indeks_google"].to_numpy(dtype=np.float64)) * log_hyp
                )
            if {"rasio_digit_url", "panjang_url"}.issubset(df.columns):
                extra["inter_digit_url_x_len_url"] = (
                    df["rasio_digit_url"].to_numpy(dtype=np.float64)
                    * df["panjang_url"].to_numpy(dtype=np.float64)
                )
            if log_traffic is not None and "peringkat_halaman" in df.columns:
                pr = np.clip(df["peringkat_halaman"].to_numpy(dtype=np.float64), 0.0, None)
                extra["inter_log_traffic_per_pagerank"] = log_traffic / (pr + 1.0)
            if log_hyp is not None and "panjang_url" in df.columns:
                lu = np.clip(df["panjang_url"].to_numpy(dtype=np.float64), 0.0, None)
                extra["inter_log_hyp_per_len_url"] = log_hyp / (lu + 1.0)
            if log_hyp is not None and "rasio_hyperlink_internal" in df.columns:
                extra["inter_int_hyp_x_log_hyp"] = (
                    df["rasio_hyperlink_internal"].to_numpy(dtype=np.float64) * log_hyp
                )
            if {"indeks_google", "peringkat_halaman"}.issubset(df.columns):
                extra["inter_gidx_x_pagerank"] = (
                    df["indeks_google"].to_numpy(dtype=np.float64)
                    * (df["peringkat_halaman"].to_numpy(dtype=np.float64) + 1.0)
                )
            if log_usia is not None and "indeks_google" in df.columns:
                extra["inter_not_gidx_x_log_usia"] = (
                    (1.0 - df["indeks_google"].to_numpy(dtype=np.float64)) * log_usia
                )
            if log_hyp is not None and "rasio_redirect_eksternal" in df.columns:
                extra["inter_ext_redir_x_log_hyp"] = (
                    df["rasio_redirect_eksternal"].to_numpy(dtype=np.float64) * log_hyp
                )
            if log_usia is not None and log_hyp is not None:
                extra["inter_log_usia_x_log_hyp"] = log_usia * log_hyp

        if self.add_rank_features:
            if fitting:
                self.rank_grids_ = {}
                for col in RANK_TRANSFORM_COLS:
                    if col in df.columns:
                        vals = df[col].to_numpy(dtype=np.float64)
                        valid = vals[~np.isnan(vals)]
                        if valid.size > 0:
                            self.rank_grids_[col] = np.sort(valid)
            for col, grid in self.rank_grids_.items():
                vals = df[col].to_numpy(dtype=np.float64)
                mask = ~np.isnan(vals)
                ranked = np.full(vals.shape, np.nan, dtype=np.float64)
                if np.any(mask):
                    lo = np.searchsorted(grid, vals[mask], side="left")
                    hi = np.searchsorted(grid, vals[mask], side="right")
                    ranked[mask] = (lo + hi) / (2.0 * grid.size)
                extra[f"rank_{col}"] = ranked

        if extra:
            df = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)

        if self.n_pca_components > 0:
            if fitting:
                self.pca_cols_ = [
                    c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                ]
                mat = df[self.pca_cols_].to_numpy(dtype=np.float64, copy=True)
                med = np.nanmedian(mat, axis=0)
                med = np.where(np.isnan(med), 0.0, med)
                nan_pos = np.isnan(mat)
                if np.any(nan_pos):
                    mat[nan_pos] = np.take(med, np.where(nan_pos)[1])
                mu = np.mean(mat, axis=0)
                sd = np.std(mat, axis=0)
                safe_sd = np.where(sd <= 1e-12, 1.0, sd)
                Z = np.where(sd <= 1e-12, 0.0, np.clip((mat - mu) / safe_sd, -10.0, 10.0))

                k = min(self.n_pca_components, Z.shape[0], Z.shape[1])
                _, _, vt = np.linalg.svd(Z, full_matrices=False)
                comps = vt[:k].T.copy()
                # Kunci tanda tiap vektor eigen agar deterministik lintas platform
                for j in range(k):
                    pivot = int(np.argmax(np.abs(comps[:, j])))
                    if comps[pivot, j] < 0.0:
                        comps[:, j] *= -1.0

                self.pca_medians_ = med
                self.pca_means_ = mu
                self.pca_stds_ = sd
                self.pca_components_ = comps
                pcs = Z @ comps
            else:
                mat = df[self.pca_cols_].to_numpy(dtype=np.float64, copy=True)
                nan_pos = np.isnan(mat)
                if np.any(nan_pos):
                    mat[nan_pos] = np.take(self.pca_medians_, np.where(nan_pos)[1])
                safe_sd = np.where(self.pca_stds_ <= 1e-12, 1.0, self.pca_stds_)
                Z = np.where(
                    self.pca_stds_ <= 1e-12,
                    0.0,
                    np.clip((mat - self.pca_means_) / safe_sd, -10.0, 10.0),
                )
                pcs = Z @ self.pca_components_

            pca_df = pd.DataFrame(
                pcs,
                columns=[f"pca_{i + 1}" for i in range(pcs.shape[1])],
                index=df.index,
            )
            df = pd.concat([df, pca_df], axis=1)

        return df

    def fit(self, df):
        self.is_fitted_ = False
        raw_df = self._clean_input(df, fitting=True)
        feat_df = self._build_base_features(raw_df, fitting=True)

        keep = [c for c in feat_df.columns if feat_df[c].nunique(dropna=True) > 1]
        self.feature_names_ = keep
        self.categorical_features_ = [
            c for c in keep if set(feat_df[c].dropna().unique()).issubset({0, 1, 0.0, 1.0})
        ]
        cat_set = set(self.categorical_features_)
        self.numeric_features_ = [c for c in keep if c not in cat_set]
        self.is_fitted_ = True
        return self

    def transform(self, df):
        if not self.is_fitted_:
            raise RuntimeError("Jalankan fit() sebelum memanggil transform().")
        raw_df = self._clean_input(df, fitting=False)
        feat_df = self._build_base_features(raw_df, fitting=False)
        return feat_df[self.feature_names_].copy()

    def fit_transform(self, df):
        return self.fit(df).transform(df)
