"""Pipeline preprocessing anti-data-leakage untuk klasifikasi phishing dan regresi rating pemain.

Modul ini menyediakan:
1. Helper pemuatan data dan pembagian split terkunci (`get_train_val_split`,
   `get_train_tune_val_split`) agar seluruh algoritma memakai partisi yang sama.
2. `ClassificationPreprocessor` dengan dua mode:
   - `mode="linear"`: imputasi median (fit di train), penanganan sentinel WHOIS (`-1`),
     indikator missing & domain, transformasi `log1p` fitur miring kanan, clipping
     outlier berbasis kuantil train, seleksi fitur (near-constant & multikolinearitas),
     `StandardScaler`, dan opsi `PCA`. Cocok untuk Logistic Regression & Naive Bayes.
   - `mode="dtl"`: mempertahankan nilai kosong (`NaN`) serta memisahkan daftar fitur
     kategorikal/biner dan numerik sesuai spesifikasi Decision Tree Learning (C4.5).
3. `RegressionPreprocessor`: imputasi median berbasis grup (kiper vs non-kiper) dari
   train, pembersihan noise `level_liga`, transformasi `log1p` fitur finansial,
   rekayasa atribut domain sepak bola + interaksi posisi, One-Hot Encoding, seleksi
   fitur nol-varians, `StandardScaler` wajib, dan opsi `PCA`.
4. Fungsi tingkat tinggi yang kompatibel dengan notebook tim:
   - `prepare_classification(data_dir, *, seed=42, ...)`
   - `prepare_classification_submission(data_dir, ...)`
   - `prepare_regression(data_dir, *, seed=42, ...)`
   - `prepare_regression_submission(data_dir, ...)`

Seluruh statistik preprocessing (median, kuantil, daftar fitur terpilih, encoder,
scaler, dan PCA) dipelajari HANYA dari split latih (`fit`) lalu diterapkan ulang
pada split tuning, validasi, dan uji (`transform`). Objek preprocessor kompatibel
penuh dengan `joblib.dump` / `joblib.load`.

Acuan:
- Salindia Kuliah IF3070 Dasar Inteligensi Artifisial (`dai-11.pdf`, `dai-12.pdf`)
  terkait pembersihan data, penanganan missing values, outlier, transformasi, dan
  pencegahan data leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_SEED = 42

# Kolom dengan nilai sentinel negatif (-1 = informasi WHOIS tidak tersedia)
CLASSIFICATION_SENTINEL_COLS = ("usia_domain", "durasi_registrasi_domain")

# Definisi kelompok atribut domain sepak bola (task regresi)
REGRESSION_CATEGORICAL_COLS = ("posisi_utama", "kaki_dominan", "tipe_badan")
REGRESSION_MONETARY_COLS = ("nilai_pasar", "gaji", "klausul_pelepasan")
REGRESSION_ZERO_FLAG_COLS = ("nilai_pasar", "gaji")

GK_ATTR_COLS = (
    "kiper_menyelam",
    "kiper_menangkap",
    "kiper_menendang",
    "kiper_posisi",
    "kiper_refleks",
)
ATTACK_ATTR_COLS = (
    "penyelesaian",
    "posisi_mental",
    "kekuatan_tembakan",
    "tendangan_voli",
    "tembakan_jarak_jauh",
    "akurasi_sundulan",
)
PASSING_ATTR_COLS = (
    "umpan_pendek",
    "umpan_panjang",
    "visi",
    "umpan_silang",
    "lengkung_bola",
)
DRIBBLING_ATTR_COLS = (
    "kontrol_bola",
    "skill_dribel",
    "kelincahan",
    "keseimbangan",
)
DEFENDING_ATTR_COLS = (
    "kesadaran_menjaga",
    "tekel_berdiri",
    "tekel_meluncur",
    "intersepsi",
    "agresivitas",
)
PHYSICAL_ATTR_COLS = (
    "stamina",
    "kekuatan",
    "lompatan",
    "kecepatan_sprint",
    "akselerasi",
)
TECH_TOPK_COLS = (
    ATTACK_ATTR_COLS
    + PASSING_ATTR_COLS
    + DRIBBLING_ATTR_COLS
    + DEFENDING_ATTR_COLS
    + ("reaksi", "ketenangan", "stamina", "kekuatan")
)
POSITION_INTERACTION_ATTRS = (
    "atk_mean",
    "pas_mean",
    "drb_mean",
    "def_mean",
    "phy_mean",
    "gk_mean",
    "reaksi",
    "ketenangan",
    "potensi",
)


def load_csv_with_str_id(path: str | Path) -> pd.DataFrame:
    """Baca CSV kompetisi dengan menjaga kolom `id` tetap bertipe string."""
    df = pd.read_csv(Path(path), dtype={"id": str})
    if "id" in df.columns:
        if df["id"].isna().any():
            raise ValueError(f"Kolom 'id' pada {path} mengandung nilai kosong.")
        df["id"] = df["id"].astype(str)
    return df


def _drop_meta_columns(
    df: pd.DataFrame,
    id_col: str = "id",
    target_col: str = "target",
) -> pd.DataFrame:
    drop_cols = [c for c in (id_col, target_col) if c in df.columns]
    return df.drop(columns=drop_cols).copy()


def get_train_val_split(
    df: pd.DataFrame,
    *,
    target_col: str = "target",
    val_size: float = 0.2,
    stratify: bool = False,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Bagi dataframe menjadi split latih dan validasi dengan seed terkunci."""
    if not 0.0 < val_size < 1.0:
        raise ValueError("val_size harus berada di antara 0 dan 1.")
    indices = np.arange(len(df))
    strat_labels = df[target_col].to_numpy() if stratify else None
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_size,
        stratify=strat_labels,
        random_state=seed,
    )
    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
        train_idx,
        val_idx,
    )


def get_train_tune_val_split(
    df: pd.DataFrame,
    *,
    target_col: str = "target",
    tune_size: float = 0.2,
    val_size: float = 0.2,
    stratify: bool = False,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Bagi dataframe menjadi split latih, tuning, dan validasi akhir (default 60/20/20).

    Pembagian dilakukan dua tahap identik dengan pola notebook klasifikasi:
    1) Pisahkan `tune_size + val_size` sebagai held-out.
    2) Pisahkan held-out menjadi `tune` dan `val`.
    """
    held_size = tune_size + val_size
    if not (0.0 < tune_size < 1.0 and 0.0 < val_size < 1.0 and held_size < 1.0):
        raise ValueError("tune_size, val_size, dan jumlahnya harus berada di antara 0 dan 1.")

    indices = np.arange(len(df))
    y_all = df[target_col].to_numpy() if stratify else None

    train_idx, held_idx = train_test_split(
        indices,
        test_size=held_size,
        stratify=y_all,
        random_state=seed,
    )
    val_ratio_in_held = val_size / held_size
    y_held = y_all[held_idx] if stratify else None
    tune_idx, val_idx = train_test_split(
        held_idx,
        test_size=val_ratio_in_held,
        stratify=y_held,
        random_state=seed,
    )
    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[tune_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
        train_idx,
        tune_idx,
        val_idx,
    )


class ClassificationPreprocessor:
    """Preprocessor anti-data-leakage untuk dataset klasifikasi situs phishing.

    Parameters
    ----------
    mode : {"linear", "dtl"}, default="linear"
        - `"linear"`: menghasilkan matriks numerik 2D berhingga terstandarisasi untuk
          Logistic Regression dan Naive Bayes.
        - `"dtl"`: mempertahankan nilai `NaN` dan tidak melakukan scaling agar Decision
          Tree C4.5 dapat memproses tipe numerik, kategorikal/biner, dan null values
          secara langsung.
    add_engineered_features : bool, default=True
        Menambahkan indikator missing, indikator sentinel WHOIS, indikator domain, dan
        rasio interaksi baris-per-baris pada mode `"linear"`.
    skew_threshold : float, default=1.5
        Ambang skewness positif (dihitung di train) untuk menerapkan `log1p`.
    clip_quantiles : tuple[float, float] | None, default=(0.005, 0.995)
        Batas bawah dan atas kuantil train untuk Winsorizing outlier numerik.
    drop_near_constant : bool, default=True
        Membuang fitur dengan frekuensi nilai dominan >= `near_constant_threshold` di train.
    near_constant_threshold : float, default=0.995
        Ambang proporsi nilai tunggal terbesar untuk fitur near-constant.
    drop_collinear : bool, default=True
        Membuang salah satu fitur dari pasangan berkolinearitas tinggi (`|r| > corr_threshold`).
    corr_threshold : float, default=0.95
        Ambang korelasi absolut Pearson di train untuk seleksi multikolinearitas.
    use_pca : bool, default=False
        Jika True (khusus mode `"linear"`), terapkan PCA setelah standarisasi.
    pca_variance : float | int, default=0.95
        Proporsi varians kumulatif atau jumlah komponen PCA.
    convert_sentinels_in_dtl : bool, default=True
        Pada mode `"dtl"`, ubah sentinel `-1` pada kolom WHOIS menjadi `NaN` agar
        diperlakukan konsisten sebagai nilai hilang oleh algoritma C4.5.
    random_state : int, default=42
        Seed untuk PCA.
    """

    def __init__(
        self,
        mode: str = "linear",
        *,
        add_engineered_features: bool = True,
        skew_threshold: float = 1.5,
        clip_quantiles: tuple[float, float] | None = (0.005, 0.995),
        drop_near_constant: bool = True,
        near_constant_threshold: float = 0.995,
        drop_collinear: bool = True,
        corr_threshold: float = 0.95,
        use_pca: bool = False,
        pca_variance: float | int = 0.95,
        convert_sentinels_in_dtl: bool = True,
        random_state: int = DEFAULT_SEED,
    ) -> None:
        if mode not in {"linear", "dtl"}:
            raise ValueError("Pilih mode: 'linear' atau 'dtl'.")
        self.mode = mode
        self.add_engineered_features = add_engineered_features
        self.skew_threshold = skew_threshold
        self.clip_quantiles = clip_quantiles
        self.drop_near_constant = drop_near_constant
        self.near_constant_threshold = near_constant_threshold
        self.drop_collinear = drop_collinear
        self.corr_threshold = corr_threshold
        self.use_pca = use_pca
        self.pca_variance = pca_variance
        self.convert_sentinels_in_dtl = convert_sentinels_in_dtl
        self.random_state = random_state

        self.is_fitted_: bool = False
        self.raw_feature_names_: list[str] = []
        self.missing_indicator_cols_: list[str] = []
        self.sentinel_cols_: list[str] = []
        self.medians_: dict[str, float] = {}
        self.binary_cols_: list[str] = []
        self.numeric_cols_: list[str] = []
        self.skewed_cols_: list[str] = []
        self.clip_lows_: dict[str, float] = {}
        self.clip_highs_: dict[str, float] = {}
        self.selected_features_: list[str] = []
        self.dropped_zero_var_: list[str] = []
        self.dropped_near_constant_: list[str] = []
        self.dropped_collinear_: list[str] = []
        self.feature_names_: list[str] = []
        self.categorical_features_: list[str] = []
        self.numeric_features_: list[str] = []
        self.scaler_: StandardScaler | None = None
        self.pca_: PCA | None = None

    def _validate_input_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")
        frame = _drop_meta_columns(df)
        if self.is_fitted_:
            missing = [c for c in self.raw_feature_names_ if c not in frame.columns]
            if missing:
                raise ValueError(f"Kolom fitur berikut tidak ditemukan: {missing}")
            frame = frame[self.raw_feature_names_].copy()
        return frame

    def _prepare_linear_frame(self, raw_df: pd.DataFrame, *, fitting: bool) -> pd.DataFrame:
        df = raw_df.copy()

        # 1. Indikator missing value (daftar kolom dikunci dari train)
        if fitting:
            self.missing_indicator_cols_ = [c for c in df.columns if df[c].isna().any()]
            self.sentinel_cols_ = [c for c in CLASSIFICATION_SENTINEL_COLS if c in df.columns]

        extra_cols: dict[str, pd.Series | np.ndarray] = {}
        if self.add_engineered_features:
            for col in self.missing_indicator_cols_:
                extra_cols[f"{col}__isna"] = df[col].isna().astype(float)

        # 2. Penanganan sentinel negatif (-1 pada fitur WHOIS)
        for col in self.sentinel_cols_:
            neg_mask = df[col] < 0
            if self.add_engineered_features:
                extra_cols[f"{col}__unknown"] = neg_mask.astype(float)
            df[col] = df[col].astype(float)
            df.loc[neg_mask, col] = np.nan

        # 3. Indikator domain sebelum imputasi & transformasi log
        if self.add_engineered_features:
            if "lalu_lintas_web" in df.columns:
                extra_cols["lalu_lintas_unranked"] = (df["lalu_lintas_web"] == 0).astype(float)
            if "peringkat_halaman" in df.columns:
                extra_cols["peringkat_halaman_nol"] = (df["peringkat_halaman"] == 0).astype(float)
                extra_cols["peringkat_halaman_tinggi"] = (df["peringkat_halaman"] >= 10).astype(float)
            if "jumlah_hyperlink" in df.columns:
                extra_cols["jumlah_hyperlink_nol"] = (df["jumlah_hyperlink"] == 0).astype(float)

        if extra_cols:
            df = pd.concat([df, pd.DataFrame(extra_cols, index=df.index)], axis=1)

        # 4. Imputasi median (dihitung hanya di train)
        if fitting:
            med_series = df.median(numeric_only=True).fillna(0.0)
            self.medians_ = {col: float(val) for col, val in med_series.items()}
        df = df.fillna(self.medians_)

        # 5. Konstruksi fitur interaksi/rasio berbasis domain (row-wise, bebas leakage)
        if self.add_engineered_features:
            eng_cols: dict[str, pd.Series] = {}
            if {"panjang_hostname", "panjang_url"}.issubset(df.columns):
                eng_cols["ratio_host_url"] = df["panjang_hostname"] / (
                    df["panjang_url"].clip(lower=0.0) + 1.0
                )
            if {"rasio_hyperlink_internal", "rasio_hyperlink_eksternal"}.issubset(df.columns):
                eng_cols["hyperlink_int_vs_ext"] = (
                    df["rasio_hyperlink_internal"] - df["rasio_hyperlink_eksternal"]
                )
            if {"rasio_media_internal", "rasio_media_eksternal"}.issubset(df.columns):
                eng_cols["media_int_vs_ext"] = (
                    df["rasio_media_internal"] - df["rasio_media_eksternal"]
                )
            if {"indeks_google", "peringkat_halaman", "lalu_lintas_web"}.issubset(df.columns):
                eng_cols["domain_trust_score"] = (
                    (-1.0) * df["indeks_google"]
                    + (df["peringkat_halaman"] > 0).astype(float)
                    + (df["lalu_lintas_web"] > 0).astype(float)
                )
            if eng_cols:
                df = pd.concat([df, pd.DataFrame(eng_cols, index=df.index)], axis=1)

        # 6. Identifikasi biner vs numerik, transformasi log1p, & clipping outlier (fit di train)
        if fitting:
            self.binary_cols_ = [
                c for c in df.columns if set(df[c].dropna().unique()).issubset({0, 1, 0.0, 1.0})
            ]
            binary_set = set(self.binary_cols_)
            self.numeric_cols_ = [c for c in df.columns if c not in binary_set]
            self.skewed_cols_ = [
                c
                for c in self.numeric_cols_
                if float(df[c].min()) >= 0.0 and float(df[c].skew()) > self.skew_threshold
            ]

        for col in self.skewed_cols_:
            df[col] = np.log1p(df[col].astype(float).clip(lower=0.0))

        if self.clip_quantiles is not None and self.numeric_cols_:
            q_low, q_high = self.clip_quantiles
            if fitting:
                low_s = df[self.numeric_cols_].quantile(q_low)
                high_s = df[self.numeric_cols_].quantile(q_high)
                self.clip_lows_ = {c: float(low_s[c]) for c in self.numeric_cols_}
                self.clip_highs_ = {c: float(high_s[c]) for c in self.numeric_cols_}
            for col in self.numeric_cols_:
                df[col] = df[col].astype(float).clip(
                    lower=self.clip_lows_[col],
                    upper=self.clip_highs_[col],
                )

        # 7. Seleksi fitur (hanya berdasarkan statistik train)
        if fitting:
            keep: list[str] = []
            self.dropped_zero_var_ = []
            self.dropped_near_constant_ = []
            self.dropped_collinear_ = []

            for col in df.columns:
                if float(df[col].std(ddof=0)) <= 1e-12:
                    self.dropped_zero_var_.append(col)
                    continue
                if self.drop_near_constant:
                    top_freq = float(df[col].value_counts(normalize=True).iloc[0])
                    if top_freq >= self.near_constant_threshold:
                        self.dropped_near_constant_.append(col)
                        continue
                keep.append(col)

            if self.drop_collinear and len(keep) > 1:
                corr_mat = df[keep].corr().abs()
                upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
                collinear_drop = [
                    col for col in upper.columns if (upper[col] > self.corr_threshold).any()
                ]
                self.dropped_collinear_ = collinear_drop
                drop_set = set(collinear_drop)
                keep = [c for c in keep if c not in drop_set]

            self.selected_features_ = keep

        return df[self.selected_features_].astype(float)

    def _prepare_dtl_frame(self, raw_df: pd.DataFrame, *, fitting: bool) -> pd.DataFrame:
        df = raw_df.copy()
        if fitting:
            self.sentinel_cols_ = [c for c in CLASSIFICATION_SENTINEL_COLS if c in df.columns]

        if self.convert_sentinels_in_dtl:
            for col in self.sentinel_cols_:
                df[col] = df[col].astype(float)
                df.loc[df[col] < 0, col] = np.nan

        if fitting:
            keep: list[str] = []
            self.dropped_zero_var_ = []
            self.dropped_near_constant_ = []
            self.dropped_collinear_ = []
            for col in df.columns:
                if df[col].nunique(dropna=True) <= 1:
                    self.dropped_zero_var_.append(col)
                else:
                    keep.append(col)
            self.selected_features_ = keep
            # Tandai kolom biner 0/1 sebagai fitur kategorikal bagi C4.5; sisanya numerik
            self.categorical_features_ = [
                c
                for c in keep
                if set(df[c].dropna().unique()).issubset({0, 1, 0.0, 1.0})
            ]
            cat_set = set(self.categorical_features_)
            self.numeric_features_ = [c for c in keep if c not in cat_set]
            self.feature_names_ = list(keep)

        return df[self.selected_features_].copy()

    def fit(self, df: pd.DataFrame) -> ClassificationPreprocessor:
        """Pelajari seluruh parameter preprocessing dari data latih saja."""
        self.is_fitted_ = False
        raw_df = self._validate_input_df(df)
        self.raw_feature_names_ = list(raw_df.columns)

        if self.mode == "dtl":
            self._prepare_dtl_frame(raw_df, fitting=True)
            self.scaler_ = None
            self.pca_ = None
            self.is_fitted_ = True
            return self

        processed = self._prepare_linear_frame(raw_df, fitting=True)
        matrix = processed.to_numpy(dtype=float)

        self.scaler_ = StandardScaler().fit(matrix)
        scaled = self.scaler_.transform(matrix)

        if self.use_pca:
            self.pca_ = PCA(n_components=self.pca_variance, random_state=self.random_state).fit(
                scaled
            )
            self.feature_names_ = [f"PC{i + 1}" for i in range(self.pca_.n_components_)]
            self.categorical_features_ = []
            self.numeric_features_ = list(self.feature_names_)
        else:
            self.pca_ = None
            self.feature_names_ = list(self.selected_features_)
            bin_set = set(self.binary_cols_)
            self.categorical_features_ = [c for c in self.feature_names_ if c in bin_set]
            self.numeric_features_ = [c for c in self.feature_names_ if c not in bin_set]

        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray | pd.DataFrame:
        """Transformasikan data menggunakan statistik yang dipelajari saat `fit()`."""
        if not self.is_fitted_:
            raise RuntimeError("Jalankan fit() sebelum memanggil transform().")
        raw_df = self._validate_input_df(df)

        if self.mode == "dtl":
            return self._prepare_dtl_frame(raw_df, fitting=False)

        processed = self._prepare_linear_frame(raw_df, fitting=False)
        matrix = self.scaler_.transform(processed.to_numpy(dtype=float))
        if self.pca_ is not None:
            matrix = self.pca_.transform(matrix)
        if not np.isfinite(matrix).all():
            raise ValueError("Hasil transformasi klasifikasi mengandung nilai non-berhingga.")
        return matrix

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray | pd.DataFrame:
        return self.fit(df).transform(df)


class RegressionPreprocessor:
    """Preprocessor anti-data-leakage untuk dataset regresi rating pemain sepak bola.

    Seluruh fitur numerik (termasuk hasil rekayasa domain & encoding) distandarisasi
    menggunakan `StandardScaler` yang di-fit pada data latih saja, memenuhi syarat
    Linear Regression dengan gradient descent dan regularisasi L1/L2.
    """

    def __init__(
        self,
        *,
        add_engineered_features: bool = True,
        add_position_interactions: bool = True,
        round_league_level: bool = True,
        use_pca: bool = False,
        pca_variance: float | int = 0.95,
        random_state: int = DEFAULT_SEED,
    ) -> None:
        self.add_engineered_features = add_engineered_features
        self.add_position_interactions = add_position_interactions
        self.round_league_level = round_league_level
        self.use_pca = use_pca
        self.pca_variance = pca_variance
        self.random_state = random_state

        self.is_fitted_: bool = False
        self.raw_feature_names_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.missing_indicator_cols_: list[str] = []
        self.numeric_impute_cols_: list[str] = []
        self.medians_global_: dict[str, float] = {}
        self.medians_gk_: dict[str, float] = {}
        self.medians_outfield_: dict[str, float] = {}
        self.interaction_means_: dict[str, float] = {}
        self.ohe_: OneHotEncoder | None = None
        self.ohe_feature_names_: list[str] = []
        self.selected_features_: list[str] = []
        self.dropped_zero_var_: list[str] = []
        self.feature_names_: list[str] = []
        self.scaler_: StandardScaler | None = None
        self.pca_: PCA | None = None

    def _validate_input_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input harus berupa pandas DataFrame.")
        frame = _drop_meta_columns(df)
        if self.is_fitted_:
            missing = [c for c in self.raw_feature_names_ if c not in frame.columns]
            if missing:
                raise ValueError(f"Kolom fitur berikut tidak ditemukan: {missing}")
            frame = frame[self.raw_feature_names_].copy()
        return frame

    @staticmethod
    def _infer_is_goalkeeper(df: pd.DataFrame) -> np.ndarray:
        """Deteksi pemain kiper secara robust meski `posisi_utama` kosong."""
        gk_present = [c for c in GK_ATTR_COLS if c in df.columns]
        gk_mean = df[gk_present].mean(axis=1) if gk_present else pd.Series(0.0, index=df.index)
        if "posisi_utama" in df.columns:
            explicit_gk = df["posisi_utama"] == "Kiper"
            inferred_gk = df["posisi_utama"].isna() & (gk_mean >= 40.0)
            return (explicit_gk | inferred_gk).astype(float).to_numpy()
        return (gk_mean >= 40.0).astype(float).to_numpy()

    def _build_feature_frame(self, raw_df: pd.DataFrame, *, fitting: bool) -> pd.DataFrame:
        df = raw_df.copy()
        is_gk = self._infer_is_goalkeeper(df)

        if fitting:
            self.categorical_cols_ = [
                c
                for c in df.columns
                if c in REGRESSION_CATEGORICAL_COLS
                or df[c].dtype == "object"
                or str(df[c].dtype) == "str"
            ]
            self.missing_indicator_cols_ = [c for c in df.columns if df[c].isna().any()]

        # 1. Indikator missing value (dikunci dari train)
        extra_flags: dict[str, pd.Series | np.ndarray] = {}
        if self.add_engineered_features:
            for col in self.missing_indicator_cols_:
                extra_flags[f"{col}__isna"] = df[col].isna().astype(float)

        # 2. Pembersihan noise desimal pada level_liga (1..4)
        if self.round_league_level and "level_liga" in df.columns:
            df["level_liga"] = df["level_liga"].round()

        # 3. Transformasi fitur finansial yang sangat right-skewed
        if self.add_engineered_features:
            for col in REGRESSION_ZERO_FLAG_COLS:
                if col in df.columns:
                    extra_flags[f"{col}__is_zero"] = (df[col] == 0).astype(float)
            for col in REGRESSION_MONETARY_COLS:
                if col in df.columns:
                    extra_flags[f"{col}_log"] = np.log1p(df[col].astype(float).clip(lower=0.0))
            drop_raw_money = [c for c in REGRESSION_MONETARY_COLS if c in df.columns]
            if drop_raw_money:
                df = df.drop(columns=drop_raw_money)

        if extra_flags:
            df = pd.concat([df, pd.DataFrame(extra_flags, index=df.index)], axis=1)

        # 4. Imputasi numerik berbasis grup (kiper vs outfield) yang dipelajari hanya dari train
        cat_set = set(self.categorical_cols_)
        if fitting:
            self.numeric_impute_cols_ = [c for c in df.columns if c not in cat_set]
            global_med = df[self.numeric_impute_cols_].median(numeric_only=True).fillna(0.0)
            gk_mask = is_gk == 1.0
            gk_med = (
                df.loc[gk_mask, self.numeric_impute_cols_].median(numeric_only=True).fillna(global_med)
                if gk_mask.any()
                else global_med
            )
            out_med = (
                df.loc[~gk_mask, self.numeric_impute_cols_].median(numeric_only=True).fillna(global_med)
                if (~gk_mask).any()
                else global_med
            )
            self.medians_global_ = {c: float(global_med[c]) for c in self.numeric_impute_cols_}
            self.medians_gk_ = {c: float(gk_med[c]) for c in self.numeric_impute_cols_}
            self.medians_outfield_ = {c: float(out_med[c]) for c in self.numeric_impute_cols_}

        gk_mask = is_gk == 1.0
        for col in self.numeric_impute_cols_:
            if df[col].isna().any():
                df[col] = df[col].astype(float)
                df.loc[gk_mask & df[col].isna(), col] = self.medians_gk_[col]
                df.loc[(~gk_mask) & df[col].isna(), col] = self.medians_outfield_[col]

        # 5. Imputasi kategorikal (isi "Kiper" bila terdeteksi kiper, selain itu "Tidak Diketahui")
        if "posisi_utama" in df.columns:
            df.loc[df["posisi_utama"].isna() & gk_mask, "posisi_utama"] = "Kiper"
        for col in self.categorical_cols_:
            df[col] = df[col].fillna("Tidak Diketahui").astype(str)

        # 6. Konstruksi fitur domain sepak bola (row-wise & mean-centered dari train)
        if self.add_engineered_features:
            eng: dict[str, pd.Series | np.ndarray] = {"is_kiper": is_gk}
            if all(c in df.columns for c in GK_ATTR_COLS):
                eng["gk_mean"] = df[list(GK_ATTR_COLS)].mean(axis=1)
            if all(c in df.columns for c in ATTACK_ATTR_COLS):
                eng["atk_mean"] = df[list(ATTACK_ATTR_COLS)].mean(axis=1)
            if all(c in df.columns for c in PASSING_ATTR_COLS):
                eng["pas_mean"] = df[list(PASSING_ATTR_COLS)].mean(axis=1)
            if all(c in df.columns for c in DRIBBLING_ATTR_COLS):
                eng["drb_mean"] = df[list(DRIBBLING_ATTR_COLS)].mean(axis=1)
            if all(c in df.columns for c in DEFENDING_ATTR_COLS):
                eng["def_mean"] = df[list(DEFENDING_ATTR_COLS)].mean(axis=1)
            if all(c in df.columns for c in PHYSICAL_ATTR_COLS):
                eng["phy_mean"] = df[list(PHYSICAL_ATTR_COLS)].mean(axis=1)

            if "usia" in df.columns:
                eng["usia_minus_27_sq"] = (df["usia"] - 27.0) ** 2
            if {"berat_kg", "tinggi_cm"}.issubset(df.columns):
                eng["bmi"] = df["berat_kg"] / ((df["tinggi_cm"] / 100.0) ** 2)
            if all(c in df.columns for c in TECH_TOPK_COLS):
                sorted_tech = np.sort(df[list(TECH_TOPK_COLS)].to_numpy(dtype=float), axis=1)
                eng["top5_skill_mean"] = sorted_tech[:, -5:].mean(axis=1)
                eng["top10_skill_mean"] = sorted_tech[:, -10:].mean(axis=1)

            df = pd.concat([df, pd.DataFrame(eng, index=df.index)], axis=1)

            # Simpan mean train untuk centering interaksi agar orthogonal & kondusif bagi GD
            center_candidates = [
                c
                for c in (*POSITION_INTERACTION_ATTRS, "usia")
                if c in df.columns
            ]
            if fitting:
                self.interaction_means_ = {c: float(df[c].mean()) for c in center_candidates}

            pair_eng: dict[str, pd.Series] = {}
            if {"potensi", "usia"}.issubset(self.interaction_means_):
                pair_eng["potensi_x_usia_c"] = (
                    (df["potensi"] - self.interaction_means_["potensi"])
                    * (df["usia"] - self.interaction_means_["usia"])
                )
            if {"reaksi", "potensi"}.issubset(self.interaction_means_):
                pair_eng["reaksi_x_potensi_c"] = (
                    (df["reaksi"] - self.interaction_means_["reaksi"])
                    * (df["potensi"] - self.interaction_means_["potensi"])
                )
            if pair_eng:
                df = pd.concat([df, pd.DataFrame(pair_eng, index=df.index)], axis=1)

        # 7. One-Hot Encoding fitur kategorikal (fit hanya di train)
        num_cols = [c for c in df.columns if c not in cat_set]
        if self.categorical_cols_:
            if fitting:
                self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                cat_mat = self.ohe_.fit_transform(df[self.categorical_cols_])
                self.ohe_feature_names_ = list(
                    self.ohe_.get_feature_names_out(self.categorical_cols_)
                )
            else:
                cat_mat = self.ohe_.transform(df[self.categorical_cols_])
            cat_df = pd.DataFrame(cat_mat, columns=self.ohe_feature_names_, index=df.index)
            full_df = pd.concat([df[num_cols], cat_df], axis=1)
        else:
            self.ohe_ = None
            self.ohe_feature_names_ = []
            full_df = df[num_cols].copy()

        # 8. Interaksi posisi x atribut terpusat (menangkap bobot rating FIFA tanpa merusak kondisi GD)
        if self.add_engineered_features and self.add_position_interactions:
            pos_cols = [c for c in self.ohe_feature_names_ if c.startswith("posisi_utama_")]
            avail_attrs = [c for c in POSITION_INTERACTION_ATTRS if c in full_df.columns]
            inter_cols: dict[str, pd.Series] = {}
            for p_col in pos_cols:
                for attr in avail_attrs:
                    mean_val = self.interaction_means_.get(attr, 0.0)
                    inter_cols[f"{p_col}__x__{attr}"] = full_df[p_col] * (full_df[attr] - mean_val)
            if inter_cols:
                full_df = pd.concat([full_df, pd.DataFrame(inter_cols, index=full_df.index)], axis=1)

        # 9. Buang fitur bervarians nol di train
        if fitting:
            self.dropped_zero_var_ = [
                c for c in full_df.columns if float(full_df[c].std(ddof=0)) <= 1e-12
            ]
            drop_set = set(self.dropped_zero_var_)
            self.selected_features_ = [c for c in full_df.columns if c not in drop_set]

        return full_df[self.selected_features_].astype(float)

    def fit(self, df: pd.DataFrame) -> RegressionPreprocessor:
        """Pelajari seluruh statistik regresi (imputasi, OHE, scaler, PCA) dari train."""
        self.is_fitted_ = False
        raw_df = self._validate_input_df(df)
        self.raw_feature_names_ = list(raw_df.columns)

        feat_df = self._build_feature_frame(raw_df, fitting=True)
        matrix = feat_df.to_numpy(dtype=float)

        self.scaler_ = StandardScaler().fit(matrix)
        scaled = self.scaler_.transform(matrix)

        if self.use_pca:
            self.pca_ = PCA(n_components=self.pca_variance, random_state=self.random_state).fit(
                scaled
            )
            self.feature_names_ = [f"PC{i + 1}" for i in range(self.pca_.n_components_)]
        else:
            self.pca_ = None
            self.feature_names_ = list(self.selected_features_)

        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transformasikan data regresi menjadi matriks numerik terstandarisasi berhingga."""
        if not self.is_fitted_:
            raise RuntimeError("Jalankan fit() sebelum memanggil transform().")
        raw_df = self._validate_input_df(df)
        feat_df = self._build_feature_frame(raw_df, fitting=False)
        matrix = self.scaler_.transform(feat_df.to_numpy(dtype=float))
        if self.pca_ is not None:
            matrix = self.pca_.transform(matrix)
        if not np.isfinite(matrix).all():
            raise ValueError("Hasil transformasi regresi mengandung nilai non-berhingga.")
        return matrix

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


def prepare_classification(
    data_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    mode: str = "linear",
    tune_size: float = 0.2,
    val_size: float = 0.2,
    use_pca: bool = False,
    **preprocessor_kwargs: Any,
) -> dict[str, Any]:
    """Siapkan split stratifikasi 60/20/20 dan fitur klasifikasi anti-leakage.

    Kompatibel langsung dengan pemanggilan notebook klasifikasi:
    `X_train, X_tune, X_val, y_train, y_tune, y_val, val_ids, preprocessor`.
    """
    train_df = load_csv_with_str_id(Path(data_dir) / "train.csv")
    tr_df, tu_df, va_df, tr_idx, tu_idx, va_idx = get_train_tune_val_split(
        train_df,
        target_col="target",
        tune_size=tune_size,
        val_size=val_size,
        stratify=True,
        seed=seed,
    )

    preprocessor = ClassificationPreprocessor(
        mode=mode,
        use_pca=use_pca,
        random_state=seed,
        **preprocessor_kwargs,
    )
    X_train = preprocessor.fit_transform(tr_df)
    X_tune = preprocessor.transform(tu_df)
    X_val = preprocessor.transform(va_df)

    y_train = tr_df["target"].to_numpy(dtype=int)
    y_tune = tu_df["target"].to_numpy(dtype=int)
    y_val = va_df["target"].to_numpy(dtype=int)

    return {
        "X_train": X_train,
        "X_tune": X_tune,
        "X_val": X_val,
        "y_train": y_train,
        "y_tune": y_tune,
        "y_val": y_val,
        "train_ids": tr_df["id"].to_numpy(dtype=str),
        "tune_ids": tu_df["id"].to_numpy(dtype=str),
        "val_ids": va_df["id"].to_numpy(dtype=str),
        "split_indices": {"train": tr_idx, "tune": tu_idx, "val": va_idx},
        "feature_names": list(preprocessor.feature_names_),
        "categorical_features": list(preprocessor.categorical_features_),
        "numeric_features": list(preprocessor.numeric_features_),
        "preprocessor": preprocessor,
    }


def prepare_classification_submission(
    data_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    mode: str = "linear",
    use_pca: bool = False,
    **preprocessor_kwargs: Any,
) -> dict[str, Any]:
    """Fit preprocessor klasifikasi pada seluruh `train.csv` lalu transformasikan `test.csv`."""
    data_path = Path(data_dir)
    train_df = load_csv_with_str_id(data_path / "train.csv")
    test_df = load_csv_with_str_id(data_path / "test.csv")

    preprocessor = ClassificationPreprocessor(
        mode=mode,
        use_pca=use_pca,
        random_state=seed,
        **preprocessor_kwargs,
    )
    X_train_full = preprocessor.fit_transform(train_df)
    X_test = preprocessor.transform(test_df)

    return {
        "X_train_full": X_train_full,
        "y_train_full": train_df["target"].to_numpy(dtype=int),
        "X_test": X_test,
        "test_ids": test_df["id"].to_numpy(dtype=str),
        "feature_names": list(preprocessor.feature_names_),
        "categorical_features": list(preprocessor.categorical_features_),
        "numeric_features": list(preprocessor.numeric_features_),
        "preprocessor": preprocessor,
    }


def prepare_regression(
    data_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    tune_size: float = 0.2,
    val_size: float = 0.2,
    use_pca: bool = False,
    **preprocessor_kwargs: Any,
) -> dict[str, Any]:
    """Siapkan split dan matriks fitur terstandarisasi untuk regresi rating pemain.

    Secara default memakai split 60% latih / 20% tuning / 20% validasi akhir agar
    pemilihan hyperparameter (L1/L2) tidak menyentuh data validasi. Jika `tune_size=0`,
    menghasilkan split 80/20 (`X_train`, `X_val`).
    """
    train_df = load_csv_with_str_id(Path(data_dir) / "train.csv")
    preprocessor = RegressionPreprocessor(
        use_pca=use_pca,
        random_state=seed,
        **preprocessor_kwargs,
    )

    if tune_size == 0.0:
        tr_df, va_df, tr_idx, va_idx = get_train_val_split(
            train_df,
            target_col="target",
            val_size=val_size,
            stratify=False,
            seed=seed,
        )
        X_train = preprocessor.fit_transform(tr_df)
        X_val = preprocessor.transform(va_df)
        return {
            "X_train": X_train,
            "X_val": X_val,
            "y_train": tr_df["target"].to_numpy(dtype=float),
            "y_val": va_df["target"].to_numpy(dtype=float),
            "train_ids": tr_df["id"].to_numpy(dtype=str),
            "val_ids": va_df["id"].to_numpy(dtype=str),
            "split_indices": {"train": tr_idx, "val": va_idx},
            "feature_names": list(preprocessor.feature_names_),
            "preprocessor": preprocessor,
        }

    tr_df, tu_df, va_df, tr_idx, tu_idx, va_idx = get_train_tune_val_split(
        train_df,
        target_col="target",
        tune_size=tune_size,
        val_size=val_size,
        stratify=False,
        seed=seed,
    )
    X_train = preprocessor.fit_transform(tr_df)
    X_tune = preprocessor.transform(tu_df)
    X_val = preprocessor.transform(va_df)

    return {
        "X_train": X_train,
        "X_tune": X_tune,
        "X_val": X_val,
        "y_train": tr_df["target"].to_numpy(dtype=float),
        "y_tune": tu_df["target"].to_numpy(dtype=float),
        "y_val": va_df["target"].to_numpy(dtype=float),
        "train_ids": tr_df["id"].to_numpy(dtype=str),
        "tune_ids": tu_df["id"].to_numpy(dtype=str),
        "val_ids": va_df["id"].to_numpy(dtype=str),
        "split_indices": {"train": tr_idx, "tune": tu_idx, "val": va_idx},
        "feature_names": list(preprocessor.feature_names_),
        "preprocessor": preprocessor,
    }


def prepare_regression_submission(
    data_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    use_pca: bool = False,
    **preprocessor_kwargs: Any,
) -> dict[str, Any]:
    """Fit preprocessor regresi pada seluruh `train.csv` lalu transformasikan `test.csv`."""
    data_path = Path(data_dir)
    train_df = load_csv_with_str_id(data_path / "train.csv")
    test_df = load_csv_with_str_id(data_path / "test.csv")

    preprocessor = RegressionPreprocessor(
        use_pca=use_pca,
        random_state=seed,
        **preprocessor_kwargs,
    )
    X_train_full = preprocessor.fit_transform(train_df)
    X_test = preprocessor.transform(test_df)

    return {
        "X_train_full": X_train_full,
        "y_train_full": train_df["target"].to_numpy(dtype=float),
        "X_test": X_test,
        "test_ids": test_df["id"].to_numpy(dtype=str),
        "feature_names": list(preprocessor.feature_names_),
        "preprocessor": preprocessor,
    }
