# Pipeline preprocessing klasifikasi situs phishing (mode "linear" dan "dtl").
# Seluruh statistik dipelajari hanya dari split latih untuk mencegah data leakage.

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .common import (
    DEFAULT_SEED,
    apply_scaler_and_pca,
    drop_meta_columns,
    fit_scaler_and_pca,
    get_train_tune_val_split,
    load_csv_with_str_id,
    resolve_data_dir,
)

# Nilai -1 pada fitur WHOIS menandakan informasi tidak tersedia.
CLASSIFICATION_SENTINEL_COLS = ("usia_domain", "durasi_registrasi_domain")


class ClassificationPreprocessor:
    # mode="linear": matriks numerik terstandarisasi untuk Logistic Regression & Naive Bayes.
    # mode="dtl": DataFrame dengan NaN dipertahankan + metadata fitur kategorikal/numerik untuk C4.5.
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
        frame = drop_meta_columns(df)
        if self.is_fitted_:
            missing = [c for c in self.raw_feature_names_ if c not in frame.columns]
            if missing:
                raise ValueError(f"Kolom fitur berikut tidak ditemukan: {missing}")
            frame = frame[self.raw_feature_names_].copy()
        return frame

    def _prepare_linear_frame(self, raw_df: pd.DataFrame, *, fitting: bool) -> pd.DataFrame:
        df = raw_df.copy()

        if fitting:
            self.missing_indicator_cols_ = [c for c in df.columns if df[c].isna().any()]
            self.sentinel_cols_ = [c for c in CLASSIFICATION_SENTINEL_COLS if c in df.columns]

        extra_cols: dict[str, pd.Series | np.ndarray] = {}
        if self.add_engineered_features:
            for col in self.missing_indicator_cols_:
                extra_cols[f"{col}__isna"] = df[col].isna().astype(float)

        # Ganti sentinel negatif (-1) menjadi NaN agar tidak mendistorsi median dan log1p.
        for col in self.sentinel_cols_:
            neg_mask = df[col] < 0
            if self.add_engineered_features:
                extra_cols[f"{col}__unknown"] = neg_mask.astype(float)
            df[col] = df[col].astype(float)
            df.loc[neg_mask, col] = np.nan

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

        if fitting:
            med_series = df.median(numeric_only=True).fillna(0.0)
            self.medians_ = {col: float(val) for col, val in med_series.items()}
        df = df.fillna(self.medians_)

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

        # Transformasi log1p dan Winsorizing kuantil train untuk menstabilkan SGD.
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

        # Seleksi fitur hanya berdasarkan statistik train.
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
        self.scaler_, self.pca_ = fit_scaler_and_pca(
            matrix,
            use_pca=self.use_pca,
            pca_variance=self.pca_variance,
            random_state=self.random_state,
        )

        if self.pca_ is not None:
            self.feature_names_ = [f"PC{i + 1}" for i in range(self.pca_.n_components_)]
            self.categorical_features_ = []
            self.numeric_features_ = list(self.feature_names_)
        else:
            self.feature_names_ = list(self.selected_features_)
            bin_set = set(self.binary_cols_)
            self.categorical_features_ = [c for c in self.feature_names_ if c in bin_set]
            self.numeric_features_ = [c for c in self.feature_names_ if c not in bin_set]

        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray | pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("Jalankan fit() sebelum memanggil transform().")
        raw_df = self._validate_input_df(df)

        if self.mode == "dtl":
            return self._prepare_dtl_frame(raw_df, fitting=False)

        processed = self._prepare_linear_frame(raw_df, fitting=False)
        return apply_scaler_and_pca(
            processed.to_numpy(dtype=float),
            self.scaler_,
            self.pca_,
            label="klasifikasi",
        )

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray | pd.DataFrame:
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
    # Split stratifikasi 60/20/20 kompatibel dengan antarmuka notebook klasifikasi.
    resolved_dir = resolve_data_dir(data_dir)
    train_df = load_csv_with_str_id(resolved_dir / "train.csv")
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
    cat_set = set(preprocessor.categorical_features_)
    cat_indices = [i for i, col in enumerate(preprocessor.feature_names_) if col in cat_set]
    num_indices = [i for i, col in enumerate(preprocessor.feature_names_) if col not in cat_set]

    return {
        "X_train": X_train,
        "X_tune": X_tune,
        "X_val": X_val,
        "y_train": tr_df["target"].to_numpy(dtype=int),
        "y_tune": tu_df["target"].to_numpy(dtype=int),
        "y_val": va_df["target"].to_numpy(dtype=int),
        "train_ids": tr_df["id"].to_numpy(dtype=str),
        "tune_ids": tu_df["id"].to_numpy(dtype=str),
        "val_ids": va_df["id"].to_numpy(dtype=str),
        "split_indices": {"train": tr_idx, "tune": tu_idx, "val": va_idx},
        "feature_names": list(preprocessor.feature_names_),
        "categorical_features": list(preprocessor.categorical_features_),
        "numeric_features": list(preprocessor.numeric_features_),
        "categorical_indices": cat_indices,
        "numeric_indices": num_indices,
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
    data_path = resolve_data_dir(data_dir)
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
    cat_set = set(preprocessor.categorical_features_)
    cat_indices = [i for i, col in enumerate(preprocessor.feature_names_) if col in cat_set]
    num_indices = [i for i, col in enumerate(preprocessor.feature_names_) if col not in cat_set]

    return {
        "X_train_full": X_train_full,
        "y_train_full": train_df["target"].to_numpy(dtype=int),
        "X_test": X_test,
        "test_ids": test_df["id"].to_numpy(dtype=str),
        "feature_names": list(preprocessor.feature_names_),
        "categorical_features": list(preprocessor.categorical_features_),
        "numeric_features": list(preprocessor.numeric_features_),
        "categorical_indices": cat_indices,
        "numeric_indices": num_indices,
        "preprocessor": preprocessor,
    }