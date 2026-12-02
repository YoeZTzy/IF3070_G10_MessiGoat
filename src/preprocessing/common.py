# Helper umum untuk pemuatan CSV, pembagian split terkunci, dan scaling/PCA anti-leakage.
# Acuan: Salindia IF3070 (dai-11.pdf, dai-12.pdf).

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DEFAULT_SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_data_dir(data_dir: str | Path) -> Path:
    # Izinkan pemanggilan dari root proyek maupun dari dalam folder notebooks/.
    path = Path(data_dir)
    if path.is_dir():
        return path
    if not path.is_absolute():
        fallback = PROJECT_ROOT / path
        if fallback.is_dir():
            return fallback
    raise FileNotFoundError(
        f"Folder dataset tidak ditemukan: {path}. Pastikan file CSV Kaggle sudah diekstrak ke lokasi tersebut."
    )


def load_csv_with_str_id(path: str | Path) -> pd.DataFrame:
    # Baca id sebagai string agar nol di depan tidak hilang.
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"File dataset tidak ditemukan: {csv_path}. Unduh dan ekstrak dataset Kaggle terlebih dahulu."
        )
    df = pd.read_csv(csv_path, dtype={"id": str})
    if "id" in df.columns:
        if df["id"].isna().any():
            raise ValueError(f"Kolom 'id' pada {csv_path} mengandung nilai kosong.")
        df["id"] = df["id"].astype(str)
    return df


def drop_meta_columns(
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
    # Split dua tahap (default 60/20/20) dengan random_state terkunci untuk semua model.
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


def fit_scaler_and_pca(
    matrix: np.ndarray,
    *,
    use_pca: bool = False,
    pca_variance: float | int = 0.95,
    random_state: int = DEFAULT_SEED,
) -> tuple[StandardScaler, PCA | None]:
    scaler = StandardScaler().fit(matrix)
    if not use_pca:
        return scaler, None
    scaled = scaler.transform(matrix)
    pca = PCA(n_components=pca_variance, random_state=random_state).fit(scaled)
    return scaler, pca


def apply_scaler_and_pca(
    matrix: np.ndarray,
    scaler: StandardScaler,
    pca: PCA | None,
    *,
    label: str = "data",
) -> np.ndarray:
    transformed = scaler.transform(matrix)
    if pca is not None:
        transformed = pca.transform(transformed)
    if not np.isfinite(transformed).all():
        raise ValueError(f"Hasil transformasi {label} mengandung nilai non-berhingga.")
    return transformed