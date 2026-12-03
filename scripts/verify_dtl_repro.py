import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_tree import DecisionTreeC45
from src.features_dtl import DTLFeatureEngineer
from src.preprocessing import load_csv_with_str_id

SEED = 42
DATA_DIR = ROOT / "data" / "klasifikasi"
OUT_DIR = ROOT / "output" / "klasifikasi" / "dtl"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_once(fe_kwargs: dict, model_kwargs: dict, use_base_splits: bool, tmp_npz: Path, tmp_csv: Path) -> tuple[str, float, int]:
    t0 = time.perf_counter()
    train_df = load_csv_with_str_id(DATA_DIR / "train.csv")
    test_df = load_csv_with_str_id(DATA_DIR / "test.csv")
    sample_df = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"id": str}, keep_default_na=False)

    y_full = train_df["target"].to_numpy(dtype=int)
    ids_test = pd.Index(test_df["id"], dtype=str)
    ids_sample = pd.Index(sample_df["id"], dtype=str)

    fe_kw = dict(fe_kwargs)
    if fe_kw.get("rbf_gammas") is not None:
        fe_kw["rbf_gammas"] = tuple(fe_kw["rbf_gammas"])

    fe = DTLFeatureEngineer(**fe_kw)
    X_full = fe.fit_transform(train_df, y_full)
    X_test = fe.transform(test_df)

    clf = DecisionTreeC45(
        categorical_features=fe.categorical_features_,
        split_features=fe.base_feature_names_ if use_base_splits else None,
        random_state=SEED,
        **dict(model_kwargs),
    ).fit(X_full, y_full)

    p_direct = clf.predict_proba(X_test)[:, 1]
    clf.save(tmp_npz)
    reloaded = DecisionTreeC45.load(tmp_npz)
    p_loaded = reloaded.predict_proba(X_test)[:, 1]
    np.testing.assert_allclose(p_loaded, p_direct, rtol=0.0, atol=0.0)

    sub = sample_df.copy()
    sub["target"] = pd.Series(p_loaded, index=ids_test).reindex(ids_sample).to_numpy()
    sub[["id", "target"]].to_csv(tmp_csv, index=False)

    digest = sha256_file(tmp_csv)
    elapsed = time.perf_counter() - t0
    return digest, elapsed, clf.get_n_nodes()


def main():
    cfg = json.loads((OUT_DIR / "best_configs.json").read_text(encoding="utf-8"))
    specs = [
        (
            "Pure C4.5 + HS",
            cfg["pure_c45"]["fe_kwargs"],
            cfg["pure_c45"]["model_kwargs"],
            False,
            OUT_DIR / "submission_dtl_pure.csv",
        ),
        (
            "Single-Tree LMT + NCA L1",
            cfg["single_tree_lmt"]["fe_kwargs"],
            cfg["single_tree_lmt"]["model_kwargs"],
            bool(cfg["single_tree_lmt"].get("use_base_splits", True)),
            OUT_DIR / "submission_dtl_lmt.csv",
        ),
    ]

    print("VERIFIKASI REPRODUCIBILITY BIT-FOR-BIT (2 RUN DARI NOL vs OUTPUT NOTEBOOK)")
    for label, fe_kw, model_kw, use_base, ref_csv in specs:
        assert ref_csv.is_file(), f"File referensi notebook tidak ditemukan: {ref_csv}"
        slug = ref_csv.stem
        tmp_files = [
            OUT_DIR / f"_tmp_{slug}_r1.npz",
            OUT_DIR / f"_tmp_{slug}_r1.csv",
            OUT_DIR / f"_tmp_{slug}_r2.npz",
            OUT_DIR / f"_tmp_{slug}_r2.csv",
        ]
        try:
            h1, t1, n1 = run_once(fe_kw, model_kw, use_base, tmp_files[0], tmp_files[1])
            h2, t2, n2 = run_once(fe_kw, model_kw, use_base, tmp_files[2], tmp_files[3])
            h_ref = sha256_file(ref_csv)

            assert h1 == h2, f"{label}: Run 1 != Run 2 ({h1} vs {h2})"
            assert h1 == h_ref, f"{label}: Run 1 != {ref_csv.name} ({h1} vs {h_ref})"

            print(f"\n  [{label}] LULUS BIT-FOR-BIT")
            print(f"    Run 1 ({t1:.2f}s, nodes={n1}) : {h1}")
            print(f"    Run 2 ({t2:.2f}s, nodes={n2}) : {h2}")
            print(f"    Notebook CSV           : {h_ref} ({ref_csv.relative_to(ROOT)})")
        finally:
            for p in tmp_files:
                if p.exists():
                    p.unlink()

    print("\nSemua file uji sementara dibersihkan. Reproducibility 100% identik bit-for-bit.")


if __name__ == "__main__":
    main()
