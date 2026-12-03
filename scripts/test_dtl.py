from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_tree import DecisionTreeC45
from src.preprocessing import (
    ClassificationPreprocessor,
    load_csv_with_str_id,
    prepare_classification,
)

SEED = 42
DATA_DIR = ROOT / "data" / "klasifikasi"
OUT_DIR = ROOT / "output" / "klasifikasi" / "dtl"
SKLEARN_CV_BASELINE = 0.965903


def test_mixed_features_and_persistence():
    print("[1] UNIT TEST FITUR CAMPURAN & SAVE/LOAD")
    rng = np.random.default_rng(SEED)
    n_train = 120
    cats = rng.choice(["merah", "biru", "hijau"], size=n_train)
    num1 = rng.normal(0.0, 1.0, size=n_train)
    num2 = rng.uniform(0.0, 10.0, size=n_train)
    flag = rng.choice([True, False], size=n_train)

    y_train = (
        ((cats == "merah") & (num1 > -0.2))
        | ((cats == "biru") & (num2 > 5.0))
        | (flag & (num1 > 0.8))
    ).astype(int)

    df_train = pd.DataFrame({
        "warna": cats.astype(object),
        "skor": num1,
        "jarak": num2,
        "aktif": flag,
    })
    df_train.loc[[0, 7, 15], "warna"] = None
    df_train.loc[[1, 10, 22], "skor"] = np.nan
    df_train.loc[[3, 18], "jarak"] = np.nan

    df_test = pd.DataFrame({
        "warna": ["merah", "biru", "hijau", "ungu_baru", None, "merah"],
        "skor": [1.5, -1.0, np.nan, 0.9, 1.2, np.nan],
        "jarak": [2.0, 8.5, 1.0, np.nan, 9.0, 3.0],
        "aktif": [True, False, False, True, False, True],
    })

    model = DecisionTreeC45(max_depth=5, min_samples_leaf=3, laplace_m=1.0, random_state=SEED)
    model.fit(df_train, y_train)
    proba_df = model.predict_proba(df_test)
    pred_df = model.predict(df_test)

    assert proba_df.shape == (len(df_test), 2)
    assert proba_df.dtype == np.float64
    assert np.isfinite(proba_df).all()
    assert np.all((proba_df >= 0.0) & (proba_df <= 1.0))
    np.testing.assert_allclose(proba_df.sum(axis=1), np.ones(len(df_test)), atol=1e-12)
    assert pred_df.shape == (len(df_test),) and pred_df.dtype == np.int64
    assert np.all(np.isin(pred_df, [0, 1]))
    assert proba_df[0, 1] > 0.7 and proba_df[1, 1] > 0.7 and proba_df[2, 1] < 0.4

    # Uji juga input ndarray object campuran
    arr_train = df_train.to_numpy(dtype=object)
    arr_test = df_test.to_numpy(dtype=object)
    model_arr = DecisionTreeC45(max_depth=5, min_samples_leaf=3, laplace_m=1.0, random_state=SEED)
    model_arr.fit(arr_train, y_train)
    proba_arr = model_arr.predict_proba(arr_test)
    np.testing.assert_allclose(proba_arr, proba_df, atol=1e-12)

    print(
        f"  LULUS campuran (DF & ndarray) | cat_idx={sorted(model.categorical_indices_)} | "
        f"nodes={model.get_n_nodes()} leaves={model.get_n_leaves()} depth={model.get_depth()}"
    )
    print(f"  p(kelas=1) test (termasuk NaN & kategori 'ungu_baru'): {np.round(proba_df[:, 1], 4).tolist()}")

    model_path = OUT_DIR / "test_model.npz"
    model.save(model_path)
    loaded = DecisionTreeC45.load(model_path)
    proba_loaded = loaded.predict_proba(df_test)
    np.testing.assert_allclose(proba_loaded, proba_df, rtol=0.0, atol=0.0)
    assert loaded.get_depth() == model.get_depth()
    assert loaded.get_n_nodes() == model.get_n_nodes()
    assert loaded.get_n_leaves() == model.get_n_leaves()
    model_path.unlink(missing_ok=True)
    print("  LULUS save/load (predict_proba identik eksak, file uji sementara dibersihkan)")


def test_play_tennis():
    print("\n[2] SANITY CHECK PLAY TENNIS (14 BARIS)")
    rows = [
        ("Sunny", "Hot", "High", "Weak", 0),
        ("Sunny", "Hot", "High", "Strong", 0),
        ("Overcast", "Hot", "High", "Weak", 1),
        ("Rain", "Mild", "High", "Weak", 1),
        ("Rain", "Cool", "Normal", "Weak", 1),
        ("Rain", "Cool", "Normal", "Strong", 0),
        ("Overcast", "Cool", "Normal", "Strong", 1),
        ("Sunny", "Mild", "High", "Weak", 0),
        ("Sunny", "Cool", "Normal", "Weak", 1),
        ("Rain", "Mild", "Normal", "Weak", 1),
        ("Sunny", "Mild", "Normal", "Strong", 1),
        ("Overcast", "Mild", "High", "Strong", 1),
        ("Overcast", "Hot", "Normal", "Weak", 1),
        ("Rain", "Mild", "High", "Strong", 0),
    ]
    df = pd.DataFrame(rows, columns=["Outlook", "Temperature", "Humidity", "Wind", "Play"])
    X = df.drop(columns=["Play"])
    y = df["Play"].to_numpy(dtype=int)

    clf = DecisionTreeC45(min_samples_split=2, min_samples_leaf=1, random_state=SEED)
    clf.fit(X, y)
    root_feat = clf.feature_names_[clf.root_.feature_idx]
    acc = accuracy_score(y, clf.predict(X))

    assert root_feat == "Outlook", f"Root harus 'Outlook', didapat '{root_feat}'"
    assert acc == 1.0, f"Akurasi Play Tennis harus 1.0, didapat {acc}"
    print(
        f"  LULUS Play Tennis | root={root_feat} (gain_ratio={clf.root_.gain_ratio:.4f}) | "
        f"train_acc={acc:.4f} | nodes={clf.get_n_nodes()} leaves={clf.get_n_leaves()} depth={clf.get_depth()}"
    )


def benchmark_phishing():
    print("\n[3] BENCHMARK PHISHING - SPLIT RESMI TIM (60/20/20, mode='dtl')")
    team_data = prepare_classification(DATA_DIR, mode="dtl", seed=SEED)
    X_tr, X_tu, X_va = team_data["X_train"], team_data["X_tune"], team_data["X_val"]
    y_tr, y_tu, y_va = team_data["y_train"], team_data["y_tune"], team_data["y_val"]
    cat_cols = team_data["categorical_features"]

    results = []
    for ccp_alpha in [0.0, 5e-4, 1e-3, 3e-3]:
        for min_leaf in [10, 20, 40]:
            for laplace_m in [0.0, 5.0, 15.0]:
                t0 = time.perf_counter()
                clf = DecisionTreeC45(
                    min_samples_leaf=min_leaf,
                    ccp_alpha=ccp_alpha,
                    laplace_m=laplace_m,
                    categorical_features=cat_cols,
                    random_state=SEED,
                )
                clf.fit(X_tr, y_tr)
                fit_time = time.perf_counter() - t0

                t1 = time.perf_counter()
                p_tu = clf.predict_proba(X_tu)[:, 1]
                p_va = clf.predict_proba(X_va)[:, 1]
                pred_time = time.perf_counter() - t1

                results.append({
                    "ccp_alpha": ccp_alpha,
                    "min_samples_leaf": min_leaf,
                    "laplace_m": laplace_m,
                    "tune_auc": roc_auc_score(y_tu, p_tu),
                    "val_auc": roc_auc_score(y_va, p_va),
                    "nodes": clf.get_n_nodes(),
                    "leaves": clf.get_n_leaves(),
                    "depth": clf.get_depth(),
                    "fit_s": fit_time,
                    "pred_s": pred_time,
                })

    res_df = (
        pd.DataFrame(results)
        .sort_values(["tune_auc", "val_auc"], ascending=False)
        .reset_index(drop=True)
    )
    print("Top 8 konfigurasi berdasarkan tune_auc:")
    for idx, r in res_df.head(8).iterrows():
        print(
            f"  {idx + 1}. alpha={r['ccp_alpha']:<6g} leaf={int(r['min_samples_leaf']):2d} "
            f"m={r['laplace_m']:<4g} | tune_auc={r['tune_auc']:.6f} | val_auc={r['val_auc']:.6f} | "
            f"nodes={int(r['nodes']):3d} depth={int(r['depth']):2d} | "
            f"fit={r['fit_s']:.3f}s pred={r['pred_s']:.3f}s"
        )

    best = res_df.iloc[0]
    best_alpha = float(best["ccp_alpha"])
    best_leaf = int(best["min_samples_leaf"])
    best_m = float(best["laplace_m"])
    print(
        f"Terpilih dari tune: ccp_alpha={best_alpha:g}, "
        f"min_samples_leaf={best_leaf}, laplace_m={best_m:g}"
    )

    print("\n[4] BENCHMARK PHISHING - 5-FOLD STRATIFIED CV")
    train_df = load_csv_with_str_id(DATA_DIR / "train.csv")
    y_all = train_df["target"].to_numpy(dtype=int)
    folds = np.load(OUT_DIR / "cv_folds.npy")

    oof = np.zeros(len(train_df), dtype=np.float64)
    fold_aucs = []
    fold_times = []
    fold_nodes = []

    for fold_id in range(5):
        val_mask = folds == fold_id
        tr_df_f = train_df.loc[~val_mask].reset_index(drop=True)
        va_df_f = train_df.loc[val_mask].reset_index(drop=True)
        y_tr_f = tr_df_f["target"].to_numpy(dtype=int)
        y_va_f = va_df_f["target"].to_numpy(dtype=int)

        t0 = time.perf_counter()
        prep = ClassificationPreprocessor(mode="dtl", random_state=SEED)
        X_tr_f = prep.fit_transform(tr_df_f)
        X_va_f = prep.transform(va_df_f)

        clf = DecisionTreeC45(
            min_samples_leaf=best_leaf,
            ccp_alpha=best_alpha,
            laplace_m=best_m,
            categorical_features=prep.categorical_features_,
            random_state=SEED,
        )
        clf.fit(X_tr_f, y_tr_f)
        probs_f = clf.predict_proba(X_va_f)[:, 1]
        elapsed = time.perf_counter() - t0

        oof[val_mask] = probs_f
        fold_auc = roc_auc_score(y_va_f, probs_f)
        fold_aucs.append(fold_auc)
        fold_times.append(elapsed)
        fold_nodes.append(clf.get_n_nodes())
        print(
            f"  Fold {fold_id}: val_auc={fold_auc:.6f} | nodes={clf.get_n_nodes():3d} "
            f"depth={clf.get_depth():2d} | time={elapsed:.3f}s"
        )

    oof_auc = roc_auc_score(y_all, oof)
    delta = oof_auc - SKLEARN_CV_BASELINE
    print(
        f"\nRingkasan 5-Fold CV DecisionTreeC45:\n"
        f"  OOF ROC AUC      : {oof_auc:.6f}\n"
        f"  Mean Fold AUC    : {np.mean(fold_aucs):.6f} (+/- {np.std(fold_aucs):.6f})\n"
        f"  Avg Time / Fold  : {np.mean(fold_times):.3f}s\n"
        f"  Avg Nodes        : {np.mean(fold_nodes):.1f}\n"
        f"  vs sklearn base  : {SKLEARN_CV_BASELINE:.6f} (delta = {delta:+.6f})"
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_mixed_features_and_persistence()
    test_play_tennis()
    benchmark_phishing()


if __name__ == "__main__":
    main()
