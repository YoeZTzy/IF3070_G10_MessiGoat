import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_tree import DecisionTreeC45
from src.features_dtl import DTLFeatureEngineer
from src.preprocessing import (
    ClassificationPreprocessor,
    load_csv_with_str_id,
    prepare_classification,
)

SEED = 42
DATA_DIR = ROOT / "data" / "klasifikasi"
OUT_DIR = ROOT / "output" / "klasifikasi" / "dtl"


def build_cv_cache(train_df, folds, builder_fn):
    y_all = train_df["target"].to_numpy(dtype=int)
    cache = []
    for fold_id in range(5):
        val_mask = folds == fold_id
        tr_df = train_df.loc[~val_mask].reset_index(drop=True)
        va_df = train_df.loc[val_mask].reset_index(drop=True)
        t0 = time.perf_counter()
        fe = builder_fn()
        X_tr = fe.fit_transform(tr_df)
        X_va = fe.transform(va_df)
        fe_time = time.perf_counter() - t0
        cache.append({
            "val_mask": val_mask,
            "X_tr": X_tr,
            "X_va": X_va,
            "y_tr": tr_df["target"].to_numpy(dtype=int),
            "y_va": va_df["target"].to_numpy(dtype=int),
            "cat_cols": list(fe.categorical_features_),
            "fe_time": fe_time,
        })
    return cache, y_all


def eval_cv(cache, y_all, model_kwargs):
    oof = np.zeros(len(y_all), dtype=np.float64)
    fold_aucs = []
    fold_times = []
    fold_nodes = []
    fold_leaves = []

    for fold in cache:
        t0 = time.perf_counter()
        clf = DecisionTreeC45(
            categorical_features=fold["cat_cols"],
            random_state=SEED,
            **model_kwargs,
        )
        clf.fit(fold["X_tr"], fold["y_tr"])
        probs = clf.predict_proba(fold["X_va"])[:, 1]
        elapsed = time.perf_counter() - t0 + fold["fe_time"]

        oof[fold["val_mask"]] = probs
        fold_aucs.append(roc_auc_score(fold["y_va"], probs))
        fold_times.append(elapsed)
        fold_nodes.append(clf.get_n_nodes())
        fold_leaves.append(clf.get_n_leaves())

    return {
        "oof_auc": float(roc_auc_score(y_all, oof)),
        "mean_auc": float(np.mean(fold_aucs)),
        "std_auc": float(np.std(fold_aucs)),
        "avg_nodes": float(np.mean(fold_nodes)),
        "avg_leaves": float(np.mean(fold_leaves)),
        "avg_time": float(np.mean(fold_times)),
        "n_features": int(cache[0]["X_tr"].shape[1]),
    }


def fmt_res(tag, res):
    return (
        f"  {tag:48s} | OOF={res['oof_auc']:.6f} | "
        f"fold={res['mean_auc']:.6f}+/-{res['std_auc']:.6f} | "
        f"nodes={res['avg_nodes']:5.1f} leaves={res['avg_leaves']:5.1f} | "
        f"t={res['avg_time']:.2f}s/f | nf={res['n_features']}"
    )


def validate_submission(csv_path, test_ids, sample_ids):
    sub = pd.read_csv(csv_path, dtype={"id": str}, keep_default_na=False)
    assert list(sub.columns) == ["id", "target"], f"Header tidak valid: {list(sub.columns)}"
    assert len(sub) == 3409, f"Jumlah baris harus 3409, didapat {len(sub)}"
    assert np.array_equal(sub["id"].to_numpy(dtype=str), test_ids), "Urutan ID tidak cocok dengan test.csv"
    assert np.array_equal(sub["id"].to_numpy(dtype=str), sample_ids), "Urutan ID tidak cocok dengan sample_submission.csv"
    vals = pd.to_numeric(sub["target"], errors="raise").to_numpy(dtype=np.float64)
    assert np.isfinite(vals).all(), "Terdapat NaN atau Inf pada target submission"
    assert float(vals.min()) >= 0.0 and float(vals.max()) <= 1.0, "Target di luar [0, 1]"
    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    print(
        f"  VALID {csv_path.relative_to(ROOT)} | rows={len(sub)} | "
        f"min={vals.min():.6f} p25={q25:.6f} med={q50:.6f} "
        f"mean={vals.mean():.6f} p75={q75:.6f} max={vals.max():.6f}",
        flush=True,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_csv_with_str_id(DATA_DIR / "train.csv")
    test_df = load_csv_with_str_id(DATA_DIR / "test.csv")
    sample_df = load_csv_with_str_id(DATA_DIR / "sample_submission.csv")
    folds = np.load(OUT_DIR / "cv_folds.npy")

    raw_cache, y_all = build_cv_cache(
        train_df,
        folds,
        lambda: ClassificationPreprocessor(mode="dtl", random_state=SEED),
    )

    print("[JALUR A] PURE C4.5 (leaf_model='constant')", flush=True)
    res_a0 = eval_cv(
        raw_cache,
        y_all,
        dict(criterion="gain_ratio", min_samples_leaf=10, ccp_alpha=1e-3, laplace_m=15.0, shrinkage_lambda=0.0),
    )
    print(fmt_res("A0 baseline C4.5 (raw, m=15, hs=0)", res_a0), flush=True)

    print("\n[A1] Uji criterion x shrinkage_lambda pada fitur mentah (leaf=10, alpha=1e-3, m=0):", flush=True)
    a1_records = []
    for crit in ["gain_ratio", "entropy", "hellinger"]:
        for lam in [0.0, 2.0, 5.0, 10.0, 20.0, 40.0]:
            res = eval_cv(
                raw_cache,
                y_all,
                dict(
                    criterion=crit,
                    min_samples_leaf=10,
                    ccp_alpha=1e-3,
                    laplace_m=0.0,
                    shrinkage_lambda=lam,
                ),
            )
            a1_records.append((res["oof_auc"], crit, lam, res))
            print(fmt_res(f"crit={crit:10s} hs={lam:<4g}", res), flush=True)

    a1_records.sort(key=lambda x: x[0], reverse=True)
    best_a1_auc, best_a1_crit, best_a1_lam, _ = a1_records[0]
    print(
        f"Pemenang A1: criterion={best_a1_crit}, shrinkage_lambda={best_a1_lam:g} "
        f"(OOF={best_a1_auc:.6f})",
        flush=True,
    )

    print("\n[A2] Ablasi DTLFeatureEngineer bertahap:", flush=True)
    fe_stages = [
        (
            "FE1: missing+sentinel",
            dict(
                add_missing_flags=True,
                convert_sentinels=True,
                add_domain_features=False,
                add_log_transforms=False,
                add_interactions=False,
                add_rank_features=False,
                n_pca_components=0,
            ),
        ),
        (
            "FE2: +domain",
            dict(
                add_missing_flags=True,
                convert_sentinels=True,
                add_domain_features=True,
                add_log_transforms=False,
                add_interactions=False,
                add_rank_features=False,
                n_pca_components=0,
            ),
        ),
        (
            "FE3: +log",
            dict(
                add_missing_flags=True,
                convert_sentinels=True,
                add_domain_features=True,
                add_log_transforms=True,
                add_interactions=False,
                add_rank_features=False,
                n_pca_components=0,
            ),
        ),
        (
            "FE4: +interactions",
            dict(
                add_missing_flags=True,
                convert_sentinels=True,
                add_domain_features=True,
                add_log_transforms=True,
                add_interactions=True,
                add_rank_features=False,
                n_pca_components=0,
            ),
        ),
        (
            "FE5: +interactions+PCA5",
            dict(
                add_missing_flags=True,
                convert_sentinels=True,
                add_domain_features=True,
                add_log_transforms=True,
                add_interactions=True,
                add_rank_features=False,
                n_pca_components=5,
            ),
        ),
        (
            "FE6: +interactions+PCA10",
            dict(
                add_missing_flags=True,
                convert_sentinels=True,
                add_domain_features=True,
                add_log_transforms=True,
                add_interactions=True,
                add_rank_features=False,
                n_pca_components=10,
            ),
        ),
    ]

    a2_records = []
    fe_cache_map = {}
    for stage_name, fe_kw in fe_stages:
        cache, _ = build_cv_cache(train_df, folds, lambda kw=fe_kw: DTLFeatureEngineer(**kw))
        fe_cache_map[stage_name] = (fe_kw, cache)
        res = eval_cv(
            cache,
            y_all,
            dict(
                criterion=best_a1_crit,
                min_samples_leaf=10,
                ccp_alpha=1e-3,
                laplace_m=0.0,
                shrinkage_lambda=best_a1_lam,
            ),
        )
        a2_records.append((res["oof_auc"], stage_name, fe_kw, cache, res))
        print(fmt_res(stage_name, res), flush=True)

    a2_records.sort(key=lambda x: x[0], reverse=True)
    best_a2_auc, best_a2_name, best_a2_fe_kw, best_a2_cache, _ = a2_records[0]
    print(f"Pemenang A2: {best_a2_name} (OOF={best_a2_auc:.6f})", flush=True)

    print("\n[A3] Tuning grid Pure C4.5 pada fitur terbaik A2:", flush=True)
    a3_struct = []
    for min_leaf in [5, 10, 20, 40]:
        for alpha in [0.0, 3e-4, 1e-3, 3e-3]:
            kw = dict(
                criterion=best_a1_crit,
                min_samples_leaf=min_leaf,
                ccp_alpha=alpha,
                max_depth=None,
                shrinkage_lambda=best_a1_lam,
                laplace_m=0.0,
            )
            res = eval_cv(best_a2_cache, y_all, kw)
            a3_struct.append((res["oof_auc"], kw, res))
            print(fmt_res(f"leaf={min_leaf:2d} alpha={alpha:<6g}", res), flush=True)

    a3_struct.sort(key=lambda x: x[0], reverse=True)
    best_a_rec = a3_struct[0]

    print("  Fine-tuning max_depth, shrinkage_lambda, laplace_m, criterion pada top-2 struktur:", flush=True)
    a3_fine = [best_a_rec]
    for rank_i in range(min(2, len(a3_struct))):
        base_kw = a3_struct[rank_i][1]
        for md in [None, 10, 14]:
            if md is None and rank_i == 0:
                continue
            kw = dict(base_kw, max_depth=md)
            res = eval_cv(best_a2_cache, y_all, kw)
            a3_fine.append((res["oof_auc"], kw, res))
            print(
                fmt_res(
                    f"top{rank_i + 1} leaf={kw['min_samples_leaf']} a={kw['ccp_alpha']:g} md={md}",
                    res,
                ),
                flush=True,
            )

    a3_fine.sort(key=lambda x: x[0], reverse=True)
    best_struct_kw = a3_fine[0][1]
    for lam in [0.0, 5.0, 10.0, 20.0, 40.0]:
        for m_val in [0.0, 5.0, 15.0]:
            if lam == best_struct_kw["shrinkage_lambda"] and m_val == best_struct_kw["laplace_m"]:
                continue
            kw = dict(best_struct_kw, shrinkage_lambda=lam, laplace_m=m_val)
            res = eval_cv(best_a2_cache, y_all, kw)
            a3_fine.append((res["oof_auc"], kw, res))
            print(fmt_res(f"hs={lam:<4g} m={m_val:<4g}", res), flush=True)

    a3_fine.sort(key=lambda x: x[0], reverse=True)
    best_a_kw = a3_fine[0][1]
    for crit in ["gain_ratio", "entropy", "hellinger"]:
        if crit == best_a_kw["criterion"]:
            continue
        kw = dict(best_a_kw, criterion=crit)
        res = eval_cv(best_a2_cache, y_all, kw)
        a3_fine.append((res["oof_auc"], kw, res))
        print(fmt_res(f"crit-check={crit}", res), flush=True)

    a3_fine.sort(key=lambda x: x[0], reverse=True)
    best_a_auc, best_a_model_kw, best_a_res = a3_fine[0]
    best_a_fe_kw = best_a2_fe_kw
    print(f"PEMENANG JALUR A (Pure C4.5): OOF={best_a_auc:.6f}", flush=True)
    print(f"  FE   : {best_a_fe_kw}", flush=True)
    print(f"  Model: {best_a_model_kw}", flush=True)

    print("\n[JALUR B] SINGLE-TREE LOGISTIC MODEL TREE (leaf_model='logistic')", flush=True)
    print("[B1] Uji variasi fitur (rank & PCA) dan criterion pada base LMT:", flush=True)
    base_fe_lmt = dict(best_a2_fe_kw)
    base_fe_lmt.pop("add_rank_features", None)
    base_fe_lmt.pop("n_pca_components", None)

    lmt_fe_variants = [
        ("LMT-FE1: best_A2 (rank=F, pca=0)", dict(base_fe_lmt, add_rank_features=False, n_pca_components=0)),
        ("LMT-FE2: +rank   (rank=T, pca=0)", dict(base_fe_lmt, add_rank_features=True, n_pca_components=0)),
        ("LMT-FE3: +pca10  (rank=F, pca=10)", dict(base_fe_lmt, add_rank_features=False, n_pca_components=10)),
        ("LMT-FE4: +rank+pca10 (rank=T, pca=10)", dict(base_fe_lmt, add_rank_features=True, n_pca_components=10)),
    ]

    b1_records = []
    for name, fe_kw in lmt_fe_variants:
        cache, _ = build_cv_cache(train_df, folds, lambda kw=fe_kw: DTLFeatureEngineer(**kw))
        res = eval_cv(
            cache,
            y_all,
            dict(
                criterion="entropy",
                max_depth=4,
                min_samples_leaf=80,
                ccp_alpha=0.0,
                leaf_model="logistic",
                root_reg=5.0,
                leaf_reg=20.0,
                leaf_max_iter=20,
            ),
        )
        b1_records.append((res["oof_auc"], name, fe_kw, cache, res))
        print(fmt_res(name, res), flush=True)

    b1_records.sort(key=lambda x: x[0], reverse=True)
    best_b1_auc, best_b1_name, best_b1_fe_kw, best_b1_cache, _ = b1_records[0]
    print(f"Fitur terpilih B1: {best_b1_name} (OOF={best_b1_auc:.6f})", flush=True)

    b1_crit_recs = []
    for crit in ["gain_ratio", "entropy", "hellinger"]:
        res = eval_cv(
            best_b1_cache,
            y_all,
            dict(
                criterion=crit,
                max_depth=4,
                min_samples_leaf=80,
                ccp_alpha=0.0,
                leaf_model="logistic",
                root_reg=5.0,
                leaf_reg=20.0,
                leaf_max_iter=20,
            ),
        )
        b1_crit_recs.append((res["oof_auc"], crit, res))
        print(fmt_res(f"B1 crit={crit}", res), flush=True)
    b1_crit_recs.sort(key=lambda x: x[0], reverse=True)
    best_b_crit = b1_crit_recs[0][1]

    print(f"\n[B2a] Tuning struktur LMT (criterion={best_b_crit}, root_reg=5, leaf_reg=20):", flush=True)
    b2_struct = []
    for md in [3, 4, 5, 6]:
        for ml in [40, 80, 150, 250]:
            kw = dict(
                criterion=best_b_crit,
                max_depth=md,
                min_samples_leaf=ml,
                ccp_alpha=0.0,
                leaf_model="logistic",
                root_reg=5.0,
                leaf_reg=20.0,
                leaf_max_iter=20,
            )
            res = eval_cv(best_b1_cache, y_all, kw)
            b2_struct.append((res["oof_auc"], kw, res))
            print(fmt_res(f"md={md} leaf={ml:3d} alpha=0", res), flush=True)

    b2_struct.sort(key=lambda x: x[0], reverse=True)
    top_struct_base = [rec[1] for rec in b2_struct[:3]]
    for idx_s, base_kw in enumerate(top_struct_base):
        for alpha in [5e-4, 2e-3]:
            kw = dict(base_kw, ccp_alpha=alpha)
            res = eval_cv(best_b1_cache, y_all, kw)
            b2_struct.append((res["oof_auc"], kw, res))
            print(
                fmt_res(
                    f"top{idx_s + 1} md={kw['max_depth']} leaf={kw['min_samples_leaf']} a={alpha:g}",
                    res,
                ),
                flush=True,
            )

    b2_struct.sort(key=lambda x: x[0], reverse=True)

    print("\n[B2b] Tuning root_reg x leaf_reg pada struktur LMT terbaik:", flush=True)
    b2_reg = [b2_struct[0]]
    best_s1 = b2_struct[0][1]
    reg_pairs = []
    for rr in [1.0, 5.0, 20.0]:
        for lr in [5.0, 20.0, 50.0, 100.0]:
            if rr == best_s1["root_reg"] and lr == best_s1["leaf_reg"]:
                reg_pairs.append((b2_struct[0][0], rr, lr))
                continue
            kw = dict(best_s1, root_reg=rr, leaf_reg=lr)
            res = eval_cv(best_b1_cache, y_all, kw)
            b2_reg.append((res["oof_auc"], kw, res))
            reg_pairs.append((res["oof_auc"], rr, lr))
            print(fmt_res(f"s1 rr={rr:<4g} lr={lr:<5g}", res), flush=True)

    reg_pairs.sort(key=lambda x: x[0], reverse=True)
    if len(b2_struct) > 1:
        best_s2 = b2_struct[1][1]
        for _, rr, lr in reg_pairs[:4]:
            kw = dict(best_s2, root_reg=rr, leaf_reg=lr)
            res = eval_cv(best_b1_cache, y_all, kw)
            b2_reg.append((res["oof_auc"], kw, res))
            print(
                fmt_res(
                    f"s2 md={kw['max_depth']} lf={kw['min_samples_leaf']} rr={rr:<4g} lr={lr:<5g}",
                    res,
                ),
                flush=True,
            )

    b2_reg.sort(key=lambda x: x[0], reverse=True)
    best_b_so_far = b2_reg[0][1]
    for crit in ["gain_ratio", "entropy", "hellinger"]:
        if crit == best_b_so_far["criterion"]:
            continue
        kw = dict(best_b_so_far, criterion=crit)
        res = eval_cv(best_b1_cache, y_all, kw)
        b2_reg.append((res["oof_auc"], kw, res))
        print(fmt_res(f"final crit-check={crit}", res), flush=True)

    b2_reg.sort(key=lambda x: x[0], reverse=True)
    best_b_auc, best_b_model_kw, best_b_res = b2_reg[0]
    best_b_fe_kw = best_b1_fe_kw
    print(f"PEMENANG JALUR B (Single-Tree LMT): OOF={best_b_auc:.6f}", flush=True)
    print(f"  FE   : {best_b_fe_kw}", flush=True)
    print(f"  Model: {best_b_model_kw}", flush=True)

    print("\n[EVALUASI SPLIT RESMI TIM 60/20/20 (seed=42) & SAVE/LOAD]", flush=True)
    team_split = prepare_classification(DATA_DIR, mode="dtl", seed=SEED)
    idx_tr = team_split["split_indices"]["train"]
    idx_tu = team_split["split_indices"]["tune"]
    idx_va = team_split["split_indices"]["val"]

    df_tr = train_df.iloc[idx_tr].reset_index(drop=True)
    df_tu = train_df.iloc[idx_tu].reset_index(drop=True)
    df_va = train_df.iloc[idx_va].reset_index(drop=True)
    y_tr = df_tr["target"].to_numpy(dtype=int)
    y_tu = df_tu["target"].to_numpy(dtype=int)
    y_va = df_va["target"].to_numpy(dtype=int)

    team_summary = {}
    for label, fe_kw, model_kw in [
        ("Pure C4.5 (Jalur A)", best_a_fe_kw, best_a_model_kw),
        ("Single-Tree LMT (Jalur B)", best_b_fe_kw, best_b_model_kw),
    ]:
        t0 = time.perf_counter()
        fe = DTLFeatureEngineer(**fe_kw)
        X_tr = fe.fit_transform(df_tr)
        X_tu = fe.transform(df_tu)
        X_va = fe.transform(df_va)

        clf = DecisionTreeC45(
            categorical_features=fe.categorical_features_,
            random_state=SEED,
            **model_kw,
        )
        clf.fit(X_tr, y_tr)
        p_tu = clf.predict_proba(X_tu)[:, 1]
        p_va = clf.predict_proba(X_va)[:, 1]
        elapsed = time.perf_counter() - t0

        tmp_path = OUT_DIR / "_tmp_verify_saveload.npz"
        clf.save(tmp_path)
        reloaded = DecisionTreeC45.load(tmp_path)
        p_va_reload = reloaded.predict_proba(X_va)[:, 1]
        np.testing.assert_allclose(p_va_reload, p_va, rtol=0.0, atol=0.0)
        tmp_path.unlink(missing_ok=True)

        pred_va = (p_va >= 0.5).astype(int)
        tu_auc = float(roc_auc_score(y_tu, p_tu))
        va_auc = float(roc_auc_score(y_va, p_va))
        prec = float(precision_score(y_va, pred_va, zero_division=0))
        rec = float(recall_score(y_va, pred_va, zero_division=0))
        f1 = float(f1_score(y_va, pred_va, zero_division=0))
        team_summary[label] = {
            "tune_auc": tu_auc,
            "val_auc": va_auc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "nodes": clf.get_n_nodes(),
            "leaves": clf.get_n_leaves(),
            "depth": clf.get_depth(),
            "time_s": elapsed,
        }
        print(
            f"  {label:26s} | tune_auc={tu_auc:.6f} | val_auc={va_auc:.6f} | "
            f"P={prec:.4f} R={rec:.4f} F1={f1:.4f} | "
            f"nodes={clf.get_n_nodes()} leaves={clf.get_n_leaves()} depth={clf.get_depth()} | "
            f"t={elapsed:.2f}s | save/load=EXACT",
            flush=True,
        )

    print("  Pembanding tim (split sama): sklearn DT val_auc=0.957989 | LR scratch val_auc=0.980588", flush=True)

    print("\n[GENERATE & VALIDASI SUBMISSION KAGGLE (100% TRAIN)]", flush=True)
    test_ids = test_df["id"].to_numpy(dtype=str)
    sample_ids = sample_df["id"].to_numpy(dtype=str)
    y_full = train_df["target"].to_numpy(dtype=int)

    for tag, fe_kw, model_kw, model_fname, sub_fname in [
        ("Pure C4.5", best_a_fe_kw, best_a_model_kw, "model_dtl_pure.npz", "submission_dtl_pure.csv"),
        ("Single-Tree LMT", best_b_fe_kw, best_b_model_kw, "model_dtl_lmt.npz", "submission_dtl_lmt.csv"),
    ]:
        t0 = time.perf_counter()
        fe = DTLFeatureEngineer(**fe_kw)
        X_full = fe.fit_transform(train_df)
        X_test = fe.transform(test_df)

        clf = DecisionTreeC45(
            categorical_features=fe.categorical_features_,
            random_state=SEED,
            **model_kw,
        )
        clf.fit(X_full, y_full)
        model_path = OUT_DIR / model_fname
        clf.save(model_path)

        reloaded = DecisionTreeC45.load(model_path)
        probs_test = clf.predict_proba(X_test)[:, 1]
        probs_reload = reloaded.predict_proba(X_test)[:, 1]
        np.testing.assert_allclose(probs_reload, probs_test, rtol=0.0, atol=0.0)

        sub_df = pd.DataFrame({"id": test_ids, "target": probs_test})
        sub_path = OUT_DIR / sub_fname
        sub_df.to_csv(sub_path, index=False)
        elapsed = time.perf_counter() - t0
        print(
            f"  {tag:16s} | saved={model_path.relative_to(ROOT)} | "
            f"nodes={clf.get_n_nodes()} leaves={clf.get_n_leaves()} depth={clf.get_depth()} | "
            f"t={elapsed:.2f}s",
            flush=True,
        )
        validate_submission(sub_path, test_ids, sample_ids)

    config_out = {
        "pure_c45": {
            "fe_kwargs": best_a_fe_kw,
            "model_kwargs": best_a_model_kw,
            "cv_5fold": best_a_res,
            "team_split": team_summary["Pure C4.5 (Jalur A)"],
        },
        "single_tree_lmt": {
            "fe_kwargs": best_b_fe_kw,
            "model_kwargs": best_b_model_kw,
            "cv_5fold": best_b_res,
            "team_split": team_summary["Single-Tree LMT (Jalur B)"],
        },
    }
    cfg_path = OUT_DIR / "best_configs.json"
    cfg_path.write_text(json.dumps(config_out, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nRingkasan konfigurasi disimpan ke: {cfg_path.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
