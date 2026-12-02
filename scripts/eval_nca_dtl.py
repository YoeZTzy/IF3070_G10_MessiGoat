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
from src.preprocessing import load_csv_with_str_id, prepare_classification

SEED = 42
DATA_DIR = ROOT / "data" / "klasifikasi"
OUT_DIR = ROOT / "output" / "klasifikasi" / "dtl"


def prepare_split_features(df_tr, y_tr, df_tu, df_va, fe_kwargs, check_row=False):
    t0 = time.perf_counter()
    fe = DTLFeatureEngineer(**fe_kwargs)
    X_tr = fe.fit_transform(df_tr, y_tr)
    X_tu = fe.transform(df_tu)
    X_va = fe.transform(df_va)
    fe_time = time.perf_counter() - t0
    if check_row:
        X_va1 = fe.transform(df_va.iloc[[0]])
        np.testing.assert_allclose(
            X_va1.to_numpy(dtype=float)[0],
            X_va.to_numpy(dtype=float)[0],
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
    return {
        "X_tr": X_tr,
        "X_tu": X_tu,
        "X_va": X_va,
        "cat_cols": list(fe.categorical_features_),
        "base_cols": list(fe.base_feature_names_),
        "fe_time": fe_time,
    }


def eval_team_split(bundle, y_tr, y_tu, y_va, model_kwargs):
    t0 = time.perf_counter()
    clf = DecisionTreeC45(
        categorical_features=bundle["cat_cols"],
        split_features=bundle["base_cols"],
        random_state=SEED,
        **model_kwargs,
    )
    clf.fit(bundle["X_tr"], y_tr)
    p_tu = clf.predict_proba(bundle["X_tu"])[:, 1]
    p_va = clf.predict_proba(bundle["X_va"])[:, 1]
    fit_time = time.perf_counter() - t0

    pred_va = (p_va >= 0.5).astype(int)
    return {
        "tune_auc": float(roc_auc_score(y_tu, p_tu)),
        "val_auc": float(roc_auc_score(y_va, p_va)),
        "precision": float(precision_score(y_va, pred_va, zero_division=0)),
        "recall": float(recall_score(y_va, pred_va, zero_division=0)),
        "f1": float(f1_score(y_va, pred_va, zero_division=0)),
        "nodes": clf.get_n_nodes(),
        "leaves": clf.get_n_leaves(),
        "depth": clf.get_depth(),
        "time_s": fit_time + bundle["fe_time"],
        "n_features": int(bundle["X_tr"].shape[1]),
        "n_split_features": int(len(bundle["base_cols"])),
    }


def eval_5fold_cv(train_df, folds, fe_kwargs, model_kwargs):
    y_all = train_df["target"].to_numpy(dtype=int)
    oof = np.zeros(len(y_all), dtype=np.float64)
    fold_aucs = []
    fold_times = []
    fold_nodes = []
    fold_leaves = []
    n_features = 0
    n_split = 0

    for fold_id in range(5):
        val_mask = folds == fold_id
        tr_df = train_df.loc[~val_mask].reset_index(drop=True)
        va_df = train_df.loc[val_mask].reset_index(drop=True)
        y_tr = tr_df["target"].to_numpy(dtype=int)
        y_va = va_df["target"].to_numpy(dtype=int)

        t0 = time.perf_counter()
        fe = DTLFeatureEngineer(**fe_kwargs)
        X_tr = fe.fit_transform(tr_df, y_tr)
        X_va = fe.transform(va_df)
        n_features = int(X_tr.shape[1])
        n_split = int(len(fe.base_feature_names_))

        clf = DecisionTreeC45(
            categorical_features=fe.categorical_features_,
            split_features=fe.base_feature_names_,
            random_state=SEED,
            **model_kwargs,
        )
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_va)[:, 1]
        elapsed = time.perf_counter() - t0

        oof[val_mask] = probs
        fold_aucs.append(roc_auc_score(y_va, probs))
        fold_times.append(elapsed)
        fold_nodes.append(clf.get_n_nodes())
        fold_leaves.append(clf.get_n_leaves())
        print(
            f"    fold {fold_id}: auc={fold_aucs[-1]:.6f} nd={fold_nodes[-1]} "
            f"lf={fold_leaves[-1]} t={elapsed:.2f}s",
            flush=True,
        )

    return {
        "oof_auc": float(roc_auc_score(y_all, oof)),
        "mean_auc": float(np.mean(fold_aucs)),
        "std_auc": float(np.std(fold_aucs)),
        "avg_nodes": float(np.mean(fold_nodes)),
        "avg_leaves": float(np.mean(fold_leaves)),
        "avg_time": float(np.mean(fold_times)),
        "n_features": n_features,
        "n_split_features": n_split,
    }


def fmt_split(tag, res):
    return (
        f"  {tag:50s} | tune={res['tune_auc']:.6f} | val={res['val_auc']:.6f} | "
        f"F1={res['f1']:.4f} | nd={res['nodes']:2d} lf={res['leaves']:2d} | "
        f"t={res['time_s']:.1f}s | nf={res['n_features']}"
    )


def validate_submission(csv_path, test_ids, sample_ids):
    sub = pd.read_csv(csv_path, dtype={"id": str}, keep_default_na=False)
    assert list(sub.columns) == ["id", "target"], f"Header tidak valid: {list(sub.columns)}"
    assert len(sub) == 3409, f"Jumlah baris harus 3409, didapat {len(sub)}"
    assert np.array_equal(sub["id"].to_numpy(dtype=str), test_ids), "ID tidak cocok test.csv"
    assert np.array_equal(sub["id"].to_numpy(dtype=str), sample_ids), "ID tidak cocok sample_submission.csv"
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


def config_signature(fe_kw, model_kw):
    return json.dumps({"fe": fe_kw, "model": model_kw}, sort_keys=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_csv_with_str_id(DATA_DIR / "train.csv")
    test_df = load_csv_with_str_id(DATA_DIR / "test.csv")
    sample_df = load_csv_with_str_id(DATA_DIR / "sample_submission.csv")
    folds = np.load(OUT_DIR / "cv_folds.npy")

    cfg_path = OUT_DIR / "best_configs.json"
    saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    prev_lmt = saved_cfg["single_tree_lmt"]
    prev_oof = float(prev_lmt["cv_5fold"]["oof_auc"])
    prev_val = float(prev_lmt["team_split"]["val_auc"])
    prev_tune = float(prev_lmt["team_split"]["tune_auc"])
    print(
        f"Patokan rekor LMT: 5-Fold OOF={prev_oof:.6f} | "
        f"Split 60/20/20 tune={prev_tune:.6f} val={prev_val:.6f}",
        flush=True,
    )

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

    base_model_kw = dict(
        criterion="gain_ratio",
        max_depth=6,
        min_samples_leaf=120,
        ccp_alpha=0.0,
        leaf_model="logistic",
        root_reg=20.0,
        leaf_reg=1500.0,
        leaf_max_iter=15,
        leaf_use_dual=True,
    )

    print("\n[TAHAP A] SCREENING CEPAT SPLIT RESMI TIM 60/20/20 (seed=42)", flush=True)
    all_candidates = []

    fe_a1_kw = dict(
        add_missing_flags=True,
        convert_sentinels=True,
        add_domain_features=True,
        add_log_transforms=False,
        add_interactions=False,
        add_rank_features=False,
        use_rank_gauss=False,
        add_spline_basis=False,
        add_pairwise_top_k=0,
        n_rbf_landmarks=600,
        rbf_gammas=(0.5, 1.5, 4.0, 10.0),
        rbf_metric="l1",
        rbf_weight_mode="nca",
        nca_base_scaling="standard",
        use_kernel_only_leaf=True,
        n_pca_components=0,
        random_state=SEED,
    )
    b_a1 = prepare_split_features(df_tr, y_tr, df_tu, df_va, fe_a1_kw, check_row=True)
    res_a1 = eval_team_split(b_a1, y_tr, y_tu, y_va, base_model_kw)
    print(fmt_split("1. nca(standard) k_only lm=600 rr=20 lr=1500", res_a1), flush=True)
    all_candidates.append(("1. nca(std) lm=600 rr=20 lr=1500", fe_a1_kw, base_model_kw, res_a1))

    fe_a2_kw = dict(fe_a1_kw, nca_base_scaling="rank")
    b_a2 = prepare_split_features(df_tr, y_tr, df_tu, df_va, fe_a2_kw, check_row=True)
    res_a2 = eval_team_split(b_a2, y_tr, y_tu, y_va, base_model_kw)
    print(fmt_split("2. nca(rank)     k_only lm=600 rr=20 lr=1500", res_a2), flush=True)
    all_candidates.append(("2. nca(rank) lm=600 rr=20 lr=1500", fe_a2_kw, base_model_kw, res_a2))

    best_scaling = "standard" if res_a1["tune_auc"] >= res_a2["tune_auc"] else "rank"
    print(f"  Terpilih nca_base_scaling (berdasar tune_auc): {best_scaling}", flush=True)

    fe_a3_kw = dict(fe_a1_kw, nca_base_scaling=best_scaling, n_rbf_landmarks=1000)
    b_a3 = prepare_split_features(df_tr, y_tr, df_tu, df_va, fe_a3_kw, check_row=False)
    res_a3 = eval_team_split(b_a3, y_tr, y_tu, y_va, base_model_kw)
    print(fmt_split(f"3. nca({best_scaling}) k_only lm=1000 rr=20 lr=1500", res_a3), flush=True)
    all_candidates.append((f"3. nca({best_scaling}) lm=1000 rr=20 lr=1500", fe_a3_kw, base_model_kw, res_a3))

    a4_recs = [(res_a3["tune_auc"], base_model_kw, res_a3)]
    for rr in [5.0, 20.0, 60.0]:
        for lr in [1500.0, 4000.0]:
            if rr == 20.0 and lr == 1500.0:
                continue
            kw = dict(base_model_kw, root_reg=rr, leaf_reg=lr)
            res = eval_team_split(b_a3, y_tr, y_tu, y_va, kw)
            tag = f"4. lm=1000 rr={rr:<3g} lr={lr:<5g}"
            print(fmt_split(tag, res), flush=True)
            a4_recs.append((res["tune_auc"], kw, res))
            all_candidates.append((tag, fe_a3_kw, kw, res))

    a4_recs.sort(key=lambda x: x[0], reverse=True)
    print("  Top-3 regularisasi Tahap A4 (berdasar tune_auc):", flush=True)
    for rank_i, (_, kw, res) in enumerate(a4_recs[:3], 1):
        print(
            f"    #{rank_i}: rr={kw['root_reg']:g} lr={kw['leaf_reg']:g} -> "
            f"tune={res['tune_auc']:.6f} val={res['val_auc']:.6f}",
            flush=True,
        )

    best_a4_kw = a4_recs[0][1]
    best_a4_tune = a4_recs[0][0]

    fe_a5_full_kw = dict(
        fe_a3_kw,
        use_kernel_only_leaf=False,
        add_log_transforms=True,
        add_interactions=True,
        add_rank_features=True,
        add_spline_basis=True,
        spline_top_k=35,
        n_knots=6,
    )
    b_a5 = prepare_split_features(df_tr, y_tr, df_tu, df_va, fe_a5_full_kw, check_row=False)
    res_a5_full = eval_team_split(b_a5, y_tr, y_tu, y_va, best_a4_kw)
    tag_a5a = f"5a. k_only=False (+spline) md=6 rr={best_a4_kw['root_reg']:g} lr={best_a4_kw['leaf_reg']:g}"
    print(fmt_split(tag_a5a, res_a5_full), flush=True)
    all_candidates.append((tag_a5a, fe_a5_full_kw, best_a4_kw, res_a5_full))

    if res_a5_full["tune_auc"] > best_a4_tune:
        fe_for_d4, b_for_d4, d4_label = fe_a5_full_kw, b_a5, "k_only=F"
    else:
        fe_for_d4, b_for_d4, d4_label = fe_a3_kw, b_a3, "k_only=T"

    kw_d4 = dict(best_a4_kw, max_depth=4)
    res_a5_d4 = eval_team_split(b_for_d4, y_tr, y_tu, y_va, kw_d4)
    tag_a5b = f"5b. {d4_label} md=4 rr={kw_d4['root_reg']:g} lr={kw_d4['leaf_reg']:g}"
    print(fmt_split(tag_a5b, res_a5_d4), flush=True)
    all_candidates.append((tag_a5b, fe_for_d4, kw_d4, res_a5_d4))

    # Pilih 2 kandidat unik terbaik murni berdasarkan tune_auc
    all_candidates.sort(key=lambda item: item[3]["tune_auc"], reverse=True)
    top2 = []
    seen_sigs = set()
    for item in all_candidates:
        sig = config_signature(item[1], item[2])
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        top2.append(item)
        if len(top2) == 2:
            break

    print("\n[TAHAP B] VERIFIKASI 5-FOLD STRATIFIED CV (TOP-2 BERDASAR TUNE_AUC)", flush=True)
    cv_results = []
    for idx_c, (tag, fe_kw, model_kw, split_res) in enumerate(top2, 1):
        print(
            f"  Kandidat #{idx_c}: {tag} (split tune={split_res['tune_auc']:.6f}, val={split_res['val_auc']:.6f})",
            flush=True,
        )
        cv_res = eval_5fold_cv(train_df, folds, fe_kw, model_kw)
        print(
            f"  -> 5-Fold OOF={cv_res['oof_auc']:.6f} | fold={cv_res['mean_auc']:.6f}+/-{cv_res['std_auc']:.6f} | "
            f"nd={cv_res['avg_nodes']:.1f} lf={cv_res['avg_leaves']:.1f} | avg_t={cv_res['avg_time']:.2f}s/f | "
            f"delta vs {prev_oof:.6f} = {cv_res['oof_auc'] - prev_oof:+.6f}",
            flush=True,
        )
        cv_results.append((cv_res["oof_auc"], tag, fe_kw, model_kw, split_res, cv_res))

    cv_results.sort(key=lambda x: x[0], reverse=True)
    best_oof, best_tag, win_fe_kw, win_model_kw, win_split_res, win_cv_res = cv_results[0]

    print("\n[TAHAP C] UPDATE SUBMISSION & MODEL (100% TRAIN)", flush=True)
    if best_oof > prev_oof:
        t0 = time.perf_counter()
        y_full = train_df["target"].to_numpy(dtype=int)
        test_ids = test_df["id"].to_numpy(dtype=str)
        sample_ids = sample_df["id"].to_numpy(dtype=str)

        fe_full = DTLFeatureEngineer(**win_fe_kw)
        X_full = fe_full.fit_transform(train_df, y_full)
        X_test = fe_full.transform(test_df)

        clf_full = DecisionTreeC45(
            categorical_features=fe_full.categorical_features_,
            split_features=fe_full.base_feature_names_,
            random_state=SEED,
            **win_model_kw,
        )
        clf_full.fit(X_full, y_full)

        model_path = OUT_DIR / "model_dtl_lmt.npz"
        clf_full.save(model_path)
        reloaded = DecisionTreeC45.load(model_path)
        probs_test = clf_full.predict_proba(X_test)[:, 1]
        np.testing.assert_allclose(reloaded.predict_proba(X_test)[:, 1], probs_test, rtol=0.0, atol=0.0)

        sub_path = OUT_DIR / "submission_dtl_lmt.csv"
        pd.DataFrame({"id": test_ids, "target": probs_test}).to_csv(sub_path, index=False)
        elapsed = time.perf_counter() - t0
        print(
            f"  UPDATED Single-Tree LMT ({best_tag}) | OOF {prev_oof:.6f} -> {best_oof:.6f} | "
            f"nodes={clf_full.get_n_nodes()} leaves={clf_full.get_n_leaves()} "
            f"depth={clf_full.get_depth()} t={elapsed:.2f}s | save/load=EXACT",
            flush=True,
        )
        validate_submission(sub_path, test_ids, sample_ids)

        fe_json = dict(win_fe_kw)
        fe_json["rbf_gammas"] = list(fe_json["rbf_gammas"])
        saved_cfg["single_tree_lmt"] = {
            "fe_kwargs": fe_json,
            "model_kwargs": win_model_kw,
            "use_base_splits": True,
            "cv_5fold": win_cv_res,
            "team_split": {
                k: win_split_res[k]
                for k in ("tune_auc", "val_auc", "precision", "recall", "f1", "nodes", "leaves", "depth", "time_s")
            },
        }
        cfg_path.write_text(json.dumps(saved_cfg, indent=2, sort_keys=True), encoding="utf-8")
        print(f"  Updated config: {cfg_path.relative_to(ROOT)}", flush=True)
    else:
        print(
            f"  Tidak melampaui rekor OOF ({best_oof:.6f} <= {prev_oof:.6f}); "
            "model, submission, dan best_configs.json dipertahankan.",
            flush=True,
        )


if __name__ == "__main__":
    main()
