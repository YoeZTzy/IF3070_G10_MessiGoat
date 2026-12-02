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
PREV_LMT_OOF = 0.988697


def build_cv_cache(train_df, folds, fe_kwargs):
    y_all = train_df["target"].to_numpy(dtype=int)
    cache = []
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
        fe_time = time.perf_counter() - t0
        cache.append({
            "val_mask": val_mask,
            "X_tr": X_tr,
            "X_va": X_va,
            "y_tr": y_tr,
            "y_va": y_va,
            "cat_cols": list(fe.categorical_features_),
            "base_cols": list(fe.base_feature_names_),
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
            split_features=fold["base_cols"],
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
        "n_split_features": int(len(cache[0]["base_cols"])),
    }


def fmt_res(tag, res):
    return (
        f"  {tag:56s} | OOF={res['oof_auc']:.6f} | "
        f"fold={res['mean_auc']:.6f}+/-{res['std_auc']:.6f} | "
        f"nd={res['avg_nodes']:4.1f} lf={res['avg_leaves']:4.1f} | "
        f"t={res['avg_time']:.2f}s/f | nf={res['n_features']}"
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


def main():
    resume_step3 = "--resume-step3" in sys.argv
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df = load_csv_with_str_id(DATA_DIR / "train.csv")
    test_df = load_csv_with_str_id(DATA_DIR / "test.csv")
    sample_df = load_csv_with_str_id(DATA_DIR / "sample_submission.csv")
    folds = np.load(OUT_DIR / "cv_folds.npy")

    cfg_path = OUT_DIR / "best_configs.json"
    saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}

    base_model_kw = dict(
        criterion="gain_ratio",
        max_depth=6,
        min_samples_leaf=120,
        ccp_alpha=0.0,
        leaf_model="logistic",
        root_reg=40.0,
        leaf_reg=2000.0,
        leaf_max_iter=15,
        leaf_use_dual=True,
    )

    fe_base_l2_kw = dict(
        add_missing_flags=True,
        convert_sentinels=True,
        add_domain_features=True,
        add_log_transforms=True,
        add_interactions=True,
        add_rank_features=True,
        use_rank_gauss=False,
        add_spline_basis=True,
        spline_top_k=35,
        n_knots=6,
        add_pairwise_top_k=18,
        n_rbf_landmarks=500,
        rbf_gammas=(0.3, 1.0, 3.0),
        rbf_metric="l2",
        rbf_weight_mode="logistic",
        rbf_weight_power=2.0,
        rbf_weight_reg=5.0,
        n_pca_components=0,
        random_state=SEED,
    )

    if resume_step3:
        y_all = train_df["target"].to_numpy(dtype=int)
        best_s2_fe = dict(
            fe_base_l2_kw,
            rbf_metric="l1",
            use_rank_gauss=True,
            n_rbf_landmarks=800,
            rbf_gammas=(0.2, 0.7, 2.0, 5.0),
        )
        s3_model_kw = dict(base_model_kw, root_reg=80.0, leaf_reg=2000.0)
        print("[RESUME LANGKAH 3] Pemenang Langkah 2: l1-800 rg=True g=(0.2,0.7,2,5) rr=80 lr=2000 (OOF=0.989532)", flush=True)
        fe_no_pair_kw = dict(best_s2_fe, add_pairwise_top_k=0)
        cache_no_pair, _ = build_cv_cache(train_df, folds, fe_no_pair_kw)
        res_no_pair = eval_cv(cache_no_pair, y_all, s3_model_kw)
        print(fmt_res("3a. tanpa pairwise", res_no_pair), flush=True)

        fe_no_both_kw = dict(best_s2_fe, add_spline_basis=False, add_pairwise_top_k=0)
        cache_no_both, _ = build_cv_cache(train_df, folds, fe_no_both_kw)
        res_no_both = eval_cv(cache_no_both, y_all, s3_model_kw)
        print(fmt_res("3a. tanpa spline & pairwise", res_no_both), flush=True)

        s3_fe_recs = [
            (res_no_pair["oof_auc"], "3a. tanpa pairwise", fe_no_pair_kw, cache_no_pair, res_no_pair),
            (res_no_both["oof_auc"], "3a. tanpa spline & pairwise", fe_no_both_kw, cache_no_both, res_no_both),
        ]
    else:
        print("[LANGKAH 1] SWEEP BATAS ATAS REGULARISASI (L2 ARD RBF 500)", flush=True)
        cache_l1, y_all = build_cv_cache(train_df, folds, fe_base_l2_kw)

        step1_recs = []
        for rr in [40.0, 80.0, 160.0]:
            for lr in [2000.0, 4000.0, 8000.0]:
                kw = dict(base_model_kw, root_reg=rr, leaf_reg=lr)
                res = eval_cv(cache_l1, y_all, kw)
                step1_recs.append((res["oof_auc"], rr, lr, kw, res))
                print(fmt_res(f"1. l2-500 rr={rr:<4g} lr={lr:<5g}", res), flush=True)

        step1_recs.sort(key=lambda x: x[0], reverse=True)
        best_s1_auc, best_rr, best_lr, best_s1_kw, best_s1_res = step1_recs[0]
        print(
            f"Pemenang Langkah 1: rr={best_rr:g}, lr={best_lr:g} (OOF={best_s1_auc:.6f})",
            flush=True,
        )

        print(f"\n[LANGKAH 2] UJI LAPLACIAN L1 KERNEL & RANKGAUSS (rr={best_rr:g}, lr={best_lr:g})", flush=True)
        fe_2a_kw = dict(fe_base_l2_kw, rbf_metric="l1", use_rank_gauss=False)
        cache_2a, _ = build_cv_cache(train_df, folds, fe_2a_kw)
        res_2a = eval_cv(cache_2a, y_all, best_s1_kw)
        print(fmt_res("2a. l1-500 (0.3,1,3) rg=False", res_2a), flush=True)

        fe_2b_kw = dict(fe_base_l2_kw, rbf_metric="l1", use_rank_gauss=True)
        cache_2b, _ = build_cv_cache(train_df, folds, fe_2b_kw)
        res_2b = eval_cv(cache_2b, y_all, best_s1_kw)
        print(fmt_res("2b. l1-500 (0.3,1,3) rg=True", res_2b), flush=True)

        fe_2c_f_kw = dict(fe_base_l2_kw, rbf_metric="both", rbf_gammas=(0.4, 1.5), use_rank_gauss=False)
        cache_2c_f, _ = build_cv_cache(train_df, folds, fe_2c_f_kw)
        res_2c_f = eval_cv(cache_2c_f, y_all, best_s1_kw)
        print(fmt_res("2c. both-500 (0.4,1.5) rg=False", res_2c_f), flush=True)

        step2_recs = [
            (res_2a["oof_auc"], "2a l1-500 rg=F", fe_2a_kw, best_s1_kw, cache_2a, res_2a),
            (res_2b["oof_auc"], "2b l1-500 rg=T", fe_2b_kw, best_s1_kw, cache_2b, res_2b),
            (res_2c_f["oof_auc"], "2c both-500 rg=F", fe_2c_f_kw, best_s1_kw, cache_2c_f, res_2c_f),
        ]

        if res_2b["oof_auc"] > res_2a["oof_auc"]:
            fe_2c_t_kw = dict(fe_base_l2_kw, rbf_metric="both", rbf_gammas=(0.4, 1.5), use_rank_gauss=True)
            cache_2c_t, _ = build_cv_cache(train_df, folds, fe_2c_t_kw)
            res_2c_t = eval_cv(cache_2c_t, y_all, best_s1_kw)
            print(fmt_res("2c. both-500 (0.4,1.5) rg=True", res_2c_t), flush=True)
            step2_recs.append((res_2c_t["oof_auc"], "2c both-500 rg=T", fe_2c_t_kw, best_s1_kw, cache_2c_t, res_2c_t))

        step2_recs.sort(key=lambda x: x[0], reverse=True)
        best_2abc = step2_recs[0]
        print(f"Terbaik 2a/b/c: {best_2abc[1]} (OOF={best_2abc[0]:.6f})", flush=True)

        print("  [2d] Skala 800 landmarks, variasi gammas, dan regularisasi lokal:", flush=True)
        win_metric = best_2abc[2]["rbf_metric"]
        if win_metric == "both":
            gamma_sets = [(0.4, 1.5), (0.25, 1.0)]
        else:
            gamma_sets = [(0.3, 1.0, 3.0), (0.2, 0.7, 2.0, 5.0)]

        s2d_recs = []
        for gammas in gamma_sets:
            fe_800_kw = dict(best_2abc[2], n_rbf_landmarks=800, rbf_gammas=gammas)
            cache_800, _ = build_cv_cache(train_df, folds, fe_800_kw)
            res = eval_cv(cache_800, y_all, best_s1_kw)
            tag = f"2d. {win_metric}-800 g={gammas} rr={best_rr:g} lr={best_lr:g}"
            print(fmt_res(tag, res), flush=True)
            rec = (res["oof_auc"], tag, fe_800_kw, best_s1_kw, cache_800, res)
            s2d_recs.append(rec)
            step2_recs.append(rec)

        s2d_recs.sort(key=lambda x: x[0], reverse=True)
        best_800_fe, best_800_cache = s2d_recs[0][2], s2d_recs[0][4]
        alt_regs = [
            (max(20.0, best_rr * 0.5), best_lr),
            (best_rr * 2.0, best_lr),
            (best_rr, best_lr * 2.0),
        ]
        for rr, lr in alt_regs:
            kw = dict(best_s1_kw, root_reg=rr, leaf_reg=lr)
            res = eval_cv(best_800_cache, y_all, kw)
            tag = f"2d. {win_metric}-800 reg rr={rr:g} lr={lr:g}"
            print(fmt_res(tag, res), flush=True)
            step2_recs.append((res["oof_auc"], tag, best_800_fe, kw, best_800_cache, res))

        step2_recs.append((best_s1_auc, "step1 l2-500", fe_base_l2_kw, best_s1_kw, cache_l1, best_s1_res))
        step2_recs.sort(key=lambda x: x[0], reverse=True)
        best_s2 = step2_recs[0]
        print(f"Pemenang Langkah 2: {best_s2[1]} (OOF={best_s2[0]:.6f})", flush=True)

        print("\n[LANGKAH 3] PRUNING FITUR BERLEBIH & TUNING KEDALAMAN/LEAF", flush=True)
        s3_fe_recs = [(best_s2[0], "3a. full (spline+pair)", best_s2[2], best_s2[4], best_s2[5])]
        s3_model_kw = dict(best_s2[3])

        for label, mod in [
            ("3a. tanpa spline", dict(add_spline_basis=False)),
            ("3a. tanpa pairwise", dict(add_pairwise_top_k=0)),
            ("3a. tanpa spline & pairwise", dict(add_spline_basis=False, add_pairwise_top_k=0)),
        ]:
            fe_kw = dict(best_s2[2], **mod)
            cache_m, _ = build_cv_cache(train_df, folds, fe_kw)
            res = eval_cv(cache_m, y_all, s3_model_kw)
            s3_fe_recs.append((res["oof_auc"], label, fe_kw, cache_m, res))
            print(fmt_res(label, res), flush=True)

    s3_fe_recs.sort(key=lambda x: x[0], reverse=True)
    win_fe_label = s3_fe_recs[0][1]
    win_fe_kw = s3_fe_recs[0][2]
    win_cache = s3_fe_recs[0][3]
    print(f"Fitur terpilih Langkah 3a: {win_fe_label} (OOF={s3_fe_recs[0][0]:.6f})", flush=True)

    s3_struct_recs = [(s3_fe_recs[0][0], s3_model_kw, s3_fe_recs[0][4])]
    depth_scores = []
    for md in [5, 6, 7]:
        if md == s3_model_kw["max_depth"]:
            depth_scores.append((s3_fe_recs[0][0], md))
            continue
        kw = dict(s3_model_kw, max_depth=md, min_samples_leaf=120)
        res = eval_cv(win_cache, y_all, kw)
        s3_struct_recs.append((res["oof_auc"], kw, res))
        depth_scores.append((res["oof_auc"], md))
        print(fmt_res(f"3b. md={md} leaf=120", res), flush=True)

    depth_scores.sort(key=lambda x: x[0], reverse=True)
    best_md = depth_scores[0][1]
    for ml in [80, 120, 160]:
        if best_md == s3_model_kw["max_depth"] and ml == s3_model_kw["min_samples_leaf"]:
            continue
        if ml == 120 and best_md != s3_model_kw["max_depth"]:
            continue
        kw = dict(s3_model_kw, max_depth=best_md, min_samples_leaf=ml)
        res = eval_cv(win_cache, y_all, kw)
        s3_struct_recs.append((res["oof_auc"], kw, res))
        print(fmt_res(f"3b. md={best_md} leaf={ml:3d}", res), flush=True)

    s3_struct_recs.sort(key=lambda x: x[0], reverse=True)
    final_oof, final_model_kw, final_res = s3_struct_recs[0]
    print(
        f"\nPEMENANG PAMUNGKAS LMT: OOF={final_oof:.6f} "
        f"(vs rekor {PREV_LMT_OOF:.6f}, delta={final_oof - PREV_LMT_OOF:+.6f})",
        flush=True,
    )
    print(f"  FE   : {win_fe_kw}", flush=True)
    print(f"  Model: {final_model_kw}", flush=True)

    print("\n[LANGKAH 4] VALIDASI SPLIT RESMI TIM (60/20/20, seed=42) & UPDATE SUBMISSION", flush=True)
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

    t0 = time.perf_counter()
    fe_team = DTLFeatureEngineer(**win_fe_kw)
    X_tr = fe_team.fit_transform(df_tr, y_tr)
    X_tu = fe_team.transform(df_tu)
    X_va = fe_team.transform(df_va)

    clf_team = DecisionTreeC45(
        categorical_features=fe_team.categorical_features_,
        split_features=fe_team.base_feature_names_,
        random_state=SEED,
        **final_model_kw,
    )
    clf_team.fit(X_tr, y_tr)
    p_tu = clf_team.predict_proba(X_tu)[:, 1]
    p_va = clf_team.predict_proba(X_va)[:, 1]
    elapsed_team = time.perf_counter() - t0

    tmp_path = OUT_DIR / "_tmp_verify_refined_lmt.npz"
    clf_team.save(tmp_path)
    reloaded_team = DecisionTreeC45.load(tmp_path)
    np.testing.assert_allclose(reloaded_team.predict_proba(X_va)[:, 1], p_va, rtol=0.0, atol=0.0)
    tmp_path.unlink(missing_ok=True)

    pred_va = (p_va >= 0.5).astype(int)
    team_summary = {
        "tune_auc": float(roc_auc_score(y_tu, p_tu)),
        "val_auc": float(roc_auc_score(y_va, p_va)),
        "precision": float(precision_score(y_va, pred_va, zero_division=0)),
        "recall": float(recall_score(y_va, pred_va, zero_division=0)),
        "f1": float(f1_score(y_va, pred_va, zero_division=0)),
        "nodes": clf_team.get_n_nodes(),
        "leaves": clf_team.get_n_leaves(),
        "depth": clf_team.get_depth(),
        "time_s": elapsed_team,
    }
    print(
        f"  Single-Tree LMT | tune_auc={team_summary['tune_auc']:.6f} | "
        f"val_auc={team_summary['val_auc']:.6f} | P={team_summary['precision']:.4f} "
        f"R={team_summary['recall']:.4f} F1={team_summary['f1']:.4f} | "
        f"nodes={team_summary['nodes']} leaves={team_summary['leaves']} depth={team_summary['depth']} | "
        f"t={elapsed_team:.2f}s | save/load=EXACT",
        flush=True,
    )

    if final_oof > PREV_LMT_OOF:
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
            **final_model_kw,
        )
        clf_full.fit(X_full, y_full)

        model_path = OUT_DIR / "model_dtl_lmt.npz"
        clf_full.save(model_path)
        reloaded_full = DecisionTreeC45.load(model_path)
        probs_test = clf_full.predict_proba(X_test)[:, 1]
        np.testing.assert_allclose(reloaded_full.predict_proba(X_test)[:, 1], probs_test, rtol=0.0, atol=0.0)

        sub_path = OUT_DIR / "submission_dtl_lmt.csv"
        pd.DataFrame({"id": test_ids, "target": probs_test}).to_csv(sub_path, index=False)
        print(
            f"  UPDATED Single-Tree LMT | OOF {PREV_LMT_OOF:.6f} -> {final_oof:.6f} | "
            f"nodes={clf_full.get_n_nodes()} leaves={clf_full.get_n_leaves()} "
            f"depth={clf_full.get_depth()} t={time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        validate_submission(sub_path, test_ids, sample_ids)

        fe_json = dict(win_fe_kw)
        if "rbf_gammas" in fe_json and fe_json["rbf_gammas"] is not None:
            fe_json["rbf_gammas"] = list(fe_json["rbf_gammas"])
        saved_cfg["single_tree_lmt"] = {
            "fe_kwargs": fe_json,
            "model_kwargs": final_model_kw,
            "use_base_splits": True,
            "cv_5fold": final_res,
            "team_split": team_summary,
        }
        cfg_path.write_text(json.dumps(saved_cfg, indent=2, sort_keys=True), encoding="utf-8")
        print(f"  Updated config: {cfg_path.relative_to(ROOT)}", flush=True)
    else:
        print(
            f"  Single-Tree LMT tidak melampaui rekor ({final_oof:.6f} <= {PREV_LMT_OOF:.6f}); "
            "file submission & config dipertahankan.",
            flush=True,
        )


if __name__ == "__main__":
    main()
