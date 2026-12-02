"""Eksperimen Logistic Regression khusus data klasifikasi Kaggle IF3070."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .cost_sensitive import choose_cost_threshold, evaluate_cost
from .logistic_features import LogisticBasisPreprocessor
from .logistic_regression import LogisticRegressionScratch
from .preprocessing import ClassificationPreprocessor, get_train_tune_val_split, load_csv_with_str_id


SEED = 42
SUBMITTED_L2_STRENGTH = 0.018
STRENGTHS = (0.008, 0.012, 0.018, 0.025, 0.035)
ROOT = Path(__file__).resolve().parents[1]


def baseline_model():
    return LogisticRegressionScratch(learning_rate=0.01, epochs=100,
                                     regularization="l2", reg_strength=0.01)


def basis_model(strength):
    return LogisticRegressionScratch(learning_rate=0.0007, epochs=35,
                                     regularization="l2", reg_strength=strength)


def lbfgs_model(strength):
    return LogisticRegressionScratch(solver="lbfgs", epochs=500,
                                     regularization="l2", reg_strength=strength)


def select_strength(x_train, y_train, x_tune, y_tune):
    rows = []
    best_score = -np.inf
    best_model = None
    for strength in STRENGTHS:
        model = basis_model(strength).fit(x_train, y_train)
        score = roc_auc_score(y_tune, model.predict_proba(x_tune)[:, 1])
        rows.append({"lambda": strength, "auc_tuning": score})
        if score > best_score:
            best_model, best_score = model, score
    return best_model, pd.DataFrame(rows)


def feature_hash(frame):
    return pd.util.hash_pandas_object(frame.drop(columns=["target", "id"]), index=False)


def check_splits(*splits):
    combined = pd.concat(splits, ignore_index=True)
    if combined["id"].isna().any() or not combined["id"].is_unique:
        raise ValueError("ID klasifikasi kosong atau berulang pada split.")
    seen = set()
    for split in splits:
        hashes = set(feature_hash(split))
        if seen.intersection(hashes):
            raise ValueError("Ada baris fitur mentah identik pada split yang berbeda.")
        seen.update(hashes)


def paired_interval(labels, old_scores, new_scores, draws=2000):
    """Persentil bootstrap berpasangan, dengan jumlah tiap kelas dipertahankan."""
    rng = np.random.default_rng(2026)
    groups = [np.flatnonzero(labels == label) for label in (0, 1)]
    deltas = []
    for _ in range(draws):
        indices = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        old_auc = roc_auc_score(labels[indices], old_scores[indices])
        new_auc = roc_auc_score(labels[indices], new_scores[indices])
        deltas.append(new_auc - old_auc)
    return np.quantile(deltas, [0.025, 0.975])


@threadpool_limits.wrap(limits=1, user_api="blas")
def compare_solvers(train, tune, holdout, output):
    """Bandingkan optimizer pada fitur submission awal dan lambda yang dikunci."""
    check_splits(train, tune, holdout)
    output.mkdir(parents=True, exist_ok=True)
    strength = SUBMITTED_L2_STRENGTH
    rows = []

    def score_partition(fit, evaluations):
        prep = LogisticBasisPreprocessor().fit(fit)
        x_fit = prep.transform(fit)
        models = {
            "sgd": basis_model(strength),
            "lbfgs": lbfgs_model(strength),
            "sklearn": LogisticRegression(solver="lbfgs", C=1 / (len(fit) * strength),
                                          tol=1e-10, max_iter=1000),
        }
        for model in models.values():
            model.fit(x_fit, fit.target)
        for name, frame in evaluations:
            matrix = x_fit if frame is fit else prep.transform(frame)
            probs = {key: model.predict_proba(matrix)[:, 1] for key, model in models.items()}
            metrics = {"split": name, "n": len(frame)}
            for key, p in probs.items():
                metrics[f"auc_{key}"] = roc_auc_score(frame.target, p)
                metrics[f"log_loss_{key}"] = log_loss(frame.target, p)
            metrics["delta_auc"] = metrics["auc_lbfgs"] - metrics["auc_sgd"]
            metrics["max_diff_p_sklearn"] = np.max(np.abs(probs["lbfgs"] - probs["sklearn"]))
            rows.append(metrics)
            if name == "holdout":
                lower, upper = paired_interval(frame.target.to_numpy(), probs["sgd"], probs["lbfgs"])
                pd.DataFrame([{"delta_auc": metrics["delta_auc"], "lower_95": lower,
                               "upper_95": upper}]).to_csv(output / "bootstrap.csv", index=False)
                pd.DataFrame({"id": frame.id, "target": frame.target, **probs}).to_csv(
                    output / "prediksi_holdout.csv", index=False)
            print(f"{name}: SGD {metrics['auc_sgd']:.6f}, L-BFGS {metrics['auc_lbfgs']:.6f}, "
                  f"sklearn {metrics['auc_sklearn']:.6f}", flush=True)

    score_partition(train, [("train", train), ("tuning", tune), ("holdout", holdout)])
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    for fold, (a, b) in enumerate(outer.split(train, train.target, feature_hash(train)), 1):
        score_partition(train.iloc[a], [(f"fold_{fold}", train.iloc[b])])
    report = pd.DataFrame(rows)
    report.to_csv(output / "perbandingan.csv", index=False)
    return report


@threadpool_limits.wrap(limits=1, user_api="blas")
def evaluate_local(train, tune, holdout, output):
    output.mkdir(parents=True, exist_ok=True)
    check_splits(train, tune, holdout)
    old_prep = ClassificationPreprocessor(mode="linear").fit(train)
    old_model = baseline_model().fit(old_prep.transform(train), train.target)
    basis = LogisticBasisPreprocessor().fit(train)
    x_train = basis.transform(train)
    x_tune = basis.transform(tune)
    model, tuning = select_strength(x_train, train.target, x_tune, tune.target)
    tuning.to_csv(output / "tuning.csv", index=False)
    threshold = choose_cost_threshold(tune.target, model.predict_proba(x_tune)[:, 1])

    # Buka holdout setelah lambda dan ambang biaya terkunci.
    x_holdout = basis.transform(holdout)
    reference = LogisticRegression(C=1 / (len(train) * model.reg_strength),
                                   solver="lbfgs", max_iter=1000, tol=1e-7)
    reference.fit(x_train, train.target)
    matrices = (x_train, x_tune, x_holdout)
    scores = {
        "L2 awal": [old_model.predict_proba(old_prep.transform(f))[:, 1]
                    for f in (train, tune, holdout)],
        "L2 fitur nonlinear": [model.predict_proba(x)[:, 1] for x in matrices],
        "sklearn fitur identik": [reference.predict_proba(x)[:, 1] for x in matrices],
    }
    labels = [f.target.to_numpy() for f in (train, tune, holdout)]
    rows = []
    for name, probabilities in scores.items():
        rows.append([name, *(roc_auc_score(y, p) for y, p in zip(labels, probabilities))])
    comparison = pd.DataFrame(rows, columns=["model", "auc_train", "auc_tuning", "auc_holdout"])
    comparison.to_csv(output / "perbandingan.csv", index=False)
    old = scores["L2 awal"][-1]
    new = scores["L2 fitur nonlinear"][-1]
    pd.DataFrame({"id": holdout.id, "target": labels[-1], "p_awal": old, "p_baru": new}
                 ).to_csv(output / "prediksi_holdout.csv", index=False)
    lower, upper = paired_interval(labels[-1], old, new)
    pd.DataFrame([{"delta_auc": rows[1][-1] - rows[0][-1], "lower_95": lower,
                   "upper_95": upper}]).to_csv(output / "bootstrap.csv", index=False)
    cost = pd.DataFrame([{"skenario": name, **evaluate_cost(labels[-1], new, cutoff)}
                         for name, cutoff in [("default", 0.5), ("cost-sensitive", threshold)]])
    cost.to_csv(output / "cost_sensitive.csv", index=False)
    print(comparison.to_string(index=False, float_format=lambda n: f"{n:.6f}"))
    print(f"Lambda terpilih {model.reg_strength:g}. IK 95% selisih AUC [{lower:.6f}, {upper:.6f}]")
    return model.reg_strength


@threadpool_limits.wrap(limits=1, user_api="blas")
def audit_cross_validation(train, output):
    """Lima fold luar pada 60% data latih, dengan satu split tuning di tiap fold."""
    output.mkdir(parents=True, exist_ok=True)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    rows = []
    for fold, (fit_idx, test_idx) in enumerate(outer.split(train, train.target, feature_hash(train)), 1):
        fit, test = train.iloc[fit_idx], train.iloc[test_idx]
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=2026 + fold)
        a, b = next(inner.split(fit, fit.target, feature_hash(fit)))
        inner_fit, inner_tune = fit.iloc[a], fit.iloc[b]
        prep = LogisticBasisPreprocessor().fit(inner_fit)
        selected, _ = select_strength(prep.transform(inner_fit), inner_fit.target,
                                      prep.transform(inner_tune), inner_tune.target)
        basis = LogisticBasisPreprocessor().fit(fit)
        matrix = basis.transform(fit)
        model = basis_model(selected.reg_strength).fit(matrix, fit.target)
        prep_old = ClassificationPreprocessor(mode="linear").fit(fit)
        old = baseline_model().fit(prep_old.transform(fit), fit.target)
        train_auc = roc_auc_score(fit.target, model.predict_proba(matrix)[:, 1])
        test_matrix = basis.transform(test)
        new_auc = roc_auc_score(test.target, model.predict_proba(test_matrix)[:, 1])
        old_auc = roc_auc_score(test.target, old.predict_proba(prep_old.transform(test))[:, 1])
        # Kontrol negatif memakai fitur identik dan label latih yang diacak.
        shuffled = np.random.default_rng(7300 + fold).permutation(fit.target)
        control = basis_model(selected.reg_strength).fit(matrix, shuffled)
        shuffled_auc = roc_auc_score(test.target, control.predict_proba(test_matrix)[:, 1])
        rows.append({"fold": fold, "n_fit": len(fit), "n_test": len(test),
                     "lambda": selected.reg_strength, "auc_train_baru": train_auc,
                     "auc_awal": old_auc, "auc_baru": new_auc, "delta_auc": new_auc - old_auc,
                     "auc_label_acak": shuffled_auc})
        print(f"Fold {fold} selesai. AUC awal {old_auc:.6f}, AUC baru {new_auc:.6f}", flush=True)
    report = pd.DataFrame(rows)
    report.to_csv(output / "cross_validation.csv", index=False)
    return report


@threadpool_limits.wrap(limits=1, user_api="blas")
def create_submission(data_dir, output, strength, *, radial_preprocessor=None, solver="sgd"):
    train = load_csv_with_str_id(data_dir / "train.csv")
    test = load_csv_with_str_id(data_dir / "test.csv")
    sample = load_csv_with_str_id(data_dir / "sample_submission.csv")
    if "target" in test or set(train.id).intersection(test.id):
        raise ValueError("Periksa pemisahan train dan test Kaggle.")
    if (not train.id.is_unique or not test.id.is_unique or not sample.id.is_unique
            or set(test.id) != set(sample.id)):
        raise ValueError("ID train/test harus unik dan ID test harus cocok dengan template.")
    prep = (LogisticBasisPreprocessor() if radial_preprocessor is None else radial_preprocessor).fit(train)
    if solver == "lbfgs":
        model = lbfgs_model(strength)
        variant = "lbfgs"
    elif solver == "sgd":
        model = basis_model(strength)
        variant = "basis" if radial_preprocessor is None else "radial"
    else:
        raise ValueError(f"Solver tidak dikenal: {solver}")
    model.fit(prep.transform(train), train.target)
    prob = model.predict_proba(prep.transform(test))[:, 1]
    output.mkdir(parents=True, exist_ok=True)
    model_file = output / "logistic_l2_basis.npz"
    pipeline_file = output / "preprocessing_l2_basis.joblib"
    model.save(model_file)
    joblib.dump(prep, pipeline_file)
    restored = LogisticRegressionScratch.load(model_file)
    restored_p = restored.predict_proba(joblib.load(pipeline_file).transform(test))[:, 1]
    np.testing.assert_allclose(restored_p, prob, rtol=1e-12, atol=1e-12)
    sample["target"] = sample.id.map(pd.Series(prob, index=test.id))
    if not sample.target.between(0, 1).all():
        raise ValueError("Probabilitas submission di luar rentang [0, 1].")
    dest = output / f"submission_logistic_l2_{variant}.csv"
    sample[["id", "target"]].to_csv(dest, index=False)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="Jalankan CV bersarang lima fold.")
    parser.add_argument("--submission", action="store_true", help="Buat CSV dan simpan model Kaggle.")
    parser.add_argument("--compare-solvers", action="store_true", help="Uji lokal SGD dan L-BFGS pada L2 tetap.")
    args = parser.parse_args()
    if args.compare_solvers and (args.audit or args.submission):
        parser.error("Jalankan --compare-solvers sendiri untuk eksperimen optimizer lokal.")
    data = ROOT / "data" / "klasifikasi"
    results = ROOT / "output" / "klasifikasi" / "logistic_basis"
    raw = load_csv_with_str_id(data / "train.csv")
    train, tune, holdout, *_ = get_train_tune_val_split(raw, stratify=True, seed=SEED)
    if args.compare_solvers:
        compare_solvers(train, tune, holdout, results / "lbfgs")
        raise SystemExit(0)
    strength = evaluate_local(train, tune, holdout, results)
    if args.audit:
        audit_cross_validation(train, results)
    if args.submission:
        print(create_submission(data, ROOT / "output" / "kaggle", strength))
