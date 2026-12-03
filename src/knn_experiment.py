"""Eksperimen dan ekspor submission KNN untuk kompetisi klasifikasi phishing."""

import argparse
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from .cost_sensitive import choose_cost_threshold, evaluate_cost
from .knn import KNNConfig, KNNScratch, gaussian_weights, vote
from .preprocessing import ClassificationPreprocessor, get_train_tune_val_split, load_csv_with_str_id


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "klasifikasi"
RESULTS = ROOT / "output" / "klasifikasi" / "knn_weighted"
K_VALUES = (5, 21, 41, 81, 151)
VOTES = (("uniform", 1.0), ("inverse", 1.0), ("gaussian", 0.25), ("gaussian", 0.4))
BASELINE = KNNConfig(metric="euclidean", k=5, voting="uniform", bandwidth=1.0)


def tune_model(x, y, x_tune, y_tune, *, verbose=False):
    rows = []
    best_auc = -np.inf
    best = None
    for scaling in ("standard", "robust", "quantile"):
        for metric, learned in (("euclidean", False), ("manhattan", False), ("manhattan", True)):
            geometry = KNNConfig(scaling=scaling, metric=metric, learned=learned, k=1)
            model = KNNScratch(geometry).fit(x, y)
            distances, indices = model.kneighbors(x_tune, k=min(max(K_VALUES), len(y)))
            labels = model.y_[indices]
            for k in K_VALUES:
                if k > len(y):
                    continue
                for voting, bandwidth in VOTES:
                    cfg = replace(geometry, k=k, voting=voting, bandwidth=bandwidth)
                    p = vote(distances[:, :k], labels[:, :k], cfg)
                    auc = roc_auc_score(y_tune, p)
                    rows.append({**asdict(cfg), "auc_tuning": auc})
                    if auc > best_auc:
                        best_auc, best = auc, cfg
            if verbose:
                print(f"Tuning {scaling}, {metric}, learned={learned} selesai. "
                      f"ROC AUC tuning terbaik sejauh ini {best_auc:.6f}", flush=True)
    if best is None:
        raise ValueError("Tuning KNN memerlukan setidaknya lima contoh latih.")
    return best, pd.DataFrame(rows)


def sklearn_predictions(model, x):
    cfg = model.config
    weights = {"uniform": "uniform", "inverse": "distance",
               "gaussian": partial(gaussian_weights, bandwidth=cfg.bandwidth)}
    reference = KNeighborsClassifier(n_neighbors=cfg.k, metric=cfg.metric, weights=weights[cfg.voting],
                                     algorithm="brute", n_jobs=1).fit(model.x_, model.y_)
    with config_context(working_memory=48), threadpool_limits(limits=1):
        return reference.predict_proba(model.transform(x))[:, 1]


def feature_hash(frame):
    return pd.util.hash_pandas_object(frame.drop(columns=["id", "target"]), index=False)


def audit_folds(train, config):
    """Konfigurasi terkunci dibandingkan dengan KNN standar pada lima fold porsi latih."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    rows = []
    for fold, (a, b) in enumerate(folds.split(train, train.target, feature_hash(train)), 1):
        fit, val = train.iloc[a], train.iloc[b]
        prep = ClassificationPreprocessor().fit(fit)
        x, x_val = prep.transform(fit), prep.transform(val)
        row = {"fold": fold, "n": len(val)}
        for name, cfg in (("baseline", BASELINE), ("knn", config)):
            p = KNNScratch(cfg).fit(x, fit.target).predict_proba(x_val)[:, 1]
            row[f"auc_{name}"] = roc_auc_score(val.target, p)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(data_dir=DATA, output=RESULTS, *, audit=False, verbose=False):
    raw = load_csv_with_str_id(Path(data_dir) / "train.csv")
    train, tune, holdout, *_ = get_train_tune_val_split(raw, stratify=True, seed=42)
    if raw.id.isna().any() or not raw.id.is_unique:
        raise ValueError("ID data latih kosong atau berulang.")
    hashes = [set(feature_hash(frame)) for frame in (train, tune, holdout)]
    if hashes[0] & hashes[1] or hashes[0] & hashes[2] or hashes[1] & hashes[2]:
        raise ValueError("Ditemukan fitur mentah identik lintas split.")
    prep = ClassificationPreprocessor().fit(train)
    x, x_tune, x_hold = [prep.transform(frame) for frame in (train, tune, holdout)]
    config, tuning = tune_model(x, train.target, x_tune, tune.target, verbose=verbose)
    model = KNNScratch(config).fit(x, train.target)
    baseline = KNNScratch(BASELINE).fit(x, train.target)
    p_tune = model.predict_proba(x_tune)[:, 1]
    p = model.predict_proba(x_hold)[:, 1]
    ref = sklearn_predictions(model, x_hold)
    predictions = pd.DataFrame({"id": holdout.id, "target": holdout.target,
                                "baseline": baseline.predict_proba(x_hold)[:, 1], "knn": p, "sklearn": ref})
    scores = pd.DataFrame([{"model": name, "auc_holdout": roc_auc_score(holdout.target, predictions[name])}
                           for name in ("baseline", "knn", "sklearn")])
    threshold = choose_cost_threshold(tune.target, p_tune)
    cost = pd.DataFrame([{"aturan": label, **evaluate_cost(holdout.target, p, t)}
                         for label, t in (("default", 0.5), ("minimum_biaya_tuning", threshold))])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(output / "tuning.csv", index=False)
    scores.to_csv(output / "metrik.csv", index=False)
    predictions.to_csv(output / "prediksi_holdout.csv", index=False)
    cost.to_csv(output / "cost_sensitive.csv", index=False)
    pd.DataFrame({"fitur": prep.feature_names_, "bobot": model.feature_weights_}).to_csv(
        output / "bobot_fitur.csv", index=False)
    if audit:
        audit_folds(train, config).to_csv(output / "cross_validation.csv", index=False)
    return config, scores


def create_submission(config, data_dir=DATA, output=ROOT / "output" / "kaggle" / "knn_weighted"):
    data_dir, output = Path(data_dir), Path(output)
    train, test, sample = [load_csv_with_str_id(data_dir / name)
                           for name in ("train.csv", "test.csv", "sample_submission.csv")]
    if any(frame.id.isna().any() or not frame.id.is_unique for frame in (train, test, sample)):
        raise ValueError("ID kosong atau berulang pada dataset Kaggle.")
    if "target" in test or set(train.id) & set(test.id) or set(test.id) != set(sample.id):
        raise ValueError("Periksa pemisahan data dan kesesuaian ID test dengan template Kaggle.")
    prep = ClassificationPreprocessor().fit(train)
    model = KNNScratch(config).fit(prep.transform(train), train.target)
    p = model.predict_proba(prep.transform(test))[:, 1]
    output.mkdir(parents=True, exist_ok=True)
    bundle = output / "knn.joblib"
    joblib.dump((prep, model), bundle)
    restored_prep, restored = joblib.load(bundle)
    np.testing.assert_allclose(restored.predict_proba(restored_prep.transform(test))[:, 1], p,
                               rtol=0, atol=1e-12)
    sample["target"] = sample.id.map(pd.Series(p, index=test.id))
    if not sample.target.between(0, 1).all():
        raise ValueError("Probabilitas submission harus berhingga dan berada dalam [0, 1].")
    dest = output / "submission_knn.csv"
    sample[["id", "target"]].to_csv(dest, index=False)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="Evaluasi konfigurasi terpilih pada lima fold latih.")
    parser.add_argument("--submission", action="store_true", help="Latih ulang pada seluruh train.csv dan ekspor.")
    args = parser.parse_args()
    selected, scores = evaluate(audit=args.audit, verbose=True)
    print(selected, flush=True)
    print(scores.to_string(index=False), flush=True)
    if args.submission:
        print(create_submission(selected))
