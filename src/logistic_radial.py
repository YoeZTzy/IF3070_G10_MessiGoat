"""Uji jumlah pusat dan skala fitur radial untuk Logistic Regression L2."""

import argparse
from dataclasses import asdict, dataclass

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from .logistic_experiment import (
    ROOT, SEED, basis_model, check_splits, create_submission, feature_hash, paired_interval,
)
from .logistic_features import DEFAULT_GROUP_SCALES, LogisticBasisPreprocessor
from .preprocessing import get_train_tune_val_split, load_csv_with_str_id

# Urutan kelompok: domain, hostname, path, hyperlink, media, dan gabungan.
# Skala lebih besar membuat kemiripan menurun lebih cepat terhadap jarak.
PROFILES = {
    "seragam": DEFAULT_GROUP_SCALES,
    "domain_lokal": (6, 1, 1, 2, 2, 2),
    "konten_lokal": (2, 1, 1, 5, 5, 2),
    "url_lokal": (1, 4, 4, 1, 1, 2),
}


@dataclass(frozen=True)
class RadialConfig:
    n_centers: int = 256
    profile: str = "seragam"
    strength: float = 0.018

    def preprocessor(self):
        return LogisticBasisPreprocessor(n_centers=self.n_centers, group_scales=PROFILES[self.profile])


BASELINE = RadialConfig()


def train_and_score(config, train, evaluation):
    prep = config.preprocessor().fit(train)
    model = basis_model(config.strength).fit(prep.transform(train), train.target)
    return model.predict_proba(prep.transform(evaluation))[:, 1]


@threadpool_limits.wrap(limits=1, user_api="blas")
def tune_radial(train, tune):
    rows = []
    candidates = [BASELINE]
    for count in (128, 256, 512):
        for profile in PROFILES:
            config = RadialConfig(count, profile)
            if config != BASELINE:
                candidates.append(config)

    def record(config):
        scores = train_and_score(config, train, tune)
        auc = roc_auc_score(tune.target, scores)
        rows.append({**asdict(config), "auc_tuning": auc})
        return auc

    # Tahap pertama membandingkan geometri dengan lambda yang sama. Baseline menang saat seri.
    geometry = max(candidates, key=record)
    best = geometry
    best_auc = max(row["auc_tuning"] for row in rows)
    for strength in (0.012, 0.025):
        config = RadialConfig(geometry.n_centers, geometry.profile, strength)
        auc = record(config)
        if auc > best_auc:
            best, best_auc = config, auc
    return best, pd.DataFrame(rows)


@threadpool_limits.wrap(limits=1, user_api="blas")
def run_experiment(data_dir, results):
    raw = load_csv_with_str_id(data_dir / "train.csv")
    train, tune, holdout, *_ = get_train_tune_val_split(raw, stratify=True, seed=SEED)
    check_splits(train, tune, holdout)
    results.mkdir(parents=True, exist_ok=True)
    winner, tuning = tune_radial(train, tune)
    tuning.to_csv(results / "tuning.csv", index=False)
    print(f"Pilihan tuning: {winner}", flush=True)

    # Fold luar identik dengan audit terdahulu. Ulangi seleksi di split internal
    # untuk mengukur prosedur tuning, serta uji konfigurasi final secara terpisah.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026)
    rows = []
    for fold, (a, b) in enumerate(outer.split(train, train.target, feature_hash(train)), 1):
        fit, test = train.iloc[a], train.iloc[b]
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=2026 + fold)
        c, d = next(inner.split(fit, fit.target, feature_hash(fit)))
        selected, _ = tune_radial(fit.iloc[c], fit.iloc[d])
        auc = {}
        for config in dict.fromkeys([BASELINE, winner, selected]):
            auc[config] = roc_auc_score(test.target, train_and_score(config, fit, test))
        rows.append({"fold": fold, "n_test": len(test), **asdict(selected),
                     "auc_baseline": auc[BASELINE], "auc_final": auc[winner],
                     "auc_nested": auc[selected]})
        print(f"Fold {fold}: awal {auc[BASELINE]:.6f}, final {auc[winner]:.6f}, "
              f"tuning internal {auc[selected]:.6f}", flush=True)
    pd.DataFrame(rows).to_csv(results / "cross_validation.csv", index=False)

    reference = train_and_score(BASELINE, train, holdout)
    candidate = train_and_score(winner, train, holdout)
    old_auc = roc_auc_score(holdout.target, reference)
    new_auc = roc_auc_score(holdout.target, candidate)
    lower, upper = paired_interval(holdout.target.to_numpy(), reference, candidate)
    pd.DataFrame([dict(**asdict(winner), auc_baseline=old_auc, auc_final=new_auc,
                       delta=new_auc-old_auc, lower_95=lower, upper_95=upper)]
                 ).to_csv(results / "holdout.csv", index=False)
    pd.DataFrame({"id": holdout.id, "target": holdout.target, "p_baseline": reference,
                  "p_final": candidate}).to_csv(results / "prediksi_holdout.csv", index=False)
    print(f"Holdout: {old_auc:.6f} -> {new_auc:.6f}, IK 95% delta [{lower:.6f}, {upper:.6f}]")
    return winner


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", action="store_true", help="Simpan CSV eksperimen secara terpisah.")
    args = parser.parse_args()
    data_dir = ROOT / "data" / "klasifikasi"
    results = ROOT / "output" / "klasifikasi" / "logistic_basis" / "radial"
    winner = run_experiment(data_dir, results)
    if args.submission:
        print(create_submission(data_dir, ROOT / "output" / "kaggle" / "radial",
                                winner.strength, radial_preprocessor=winner.preprocessor()))
