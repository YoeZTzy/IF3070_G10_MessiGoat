import heapq
import json
import math
from pathlib import Path
import sys

import numpy as np


def _is_missing_value(val):
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return math.isnan(float(val))
    if type(val).__name__ in ("NAType", "NaTType"):
        return True
    return False


def _canonical_cat_key(val):
    if isinstance(val, (bool, np.bool_)):
        return "True" if bool(val) else "False"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if fval.is_integer():
            return str(int(fval))
        return repr(fval)
    return str(val)


def _binary_entropy(w1, w_tot):
    if w_tot <= 0.0:
        return 0.0
    p1 = w1 / w_tot
    if p1 <= 0.0 or p1 >= 1.0:
        return 0.0
    p0 = 1.0 - p1
    return -(p1 * math.log2(p1) + p0 * math.log2(p0))


def _binary_entropy_vec(w1, w_tot):
    p1 = np.divide(w1, w_tot, out=np.zeros_like(w_tot, dtype=np.float64), where=w_tot > 0.0)
    p0 = 1.0 - p1
    h = np.zeros_like(p1, dtype=np.float64)
    m1 = p1 > 0.0
    m0 = p0 > 0.0
    h[m1] -= p1[m1] * np.log2(p1[m1])
    h[m0] -= p0[m0] * np.log2(p0[m0])
    return h


def _sigmoid(eta):
    clipped = np.clip(eta, -30.0, 30.0)
    return np.exp(-np.logaddexp(0.0, -clipped))


def _logistic_objective(Z_aug, y, weights, theta, theta_prior, reg_diag):
    eta = np.clip(Z_aug @ theta, -30.0, 30.0)
    nll = float(np.dot(weights, np.logaddexp(0.0, eta) - y * eta))
    diff = theta - theta_prior
    pen = 0.5 * float(np.dot(reg_diag * diff, diff))
    return nll + pen


def _solve_newton_step(Z_aug, s, grad, reg_diag, use_dual):
    n_samples, d = Z_aug.shape
    r = reg_diag + 1e-5

    if use_dual and n_samples < d:
        # Identitas Woodbury agar ukuran sistem n x n saat fitur > sampel
        inv_r = 1.0 / r
        ag = inv_r * grad
        sqrt_s = np.sqrt(np.maximum(s, 0.0))
        Z_s = Z_aug * sqrt_s[:, None]
        Z_sr = Z_s * inv_r[None, :]
        M = Z_sr @ Z_s.T
        M[np.arange(n_samples), np.arange(n_samples)] += 1.0
        rhs = Z_s @ ag
        try:
            u = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            M[np.arange(n_samples), np.arange(n_samples)] += 1e-4
            try:
                u = np.linalg.solve(M, rhs)
            except np.linalg.LinAlgError:
                u, _, _, _ = np.linalg.lstsq(M, rhs, rcond=None)
        return ag - Z_sr.T @ u

    z_weighted = Z_aug * np.sqrt(np.maximum(s, 0.0))[:, None]
    hess = z_weighted.T @ z_weighted
    diag_idx = np.arange(d)
    hess[diag_idx, diag_idx] += r
    try:
        return np.linalg.solve(hess, grad)
    except np.linalg.LinAlgError:
        hess[diag_idx, diag_idx] += 1e-3
        try:
            return np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            delta, _, _, _ = np.linalg.lstsq(hess, grad, rcond=None)
            return delta


def _fit_logistic_irls(Z_aug, y, weights, theta_prior, reg_diag, max_iter, use_dual=False):
    # Ref: Landwehr, Hall, & Frank (2005), Logistic Model Trees
    theta = theta_prior.copy()
    obj = _logistic_objective(Z_aug, y, weights, theta, theta_prior, reg_diag)

    for _ in range(max_iter):
        eta = np.clip(Z_aug @ theta, -30.0, 30.0)
        p = np.exp(-np.logaddexp(0.0, -eta))
        grad = Z_aug.T @ (weights * (p - y)) + reg_diag * (theta - theta_prior)
        s = weights * p * (1.0 - p)
        delta = _solve_newton_step(Z_aug, s, grad, reg_diag, use_dual=use_dual)

        dir_deriv = float(np.dot(grad, delta))
        if not np.isfinite(dir_deriv) or dir_deriv <= 1e-12:
            break

        step = 1.0
        accepted = False
        for _ in range(8):
            cand = theta - step * delta
            cand_obj = _logistic_objective(Z_aug, y, weights, cand, theta_prior, reg_diag)
            if np.isfinite(cand_obj) and cand_obj <= obj - 1e-4 * step * dir_deriv:
                theta = cand
                obj = cand_obj
                accepted = True
                break
            step *= 0.5

        if not accepted or step * float(np.max(np.abs(delta))) < 1e-4:
            break

    return theta[:-1].copy(), float(theta[-1])


class _TreeNode:
    __slots__ = (
        "n_samples",
        "pos_weight",
        "impurity",
        "proba",
        "gain_ratio",
        "feature_idx",
        "is_numeric",
        "threshold",
        "left",
        "right",
        "children",
        "branch_probs",
        "leaf_w",
        "leaf_b",
    )

    def __init__(self, n_samples, pos_weight, impurity, proba):
        self.n_samples = float(n_samples)
        self.pos_weight = float(pos_weight)
        self.impurity = float(impurity)
        self.proba = float(proba)
        self.gain_ratio = 0.0
        self.feature_idx = None
        self.is_numeric = True
        self.threshold = None
        self.left = None
        self.right = None
        self.children = None
        self.branch_probs = None
        self.leaf_w = None
        self.leaf_b = 0.0

    @property
    def is_leaf(self):
        return self.feature_idx is None

    def make_leaf(self):
        self.gain_ratio = 0.0
        self.feature_idx = None
        self.threshold = None
        self.left = None
        self.right = None
        self.children = None
        self.branch_probs = None

    def to_dict(self):
        data = {
            "n_samples": self.n_samples,
            "pos_weight": self.pos_weight,
            "impurity": self.impurity,
            "proba": self.proba,
            "gain_ratio": self.gain_ratio,
            "feature_idx": self.feature_idx,
            "is_numeric": self.is_numeric,
        }
        if self.feature_idx is None:
            if self.leaf_w is not None:
                data["leaf_w"] = self.leaf_w.tolist()
                data["leaf_b"] = float(self.leaf_b)
            return data
        if self.is_numeric:
            data["threshold"] = self.threshold
            data["branch_probs"] = list(self.branch_probs)
            data["left"] = self.left.to_dict()
            data["right"] = self.right.to_dict()
        else:
            data["branch_probs"] = dict(self.branch_probs)
            data["children"] = {k: child.to_dict() for k, child in self.children.items()}
        return data

    @classmethod
    def from_dict(cls, data):
        node = cls(
            n_samples=data["n_samples"],
            pos_weight=data["pos_weight"],
            impurity=data["impurity"],
            proba=data["proba"],
        )
        node.gain_ratio = float(data["gain_ratio"])
        node.feature_idx = data["feature_idx"]
        node.is_numeric = bool(data["is_numeric"])
        if node.feature_idx is None:
            if "leaf_w" in data:
                node.leaf_w = np.asarray(data["leaf_w"], dtype=np.float64)
                node.leaf_b = float(data["leaf_b"])
        elif node.is_numeric:
            node.threshold = float(data["threshold"])
            node.branch_probs = [float(p) for p in data["branch_probs"]]
            node.left = cls.from_dict(data["left"])
            node.right = cls.from_dict(data["right"])
        else:
            node.branch_probs = {str(k): float(v) for k, v in data["branch_probs"].items()}
            node.children = {str(k): cls.from_dict(v) for k, v in data["children"].items()}
        return node


# Ref: Quinlan (1993), C4.5: Programs for Machine Learning
# Ref: Breiman et al. (1984), Classification and Regression Trees
# Ref: Cieslak et al. (2012), Hellinger Distance Decision Trees
# Ref: Agarwal et al. (2022), Hierarchical Shrinkage
# Ref: Landwehr, Hall, & Frank (2005), Logistic Model Trees
class DecisionTreeC45:
    def __init__(
        self,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        min_gain=1e-7,
        ccp_alpha=0.0,
        laplace_m=0.0,
        categorical_features=None,
        random_state=42,
        criterion="gain_ratio",
        shrinkage_lambda=0.0,
        leaf_model="constant",
        leaf_reg=10.0,
        root_reg=1.0,
        leaf_max_iter=15,
        split_features=None,
        leaf_use_dual=False,
    ):
        if max_depth is not None and (not isinstance(max_depth, (int, np.integer)) or max_depth < 0):
            raise ValueError("max_depth harus None atau bilangan bulat nonnegatif.")
        if not isinstance(min_samples_split, (int, np.integer)) or min_samples_split < 2:
            raise ValueError("min_samples_split harus bilangan bulat >= 2.")
        if not isinstance(min_samples_leaf, (int, np.integer)) or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf harus bilangan bulat >= 1.")
        if not np.isfinite(min_gain) or min_gain < 0.0:
            raise ValueError("min_gain harus nonnegatif dan berhingga.")
        if not np.isfinite(ccp_alpha) or ccp_alpha < 0.0:
            raise ValueError("ccp_alpha harus nonnegatif dan berhingga.")
        if not np.isfinite(laplace_m) or laplace_m < 0.0:
            raise ValueError("laplace_m harus nonnegatif dan berhingga.")
        if criterion not in {"gain_ratio", "entropy", "hellinger"}:
            raise ValueError("Pilih criterion: 'gain_ratio', 'entropy', atau 'hellinger'.")
        if not np.isfinite(shrinkage_lambda) or shrinkage_lambda < 0.0:
            raise ValueError("shrinkage_lambda harus nonnegatif dan berhingga.")
        if leaf_model not in {"constant", "logistic"}:
            raise ValueError("Pilih leaf_model: 'constant' atau 'logistic'.")
        if not np.isfinite(leaf_reg) or leaf_reg < 0.0:
            raise ValueError("leaf_reg harus nonnegatif dan berhingga.")
        if not np.isfinite(root_reg) or root_reg < 0.0:
            raise ValueError("root_reg harus nonnegatif dan berhingga.")
        if not isinstance(leaf_max_iter, (int, np.integer)) or leaf_max_iter < 1:
            raise ValueError("leaf_max_iter harus bilangan bulat >= 1.")

        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_gain = float(min_gain)
        self.ccp_alpha = float(ccp_alpha)
        self.laplace_m = float(laplace_m)
        self.categorical_features = (
            None if categorical_features is None else list(categorical_features)
        )
        self.random_state = int(random_state)
        self.criterion = str(criterion)
        self.shrinkage_lambda = float(shrinkage_lambda)
        self.leaf_model = str(leaf_model)
        self.leaf_reg = float(leaf_reg)
        self.root_reg = float(root_reg)
        self.leaf_max_iter = int(leaf_max_iter)
        self.split_features = None if split_features is None else list(split_features)
        self.leaf_use_dual = bool(leaf_use_dual)

        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.root_ = None
        self.n_features_in_ = 0
        self.feature_names_ = None
        self.categorical_indices_ = set()
        self.split_indices_ = []
        self.cat_vocab_ = {}
        self.prior_ = 0.5
        self._root_weight_ = 0.0

        self.lmt_feature_indices_ = []
        self.lmt_medians_ = None
        self.lmt_means_ = None
        self.lmt_stds_ = None

    def _extract_raw_columns(self, X, fitting):
        if hasattr(X, "to_numpy") and hasattr(X, "columns"):
            col_names = [str(c) for c in X.columns]
            if fitting:
                self.feature_names_ = col_names
                raw_cols = [np.asarray(X[c]) for c in X.columns]
            else:
                if self.feature_names_ is not None and all(c in col_names for c in self.feature_names_):
                    name_to_orig = {str(c): c for c in X.columns}
                    raw_cols = [np.asarray(X[name_to_orig[name]]) for name in self.feature_names_]
                else:
                    if len(col_names) != self.n_features_in_:
                        raise ValueError("Jumlah fitur tidak sesuai dengan data training.")
                    raw_cols = [np.asarray(X[c]) for c in X.columns]
            return raw_cols, len(X), col_names

        arr = np.asarray(X)
        if arr.ndim != 2 or arr.shape[1] == 0:
            raise ValueError("X harus berupa tabel atau matriks 2D dengan minimal 1 fitur.")
        n_rows, n_cols = arr.shape
        if not fitting and n_cols != self.n_features_in_:
            raise ValueError("Jumlah fitur tidak sesuai dengan data training.")
        if fitting:
            self.feature_names_ = [f"x{i}" for i in range(n_cols)]
        raw_cols = [np.ascontiguousarray(arr[:, j]) for j in range(n_cols)]
        return raw_cols, n_rows, self.feature_names_

    @staticmethod
    def _is_column_categorical(col_arr):
        kind = col_arr.dtype.kind
        if kind in ("i", "u", "f"):
            return False
        if kind in ("b", "U", "S"):
            return True
        has_valid = False
        for v in col_arr:
            if _is_missing_value(v):
                continue
            has_valid = True
            if isinstance(v, (bool, np.bool_)):
                return True
            if not isinstance(v, (int, float, np.integer, np.floating)):
                return True
        return not has_valid

    @staticmethod
    def _is_lmt_numeric_or_binary(col_arr):
        kind = col_arr.dtype.kind
        if kind in ("i", "u", "f", "b"):
            return True
        if kind in ("U", "S"):
            return False
        has_valid = False
        for v in col_arr:
            if _is_missing_value(v):
                continue
            has_valid = True
            if not isinstance(v, (bool, np.bool_, int, float, np.integer, np.floating)):
                return False
        return has_valid

    @staticmethod
    def _to_float_column(col_arr):
        kind = col_arr.dtype.kind
        if kind in ("i", "u", "f", "b"):
            return np.ascontiguousarray(col_arr, dtype=np.float64)
        out = np.empty(len(col_arr), dtype=np.float64)
        for i, v in enumerate(col_arr):
            if _is_missing_value(v):
                out[i] = np.nan
            elif isinstance(v, (bool, np.bool_)):
                out[i] = 1.0 if bool(v) else 0.0
            else:
                out[i] = float(v)
        return out

    @staticmethod
    def _encode_cat_column(col_arr, vocab=None):
        fit_mode = vocab is None
        n = len(col_arr)
        kind = col_arr.dtype.kind

        if kind == "b":
            if fit_mode:
                keys = []
                if np.any(~col_arr):
                    keys.append("False")
                if np.any(col_arr):
                    keys.append("True")
                vocab = {k: idx for idx, k in enumerate(keys)}
            code_f = vocab.get("False", -2)
            code_t = vocab.get("True", -2)
            codes = np.where(col_arr, code_t, code_f).astype(np.int32)
            return codes, vocab

        if kind in ("i", "u", "f"):
            arr = np.asarray(col_arr, dtype=np.float64)
            valid = ~np.isnan(arr) if kind == "f" else np.ones(n, dtype=bool)
            codes = np.full(n, -1, dtype=np.int32)
            if not np.any(valid):
                return codes, ({} if fit_mode else vocab)
            vals = arr[valid]

            if fit_mode:
                uvals = np.unique(vals)
                u_keys = [_canonical_cat_key(float(v)) for v in uvals]
                sorted_keys = sorted(set(u_keys))
                vocab = {k: idx for idx, k in enumerate(sorted_keys)}
                u_codes = np.array([vocab[k] for k in u_keys], dtype=np.int32)
                pos = np.searchsorted(uvals, vals)
                codes[valid] = u_codes[pos]
                return codes, vocab

            pairs = []
            for k, c in vocab.items():
                try:
                    pairs.append((float(k), int(c)))
                except ValueError:
                    continue
            if not pairs:
                codes[valid] = -2
                return codes, vocab
            pairs.sort(key=lambda item: item[0])
            v_floats = np.array([p[0] for p in pairs], dtype=np.float64)
            v_codes = np.array([p[1] for p in pairs], dtype=np.int32)
            pos = np.searchsorted(v_floats, vals)
            in_bounds = pos < v_floats.size
            matched = np.zeros(vals.size, dtype=bool)
            matched[in_bounds] = v_floats[pos[in_bounds]] == vals[in_bounds]
            mapped = np.full(vals.size, -2, dtype=np.int32)
            mapped[matched] = v_codes[pos[matched]]
            codes[valid] = mapped
            return codes, vocab

        if fit_mode:
            keys = []
            seen = set()
            raw_keys = [None] * n
            for i, v in enumerate(col_arr):
                if _is_missing_value(v):
                    continue
                k = _canonical_cat_key(v)
                raw_keys[i] = k
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
            keys.sort()
            vocab = {k: idx for idx, k in enumerate(keys)}
            codes = np.full(n, -1, dtype=np.int32)
            for i, k in enumerate(raw_keys):
                if k is not None:
                    codes[i] = vocab[k]
            return codes, vocab

        codes = np.full(n, -1, dtype=np.int32)
        for i, v in enumerate(col_arr):
            if _is_missing_value(v):
                continue
            k = _canonical_cat_key(v)
            codes[i] = vocab.get(k, -2)
        return codes, vocab

    @staticmethod
    def _resolve_feature_subset(items, col_names, n_cols, label):
        name_to_idx = {name: idx for idx, name in enumerate(col_names)}
        resolved = []
        seen = set()
        for item in items:
            if isinstance(item, (int, np.integer)):
                idx = int(item)
                if idx < 0 or idx >= n_cols:
                    raise ValueError(f"Indeks {label} di luar rentang: {idx}")
            else:
                key = str(item)
                if key not in name_to_idx:
                    raise ValueError(f"Nama {label} tidak ditemukan: {key}")
                idx = name_to_idx[key]
            if idx not in seen:
                seen.add(idx)
                resolved.append(idx)
        return resolved

    def _prepare_columns(self, X, fitting):
        raw_cols, n_rows, col_names = self._extract_raw_columns(X, fitting=fitting)
        n_cols = len(raw_cols)

        if fitting:
            self.n_features_in_ = n_cols
            if self.categorical_features is None:
                self.categorical_indices_ = {
                    j for j, col in enumerate(raw_cols) if self._is_column_categorical(col)
                }
            else:
                self.categorical_indices_ = set(
                    self._resolve_feature_subset(
                        self.categorical_features, col_names, n_cols, "fitur kategorikal"
                    )
                )

            if self.split_features is None:
                self.split_indices_ = list(range(n_cols))
            else:
                self.split_indices_ = sorted(
                    self._resolve_feature_subset(
                        self.split_features, col_names, n_cols, "fitur split"
                    )
                )
                if not self.split_indices_:
                    raise ValueError("split_features tidak boleh kosong.")
            self.cat_vocab_ = {}

        split_set = set(self.split_indices_)
        prepared = [None] * n_cols
        for j in self.split_indices_:
            col = raw_cols[j]
            if j in self.categorical_indices_:
                if fitting:
                    codes, vocab = self._encode_cat_column(col, vocab=None)
                    self.cat_vocab_[j] = vocab
                else:
                    codes, _ = self._encode_cat_column(col, vocab=self.cat_vocab_.get(j, {}))
                prepared[j] = codes
            else:
                prepared[j] = self._to_float_column(col)

        if not fitting and self.root_ is not None:
            # Pastikan fitur yang benar-benar digunakan pohon juga siap jika split_indices berubah
            for j in self.cat_vocab_:
                if j not in split_set and prepared[j] is None:
                    codes, _ = self._encode_cat_column(raw_cols[j], vocab=self.cat_vocab_[j])
                    prepared[j] = codes

        return prepared, raw_cols, n_rows

    def _prepare_lmt_matrix(self, raw_cols, n_rows, fitting):
        if fitting:
            self.lmt_feature_indices_ = [
                j for j, col in enumerate(raw_cols) if self._is_lmt_numeric_or_binary(col)
            ]
            d = len(self.lmt_feature_indices_)
            if d == 0:
                self.lmt_medians_ = np.zeros(0, dtype=np.float64)
                self.lmt_means_ = np.zeros(0, dtype=np.float64)
                self.lmt_stds_ = np.zeros(0, dtype=np.float64)
                return np.zeros((n_rows, 0), dtype=np.float64)

            mat = np.column_stack(
                [self._to_float_column(raw_cols[j]) for j in self.lmt_feature_indices_]
            )
            all_nan = np.all(np.isnan(mat), axis=0)
            medians = np.zeros(d, dtype=np.float64)
            valid_cols = ~all_nan
            if np.any(valid_cols):
                medians[valid_cols] = np.nanmedian(mat[:, valid_cols], axis=0)
            nan_pos = np.isnan(mat)
            if np.any(nan_pos):
                mat[nan_pos] = np.take(medians, np.where(nan_pos)[1])

            means = np.mean(mat, axis=0)
            stds = np.std(mat, axis=0)
            safe_stds = np.where(stds <= 1e-12, 1.0, stds)
            Z = np.where(
                stds <= 1e-12,
                0.0,
                np.clip((mat - means) / safe_stds, -10.0, 10.0),
            )
            self.lmt_medians_ = medians
            self.lmt_means_ = means
            self.lmt_stds_ = np.where(stds <= 1e-12, 0.0, stds)
            return np.ascontiguousarray(Z, dtype=np.float64)

        d = len(self.lmt_feature_indices_)
        if d == 0:
            return np.zeros((n_rows, 0), dtype=np.float64)
        mat = np.column_stack(
            [self._to_float_column(raw_cols[j]) for j in self.lmt_feature_indices_]
        )
        nan_pos = np.isnan(mat)
        if np.any(nan_pos):
            mat[nan_pos] = np.take(self.lmt_medians_, np.where(nan_pos)[1])
        safe_stds = np.where(self.lmt_stds_ <= 0.0, 1.0, self.lmt_stds_)
        Z = np.where(
            self.lmt_stds_ <= 0.0,
            0.0,
            np.clip((mat - self.lmt_means_) / safe_stds, -10.0, 10.0),
        )
        return np.ascontiguousarray(Z, dtype=np.float64)

    def _node_proba(self, w1, w_tot):
        denom = w_tot + self.laplace_m
        if denom <= 0.0:
            return self.prior_
        return (w1 + self.laplace_m * self.prior_) / denom

    def _best_numeric_split(self, col_vals, idx, y_sub, w_sub, w_total, feat_idx):
        vals = col_vals[idx]
        known_mask = ~np.isnan(vals)
        if int(np.count_nonzero(known_mask)) < 2:
            return None

        v_k = vals[known_mask]
        w_k = w_sub[known_mask]
        y_k = y_sub[known_mask]
        w_known = float(w_k.sum())
        if w_known <= 1e-12:
            return None

        w1_known = float(np.dot(w_k, y_k))
        w0_known = w_known - w1_known
        if w1_known <= 1e-12 or w0_known <= 1e-12:
            return None
        if float(v_k.min()) == float(v_k.max()):
            return None

        order = np.argsort(v_k, kind="mergesort")
        v_s = v_k[order]
        w_s = w_k[order]
        y_s = y_k[order]

        diff_idx = np.flatnonzero(v_s[1:] > v_s[:-1])
        if diff_idx.size == 0:
            return None

        cum_w = np.cumsum(w_s)
        cum_w1 = np.cumsum(w_s * y_s)

        w_left = cum_w[diff_idx]
        w_right = w_known - w_left
        scale = w_total / w_known
        valid = (
            (w_left > 1e-12)
            & (w_right > 1e-12)
            & (w_left * scale >= self.min_samples_leaf)
            & (w_right * scale >= self.min_samples_leaf)
        )
        if not np.any(valid):
            return None

        diff_idx = diff_idx[valid]
        w_left = w_left[valid]
        w_right = w_right[valid]
        w1_left = cum_w1[diff_idx]
        w1_right = w1_known - w1_left

        if self.criterion == "hellinger":
            w0_left = np.maximum(w_left - w1_left, 0.0)
            w0_right = np.maximum(w_right - w1_right, 0.0)
            term_l = np.sqrt(np.maximum(w1_left, 0.0) / w1_known) - np.sqrt(w0_left / w0_known)
            term_r = np.sqrt(np.maximum(w1_right, 0.0) / w1_known) - np.sqrt(w0_right / w0_known)
            scores = (w_known / w_total) * np.sqrt(term_l * term_l + term_r * term_r)
            best_pos = int(np.argmax(scores))
            best_score = float(scores[best_pos])
            if best_score <= self.min_gain:
                return None
            best_gain = best_score
            best_ratio = best_score
        else:
            h_known = _binary_entropy(w1_known, w_known)
            if h_known <= 1e-12:
                return None
            h_left = _binary_entropy_vec(w1_left, w_left)
            h_right = _binary_entropy_vec(w1_right, w_right)
            h_after = (w_left * h_left + w_right * h_right) / w_known
            gains = (w_known / w_total) * (h_known - h_after)
            best_pos = int(np.argmax(gains))
            best_gain = float(gains[best_pos])
            if best_gain <= self.min_gain:
                return None

            if self.criterion == "entropy":
                best_ratio = best_gain
            else:
                wl_best = float(w_left[best_pos])
                wr_best = float(w_right[best_pos])
                w_missing = max(0.0, w_total - w_known)
                pl = wl_best / w_total
                pr = wr_best / w_total
                split_info = -(pl * math.log2(pl) + pr * math.log2(pr))
                if w_missing > 1e-12:
                    pm = w_missing / w_total
                    split_info -= pm * math.log2(pm)
                if split_info <= 1e-12:
                    return None
                best_ratio = best_gain / split_info

        wl_best = float(w_left[best_pos])
        wr_best = float(w_right[best_pos])
        split_i = int(diff_idx[best_pos])
        v_lo = float(v_s[split_i])
        v_hi = float(v_s[split_i + 1])
        thr = 0.5 * (v_lo + v_hi)
        if thr >= v_hi:
            thr = v_lo

        return {
            "feature_idx": feat_idx,
            "is_numeric": True,
            "threshold": thr,
            "gain": best_gain,
            "gain_ratio": best_ratio,
            "branch_probs": [wl_best / w_known, wr_best / w_known],
        }

    def _best_categorical_split(self, col_codes, idx, y_sub, w_sub, w_total, feat_idx, n_cats):
        if n_cats < 2:
            return None
        codes = col_codes[idx]
        known_mask = codes >= 0
        if not np.any(known_mask):
            return None

        c_k = codes[known_mask]
        w_k = w_sub[known_mask]
        y_k = y_sub[known_mask]
        w_known = float(w_k.sum())
        if w_known <= 1e-12:
            return None

        w1_known = float(np.dot(w_k, y_k))
        w0_known = w_known - w1_known
        if w1_known <= 1e-12 or w0_known <= 1e-12:
            return None

        counts_w = np.bincount(c_k, weights=w_k, minlength=n_cats)
        counts_w1 = np.bincount(c_k, weights=w_k * y_k, minlength=n_cats)
        active = np.flatnonzero(counts_w > 1e-12)
        if active.size < 2:
            return None

        w_act = counts_w[active]
        w1_act = counts_w1[active]
        scale = w_total / w_known
        if int(np.count_nonzero(w_act * scale >= self.min_samples_leaf)) < 2:
            return None

        if self.criterion == "hellinger":
            w0_act = np.maximum(w_act - w1_act, 0.0)
            diff = np.sqrt(np.maximum(w1_act, 0.0) / w1_known) - np.sqrt(w0_act / w0_known)
            score = (w_known / w_total) * math.sqrt(float(np.dot(diff, diff)))
            if score <= self.min_gain:
                return None
            gain = score
            ratio = score
        else:
            h_known = _binary_entropy(w1_known, w_known)
            if h_known <= 1e-12:
                return None
            h_act = _binary_entropy_vec(w1_act, w_act)
            h_after = float(np.dot(w_act, h_act) / w_known)
            gain = (w_known / w_total) * (h_known - h_after)
            if gain <= self.min_gain:
                return None

            if self.criterion == "entropy":
                ratio = gain
            else:
                p_act = w_act / w_total
                split_info = float(-np.sum(p_act * np.log2(p_act)))
                w_missing = max(0.0, w_total - w_known)
                if w_missing > 1e-12:
                    pm = w_missing / w_total
                    split_info -= pm * math.log2(pm)
                if split_info <= 1e-12:
                    return None
                ratio = gain / split_info

        return {
            "feature_idx": feat_idx,
            "is_numeric": False,
            "active_codes": active,
            "gain": gain,
            "gain_ratio": ratio,
            "branch_probs": (w_act / w_known).tolist(),
        }

    def _build_tree(self, cols, y, idx, weights, depth, code_to_key):
        w_total = float(weights.sum())
        y_sub = y[idx]
        w1 = float(np.dot(weights, y_sub))
        impurity = _binary_entropy(w1, w_total)
        proba = self._node_proba(w1, w_total)
        node = _TreeNode(w_total, w1, impurity, proba)

        if (
            impurity <= 1e-12
            or w_total < self.min_samples_split
            or w_total < 2.0 * self.min_samples_leaf
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return node

        candidates = []
        for feat_idx in self.split_indices_:
            if feat_idx in self.categorical_indices_:
                cand = self._best_categorical_split(
                    cols[feat_idx],
                    idx,
                    y_sub,
                    weights,
                    w_total,
                    feat_idx,
                    len(code_to_key[feat_idx]),
                )
            else:
                cand = self._best_numeric_split(
                    cols[feat_idx],
                    idx,
                    y_sub,
                    weights,
                    w_total,
                    feat_idx,
                )
            if cand is not None:
                candidates.append(cand)

        if not candidates:
            return node

        if self.criterion == "gain_ratio":
            avg_gain = sum(c["gain"] for c in candidates) / len(candidates)
            eligible = [c for c in candidates if c["gain"] >= avg_gain - 1e-12]
            best = max(eligible, key=lambda c: (c["gain_ratio"], c["gain"], -c["feature_idx"]))
        else:
            best = max(candidates, key=lambda c: (c["gain_ratio"], -c["feature_idx"]))

        feat_idx = best["feature_idx"]
        node.feature_idx = feat_idx
        node.is_numeric = best["is_numeric"]
        node.gain_ratio = float(best["gain_ratio"])

        if best["is_numeric"]:
            thr = best["threshold"]
            p_left, p_right = best["branch_probs"]
            node.threshold = thr
            node.branch_probs = [p_left, p_right]

            vals = cols[feat_idx][idx]
            miss_mask = np.isnan(vals)
            known_mask = ~miss_mask
            left_mask = known_mask & (vals <= thr)
            right_mask = known_mask & (vals > thr)

            if np.any(miss_mask):
                miss_idx = idx[miss_mask]
                miss_w = weights[miss_mask]
                left_idx = np.concatenate((idx[left_mask], miss_idx))
                left_w = np.concatenate((weights[left_mask], miss_w * p_left))
                right_idx = np.concatenate((idx[right_mask], miss_idx))
                right_w = np.concatenate((weights[right_mask], miss_w * p_right))

                keep_l = left_w > 1e-12
                keep_r = right_w > 1e-12
                left_idx, left_w = left_idx[keep_l], left_w[keep_l]
                right_idx, right_w = right_idx[keep_r], right_w[keep_r]
            else:
                left_idx, left_w = idx[left_mask], weights[left_mask]
                right_idx, right_w = idx[right_mask], weights[right_mask]

            node.left = self._build_tree(cols, y, left_idx, left_w, depth + 1, code_to_key)
            node.right = self._build_tree(cols, y, right_idx, right_w, depth + 1, code_to_key)
        else:
            active_codes = best["active_codes"]
            probs = best["branch_probs"]
            key_list = code_to_key[feat_idx]

            codes = cols[feat_idx][idx]
            miss_mask = codes < 0
            has_miss = bool(np.any(miss_mask))
            miss_idx = idx[miss_mask] if has_miss else None
            miss_w = weights[miss_mask] if has_miss else None

            node.children = {}
            node.branch_probs = {}
            for code_val, p_branch in zip(active_codes, probs):
                key = key_list[int(code_val)]
                node.branch_probs[key] = float(p_branch)
                match_mask = codes == code_val
                if has_miss:
                    c_idx = np.concatenate((idx[match_mask], miss_idx))
                    c_w = np.concatenate((weights[match_mask], miss_w * p_branch))
                    keep = c_w > 1e-12
                    c_idx, c_w = c_idx[keep], c_w[keep]
                else:
                    c_idx, c_w = idx[match_mask], weights[match_mask]
                node.children[key] = self._build_tree(
                    cols, y, c_idx, c_w, depth + 1, code_to_key
                )

        return node

    def _ccp_prune(self):
        if self.ccp_alpha <= 0.0 or self.root_ is None or self._root_weight_ <= 0.0:
            return
        w_root = self._root_weight_

        while not self.root_.is_leaf:
            candidates = []

            def evaluate(node):
                r_node = (node.n_samples / w_root) * node.impurity
                if node.is_leaf:
                    return 1, r_node
                if node.is_numeric:
                    l_cnt, l_r = evaluate(node.left)
                    r_cnt, r_r = evaluate(node.right)
                    n_leaves = l_cnt + r_cnt
                    r_sub = l_r + r_r
                else:
                    n_leaves = 0
                    r_sub = 0.0
                    for child in node.children.values():
                        c_cnt, c_r = evaluate(child)
                        n_leaves += c_cnt
                        r_sub += c_r
                eff_alpha = max(0.0, (r_node - r_sub) / max(1, n_leaves - 1))
                candidates.append((eff_alpha, node))
                return n_leaves, r_sub

            evaluate(self.root_)
            if not candidates:
                break
            min_alpha = min(a for a, _ in candidates)
            if min_alpha > self.ccp_alpha:
                break
            for alpha, node in candidates:
                if alpha <= min_alpha + 1e-12:
                    node.make_leaf()

    def _apply_hierarchical_shrinkage(self):
        # Ref: Agarwal et al. (2022), Hierarchical Shrinkage
        if self.shrinkage_lambda <= 0.0 or self.root_ is None:
            return
        lam = self.shrinkage_lambda

        def recurse(node, parent_hs, parent_raw, parent_w):
            p_raw = node.proba
            if parent_hs is None:
                p_hs = p_raw
            else:
                p_hs = parent_hs + (p_raw - parent_raw) / (1.0 + lam / max(parent_w, 1e-12))
            node.proba = float(np.clip(p_hs, 1e-7, 1.0 - 1e-7))
            if node.is_leaf:
                return
            if node.is_numeric:
                recurse(node.left, p_hs, p_raw, node.n_samples)
                recurse(node.right, p_hs, p_raw, node.n_samples)
            else:
                for child in node.children.values():
                    recurse(child, p_hs, p_raw, node.n_samples)

        recurse(self.root_, None, None, 0.0)

    def _fit_lmt_models(self, cols, Z, y, root_idx, root_weights):
        d = Z.shape[1]
        if d == 0 or self.root_ is None:
            return
        Z_aug_all = np.ascontiguousarray(
            np.hstack((Z, np.ones((Z.shape[0], 1), dtype=np.float64)))
        )
        root_reg_diag = np.full(d + 1, self.root_reg, dtype=np.float64)
        root_reg_diag[-1] = 0.0
        child_reg_diag = np.full(d + 1, self.leaf_reg, dtype=np.float64)

        def recurse(node, idx, weights, parent_theta, is_root):
            w_total = float(weights.sum())
            if is_root:
                prior = np.zeros(d + 1, dtype=np.float64)
                w_node, b_node = _fit_logistic_irls(
                    Z_aug_all[idx],
                    y[idx],
                    weights,
                    prior,
                    root_reg_diag,
                    self.leaf_max_iter,
                    use_dual=self.leaf_use_dual,
                )
            elif w_total >= self.min_samples_leaf and idx.size > 0:
                w_node, b_node = _fit_logistic_irls(
                    Z_aug_all[idx],
                    y[idx],
                    weights,
                    parent_theta,
                    child_reg_diag,
                    self.leaf_max_iter,
                    use_dual=self.leaf_use_dual,
                )
            else:
                w_node = parent_theta[:-1].copy()
                b_node = float(parent_theta[-1])

            if node.is_leaf:
                node.leaf_w = w_node
                node.leaf_b = b_node
                return

            cur_theta = np.empty(d + 1, dtype=np.float64)
            cur_theta[:-1] = w_node
            cur_theta[-1] = b_node
            feat_idx = node.feature_idx

            if node.is_numeric:
                vals = cols[feat_idx][idx]
                miss_mask = np.isnan(vals)
                known_mask = ~miss_mask
                left_mask = known_mask & (vals <= node.threshold)
                right_mask = known_mask & (vals > node.threshold)
                p_left, p_right = node.branch_probs

                if np.any(miss_mask):
                    miss_idx = idx[miss_mask]
                    miss_w = weights[miss_mask]
                    l_idx = np.concatenate((idx[left_mask], miss_idx))
                    l_w = np.concatenate((weights[left_mask], miss_w * p_left))
                    r_idx = np.concatenate((idx[right_mask], miss_idx))
                    r_w = np.concatenate((weights[right_mask], miss_w * p_right))
                    keep_l = l_w > 1e-12
                    keep_r = r_w > 1e-12
                    l_idx, l_w = l_idx[keep_l], l_w[keep_l]
                    r_idx, r_w = r_idx[keep_r], r_w[keep_r]
                else:
                    l_idx, l_w = idx[left_mask], weights[left_mask]
                    r_idx, r_w = idx[right_mask], weights[right_mask]

                recurse(node.left, l_idx, l_w, cur_theta, False)
                recurse(node.right, r_idx, r_w, cur_theta, False)
            else:
                codes = cols[feat_idx][idx]
                vocab = self.cat_vocab_.get(feat_idx, {})
                miss_mask = codes < 0
                has_miss = bool(np.any(miss_mask))
                miss_idx = idx[miss_mask] if has_miss else None
                miss_w = weights[miss_mask] if has_miss else None

                for key, child in node.children.items():
                    code_val = vocab.get(key, -999)
                    match_mask = codes == code_val
                    p_branch = node.branch_probs.get(key, 0.0)
                    if has_miss and p_branch > 0.0:
                        c_idx = np.concatenate((idx[match_mask], miss_idx))
                        c_w = np.concatenate((weights[match_mask], miss_w * p_branch))
                        keep = c_w > 1e-12
                        c_idx, c_w = c_idx[keep], c_w[keep]
                    else:
                        c_idx, c_w = idx[match_mask], weights[match_mask]
                    recurse(child, c_idx, c_w, cur_theta, False)

        recurse(self.root_, root_idx, root_weights, None, True)

    def fit(self, X, y, sample_weight=None):
        cols, raw_cols, n_rows = self._prepare_columns(X, fitting=True)
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim != 1 or len(y_arr) != n_rows:
            raise ValueError("y harus berupa vektor 1D dengan panjang sama dengan X.")
        unique_y = np.unique(y_arr)
        if not np.all(np.isin(unique_y, [0.0, 1.0])):
            raise ValueError("y harus berisi label biner 0 dan 1.")

        if sample_weight is None:
            weights = np.ones(n_rows, dtype=np.float64)
        else:
            weights = np.asarray(sample_weight, dtype=np.float64)
            if weights.shape != (n_rows,) or not np.isfinite(weights).all() or np.any(weights < 0.0):
                raise ValueError("sample_weight harus nonnegatif dan panjangnya sama dengan X.")

        keep = weights > 1e-12
        idx = np.flatnonzero(keep)
        weights = weights[keep]
        w_root = float(weights.sum())
        if w_root <= 1e-12:
            raise ValueError("Total sample_weight harus positif.")

        self._root_weight_ = w_root
        self.prior_ = float(np.dot(weights, y_arr[idx]) / w_root)

        code_to_key = {}
        for feat_idx, vocab in self.cat_vocab_.items():
            key_list = [None] * len(vocab)
            for k, code in vocab.items():
                key_list[code] = k
            code_to_key[feat_idx] = key_list

        self.root_ = self._build_tree(cols, y_arr, idx, weights, 0, code_to_key)
        self._ccp_prune()
        self._apply_hierarchical_shrinkage()

        if self.leaf_model == "logistic":
            Z = self._prepare_lmt_matrix(raw_cols, n_rows, fitting=True)
            self._fit_lmt_models(cols, Z, y_arr, idx, weights)
        else:
            self.lmt_feature_indices_ = []
            self.lmt_medians_ = None
            self.lmt_means_ = None
            self.lmt_stds_ = None

        return self

    def _predict_node(self, node, cols, Z, idx, weights, out_p1):
        if idx.size == 0:
            return
        if node.is_leaf:
            if Z is not None and node.leaf_w is not None:
                leaf_p1 = _sigmoid(Z[idx] @ node.leaf_w + node.leaf_b)
                out_p1[idx] += weights * leaf_p1
            else:
                out_p1[idx] += weights * node.proba
            return

        feat_idx = node.feature_idx
        if node.is_numeric:
            vals = cols[feat_idx][idx]
            miss_mask = np.isnan(vals)
            has_miss = bool(np.any(miss_mask))
            known_mask = ~miss_mask
            left_mask = known_mask & (vals <= node.threshold)
            right_mask = known_mask & (vals > node.threshold)
            p_left, p_right = node.branch_probs

            if has_miss:
                miss_idx = idx[miss_mask]
                miss_w = weights[miss_mask]
                if p_left > 0.0:
                    l_idx = np.concatenate((idx[left_mask], miss_idx))
                    l_w = np.concatenate((weights[left_mask], miss_w * p_left))
                    self._predict_node(node.left, cols, Z, l_idx, l_w, out_p1)
                elif np.any(left_mask):
                    self._predict_node(node.left, cols, Z, idx[left_mask], weights[left_mask], out_p1)

                if p_right > 0.0:
                    r_idx = np.concatenate((idx[right_mask], miss_idx))
                    r_w = np.concatenate((weights[right_mask], miss_w * p_right))
                    self._predict_node(node.right, cols, Z, r_idx, r_w, out_p1)
                elif np.any(right_mask):
                    self._predict_node(node.right, cols, Z, idx[right_mask], weights[right_mask], out_p1)
            else:
                if np.any(left_mask):
                    self._predict_node(node.left, cols, Z, idx[left_mask], weights[left_mask], out_p1)
                if np.any(right_mask):
                    self._predict_node(node.right, cols, Z, idx[right_mask], weights[right_mask], out_p1)
        else:
            codes = cols[feat_idx][idx]
            vocab = self.cat_vocab_.get(feat_idx, {})
            valid_codes = {vocab[k]: k for k in node.children if k in vocab}

            matched = np.zeros(idx.size, dtype=bool)
            branch_masks = []
            for code_val, key in valid_codes.items():
                m = codes == code_val
                if np.any(m):
                    matched |= m
                branch_masks.append((key, m))

            soft_mask = ~matched
            has_soft = bool(np.any(soft_mask))
            soft_idx = idx[soft_mask] if has_soft else None
            soft_w = weights[soft_mask] if has_soft else None

            for key, m in branch_masks:
                child = node.children[key]
                p_branch = node.branch_probs.get(key, 0.0)
                if has_soft and p_branch > 0.0:
                    c_idx = np.concatenate((idx[m], soft_idx))
                    c_w = np.concatenate((weights[m], soft_w * p_branch))
                    self._predict_node(child, cols, Z, c_idx, c_w, out_p1)
                elif np.any(m):
                    self._predict_node(child, cols, Z, idx[m], weights[m], out_p1)

    def predict_proba(self, X):
        if self.root_ is None:
            raise RuntimeError("Jalankan fit() atau load() sebelum memprediksi.")
        cols, raw_cols, n_rows = self._prepare_columns(X, fitting=False)
        Z = (
            self._prepare_lmt_matrix(raw_cols, n_rows, fitting=False)
            if self.leaf_model == "logistic" and len(self.lmt_feature_indices_) > 0
            else None
        )
        out_p1 = np.zeros(n_rows, dtype=np.float64)
        idx = np.arange(n_rows, dtype=np.int64)
        weights = np.ones(n_rows, dtype=np.float64)
        self._predict_node(self.root_, cols, Z, idx, weights, out_p1)
        out_p1 = np.clip(out_p1, 0.0, 1.0)
        return np.column_stack((1.0 - out_p1, out_p1))

    def predict(self, X, threshold=0.5):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold harus berada di antara 0 dan 1.")
        return (self.predict_proba(X)[:, 1] >= threshold).astype(np.int64)

    def get_depth(self):
        if self.root_ is None:
            return 0

        def depth_of(node):
            if node.is_leaf:
                return 0
            if node.is_numeric:
                return 1 + max(depth_of(node.left), depth_of(node.right))
            return 1 + max(depth_of(c) for c in node.children.values())

        return depth_of(self.root_)

    def get_n_nodes(self):
        if self.root_ is None:
            return 0

        def count_nodes(node):
            if node.is_leaf:
                return 1
            if node.is_numeric:
                return 1 + count_nodes(node.left) + count_nodes(node.right)
            return 1 + sum(count_nodes(c) for c in node.children.values())

        return count_nodes(self.root_)

    def get_n_leaves(self):
        if self.root_ is None:
            return 0

        def count_leaves(node):
            if node.is_leaf:
                return 1
            if node.is_numeric:
                return count_leaves(node.left) + count_leaves(node.right)
            return sum(count_leaves(c) for c in node.children.values())

        return count_leaves(self.root_)

    @staticmethod
    def _wrap_label_name(name, max_len=19):
        text = str(name)
        if len(text) <= max_len:
            return text
        parts = text.split("_")
        lines = []
        cur = ""
        for part in parts:
            cand = part if not cur else f"{cur}_{part}"
            if len(cand) <= max_len:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = part
        if cur:
            lines.append(cur)
        return "\n".join(lines[:3])

    @staticmethod
    def _proba_box_color(p1):
        p = float(np.clip(p1, 0.0, 1.0))
        if p <= 0.5:
            t = p / 0.5
            r = 0.76 + (0.96 - 0.76) * t
            g = 0.87 + (0.96 - 0.87) * t
            b = 0.98 + (0.96 - 0.98) * t
        else:
            t = (p - 0.5) / 0.5
            r = 0.96 + (0.99 - 0.96) * t
            g = 0.96 + (0.78 - 0.96) * t
            b = 0.96 + (0.70 - 0.96) * t
        return (r, g, b)

    @staticmethod
    def _count_subtree_nodes(node):
        if node.is_leaf:
            return 1
        if node.is_numeric:
            return 1 + DecisionTreeC45._count_subtree_nodes(node.left) + DecisionTreeC45._count_subtree_nodes(node.right)
        return 1 + sum(DecisionTreeC45._count_subtree_nodes(c) for c in node.children.values())

    def _resolve_display_names(self, feature_names):
        if feature_names is not None:
            names = [str(c) for c in feature_names]
            if len(names) < self.n_features_in_:
                raise ValueError("Jumlah feature_names kurang dari jumlah fitur model.")
            return names
        if self.feature_names_ is not None:
            return list(self.feature_names_)
        return [f"x{i}" for i in range(self.n_features_in_)]

    def _select_expanded_splits(self, top_n):
        if self.root_ is None:
            raise RuntimeError("Jalankan fit() atau load() sebelum mengekspor atau memplot pohon.")
        if top_n is not None and (not isinstance(top_n, (int, np.integer)) or int(top_n) < 1):
            raise ValueError("top_n harus None atau bilangan bulat >= 1.")

        limit = None if top_n is None else int(top_n)
        expanded_ids = set()
        ordered_splits = []
        heap = []
        counter = 0
        if not self.root_.is_leaf:
            heapq.heappush(heap, (0, -self.root_.n_samples, counter, self.root_))
            counter += 1

        while heap and (limit is None or len(expanded_ids) < limit):
            depth, _, _, node = heapq.heappop(heap)
            expanded_ids.add(id(node))
            ordered_splits.append((depth, node))
            if node.is_numeric:
                children = (node.left, node.right)
            else:
                children = tuple(node.children[k] for k in sorted(node.children.keys()))
            for child in children:
                if not child.is_leaf:
                    heapq.heappush(heap, (depth + 1, -child.n_samples, counter, child))
                    counter += 1

        return expanded_ids, ordered_splits

    def export_rules(self, feature_names=None, top_n=10):
        names = self._resolve_display_names(feature_names)
        _, ordered_splits = self._select_expanded_splits(top_n)
        metric_tag = {"gain_ratio": "gr", "entropy": "gain", "hellinger": "hd"}.get(
            self.criterion, "score"
        )
        rules = []
        for idx, (depth, node) in enumerate(ordered_splits, 1):
            fname = names[node.feature_idx]
            if node.is_numeric:
                cond = f"{fname} <= {node.threshold:.4g}"
            else:
                cats = ", ".join(sorted(node.children.keys()))
                cond = f"{fname} in {{{cats}}}"
            rules.append(
                f"{idx:2d}. [D{depth}] {cond} | n={node.n_samples:.0f}, "
                f"{metric_tag}={node.gain_ratio:.4f}, H={node.impurity:.3f}, p1={node.proba:.3f}"
            )
        return rules

    def plot_tree(self, feature_names=None, top_n=10, save_path=None, title=None, figsize=None):
        names = self._resolve_display_names(feature_names)
        expanded_ids, ordered_splits = self._select_expanded_splits(top_n)
        total_splits = self.get_n_nodes() - self.get_n_leaves()
        metric_tag = {"gain_ratio": "GR", "entropy": "IG", "hellinger": "HD"}.get(
            self.criterion, "score"
        )

        def build_display(node, depth):
            if node.is_leaf:
                if self.leaf_model == "logistic" and node.leaf_w is not None:
                    d_w = int(node.leaf_w.size)
                    lbl = (
                        f"LMT Leaf\n"
                        f"n={node.n_samples:.0f} | p_node={node.proba:.3f}\n"
                        f"logistic(d={d_w})"
                    )
                else:
                    tag = "p_hs" if self.shrinkage_lambda > 0.0 else "p1"
                    cls_lbl = "Phishing" if node.proba >= 0.5 else "Legit"
                    lbl = f"Leaf ({cls_lbl})\nn={node.n_samples:.0f}\n{tag}={node.proba:.3f}"
                return {
                    "kind": "leaf",
                    "label": lbl,
                    "proba": node.proba,
                    "depth": depth,
                    "children": [],
                }

            if id(node) not in expanded_ids:
                sub_cnt = self._count_subtree_nodes(node) - 1
                lbl = (
                    f"... (+{sub_cnt} sub-nodes)\n"
                    f"n={node.n_samples:.0f} | p1={node.proba:.3f}"
                )
                return {
                    "kind": "truncated",
                    "label": lbl,
                    "proba": node.proba,
                    "depth": depth,
                    "children": [],
                }

            fname = self._wrap_label_name(names[node.feature_idx], max_len=19)
            if node.is_numeric:
                head = f"{fname}\n<= {node.threshold:.3g}"
                ch = [
                    (f"<= {node.threshold:.3g}", build_display(node.left, depth + 1)),
                    (f"> {node.threshold:.3g}", build_display(node.right, depth + 1)),
                ]
            else:
                head = f"{fname} (cat)"
                ch = [
                    (f"= {k}", build_display(node.children[k], depth + 1))
                    for k in sorted(node.children.keys())
                ]
            lbl = (
                f"{head}\n"
                f"n={node.n_samples:.0f} | {metric_tag}={node.gain_ratio:.3f}\n"
                f"H={node.impurity:.2f} | p1={node.proba:.3f}"
            )
            return {
                "kind": "split",
                "label": lbl,
                "proba": node.proba,
                "depth": depth,
                "children": ch,
            }

        disp_root = build_display(self.root_, 0)

        leaf_x = [0.0]
        max_depth_disp = [0]
        y_step = 1.45

        def assign_coords(dnode):
            if dnode["depth"] > max_depth_disp[0]:
                max_depth_disp[0] = dnode["depth"]
            if not dnode["children"]:
                dnode["x"] = leaf_x[0]
                leaf_x[0] += 1.0
            else:
                for _, child in dnode["children"]:
                    assign_coords(child)
                dnode["x"] = 0.5 * (dnode["children"][0][1]["x"] + dnode["children"][-1][1]["x"])
            dnode["y"] = -float(dnode["depth"]) * y_step

        assign_coords(disp_root)
        n_disp_leaves = max(1, int(leaf_x[0]))
        max_d = max_depth_disp[0]

        import matplotlib
        if "matplotlib.pyplot" not in sys.modules:
            matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from matplotlib.patches import FancyBboxPatch, Patch

        if figsize is None:
            fig_w = max(11.0, min(34.0, n_disp_leaves * 2.1))
            fig_h = max(6.0, min(20.0, (max_d + 1) * 2.35))
            figsize = (fig_w, fig_h)

        fig, ax = plt.subplots(figsize=figsize)
        ax.set_axis_off()

        box_w = 0.88
        box_h = 0.72
        fontsize = max(6.4, min(8.8, 9.6 - 0.10 * n_disp_leaves))
        edge_fs = max(6.0, fontsize - 0.6)
        has_truncated = [False]

        def draw(dnode):
            x, y = dnode["x"], dnode["y"]
            for edge_lbl, child in dnode["children"]:
                cx, cy = child["x"], child["y"]
                ax.annotate(
                    "",
                    xy=(cx, cy + box_h * 0.5),
                    xytext=(x, y - box_h * 0.5),
                    arrowprops=dict(arrowstyle="-|>", color="#4b5563", lw=1.1, shrinkA=0, shrinkB=0),
                    zorder=1,
                )
                ex = 0.56 * cx + 0.44 * x
                ey = 0.56 * (cy + box_h * 0.5) + 0.44 * (y - box_h * 0.5)
                ax.text(
                    ex,
                    ey,
                    edge_lbl,
                    ha="center",
                    va="center",
                    fontsize=edge_fs,
                    color="#1f2937",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
                    zorder=3,
                )
                draw(child)

            kind = dnode["kind"]
            face = self._proba_box_color(dnode["proba"])
            if kind == "truncated":
                has_truncated[0] = True
                edge_col = "#6b7280"
                ls = "--"
                lw = 1.2
            else:
                edge_col = "#1d4ed8" if dnode["proba"] < 0.5 else "#b91c1c"
                ls = "-"
                lw = 1.5 if kind == "leaf" else 1.2

            patch = FancyBboxPatch(
                (x - box_w * 0.5, y - box_h * 0.5),
                box_w,
                box_h,
                boxstyle="round,pad=0.03,rounding_size=0.08",
                facecolor=face,
                edgecolor=edge_col,
                linestyle=ls,
                linewidth=lw,
                zorder=2,
            )
            ax.add_patch(patch)
            ax.text(
                x,
                y,
                dnode["label"],
                ha="center",
                va="center",
                fontsize=fontsize,
                color="#111827",
                zorder=4,
            )

        draw(disp_root)

        ax.set_xlim(-0.65, n_disp_leaves - 0.35)
        ax.set_ylim(-max_d * y_step - 0.65, 0.72)

        shown_splits = len(ordered_splits)
        if title is None:
            top_str = "all" if top_n is None else str(top_n)
            title = (
                f"DecisionTreeC45 (criterion={self.criterion}, leaf={self.leaf_model}) | "
                f"top_n={top_str} ({shown_splits}/{total_splits} percabangan ditampilkan)"
            )
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12, color="#111827")

        legend_items = [
            Patch(facecolor=self._proba_box_color(0.05), edgecolor="#1d4ed8", label="Legitimate (p1 rendah)"),
            Patch(facecolor=self._proba_box_color(0.50), edgecolor="#6b7280", label="Campuran (p1 ~ 0.5)"),
            Patch(facecolor=self._proba_box_color(0.95), edgecolor="#b91c1c", label="Phishing (p1 tinggi)"),
        ]
        if has_truncated[0]:
            legend_items.append(
                Patch(facecolor="#f3f4f6", edgecolor="#6b7280", linestyle="--", label="Cabang dipotong (di luar top_n)")
            )
        ax.legend(handles=legend_items, loc="upper right", frameon=True, fontsize=8.0)

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
            plt.close(fig)
            return out
        return fig

    def save(self, path):
        if self.root_ is None:
            raise RuntimeError("Latih model sebelum menyimpannya.")
        state = {
            "n_features_in": self.n_features_in_,
            "feature_names": self.feature_names_,
            "categorical_indices": sorted(self.categorical_indices_),
            "split_indices": list(self.split_indices_),
            "cat_vocab": {str(k): v for k, v in self.cat_vocab_.items()},
            "prior": self.prior_,
            "root_weight": self._root_weight_,
            "lmt_feature_indices": list(self.lmt_feature_indices_),
            "lmt_medians": None if self.lmt_medians_ is None else self.lmt_medians_.tolist(),
            "lmt_means": None if self.lmt_means_ is None else self.lmt_means_.tolist(),
            "lmt_stds": None if self.lmt_stds_ is None else self.lmt_stds_.tolist(),
            "root": self.root_.to_dict(),
        }
        payload = {
            "params": {
                "max_depth": self.max_depth,
                "min_samples_split": self.min_samples_split,
                "min_samples_leaf": self.min_samples_leaf,
                "min_gain": self.min_gain,
                "ccp_alpha": self.ccp_alpha,
                "laplace_m": self.laplace_m,
                "categorical_features": self.categorical_features,
                "random_state": self.random_state,
                "criterion": self.criterion,
                "shrinkage_lambda": self.shrinkage_lambda,
                "leaf_model": self.leaf_model,
                "leaf_reg": self.leaf_reg,
                "root_reg": self.root_reg,
                "leaf_max_iter": self.leaf_max_iter,
                "split_features": self.split_features,
                "leaf_use_dual": self.leaf_use_dual,
            },
            "state": state,
        }
        raw_bytes = np.frombuffer(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"),
            dtype=np.uint8,
        )
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as model_file:
            np.savez(model_file, payload_utf8=raw_bytes)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            raw_bytes = data["payload_utf8"].tobytes()
        payload = json.loads(raw_bytes.decode("utf-8"))
        model = cls(**payload["params"])
        state = payload["state"]
        model.n_features_in_ = int(state["n_features_in"])
        model.feature_names_ = state["feature_names"]
        model.categorical_indices_ = {int(i) for i in state["categorical_indices"]}
        model.split_indices_ = [
            int(i) for i in state.get("split_indices", list(range(model.n_features_in_)))
        ]
        model.cat_vocab_ = {
            int(k): {str(ck): int(cv) for ck, cv in v.items()}
            for k, v in state["cat_vocab"].items()
        }
        model.prior_ = float(state["prior"])
        model._root_weight_ = float(state["root_weight"])
        model.lmt_feature_indices_ = [int(i) for i in state.get("lmt_feature_indices", [])]
        model.lmt_medians_ = (
            None if state.get("lmt_medians") is None
            else np.asarray(state["lmt_medians"], dtype=np.float64)
        )
        model.lmt_means_ = (
            None if state.get("lmt_means") is None
            else np.asarray(state["lmt_means"], dtype=np.float64)
        )
        model.lmt_stds_ = (
            None if state.get("lmt_stds") is None
            else np.asarray(state["lmt_stds"], dtype=np.float64)
        )
        model.root_ = _TreeNode.from_dict(state["root"])
        return model
