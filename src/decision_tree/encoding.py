import math

import numpy as np


def is_missing_value(val):
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return math.isnan(float(val))
    return type(val).__name__ in ("NAType", "NaTType")


def canonical_cat_key(val):
    if isinstance(val, (bool, np.bool_)):
        return "True" if bool(val) else "False"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return str(int(fval)) if fval.is_integer() else repr(fval)
    return str(val)


def is_column_categorical(col_arr):
    kind = col_arr.dtype.kind
    if kind in ("i", "u", "f"):
        return False
    if kind in ("b", "U", "S"):
        return True
    has_valid = False
    for v in col_arr:
        if is_missing_value(v):
            continue
        has_valid = True
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            return True
    return not has_valid


def to_float_column(col_arr):
    if col_arr.dtype.kind in ("i", "u", "f", "b"):
        return np.ascontiguousarray(col_arr, dtype=np.float64)
    out = np.empty(len(col_arr), dtype=np.float64)
    for i, v in enumerate(col_arr):
        if is_missing_value(v):
            out[i] = np.nan
        elif isinstance(v, (bool, np.bool_)):
            out[i] = 1.0 if bool(v) else 0.0
        else:
            out[i] = float(v)
    return out


def encode_cat_column(col_arr, vocab=None):
    fit_mode = vocab is None
    n = len(col_arr)
    kind = col_arr.dtype.kind

    if kind == "b":
        if fit_mode:
            keys = [k for k, cond in (("False", np.any(~col_arr)), ("True", np.any(col_arr))) if cond]
            vocab = {k: idx for idx, k in enumerate(keys)}
        codes = np.where(col_arr, vocab.get("True", -2), vocab.get("False", -2)).astype(np.int32)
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
            u_keys = [canonical_cat_key(float(v)) for v in uvals]
            vocab = {k: idx for idx, k in enumerate(sorted(set(u_keys)))}
            u_codes = np.array([vocab[k] for k in u_keys], dtype=np.int32)
            codes[valid] = u_codes[np.searchsorted(uvals, vals)]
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

    codes = np.full(n, -1, dtype=np.int32)
    if fit_mode:
        raw_keys = [None if is_missing_value(v) else canonical_cat_key(v) for v in col_arr]
        keys = sorted({k for k in raw_keys if k is not None})
        vocab = {k: idx for idx, k in enumerate(keys)}
        for i, k in enumerate(raw_keys):
            if k is not None:
                codes[i] = vocab[k]
        return codes, vocab

    for i, v in enumerate(col_arr):
        if not is_missing_value(v):
            codes[i] = vocab.get(canonical_cat_key(v), -2)
    return codes, vocab


def resolve_feature_subset(items, col_names, n_cols, label):
    name_to_idx = {name: idx for idx, name in enumerate(col_names)}
    resolved, seen = [], set()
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


def extract_raw_columns(model, X, fitting):
    if hasattr(X, "to_numpy") and hasattr(X, "columns"):
        col_names = [str(c) for c in X.columns]
        if fitting:
            model.feature_names_ = col_names
            raw_cols = [np.asarray(X[c]) for c in X.columns]
        elif model.feature_names_ is not None and all(c in col_names for c in model.feature_names_):
            name_to_orig = {str(c): c for c in X.columns}
            raw_cols = [np.asarray(X[name_to_orig[name]]) for name in model.feature_names_]
        else:
            if len(col_names) != model.n_features_in_:
                raise ValueError("Jumlah fitur tidak sesuai dengan data training.")
            raw_cols = [np.asarray(X[c]) for c in X.columns]
        return raw_cols, len(X), col_names

    arr = np.asarray(X)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("X harus berupa tabel atau matriks 2D dengan minimal 1 fitur.")
    n_rows, n_cols = arr.shape
    if not fitting and n_cols != model.n_features_in_:
        raise ValueError("Jumlah fitur tidak sesuai dengan data training.")
    if fitting:
        model.feature_names_ = [f"x{i}" for i in range(n_cols)]
    return [np.ascontiguousarray(arr[:, j]) for j in range(n_cols)], n_rows, model.feature_names_


def prepare_columns(model, X, fitting):
    raw_cols, n_rows, col_names = extract_raw_columns(model, X, fitting=fitting)
    n_cols = len(raw_cols)
    if fitting:
        model.n_features_in_ = n_cols
        if model.categorical_features is None:
            model.categorical_indices_ = {j for j, c in enumerate(raw_cols) if is_column_categorical(c)}
        else:
            model.categorical_indices_ = set(
                resolve_feature_subset(model.categorical_features, col_names, n_cols, "fitur kategorikal")
            )
        if model.split_features is None:
            model.split_indices_ = list(range(n_cols))
        else:
            model.split_indices_ = sorted(
                resolve_feature_subset(model.split_features, col_names, n_cols, "fitur split")
            )
            if not model.split_indices_:
                raise ValueError("split_features tidak boleh kosong.")
        model.cat_vocab_ = {}

    split_set = set(model.split_indices_)
    prepared = [None] * n_cols
    for j in model.split_indices_:
        col = raw_cols[j]
        if j in model.categorical_indices_:
            if fitting:
                codes, vocab = encode_cat_column(col, vocab=None)
                model.cat_vocab_[j] = vocab
            else:
                codes, _ = encode_cat_column(col, vocab=model.cat_vocab_.get(j, {}))
            prepared[j] = codes
        else:
            prepared[j] = to_float_column(col)

    if not fitting and model.root_ is not None:
        for j in model.cat_vocab_:
            if j not in split_set and prepared[j] is None:
                prepared[j], _ = encode_cat_column(raw_cols[j], vocab=model.cat_vocab_[j])
    return prepared, raw_cols, n_rows
