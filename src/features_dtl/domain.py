import numpy as np

SENTINEL_COLS = ("usia_domain", "durasi_registrasi_domain")

SPECIAL_CHAR_COLS = (
    "jumlah_tanda_hubung",
    "jumlah_at",
    "jumlah_tanda_tanya",
    "jumlah_dan",
    "jumlah_sama_dengan",
    "jumlah_garis_bawah",
    "jumlah_tilde",
    "jumlah_persen",
    "jumlah_bintang",
    "jumlah_titik_dua",
    "jumlah_koma",
    "jumlah_titik_koma",
    "jumlah_dolar",
    "jumlah_spasi",
)

RISK_FLAG_COLS = (
    "alamat_ip",
    "token_https",
    "tld_di_path",
    "tld_di_subdomain",
    "subdomain_abnormal",
    "awalan_akhiran",
    "domain_acak",
    "layanan_pemendek",
    "merek_di_subdomain",
    "merek_di_path",
    "tld_mencurigakan",
    "judul_kosong",
    "domain_di_judul",
    "domain_terdaftar_whois",
    "catatan_dns",
    "indeks_google",
    "jumlah_garis_miring_ganda",
    "jumlah_tilde",
    "penggunaan_iframe",
    "ekstensi_path",
)

LOG_TRANSFORM_COLS = (
    "lalu_lintas_web",
    "usia_domain",
    "durasi_registrasi_domain",
    "jumlah_hyperlink",
    "panjang_url",
    "panjang_hostname",
    "panjang_kata_mentah",
    "kata_terpanjang_mentah",
    "kata_terpanjang_path",
    "jumlah_css_eksternal",
)


def safe_log1p(series):
    vals = series.to_numpy(dtype=np.float64, copy=True)
    mask = ~np.isnan(vals)
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    out[mask] = np.log1p(np.clip(vals[mask], 0.0, None))
    return out


def safe_binary_flag(series, cond):
    vals = series.to_numpy(dtype=np.float64, copy=False)
    out = cond.astype(np.float64)
    if np.isnan(vals).any():
        out = np.where(np.isnan(vals), np.nan, out)
    return out


def build_domain_features(df):
    extra = {}
    cols = df.columns
    if {"panjang_hostname", "panjang_url"}.issubset(cols):
        len_url_pos = df["panjang_url"].astype(np.float64).clip(lower=0.0)
        extra["ratio_host_url"] = df["panjang_hostname"].astype(np.float64) / (len_url_pos + 1.0)

    avail_special = [c for c in SPECIAL_CHAR_COLS if c in cols]
    if avail_special:
        spec_sum = df[avail_special].astype(np.float64).sum(axis=1, min_count=1)
        extra["special_char_sum"] = spec_sum
        if "panjang_url" in cols:
            len_url_pos = df["panjang_url"].astype(np.float64).clip(lower=0.0)
            extra["special_char_ratio"] = spec_sum / (len_url_pos + 1.0)

    if "panjang_url" in cols:
        len_url_pos = df["panjang_url"].astype(np.float64).clip(lower=0.0)
        for src_col, out_col in (
            ("jumlah_titik", "dots_per_len"),
            ("jumlah_garis_miring", "slashes_per_len"),
            ("jumlah_tanda_hubung", "hyphens_per_len"),
        ):
            if src_col in cols:
                extra[out_col] = df[src_col].astype(np.float64) / (len_url_pos + 1.0)

    if {"jumlah_subdomain", "jumlah_titik"}.issubset(cols):
        extra["subdomains_per_dot"] = df["jumlah_subdomain"].astype(np.float64) / (
            df["jumlah_titik"].astype(np.float64).clip(lower=0.0) + 1.0
        )

    if {"kata_terpanjang_mentah", "kata_terpendek_mentah"}.issubset(cols):
        max_w = df["kata_terpanjang_mentah"].astype(np.float64)
        min_w = df["kata_terpendek_mentah"].astype(np.float64)
        extra["word_range_raw"] = max_w - min_w
        extra["word_ratio_raw"] = max_w / (min_w.clip(lower=0.0) + 1.0)

    if {"kata_terpanjang_host", "rata_kata_host"}.issubset(cols):
        extra["word_ratio_host"] = df["kata_terpanjang_host"].astype(np.float64) / (
            df["rata_kata_host"].astype(np.float64).clip(lower=0.0) + 1e-5
        )

    if {"rata_kata_path", "rata_kata_host"}.issubset(cols):
        extra["diff_avg_word_path_host"] = (
            df["rata_kata_path"].astype(np.float64) - df["rata_kata_host"].astype(np.float64)
        )

    if {"kata_terpanjang_path", "kata_terpanjang_host"}.issubset(cols):
        extra["ratio_word_path_host"] = df["kata_terpanjang_path"].astype(np.float64) / (
            df["kata_terpanjang_host"].astype(np.float64).clip(lower=0.0) + 1.0
        )

    if {"rasio_hyperlink_internal", "rasio_hyperlink_eksternal"}.issubset(cols):
        h_int = df["rasio_hyperlink_internal"].astype(np.float64)
        h_ext = df["rasio_hyperlink_eksternal"].astype(np.float64)
        extra["hyperlink_int_vs_ext"] = h_int - h_ext
        extra["hyperlink_ratio_ext_to_int"] = h_ext / (h_int.clip(lower=0.0) + 1e-4)

    if {"rasio_media_internal", "rasio_media_eksternal"}.issubset(cols):
        extra["media_int_vs_ext"] = (
            df["rasio_media_internal"].astype(np.float64)
            - df["rasio_media_eksternal"].astype(np.float64)
        )

    if "lalu_lintas_web" in cols:
        extra["lalu_lintas_unranked"] = safe_binary_flag(df["lalu_lintas_web"], df["lalu_lintas_web"] == 0)
    if "peringkat_halaman" in cols:
        extra["peringkat_halaman_nol"] = safe_binary_flag(df["peringkat_halaman"], df["peringkat_halaman"] == 0)
        extra["peringkat_halaman_tinggi"] = safe_binary_flag(df["peringkat_halaman"], df["peringkat_halaman"] >= 10)
    if "jumlah_hyperlink" in cols:
        extra["jumlah_hyperlink_nol"] = safe_binary_flag(df["jumlah_hyperlink"], df["jumlah_hyperlink"] == 0)

    if {"indeks_google", "peringkat_halaman", "lalu_lintas_web", "usia_domain"}.issubset(cols):
        extra["domain_trust_score"] = (
            (1.0 - df["indeks_google"].astype(np.float64))
            + (df["peringkat_halaman"].astype(np.float64) > 0.0).astype(np.float64)
            + (df["lalu_lintas_web"].astype(np.float64) > 0.0).astype(np.float64)
            + (df["usia_domain"].fillna(-1.0).astype(np.float64) > 365.0).astype(np.float64)
        )

    avail_risk = [c for c in RISK_FLAG_COLS if c in cols]
    if avail_risk:
        extra["risk_flag_sum"] = df[avail_risk].astype(np.float64).sum(axis=1)
    return extra


def build_interaction_features(df, add_log_transforms, add_interactions):
    extra = {}
    cols = df.columns
    if add_log_transforms:
        for col in LOG_TRANSFORM_COLS:
            if col in cols:
                extra[f"log_{col}"] = safe_log1p(df[col])

    if not add_interactions:
        return extra

    log_hyp = safe_log1p(df["jumlah_hyperlink"]) if "jumlah_hyperlink" in cols else None
    log_usia = safe_log1p(df["usia_domain"]) if "usia_domain" in cols else None
    log_traffic = safe_log1p(df["lalu_lintas_web"]) if "lalu_lintas_web" in cols else None
    gidx = df["indeks_google"].to_numpy(dtype=np.float64) if "indeks_google" in cols else None

    if log_hyp is not None and "peringkat_halaman" in cols:
        extra["inter_log_hyp_x_pagerank"] = log_hyp * (df["peringkat_halaman"].to_numpy(dtype=np.float64) + 1.0)
    if log_usia is not None and "peringkat_halaman" in cols:
        extra["inter_log_usia_x_pagerank"] = log_usia * (df["peringkat_halaman"].to_numpy(dtype=np.float64) + 1.0)
    if gidx is not None and "rasio_digit_url" in cols:
        extra["inter_gidx_x_digit_url"] = gidx * df["rasio_digit_url"].to_numpy(dtype=np.float64)
    if gidx is not None and log_hyp is not None:
        extra["inter_gidx_x_log_hyp"] = gidx * log_hyp
        extra["inter_not_gidx_x_log_hyp"] = (1.0 - gidx) * log_hyp
    if gidx is not None and log_usia is not None:
        extra["inter_gidx_x_log_usia"] = gidx * log_usia
        extra["inter_not_gidx_x_log_usia"] = (1.0 - gidx) * log_usia
    if gidx is not None and log_traffic is not None:
        extra["inter_gidx_x_log_traffic"] = gidx * log_traffic
        extra["inter_not_gidx_x_log_traffic"] = (1.0 - gidx) * log_traffic
    if gidx is not None and "peringkat_halaman" in cols:
        pr = df["peringkat_halaman"].to_numpy(dtype=np.float64)
        extra["inter_gidx_x_pagerank"] = gidx * (pr + 1.0)
        extra["inter_not_gidx_x_pagerank"] = (1.0 - gidx) * (pr + 1.0)
    if gidx is not None and "rasio_hyperlink_internal" in cols:
        extra["inter_gidx_x_int_hyp"] = gidx * df["rasio_hyperlink_internal"].to_numpy(dtype=np.float64)
    if gidx is not None and "rasio_hyperlink_eksternal" in cols:
        extra["inter_gidx_x_ext_hyp"] = gidx * df["rasio_hyperlink_eksternal"].to_numpy(dtype=np.float64)
    if gidx is not None and "domain_di_judul" in cols:
        dt = df["domain_di_judul"].to_numpy(dtype=np.float64)
        extra["inter_gidx_x_dom_title"] = gidx * dt
        extra["inter_not_gidx_x_dom_title"] = (1.0 - gidx) * dt
    if {"rasio_digit_url", "panjang_url"}.issubset(cols):
        extra["inter_digit_url_x_len_url"] = (
            df["rasio_digit_url"].to_numpy(dtype=np.float64) * df["panjang_url"].to_numpy(dtype=np.float64)
        )
    if log_traffic is not None and "peringkat_halaman" in cols:
        pr = np.clip(df["peringkat_halaman"].to_numpy(dtype=np.float64), 0.0, None)
        extra["inter_log_traffic_per_pagerank"] = log_traffic / (pr + 1.0)
    if log_hyp is not None and "panjang_url" in cols:
        lu = np.clip(df["panjang_url"].to_numpy(dtype=np.float64), 0.0, None)
        extra["inter_log_hyp_per_len_url"] = log_hyp / (lu + 1.0)
    if log_hyp is not None and "rasio_hyperlink_internal" in cols:
        extra["inter_int_hyp_x_log_hyp"] = df["rasio_hyperlink_internal"].to_numpy(dtype=np.float64) * log_hyp
    if log_hyp is not None and "rasio_redirect_eksternal" in cols:
        extra["inter_ext_redir_x_log_hyp"] = df["rasio_redirect_eksternal"].to_numpy(dtype=np.float64) * log_hyp
    if log_usia is not None and log_hyp is not None:
        extra["inter_log_usia_x_log_hyp"] = log_usia * log_hyp
    return extra
