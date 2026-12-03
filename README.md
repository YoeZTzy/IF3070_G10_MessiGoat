# IF3070_G10_MessiGoat — Deteksi Situs Phishing dan Prediksi Rating Pemain Sepak Bola

Tugas Besar II **IF3070 Dasar Inteligensi Artifisial 2026/2027**, Institut Teknologi Bandung, oleh **Kelompok 10 — MessiGoat**. Repositori ini mengimplementasikan algoritma *supervised learning* dari awal (*from scratch* menggunakan NumPy dan pustaka standar Python) serta membandingkannya secara adil dengan `scikit-learn` pada partisi validasi terkunci (`60% latih / 20% tuning / 20% validasi`, `SEED = 42`) untuk dua persoalan berikut.

| Persoalan | Target Prediksi | Algoritma *From Scratch* | Metrik Utama | Hasil Terbaik Validasi (`main`) |
| --- | --- | --- | --- | --- |
| Klasifikasi situs phishing | Probabilitas situs merupakan phishing (`0..1`) berdasarkan 81 fitur URL, teks, HTML, dan WHOIS | Decision Tree C4.5 (`Pure C4.5 + HS` & `Single-Tree LMT + NCA L1`), Logistic Regression (`none`, `L1`, `L2`, `Elastic Net`), KNN (`HardNCA-L1 + Local Scaling`), Naive Bayes (Hibrida) | ROC AUC (+ biaya `2 × FN + FP`) | **KNN HardNCA-L1 + Local Scaling** (ROC AUC `0,9928`, F1 `0,9574`) |
| Regresi rating pemain sepak bola | Rating keseluruhan pemain (`47..91`) berdasarkan 48 fitur profil, finansial, teknis, fisik, dan kiper | Linear Regression (Mini-batch GD `none`/`L1`/`L2`, L1 Coordinate Descent, Normal Equation + Bayes integer *post-processing*) | RMSE (+ MAE, R²) | **Linear Regression L1 CD + Bayes Int** (RMSE `0,2354`, MAE `0,1055`, R² `0,9988`) |

Seluruh pipeline prapemrosesan anti-*data leakage* (`src/preprocessing/`), implementasi *from scratch* kelima algoritma (`src/`), komparasi `scikit-learn`, evaluasi gabungan (termasuk uji DeLong & McNemar serta kalibrasi probabilitas), analisis *cost-sensitive*, bonus visualisasi pohon & graf Naive Bayes, verifikasi `save`/`load`, dan ekspor submisi Kaggle terintegrasi penuh pada [notebooks/01_klasifikasi.ipynb](notebooks/01_klasifikasi.ipynb) dan [notebooks/02_regresi.ipynb](notebooks/02_regresi.ipynb). [Spesifikasi tugas besar](https://docs.google.com/document/d/1-w5P6TvGS_3lrjkK7cig1UhddBKqknNzNtNxUPIeC_4/edit?usp=sharing).

## Struktur Repositori

```text
IF3070_G10_MessiGoat/
├── data/
│   ├── klasifikasi/              # Dataset Kaggle phishing (train.csv, test.csv, sample_submission.csv)
│   └── regresi/                  # Dataset Kaggle rating pemain (train.csv, test.csv, sample_submission.csv)
├── docs/                         # Laporan akhir Tugas Besar 2 dalam format PDF
├── notebooks/
│   ├── 01_klasifikasi.ipynb      # Notebook utama klasifikasi (11 bagian: EDA, C4.5, LogReg, KNN, NB, Evaluasi, Submisi)
│   └── 02_regresi.ipynb          # Notebook utama regresi (11 bagian: EDA, Preprocessing, Linear Regression, Submisi)
├── output/
│   ├── klasifikasi/              # Artefak EDA, DTL, Logistic Regression, KNN, Naive Bayes, dan Evaluasi Gabungan
│   ├── regresi/                  # Artefak EDA, ablasi preprocessing, metrik perbandingan, plot, dan model tersimpan
│   └── kaggle/                   # Hasil ekspor CSV submisi Kaggle (tidak dilacak Git)
├── scripts/                      # Skrip benchmark & verifikasi reproduktibilitas DTL
│   ├── compare_dtl_sklearn.py
│   ├── test_dtl.py
│   └── verify_dtl_repro.py
├── src/
│   ├── decision_tree/            # Paket Decision Tree C4.5 + pruning, Hellinger, Hierarchical Shrinkage, LMT, plot_tree
│   ├── features_dtl/             # Feature engineering anti-leakage khusus DTL (domain, nonlinear, kernel Nyström + NCA)
│   ├── preprocessing/            # Paket preprocessing anti-leakage (common.py, classification.py, regression.py)
│   ├── cost_sensitive.py         # Perhitungan biaya 2×FN + FP dan pemilihan ambang optimal pada split tuning
│   ├── evaluation.py             # Evaluasi gabungan, uji DeLong & McNemar, kalibrasi, serta visualisasi komparatif
│   ├── knn.py                    # HardNCALocalScaleKNN & KNNScratch (NumPy + stdlib, serialisasi .npz aman)
│   ├── knn_experiment.py         # Skrip eksperimen dan audit pembanding KNN berbobot awal
│   ├── linear_regression.py      # LinearRegressionScratch (GD, L1 Coordinate Descent, Normal Equation, save/load .npz)
│   ├── logistic_regression.py    # LogisticRegressionScratch (SGD: none, L1, L2, Elastic Net, save/load .npz)
│   └── naive_bayes.py            # NaiveBayes hibrida diskrit-Gaussian + bonus plot_graph (mutual information)
├── tests/
│   └── test_knn.py               # Uji unit determinisme, induktivitas, dan save/load KNN
├── requirements.txt              # Daftar dependensi Python (numpy, pandas, scikit-learn, matplotlib, joblib, jupyterlab, networkx, scipy)
└── README.md
```

## Setup Environment dan Menjalankan Program

Gunakan **Python 3.12+** (disarankan Python 3.13 sesuai `requirements.txt`). Dari direktori utama repositori, buat lingkungan virtual, instal seluruh dependensi dari `requirements.txt`, lalu jalankan JupyterLab.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

**Linux atau macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

### Menjalankan Notebook Utama

1. Ekstrak dataset kompetisi Kaggle ke `data/klasifikasi/` dan `data/regresi/` (lihat bagian **Dataset Kompetisi**). Pada `notebooks/01_klasifikasi.ipynb`, `PAKAI_DATA_TIM` otomatis bernilai `True` apabila `data/klasifikasi/train.csv` tersedia, dan beralih ke mode demo sintetis bila dataset belum diunduh.
2. Buka [notebooks/01_klasifikasi.ipynb](notebooks/01_klasifikasi.ipynb) atau [notebooks/02_regresi.ipynb](notebooks/02_regresi.ipynb).
3. Pilih **Kernel → Restart Kernel and Run All Cells**.
   - **Notebook klasifikasi** menjalankan EDA, split stratifikasi 60/20/20 (`SEED = 42`), preprocessing `mode="linear"` dan `mode="dtl"`, pelatihan dan komparasi **C4.5**, **Logistic Regression**, **KNN (`HardNCALocalScaleKNN`)**, dan **Naive Bayes**, evaluasi gabungan (DeLong/McNemar/kalibrasi), analisis *cost-sensitive*, verifikasi `save`/`load`, serta ekspor submisi Kaggle (`output/kaggle/klasifikasi.csv` dan `output/kaggle/submission_knn_localscale.csv`, dengan `BUAT_SUBMISSION = True`, `MODEL_SUBMISSION = "knn"`).
   - **Notebook regresi** menjalankan EDA, split 60/20/20 (`SEED = 42`), `RegressionPreprocessor` beserta ablasi pipeline, pelatihan **Linear Regression** (*Mini-batch GD*, *L1 Coordinate Descent*, *Normal Equation*, serta *Bayes integer post-processing*), komparasi dengan `LinearRegression`/`Ridge`/`Lasso` dari `scikit-learn`, verifikasi `save`/`load`, ekspor submisi Kaggle (`output/kaggle/regresi.csv`), dan analisis residual.

### Menjalankan Uji Unit dan Skrip Verifikasi

```bash
# Uji unit KNN (determinisme, induktivitas, serialisasi .npz allow_pickle=False)
python -m unittest discover -s tests -v

# Verifikasi reproduktibilitas DTL dan komparasi scikit-learn
python scripts/verify_dtl_repro.py
python scripts/compare_dtl_sklearn.py

# Eksperimen pembanding KNN berbobot awal (KNNScratch)
python -m src.knn_experiment --audit --submission
```

## Antarmuka Pipeline (`src/preprocessing/`)

Seluruh algoritma memakai fungsi terpusat dari `src/preprocessing/` agar indeks split dan urutan `val_ids` identik serta bebas *data leakage* (seluruh statistik di-`fit` hanya pada data latih):

```python
from src import preprocessing

# Klasifikasi (Logistic Regression, KNN, & Naive Bayes: 95 fitur numerik terstandarisasi)
clf_lin = preprocessing.prepare_classification("data/klasifikasi", seed=42, mode="linear")

# Klasifikasi (Decision Tree C4.5: 81 fitur mempertahankan NaN + metadata kategorikal/numerik)
clf_dtl = preprocessing.prepare_classification("data/klasifikasi", seed=42, mode="dtl")

# Regresi (Linear Regression: 1.004 fitur terstandarisasi + EM Bayes unsupervised & interaksi posisi)
reg_data = preprocessing.prepare_regression("data/regresi", seed=42)
```

## Dataset Kompetisi

Unduh arsip dari masing-masing kompetisi Kaggle dan ekstrak langsung ke folder lokal yang sesuai (`data/klasifikasi/` dan `data/regresi/`). File CSV data mentah dan hasil submisi `output/kaggle/` tidak dilacak oleh Git sesuai `.gitignore`.

| Sumber | Folder Lokal | Baris Latih / Uji | Isi Kolom `target` pada Submission |
| --- | --- | ---: | --- |
| [Kaggle Deteksi Situs Phishing](https://www.kaggle.com/competitions/t2-if3070-c-2026-2027) | `data/klasifikasi/` | 8.021 / 3.409 | Probabilitas kelas phishing (`0..1`) |
| [Kaggle Prediksi Rating Pemain](https://www.kaggle.com/competitions/t2-if3070-r-2026-2027) | `data/regresi/` | 12.883 / 5.522 | Prediksi rating pemain (`47..91`) |

Di setiap folder, `train.csv` berisi fitur dan target untuk pelatihan serta validasi lokal, `test.csv` berisi fitur uji, dan `sample_submission.csv` menjadi acuan kolom `id,target` beserta urutan baris. Kolom `id` selalu dibaca sebagai teks (`dtype={"id": str}`) agar angka nol di depan tetap terjaga. Pada klasifikasi, label `1` berarti phishing dan `0` berarti situs sah.

## Pembagian Tugas Anggota (Kelompok 10 — MessiGoat)

| No. | Nama | NIM | Tanggung Jawab Utama (Sesuai Implementasi di `main`) |
| :---: | --- | :---: | --- |
| 1 | Abdullah Ahmad Yusuf | `18224073` | Eksplorasi data (EDA), audit kualitas data, perancangan split anti-*data leakage* (`60/20/20`, `SEED = 42`), implementasi paket `src/preprocessing/`, penyelarasan struktur 11 bagian kedua notebook, serta koordinasi Git dan Kaggle |
| 2 | Abhinaya Rajendra Fargaz | `18224087` | Implementasi Decision Tree Learning C4.5 *from scratch* (`src/decision_tree/`, `src/features_dtl/`), optimasi *Hierarchical Shrinkage* & Single-Tree LMT + NCA L1, bonus visualisasi pohon `top_n`, integrasi `HardNCALocalScaleKNN` (`src/knn.py`, `tests/test_knn.py`), dan skrip verifikasi DTL |
| 3 | Muchammad Rafif Azis Syahlevi | `18224123` | Implementasi Logistic Regression *from scratch* (`src/logistic_regression.py`: SGD tanpa regularisasi, L1, L2, Elastic Net), klasifikasi berbasis biaya (`src/cost_sensitive.py`), eksperimen KNN berbobot awal (`src/knn_experiment.py`), dan bonus video kontur log-loss |
| 4 | Muhammad Okto Huzainy | `18224021` | Implementasi Naive Bayes hibrida *from scratch* (`src/naive_bayes.py`) beserta bonus graf *mutual information*, serta modul evaluasi gabungan seluruh model klasifikasi (`src/evaluation.py`: ROC/PR, kalibrasi, uji signifikansi DeLong & McNemar) |
| 5 | Evan Nathanael Tanuri | `18224019` | Implementasi Linear Regression *from scratch* (`src/linear_regression.py`: Mini-batch GD, L1 Coordinate Descent, Normal Equation), peningkatan preprocessing regresi EM Bayes diskrit 5-pass *unsupervised* (`src/preprocessing/regression.py`), integrasi eksperimen `notebooks/02_regresi.ipynb`, dan koordinasi penyusunan laporan |
