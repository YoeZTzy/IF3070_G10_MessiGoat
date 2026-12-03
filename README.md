# Deteksi Situs Phishing dan Prediksi Rating Pemain Sepak Bola

Tugas Besar II IF3070 Dasar Inteligensi Artifisial 2026/2027, Institut Teknologi Bandung, oleh Kelompok 10 **MessiGoat**. Proyek ini membandingkan algoritma *supervised learning* yang diimplementasikan dari awal dengan model scikit-learn pada dua persoalan berikut.

| Persoalan | Prediksi | Algoritma yang dikaji | Metrik Kaggle |
| --- | --- | --- | --- |
| Klasifikasi situs phishing | Probabilitas sebuah situs merupakan phishing berdasarkan karakteristik URL dan halaman | Decision Tree C4.5, Logistic Regression, KNN, Naive Bayes | ROC AUC |
| Regresi rating pemain sepak bola | Rating keseluruhan pemain berdasarkan profil serta atribut teknis, fisik, dan kiper | Linear Regression, termasuk regularisasi L1 dan L2 | RMSE |

**Status implementasi.** Pipeline preprocessing anti-*data leakage* (`src/preprocessing/`), eksplorasi data (EDA) klasifikasi & regresi, serta eksperimen Logistic Regression dan analisis *cost-sensitive* telah berjalan pada dataset kompetisi asli (`notebooks/01_klasifikasi.ipynb`) maupun mode demo sintetis. Kerangka lengkap beserta EDA & pipeline terstandarisasi untuk regresi telah tersedia pada `notebooks/02_regresi.ipynb`. Implementasi C4.5, Naive Bayes, evaluasi gabungan, dan Linear Regression *from scratch* masih dalam tahap pengembangan. [Spesifikasi tugas besar](https://docs.google.com/document/d/1-w5P6TvGS_3lrjkK7cig1UhddBKqknNzNtNxUPIeC_4/edit?usp=sharing)

## Menjalankan demo

Gunakan Python 3.13. Dari direktori utama repositori, buat lingkungan virtual, instal dependensi, lalu buka JupyterLab.

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

**Linux atau macOS**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

1. Buka [notebook klasifikasi](notebooks/01_klasifikasi.ipynb) atau [notebook regresi](notebooks/02_regresi.ipynb). Pada notebook klasifikasi, `PAKAI_DATA_TIM` otomatis bernilai `True` apabila `data/klasifikasi/train.csv` tersedia, dan otomatis beralih ke mode demo sintetis bila dataset belum diunduh.
2. Pilih **Kernel → Restart Kernel and Run All Cells**. Notebook menjalankan EDA, split terkunci (`SEED = 42`), pipeline preprocessing anti-*data leakage*, pelatihan model, tuning, validasi akhir, dan verifikasi `save`/`load`.
3. Periksa `output/klasifikasi/eda/` dan `output/regresi/eda/` untuk grafik EDA. Untuk hasil Logistic Regression, periksa `output/klasifikasi/logistic/metrik.csv` (atau `output/demo/logistic/` pada mode demo), `roc_auc.png`, `cost_sensitive.csv`, dan `cost_sensitive.png`.

### Menguji KNN klasifikasi

Model KNN utama adalah **Kernel KNN** (`src/kernel_knn.py`): representasi rank kuantil ditambah fitur Weight of Evidence, jarak L1 berbobot NCA diagonal, dan voting kernel Laplace (Nadaraya–Watson) dengan bandwidth dari data latih. Bagian **K-Nearest Neighbors** di notebook klasifikasi melatihnya pada split 60/20/20 (seed 42), memilih `k` dan `gamma` berdasarkan ROC AUC tuning, membandingkannya dengan `KNeighborsClassifier`, lalu memverifikasi `save`/`load`. Hasilnya (metrik, probabilitas validasi per ID, bobot fitur, kurva ROC, dan biaya `2 × FN + FP`) tersimpan di `output/klasifikasi/knn/`. Untuk menghasilkan `output/kaggle/knn/submission_knn.csv` melalui **Run All**, atur `BUAT_SUBMISSION = True` dan `MODEL_SUBMISSION = "knn"` di **Settings**.

Eksperimen KNN berbobot versi awal (`src/knn.py`) masih dapat dijalankan dari lingkungan virtual aktif.

```bash
python -m src.knn_experiment --audit --submission
```

Kandidatnya mencakup jarak Euclidean, Manhattan, dan Manhattan dengan bobot per fitur yang dipelajari dari label latih. Opsi `--audit` menguji konfigurasi terpilih di lima fold dalam porsi latih, sedangkan `--submission` melatih ulang model pada seluruh `train.csv`. Hasilnya tersimpan di `output/klasifikasi/knn_weighted/` dan `output/kaggle/knn_weighted/`.

Uji unit kedua implementasi KNN: `python -m unittest tests.test_knn tests.test_kernel_knn`.

## Antarmuka Pipeline (`src/preprocessing/`)

Seluruh algoritma memakai fungsi yang sama agar split dan urutan `val_ids` identik:

```python
from src import preprocessing

# Klasifikasi (Logistic Regression & Naive Bayes: matriks numerik terstandarisasi)
clf_lin = preprocessing.prepare_classification("data/klasifikasi", seed=42, mode="linear")

# Klasifikasi (Decision Tree C4.5: mempertahankan NaN + metadata kategorikal/numerik)
clf_dtl = preprocessing.prepare_classification("data/klasifikasi", seed=42, mode="dtl")

# Regresi (Linear Regression: fitur numerik terstandarisasi + fitur domain)
reg_data = preprocessing.prepare_regression("data/regresi", seed=42)
```

## Dataset kompetisi

Unduh arsip dari masing-masing kompetisi dan ekstrak langsung ke folder yang sesuai. Kedua arsip memakai nama file yang sama.

| Sumber | Folder lokal | Baris latih / uji | Isi kolom `target` pada submission |
| --- | --- | ---: | --- |
| [Kaggle Deteksi Situs Phishing](https://www.kaggle.com/competitions/t2-if3070-c-2026-2027) | `data/klasifikasi/` | 8.021 / 3.409 | Probabilitas kelas phishing dari 0 hingga 1 |
| [Kaggle Prediksi Rating Pemain](https://www.kaggle.com/competitions/t2-if3070-r-2026-2027) | `data/regresi/` | 12.883 / 5.522 | Prediksi rating pemain |

Di setiap folder, `train.csv` berisi fitur dan target untuk pelatihan serta validasi lokal. `test.csv` berisi fitur yang akan diprediksi. Gunakan `sample_submission.csv` sebagai acuan untuk kolom `id,target` dan urutan baris. Baca `id` sebagai teks agar nol di depan tetap terjaga. Pada data latih klasifikasi, label `1` berarti phishing dan `0` berarti situs sah.

## Struktur repositori

| Lokasi | Isi |
| --- | --- |
| [notebooks/](notebooks/) | [Eksperimen klasifikasi](notebooks/01_klasifikasi.ipynb) dan [kerangka eksperimen regresi](notebooks/02_regresi.ipynb) |
| [src/](src/) | Kode algoritma, perhitungan biaya klasifikasi, dan [paket preprocessing](src/preprocessing/) (`common.py`, `classification.py`, `regression.py`) |
| [data/](data/) | Lokasi dataset Kaggle setelah diekstrak |
| [output/](output/) | Metrik, grafik EDA & evaluasi, serta model/preprocessor tersimpan dari eksperimen |
| [docs/](docs/) | Lokasi laporan akhir dalam format PDF |

## Pembagian tugas

| Anggota | Tanggung jawab |
| --- | --- |
| Ayus | Pengolahan data, pipeline, koordinasi Git dan Kaggle |
| Abhin | Decision Tree Learning (C4.5) |
| Rafif | Logistic Regression dan klasifikasi berbasis biaya |
| Okto | Naive Bayes dan perbandingan kinerja model klasifikasi |
| Evan | Linear Regression untuk prediksi rating dan penyusunan laporan |
