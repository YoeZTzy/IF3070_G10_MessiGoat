# Deteksi Situs Phishing dan Prediksi Rating Pemain Sepak Bola

Tugas Besar II IF3070 Dasar Inteligensi Artifisial 2026/2027, Institut Teknologi Bandung, oleh Kelompok 10 **MessiGoat**. Proyek ini membandingkan algoritma *supervised learning* yang diimplementasikan dari awal dengan model scikit-learn pada dua persoalan berikut.

| Persoalan | Prediksi | Algoritma yang dikaji | Metrik Kaggle |
| --- | --- | --- | --- |
| Klasifikasi situs phishing | Probabilitas sebuah situs merupakan phishing berdasarkan karakteristik URL dan halaman | Decision Tree C4.5, Logistic Regression, Naive Bayes | ROC AUC |
| Regresi rating pemain sepak bola | Rating keseluruhan pemain berdasarkan profil serta atribut teknis, fisik, dan kiper | Linear Regression, termasuk regularisasi L1 dan L2 | RMSE |

**Status implementasi.** Demo Logistic Regression sudah dapat dijalankan dengan data sintetis. Demo membandingkan empat varian (tanpa regularisasi, L1, L2, dan Elastic Net) dan mengukur dampak perubahan ambang keputusan saat biaya meloloskan situs phishing dua kali biaya salah menandai situs sah. Pipeline dataset kompetisi, C4.5, Naive Bayes, dan eksperimen regresi masih dalam tahap pengembangan. [Spesifikasi tugas besar](https://docs.google.com/document/d/1-w5P6TvGS_3lrjkK7cig1UhddBKqknNzNtNxUPIeC_4/edit?usp=sharing)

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

1. Buka [notebook klasifikasi](notebooks/01_klasifikasi.ipynb). Pengaturan bawaan `PAKAI_DATA_TIM = False` dan `BUAT_SUBMISSION = False` menjalankan demo tanpa unduhan dataset.
2. Pilih **Kernel → Restart Kernel and Run All Cells**. Notebook melatih model, memilih konfigurasi pada data tuning, lalu mengevaluasinya pada data validasi akhir.
3. Periksa `output/demo/logistic/metrik.csv` untuk perbandingan dengan scikit-learn dan `roc_auc.png` untuk kurva ROC. Dalam folder yang sama, `cost_sensitive.csv` dan `cost_sensitive.png` menunjukkan perubahan jumlah kesalahan dan biaya saat ambang keputusan diubah.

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
| [src/](src/) | Kode algoritma, perhitungan biaya klasifikasi, dan [antarmuka preprocessing](src/preprocessing.py) |
| [data/](data/) | Lokasi dataset Kaggle setelah diekstrak |
| [output/](output/) | Metrik, grafik, dan model tersimpan dari eksperimen |
| [docs/](docs/) | Lokasi laporan akhir dalam format PDF |

## Pembagian tugas

| Anggota | Tanggung jawab |
| --- | --- |
| Ayus | Pengolahan data, pipeline, koordinasi Git dan Kaggle |
| Abhin | Decision Tree Learning (C4.5) |
| Rafif | Logistic Regression dan klasifikasi berbasis biaya |
| Okto | Naive Bayes dan perbandingan kinerja model klasifikasi |
| Evan | Linear Regression untuk prediksi rating dan penyusunan laporan |
