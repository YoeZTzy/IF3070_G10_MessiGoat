"""Antarmuka preprocessing yang digunakan notebook klasifikasi.

prepare_classification(data_dir, *, seed) mengembalikan dictionary dengan
X_train, X_tune, X_val, y_train, y_tune, y_val, val_ids, dan preprocessor.
Setiap X berupa matriks numerik berhingga dengan urutan fitur yang sama.
Label berupa vektor 0/1. val_ids berisi ID teks unik yang sejajar dengan
X_val dan y_val. Preprocessor di-fit pada split latih dan disimpan dengan joblib.

prepare_classification_submission(data_dir) mengembalikan X_train_full,
y_train_full, X_test, test_ids, dan preprocessor dalam satu dictionary.
Preprocessor di-fit pada seluruh data latih. Urutan test_ids mengikuti X_test.
"""

# TODO Ayus — isi persiapan data klasifikasi dan regresi.
