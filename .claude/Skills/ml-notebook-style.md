---
name: ml-notebook-style
description: Gunakan skill ini setiap kali membuat, merapikan, atau me-review Jupyter/Colab notebook (.ipynb) untuk data science atau machine learning, termasuk notebook EDA, preprocessing, training model, evaluasi, skripsi, portofolio, atau submission. Menetapkan struktur, gaya markdown, gaya kode, reproducibility, pencegahan data leakage, dan standar evaluasi setara ML Engineer profesional.
---

# ML Notebook Style Guide (Standar ML Engineer Profesional)

Notebook adalah **dokumen yang bisa dieksekusi**: harus bisa dibaca seperti laporan teknis, dijalankan ulang dari atas ke bawah tanpa error, dan menghasilkan hasil yang sama.

## 1. Prinsip Utama

1. **Narasi sebelum kode**: setiap bagian dibuka markdown yang menjelaskan *apa*, *mengapa*, dan *ekspektasi hasil*.
2. **Reproducible**: Run All dari kernel bersih harus berhasil dan menghasilkan angka yang sama.
3. **Satu cell = satu tujuan**. Hindari cell raksasa yang melakukan banyak hal.
4. **Setiap keputusan punya alasan** (pilihan imputasi, encoding, metrik, model) dan didukung bukti dari data.
5. **Hasil harus diinterpretasi**, bukan hanya ditampilkan. Setiap tabel/grafik penting diikuti 1-3 kalimat insight.
6. **Bebas data leakage**: semua fitting (scaler, encoder, imputer, resampling) hanya pada data train.
7. **Jujur terhadap hasil**: laporkan keterbatasan, bukan hanya angka terbaik.

## 2. Struktur Wajib Notebook

Urutan section (gunakan heading bernomor, `#` untuk judul, `##` untuk section, `###` untuk sub-section):

0. **Judul & Ringkasan**: nama proyek, tujuan singkat, dataset, target, metrik utama, hasil akhir (1 paragraf), penulis, tanggal.
1. **Daftar Isi** (link anchor ke tiap section).
2. **Business/Problem Understanding**: masalah, tipe task (klasifikasi/regresi/clustering/NLP, dll.), definisi sukses, metrik yang dipilih dan alasannya.
3. **Setup & Konfigurasi**: import, seed, konfigurasi global, path.
4. **Data Loading**: sumber data, ukuran, skema, periode.
5. **Data Understanding & Quality Check**: tipe data, missing value, duplikat, outlier, distribusi target, class imbalance.
6. **Exploratory Data Analysis (EDA)**: univariate, bivariate, korelasi, hubungan fitur dengan target. Tiap grafik diikuti insight.
7. **Data Preprocessing & Feature Engineering**: cleaning, encoding, scaling, pembuatan fitur, seleksi fitur; jelaskan alasannya.
8. **Data Splitting**: train/validation/test (stratified bila klasifikasi, time-based bila time series). Lakukan **sebelum** fitting transformasi apa pun.
9. **Baseline Model**: model sederhana/dummy sebagai pembanding.
10. **Modeling**: beberapa kandidat model, dibandingkan dengan cross-validation pada kondisi yang sama.
11. **Hyperparameter Tuning**: ruang pencarian, strategi (Grid/Random/Optuna), metrik, hasil.
12. **Evaluasi Final pada Test Set**: dijalankan **sekali** setelah model final dipilih.
13. **Error Analysis & Interpretability**: confusion matrix, residual, feature importance/SHAP, contoh kasus salah prediksi.
14. **Kesimpulan, Keterbatasan & Next Steps**.
15. **Menyimpan Artifact** (model, pipeline, encoder, metadata) dan contoh inferensi.
16. **Referensi** (opsional).

## 3. Aturan Markdown Cell

- Gunakan bahasa yang konsisten dalam satu notebook (sesuai permintaan user; default mengikuti bahasa user).
- Awali section dengan: **Tujuan**, lalu **Pendekatan**, lalu (setelah kode) **Temuan/Interpretasi**.
- Tulis hasil dengan angka konkret, contoh: "Kelas positif hanya 14,2% dari data, sehingga accuracy tidak cocok sebagai metrik utama."
- Hindari markdown dekoratif berlebihan (emoji, warna, banner). Gunakan tabel untuk ringkasan perbandingan.
- Gunakan LaTeX seperlunya untuk rumus metrik.
- Hindari kalimat kosong seperti "Berikut adalah hasilnya". Jelaskan maknanya.

## 4. Aturan Code Cell

**Gaya kode**
- Ikuti PEP 8; `snake_case` untuk variabel/fungsi, `UPPER_CASE` untuk konstanta/konfigurasi.
- Nama bermakna: `X_train`, `y_val`, `df_clean`, bukan `df2`, `a`, `tmp`.
- Pecah logika berulang menjadi **fungsi** dengan docstring dan type hint; letakkan di cell terpisah dan uji.
- Tidak ada magic number: pindahkan ke konfigurasi (`RANDOM_STATE`, `TEST_SIZE`, `N_FOLDS`).
- Komentar menjelaskan **mengapa**, bukan **apa**.
- Hindari `import *`; import dikelompokkan: standard library, third-party, lokal.
- Gunakan `pathlib.Path`, bukan string path mentah; hindari path absolut mesin pribadi.
- Hindari loop pada baris DataFrame bila bisa vectorized.

**Cell konfigurasi (contoh)**
```python
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5
TARGET = "target"
DATA_PATH = Path("data/raw/dataset.csv")
```

**Pipeline**
- Gunakan `sklearn.pipeline.Pipeline` + `ColumnTransformer` agar preprocessing dan model satu kesatuan dan bebas leakage.
- Simpan pipeline lengkap, bukan hanya model.

## 5. Reproducibility

- Set seed untuk `random`, `numpy`, dan framework (torch/tensorflow) di satu cell konfigurasi; berikan `random_state` ke semua komponen.
- Cetak versi library utama (`pandas`, `numpy`, `scikit-learn`, dll.) dan sediakan `requirements.txt`/`environment.yml`.
- Jangan bergantung pada urutan eksekusi manual; notebook harus lolos **Restart Kernel & Run All**.
- Cantumkan sumber dan versi dataset; jangan hardcode kredensial atau token.

## 6. Pencegahan Data Leakage (Wajib)

- Split sebelum scaling/encoding/imputasi/oversampling (SMOTE hanya pada train, di dalam fold CV).
- Fitur turunan dari target dilarang.
- Time series: split kronologis, tanpa shuffle.
- Data grup/pengguna sama tidak boleh tersebar ke train dan test (`GroupKFold`).
- Test set tidak dipakai untuk tuning atau pemilihan model.
- Tulis eksplisit section "Leakage check" yang menjelaskan langkah pencegahan.

## 7. Standar Evaluasi

- Pilih metrik sesuai masalah dan justifikasi:
  - Klasifikasi: precision, recall, F1, ROC-AUC, PR-AUC (utama bila imbalance), confusion matrix.
  - Regresi: MAE, RMSE, R², plus plot residual.
  - Clustering: silhouette, Davies-Bouldin, interpretasi segmen.
- Selalu bandingkan dengan **baseline**.
- Gunakan cross-validation; laporkan **mean ± std**, bukan satu angka.
- Bandingkan train vs validation vs test untuk mendeteksi overfitting/underfitting.
- Untuk imbalance: laporkan metrik per kelas; pertimbangkan threshold tuning dan class weight.
- Sertakan tabel perbandingan model yang rapi (model, metrik CV, waktu training).
- Sertakan error analysis dan interpretabilitas (SHAP/permutation importance), jangan hanya angka agregat.

## 8. Standar Visualisasi

- Setiap plot punya judul, label sumbu (dengan satuan), dan legenda bila perlu.
- Ukuran konsisten (`figsize`), palet warna konsisten dan ramah buta warna.
- Pilih jenis grafik sesuai tujuan (histogram/KDE untuk distribusi, boxplot untuk outlier, heatmap untuk korelasi, bar untuk perbandingan).
- Jangan menampilkan plot tanpa interpretasi; satu plot, satu pesan.
- Hindari grafik 3D atau pie chart yang tidak perlu.

## 9. Kebersihan Output

- Hapus output debugging, `print` berlebihan, dan warning yang tidak relevan (jangan menekan semua warning tanpa alasan).
- Batasi tampilan DataFrame (`.head()`, `.sample()`, `display(df.describe())`); jangan mencetak ribuan baris.
- Tampilkan progress bar (`tqdm`) hanya untuk proses panjang.
- Simpan output berat (model, hasil tuning) ke disk dan muat ulang, jangan dilatih ulang tiap run bila tidak perlu.
- Jangan commit notebook dengan output sensitif atau data pribadi.

## 10. Penyimpanan & Deployment Readiness

- Simpan artifact dengan nama dan versi jelas (`joblib`/`pickle`/`ONNX`), beserta metadata: tanggal, versi library, metrik, daftar fitur.
- Sertakan contoh inferensi pada data baru (load pipeline lalu `predict`).
- Bila relevan, tunjukkan cara memigrasikan logika ke script `.py`/modul agar siap produksi.

## 11. Checklist Sebelum Selesai

- [ ] Judul, tujuan, dan ringkasan hasil ada di bagian atas
- [ ] Daftar isi dan struktur section lengkap
- [ ] Seed dan konfigurasi terpusat; versi library tercatat
- [ ] Restart & Run All berhasil tanpa error
- [ ] Tidak ada data leakage; test set dipakai sekali
- [ ] Ada baseline dan perbandingan multi-model dengan CV
- [ ] Metrik sesuai masalah dan dijustifikasi
- [ ] Setiap grafik/tabel penting punya interpretasi
- [ ] Error analysis dan interpretabilitas disertakan
- [ ] Kesimpulan mencakup keterbatasan dan next steps
- [ ] Artifact tersimpan dan contoh inferensi berfungsi
- [ ] Output bersih; tidak ada kredensial atau path pribadi

## 12. Anti-Pattern yang Dihindari

- Fit scaler/encoder pada seluruh dataset sebelum split
- Memilih model terbaik berdasarkan skor test set
- Melaporkan accuracy saja pada data imbalance
- Cell tanpa penjelasan, variabel bernama `df1`, `df2`, `temp`
- Hasil tanpa interpretasi, grafik tanpa label
- Copy-paste blok kode yang sama berulang kali
- Notebook yang hanya jalan jika sel dieksekusi tidak berurutan
- Klaim berlebihan ("model sangat akurat") tanpa bukti dan konteks baseline
