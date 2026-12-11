# Product Requirements Document (PRD): Sistem Deteksi Anomali Suhu Mesin (Predictive Maintenance)

| Atribut Dokumen | Detail |
| :--- | :--- |
| **Nama Produk** | ThermoGuard — Industrial Sensor Anomaly Detection & Early Warning System |
| **Versi Dokumen** | v1.0 (MVP) |
| **Status** | Ready for Development |
| **Dataset Utama** | Numenta Anomaly Benchmark (NAB) — `realKnownCause/machine_temperature_system_failure.csv` |
| **Target Rilis** | Hari ke-7 (1-Week Sprint) |

---

## 1. Ringkasan Eksekutif & Latar Belakang Masalah

### Latar Belakang
Pada operasional mesin industri, kegagalan komponen sering kali didahului oleh perubahan pola suhu yang halus sebelum terjadi kerusakan total (*catastrophic failure*). Pendekatan pemeliharaan reaktif (memperbaiki mesin setelah mati) menimbulkan biaya *unplanned downtime* yang tinggi, sedangkan inspeksi manual berkala tidak mampu menangkap anomali yang muncul di luar jadwal pengecekan.

### Pernyataan Masalah (Problem Statement)
Operator mesin membutuhkan sistem pemantauan otomatis yang mampu mengenali penyimpangan pola suhu secara dini dari aliran data sensor berkala (interval 5 menit), memberikan peringatan sebelum suhu mencapai titik kerusakan kritis, sekaligus menjaga tingkat peringatan palsu tetap rendah agar teknisi tidak mengalami kelelahan alarm (*alert fatigue*).

### Solusi yang Diusulkan
Membangun sistem **Semi-Supervised Anomaly Detection** yang dilatih murni menggunakan data kondisi operasi mesin normal untuk mempelajari profil termal standar, lalu mendeteksi penyimpangan pada data operasional baru menggunakan kombinasi model statistik (**Isolation Forest**) dan *deep learning* sekuensial (**LSTM Autoencoder**), yang disajikan melalui dashboard simulasi *monitoring* interaktif berbasis **Streamlit**.

---

## 2. Tujuan & Metrik Keberhasilan (Goals & Success Metrics)

Keberhasilan produk diukur berdasarkan keseimbangan antara kecepatan deteksi dini (*lead time*) dan keandalan sinyal peringatan:

| Kategori | Metrik | Definisi Operasional | Target Baseline (Isolation Forest) | Target Utama (LSTM Autoencoder) |
| :--- | :--- | :--- | :--- | :--- |
| **Deteksi Insiden** | **Window-Level Recall** | Persentase jendela insiden anomali pada `combined_windows.json` yang berhasil memicu minimal 1 peringatan valid. | $\ge 75\%$ (3 dari 4 insiden) | **$100\%$** (4 dari 4 insiden) |
| **Peringatan Dini** | **Detection Lead Time** | Selisih waktu antara peringatan anomali pertama yang muncul dengan titik puncak kegagalan sistem. | $\ge 1\text{ jam}$ | **$\ge 2\text{ jam}$** |
| **Efisiensi Operasional** | **False Alarm Rate (FAR)** | Persentase titik data di luar jendela anomali yang salah diklasifikasikan sebagai peringatan. | $< 3.0\%$ | **$< 1.5\%$** |
| **Performa Sistem** | **Inference Latency** | Waktu komputasi untuk memproses 1 jendela sensor (24 titik data) dan menghasilkan skor anomali. | $< 10\text{ ms}$ | **$< 100\text{ ms}$** (CPU) |

---

## 3. Target Pengguna & User Stories

### Persona Pengguna
1. **Maintenance Engineer / Operator Lapangan:** Memantau kondisi kesehatan mesin secara berkala dan membutuhkan sinyal peringatan visual yang jelas beserta tingkat keparahannya untuk menjadwalkan inspeksi preventif.
2. **Data Scientist / ML Evaluator:** Mengevaluasi keakuratan model deteksi anomali, membandingkan performa antar-algoritma, dan menyesuaikan sensitivitas *threshold* peringatan.

### User Stories & Acceptance Criteria

| ID | Peran | User Story | Acceptance Criteria (Kriteria Penerimaan) |
| :--- | :--- | :--- | :--- |
| **US-01** | Maintenance Engineer | Sebagai operator, saya ingin melihat grafik suhu mesin secara bertahap seolah-olah *real-time* beserta status kesehatan saat ini (`NORMAL` / `WARNING`). | Dashboard menampilkan pembaruan grafik per interval 5 menit dengan indikator warna hijau (`NORMAL`) dan merah (`WARNING`) yang berubah otomatis saat skor melewati *threshold*. |
| **US-02** | Maintenance Engineer | Sebagai operator, saya ingin menerima peringatan dini sebelum mesin mengalami kerusakan total agar memiliki waktu untuk melakukan tindakan pencegahan. | Sistem memicu status `WARNING` minimal 2 jam sebelum titik puncak kegagalan sistem pada data pengujian. |
| **US-03** | Data Scientist | Sebagai pengembang model, saya ingin memastikan proses pelatihan dan normalisasi bebas dari kebocoran data masa depan (*data leakage*). | Parameter `StandardScaler` dan nilai ambang batas (*threshold*) dihitung secara eksklusif dari data periode normal (`< 2013-12-10 00:00:00`). |
| **US-04** | Data Scientist | Sebagai pengembang model, saya ingin membandingkan performa baseline Isolation Forest dengan LSTM Autoencoder menggunakan metrik berbasis jendela waktu. | Tersedia laporan evaluasi yang menampilkan perbandingan *Window-Level Recall*, *Lead Time*, dan *False Alarm Rate* dari kedua model secara berdampingan. |

---

## 4. Ruang Lingkup Produk (Scope)

### Dalam Ruang Lingkup (In-Scope — MVP)
* **Ingestion & Labeling Pipeline:** Pengolahan data mentah `machine_temperature_system_failure.csv` dan pemetaan otomatis label *ground-truth* dari `combined_windows.json`.
* **Feature Engineering Time-Series:** Pembuatan fitur statistik bergulir (*rolling mean* & *std* 1 jam dan 6 jam), laju perubahan suhu (`diff_1`, `diff_12`), dan encoding waktu siklik (`hour_sin`, `hour_cos`).
* **Dual-Model Engine:** Implementasi dan penyimpanan artefak untuk **Isolation Forest** (baseline) dan **LSTM Autoencoder** (model utama dengan *sequence length* 24 langkah / 2 jam).
* **Dashboard Simulasi Interaktif:** Aplikasi web **Streamlit** yang mensimulasikan aliran data uji baris demi baris, menampilkan kurva suhu, kurva *reconstruction error* + garis batas *threshold*, serta log waktu peringatan.

### Di Luar Ruang Lingkup (Out-of-Scope)
* Koneksi langsung ke perangkat keras sensor IoT fisik atau *message broker* (MQTT/Kafka) pada lingkungan pabrik nyata.
* Sistem *automated retraining* terjadwal atau orkestrasi pipeline cloud (Airflow/Kubeflow).
* Prediksi sisa umur pakai spesifik dalam satuan jam (*Remaining Useful Life* / RUL regression).

---

## 5. Persyaratan Data & Arsitektur Pemodelan

### Spesifikasi Sumber Data
* **File Input:** `machine_temperature_system_failure.csv` (22.695 baris pencatatan suhu setiap 5 menit, rentang waktu `2013-12-02 21:15:00` hingga `2014-02-19 15:25:00`).
* **File Label:** `combined_windows.json` (berisi 4 rentang waktu insiden anomali terverifikasi).

### Aturan Pemisahan Data (Anti-Leakage Protocol)
1. **Training Set (Normal Only):** Seluruh data dari awal pencatatan hingga `2013-12-09 23:55:00` (~2.049 baris). Tidak boleh ada data insiden yang masuk ke fase pelatihan maupun perhitungan parameter skala.
2. **Test Set (Evaluation & Simulation):** Seluruh data mulai `2013-12-10 00:00:00` hingga akhir dataset (~20.646 baris) yang mencakup keempat insiden kerusakan.

### Logika Deteksi & Thresholding
* **Isolation Forest:** Menggunakan skor anomali negatif (`-score_samples`) dengan ambang batas ditetapkan pada **persentil ke-99,5** dari distribusi skor data *training* normal.
* **LSTM Autoencoder:** Menggunakan *Mean Absolute Error* (MAE) rekonstruksi pada jendela 24 langkah waktu (`2 jam`), dengan ambang batas peringatan ditetapkan menggunakan formula statistik:
  $$\text{Threshold} = \mu_{\text{train\_mae}} + 3 \cdot \sigma_{\text{train\_mae}}$$

---

## 6. Persyaratan Fungsional Aplikasi (Functional Requirements)

* **FR-01 (Data Validation):** Skrip preprocessing wajib memvalidasi kelengkapan *timestamp* interval 5 menit dan menangani nilai kosong hasil operasi *rolling window* sebelum data masuk ke tahap *scaling*.
* **FR-02 (Artifact Serialization):** Model terlatih beserta objek `StandardScaler` dan nilai konstanta `threshold` wajib disimpan ke direktori `models/` (`scaler.pkl`, `iforest.pkl`, `lstm_ae.keras`, `config.json`) agar aplikasi inferensi tidak perlu melatih ulang model.
* **FR-03 (Interactive Playback Controls):** Dashboard Streamlit wajib menyediakan kontrol kecepatan simulasi (*play/pause*, pengatur kecepatan aliran data, dan pemilihan rentang tanggal uji).
* **FR-04 (Dual-Panel Visualization):** Dashboard wajib menampilkan dua grafik sinkron:
  1. Grafik garis suhu mesin aktual beserta penanda titik peringatan merah saat anomali terdeteksi.
  2. Grafik garis *Anomaly Score / Reconstruction Error* beserta garis horizontal putus-putus yang menunjukkan batas `Threshold`.
* **FR-05 (Alert Log Table):** Dashboard menampilkan tabel riwayat peringatan yang mencatat `timestamp` kejadian, nilai suhu saat itu, skor anomali, dan selisih terhadap batas ambang.

---

## 7. Persyaratan Non-Fungsional (Non-Functional Requirements)

* **Reproduksibilitas:** Seluruh proses pelatihan wajib mengunci nilai *random seed* (`random_state=42` / `tf.random.set_seed(42)`) dan menyertakan file `requirements.txt` dengan versi pustaka yang kompatibel.
* **Modularitas Kode:** Logika ekstraksi fitur (`src/features.py`) dan kalkulasi metrik evaluasi (`src/evaluate.py`) harus dipisahkan dari kode antarmuka pengguna (`app/dashboard.py`) agar mudah diuji dan dipelihara.
* **Portabilitas:** Aplikasi dapat dijalankan secara lokal menggunakan CPU standar tanpa ketergantungan wajib terhadap GPU NVIDIA saat fase inferensi/demo.

---

## 8. Risiko, Asumsi & Mitigasi

| Risiko | Dampak | Strategi Mitigasi |
| :--- | :--- | :--- |
| **Alert Fatigue akibat Lonjakan Sesaat** (*Single-point spike*) | Teknisi terganggu oleh alarm palsu dari *noise* sensor 1 titik (5 menit). | Terapkan aturan *persistence* (peringatan baru aktif jika skor melewati *threshold* selama minimal **2–3 titik berturut-turut** / 10–15 menit). |
| **Periode Normal Awal Terlalu Singkat** | Model kurang menangkap variasi pola suhu harian atau akhir pekan (*weekend*). | Sertakan fitur waktu siklik (`hour_sin`, `hour_cos`) dan validasi kestabilan distribusi error pada hari-hari normal di awal *test set*. |
| **Bias Evaluasi Akurasi Mentah** | Akurasi terlihat $>95\%$ meskipun model gagal mendeteksi seluruh insiden karena kelas anomali sangat minoritas. | Larang penggunaan metrik *Accuracy*; gunakan **Window-Level Recall**, **Lead Time**, dan **False Alarm Rate** sebagai indikator utama. |

---

## 9. Struktur Repositori & Milestone Pengerjaan

### Struktur Direktori Target
```text
nab-sensor-anomaly-detection/
├── data/
│   ├── raw/                 # machine_temperature_system_failure.csv & combined_windows.json
│   └── processed/           # Data hasil feature engineering
├── models/
│   ├── scaler.pkl           # StandardScaler yang di-fit pada data train normal
│   ├── iforest.pkl          # Model baseline Isolation Forest
│   ├── lstm_ae.keras        # Model utama LSTM Autoencoder
│   └── config.json          # Menyimpan nilai threshold & metadata fitur
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline_iforest.ipynb
│   └── 03_lstm_autoencoder.ipynb
├── src/
│   ├── features.py          # Fungsi rolling stats & pembuatan sequence 3D
│   └── evaluate.py          # Kalkulasi Window Recall, Lead Time, & FAR
├── app/
│   └── dashboard.py         # Aplikasi Streamlit simulasi monitoring real-time
├── PRD.md                   # Dokumen spesifikasi produk ini
├── requirements.txt
└── README.md
```

### Milestone
* **Milestone 1 (Hari 1–2):** Repositori siap, dataset terpetakan dengan label JSON, dan laporan EDA selesai.
* **Milestone 2 (Hari 3–4):** Pipeline fitur bebas *data leakage* selesai dan model baseline **Isolation Forest** terevaluasi.
* **Milestone 3 (Hari 5–6):** Model **LSTM Autoencoder** terlatih dan tabel komparasi metrik berbasis jendela anomali selesai.
* **Milestone 4 (Hari 7):** Dashboard simulasi **Streamlit** berjalan lancar dan dokumentasi `README.md` siap dipublikasikan.