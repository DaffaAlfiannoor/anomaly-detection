# ThermoGuard — Industrial Sensor Anomaly Detection & Early Warning System

Sistem deteksi anomali semi-supervised untuk data suhu mesin industri (interval 5 menit). Model dilatih **hanya pada kondisi operasi normal**, lalu memberi status `NORMAL` / `WARNING` saat pola suhu menyimpang — cukup dini untuk menjadwalkan inspeksi, tanpa membanjiri teknisi dengan alarm palsu.

Dua model memakai fitur dan aturan alert yang sama persis, sehingga perbandingannya adil:

- **Isolation Forest** — baseline statistik (Milestone 2)
- **LSTM Autoencoder** — model utama sekuensial, sequence 24 langkah / 2 jam (Milestone 3)

Dashboard Streamlit (Milestone 4) memutar ulang stream test detik demi detik dari artifact tersimpan.

Dokumen spesifikasi: [product_requirements_document_thermoguard.md](product_requirements_document_thermoguard.md) · Diagnosis angka LSTM: [docs/diagnosis_far_lstm.md](docs/diagnosis_far_lstm.md)

## Masalah

Kegagalan mesin jarang terjadi tiba-tiba: perubahan pola suhu muncul lebih dulu. Pemeliharaan reaktif (perbaiki setelah mati) mahal karena *unplanned downtime*; inspeksi manual berkala melewatkan anomali di luar jadwal. Operator butuh pemantauan otomatis yang menangkap penyimpangan sejak dini dari stream sensor berkala — sekaligus menekan alarm palsu agar tidak terjadi *alert fatigue*.

## Dataset

| File | Isi |
|---|---|
| `data/raw/machine_temperature_system_failure.csv` | Suhu mesin per 5 menit, 22.695 baris mentah (2013-12-02 21:15 → 2014-02-19 15:25), sumber NAB `realKnownCause/...` |
| `data/raw/combined_windows.json` | 4 rentang waktu insiden terverifikasi dari NAB (key JSON adalah nama dataset NAB, bukan path repo) |
| `data/processed/machine_temperature_labeled.csv` | Hasil EDA: 22.683 baris setelah 12 timestamp duplikat dibuang, dengan kolom `is_anomaly` dan `window_id` |

Catatan kualitas data: 12 timestamp duplikat (blok 2014-01-07 02:00–02:25) dibuang dengan `keep="first"`; setelah itu grid 5 menit lengkap tanpa celah.

## Protokol anti-leakage (non-negotiable)

Setiap statistik yang dipelajari model berasal **hanya** dari data sebelum `2013-12-10 00:00:00`:

- Fit `StandardScaler` — hanya baris train (±2.049 baris mentah; 1.978 setelah warm-up rolling dibuang).
- Threshold Isolation Forest — persentil ke-99,5 skor `-score_samples` pada train.
- Threshold LSTM — `mean + 3×std` MAE rekonstruksi pada seluruh sequence normal sebelum split.
- Fitur rolling bersifat trailing (causal): titik waktu tidak pernah membaca baris sesudahnya.
- Sequence test pertama boleh memakai 23 titik pre-split sebagai konteks; timestamp sequence ditentukan oleh titik akhirnya.

Semua data mulai `2013-12-10 00:00:00` adalah test/simulasi (±20.634 baris) dan mencakup keempat insiden.

## Fitur

Delapan fitur kausal dari [src/features.py](src/features.py), sama untuk kedua model:

- `roll_mean_1h`, `roll_std_1h` — rolling 1 jam (12 titik)
- `roll_mean_6h`, `roll_std_6h` — rolling 6 jam (72 titik)
- `diff_1`, `diff_12` — laju perubahan 5 menit dan 1 jam
- `hour_sin`, `hour_cos` — encoding waktu siklik

## Model

### Isolation Forest (baseline)

`IsolationForest(n_estimators=100, max_samples="auto", contamination="auto", random_state=42)` pada seluruh 8 fitur; skor anomali = `-score_samples`; threshold = persentil ke-99,5 skor training normal.

### LSTM Autoencoder (utama)

Encoder `LSTM(32) → LSTM(16)`, `RepeatVector(24)`, decoder `LSTM(16) → LSTM(32)`, output `TimeDistributed(Dense(8))` — merekonstruksi jendela 24×8. Adam lr 0,001, loss MAE, early stopping patience 5 dengan bobot terbaik dipulihkan, maksimum 50 epoch. Validasi memakai 10% sequence terakhir yang terpisah **kronologis dengan gap 23 sequence** agar tidak tumpang-tindih dengan training (lihat `chrono_split_with_gap` di [src/lstm_eval.py](src/lstm_eval.py)). Threshold = `mean + 3×std` MAE pada seluruh sequence normal sebelum split.

### Aturan alert bersama

`WARNING` hanya aktif setelah skor melewati threshold selama **3 titik berturut-turut** (15 menit) — satu lonjakan sensor tidak cukup. Log mencatat **satu baris per episode** (`NORMAL → WARNING`), bukan per titik. Logika ini hidup sekali di [src/evaluate.py](src/evaluate.py) dan dipakai ulang oleh kedua notebook agar perbandingan adil.

## Hasil evaluasi

Metrik berbasis jendela waktu (accuracy sengaja tidak dipakai — kelas anomali terlalu langka sehingga accuracy selalu terlihat tinggi):

| Model | Window-Level Recall | Lead Time Rata-rata | False Alarm Rate |
|---|---|---|---:|
| Isolation Forest (baseline) | 75,0% (3/4) | −4j31m | 0,5281% |
| LSTM Autoencoder | 75,0% (3/4) | +23j06m | 7,2144% |

Target PRD: baseline recall ≥ 75% & FAR < 3% **terpenuhi**; LSTM recall 100%, FAR < 1,5%, lead time ≥ 2 jam **belum terpenuhi**. Lead time dihitung terhadap **proxy puncak suhu** (timestamp nilai tertinggi di dalam window) — rentang NAB tidak menyediakan waktu kegagalan fisik. Keduanya gagal menangkap insiden 4; FAR LSTM yang tinggi disebabkan pergeseran distribusi suhu normal dari periode train yang hanya ±7 hari. Diagnosis lengkap: [docs/diagnosis_far_lstm.md](docs/diagnosis_far_lstm.md). Tabel komparasi juga tersedia sebagai cell terakhir di [notebooks/03_lstm_autoencoder.ipynb](notebooks/03_lstm_autoencoder.ipynb).

## Struktur repo

```
data/
  raw/          # CSV mentah + combined_windows.json (sumber NAB)
  processed/    # dataset berlabel EDA, skor & tabel diagnosis
models/         # scaler.pkl, iforest.pkl, lstm_ae.keras, config.json
notebooks/      # 01_eda.ipynb, 02_baseline_iforest.ipynb, 03_lstm_autoencoder.ipynb
src/            # features.py, evaluate.py, lstm_eval.py
app/            # dashboard.py — Streamlit, hanya memuat artifact
docs/           # diagnosis_far_lstm.md
tests/          # test_features.py, test_evaluate.py, test_lstm_eval.py
product_requirements_document_thermoguard.md  # PRD (sumber kebenaran)
requirements.txt
```

## Menjalankan

Persyaratan: Python 3.11+ (terverifikasi di 3.13.9), CPU saja — tidak ada GPU yang dibutuhkan.

```bash
pip install -r requirements.txt

# 1) EDA
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb

# 2) Baseline Isolation Forest -> models/scaler.pkl, models/iforest.pkl, config.json (bagian iforest)
jupyter nbconvert --to notebook --execute --inplace notebooks/02_baseline_iforest.ipynb

# 3) LSTM Autoencoder -> models/lstm_ae.keras, config.json (bagian lstm)
jupyter nbconvert --to notebook --execute --inplace notebooks/03_lstm_autoencoder.ipynb

# 4) Unit test (28 test)
python -m unittest discover -s tests

# 5) Dashboard — hanya memuat artifact, tidak pernah melatih ulang
streamlit run app/dashboard.py
```

Dashboard menyediakan: pilihan model (LSTM default), rentang tanggal, replay play/pause dengan jeda per titik, status `NORMAL`/`WARNING` besar, grafik suhu dengan penanda warning, grafik skor vs garis threshold, dan tabel log peringatan per episode (timestamp, suhu, skor, selisih terhadap threshold).

## Milestone

| Milestone | Isi | Status |
|---|---|---|
| M1 | Scaffold repo, pemetaan label JSON, EDA | ✅ |
| M2 | Pipeline fitur anti-leakage + baseline Isolation Forest + artifact | ✅ |
| M3 | LSTM Autoencoder + tabel komparasi metrik | ✅ (target LSTM di PRD belum tercapai — lihat diagnosis) |
| M4 | Dashboard Streamlit + dokumentasi rilis | ✅ |

## Keterbatasan

- **Lead time berbasis proxy.** Acuan “puncak kegagalan” adalah timestamp suhu tertinggi di dalam window insiden, bukan waktu kerusakan fisik terukur.
- **Peringatan sebelum window = false alarm.** Mengikuti definisi FAR PRD, warning yang muncul sebelum awal window terhitung positif palsu, meskipun secara operasional itu justru peringatan dini yang diinginkan.
- **Train hanya ±7 hari.** Model belum melihat variasi mingguan/akhir pekan penuh; rezim suhu normal di luar periode itu dapat memicu false alarm (terutama LSTM) atau menyembunyikan anomali (insiden 4).
- **Versi pustaka.** Artifact Isolation Forest dibuat dengan scikit-learn 1.7.2; memuatnya dengan versi lain dapat memunculkan peringatan ketidakcocokan.
- **Di luar ruang lingkup:** koneksi sensor IoT fisik/MQTT, automated retraining, dan prediksi sisa umur pakai (RUL).
