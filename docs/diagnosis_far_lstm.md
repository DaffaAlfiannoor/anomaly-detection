# Diagnosis FAR Tinggi LSTM Autoencoder (M3)

**Tanggal:** 2026-12-11
**Model:** `models/lstm_ae.keras` (threshold 0,7274 = mean + 3σ MAE train)
**Metode:** skor dihitung ulang dari artifact tersimpan, tanpa training ulang. Skor lengkap di `data/processed/lstm_test_scores.pkl`, daftar episode false di `data/processed/lstm_false_episodes.csv`.

## Ringkasan

FAR LSTM adalah **7,21%** (1.325 dari 18.366 titik normal), jauh di atas target PRD < 1,5% dan jauh di atas baseline Isolation Forest (0,53%). Diagnosis menunjukkan akar masalahnya bukan bug metrik, bukan kesalahan hitung threshold, dan bukan persistence — melainkan **pergeseran distribusi suhu normal di luar periode training yang sangat pendek (~7 hari)**.

## 1. Dari mana false alarm berasal

- 2.404 sequence test melewati threshold mentah; setelah persistence 3 titik, tersisa 1.325 titik warning di luar window insiden.
- Dari 44 episode warning, **35 episode murni false** (tidak menyentuh window insiden mana pun) menyumbang **1.270 titik (96%)** dari seluruh false alarm.
- Episode false terpanjang:

| Mulai | Selesai | Titik |
|---|---|---:|
| 2014-02-03 05:50 | 2014-02-03 19:05 | 160 |
| 2013-12-10 09:15 | 2013-12-10 19:40 | 126 |
| 2014-01-24 09:35 | 2014-01-24 17:55 | 101 |
| 2014-01-16 09:45 | 2014-01-16 15:30 | 70 |
| 2014-01-12 08:40 | 2014-01-12 13:35 | 60 |

- Hari pertama test (2013-12-10) memiliki FAR harian **66%** — hampir seluruh hari berstatus warning pada hari bersih pertama setelah split.

## 2. FAR per minggu

| Minggu mulai | Titik FA | FAR |
|---|---:|---:|
| 2013-12-09 | 199 | 11,5% |
| 2013-12-16 | 21 | 1,0% |
| 2013-12-23 | 200 | 9,9% |
| 2013-12-30 | 93 | 4,6% |
| 2014-01-06 | 64 | 3,2% |
| 2014-01-13 | 116 | 5,8% |
| 2014-01-20 | 125 | 6,2% |
| 2014-01-27 | 97 | 4,8% |
| 2014-02-03 | 345 | 17,1% |
| 2014-02-10 | 65 | 3,2% |
| 2014-02-17 | 0 | 0,0% |

Pola ini tidak monoton: turun tajam di minggu kedua, lalu naik lagi. Jadi masalahnya bukan sekadar “model buruk di awal lalu membaik”.

## 3. Akar masalah: distribusi suhu normal bergeser jauh dari train

Model hanya pernah melihat ±7 hari pertama (sebelum `2013-12-10 00:00:00`). Suhu normal di luar periode itu berayun jauh di luar yang pernah dilihat:

| Blok waktu | Suhu rata-rata | Std | Min | Max |
|---|---:|---:|---:|---:|
| Periode train (2013-12-02 s.d. 09) | 80,1 | 8,8 | 52,7 | 94,4 |
| Episode false 2013-12-10 | 51,7 | 2,0 | 48,4 | 55,8 |
| Episode false 2014-02-03 | 75,0 | 23,8 | 43,9 | 101,5 |
| Episode false 2014-01-24 | 73,0 | 12,1 | 51,3 | 86,3 |
| Periode tenang 2013-12-12 s.d. 14 | 96,8 | 4,0 | 86,1 | 104,0 |

MAE rekonstruksi berkorelasi **0,51** dengan penyimpangan absolut suhu dari median train: semakin jauh level suhu normal bergeser dari periode train, semakin besar error — terlepas dari apakah itu anomali sungguhan atau rezim operasi lain yang sah. Error per fitur pada sequence yang salah alarm membengkak di semua fitur rolling (`roll_std_6h` 1,67; `roll_mean_6h` 1,58; `roll_mean_1h` 1,35), bukan satu fitur rusak — pola keseluruhan tidak dikenali sebagai “normal” oleh model.

## 4. Hubungan dengan insiden yang tak terdeteksi (insiden 4)

| Window insiden | Suhu rata-rata (24 jam sebelumnya) | Suhu rata-rata (di dalam window) | MAE 24 jam sebelumnya | MAE di window | Fraksi > threshold |
|---|---:|---:|---:|---:|---:|
| 1 | 98,7 | 72,9 | 0,490 | 1,159 | 0,66 |
| 2 | 83,9 | 64,7 | 0,255 | 0,619 | 0,24 |
| 3 | 85,9 | 39,5 | 0,553 | 1,420 | 0,86 |
| 4 | 95,8 | 91,6 | 0,429 | 0,314 | 0,00 |

Insiden 4 secara suhu nyaris tidak berbeda dari hari normal sebelumnya (selisih hanya −4,2), dan MAE-nya justru *lebih rendah* di dalam window daripada sehari sebelumnya. Kegagalan mendeteksi insiden 4 dan banjirnya false alarm adalah dua gejala penyakit yang sama: **model beroperasi di luar wilayah data training-nya**, sehingga ia menghukum pergeseran level normal sebagai anomali sekaligus melewatkan anomali yang berada di dalam zona “normal” yang pernah ia pelajari.

## 5. Yang bukan penyebabnya

- **Bukan bug metrik.** Tanda `lead_time` sudah diperbaiki dan terverifikasi test; recall/FAR dihitung dari helper yang sama dengan baseline.
- **Bukan kesalahan hitung threshold.** 0,7274 memang `mean + 3σ` dari MAE seluruh sequence normal sebelum split (45 dari 1.955 sequence train melewatinya, sesuai ekspektasi statistik).
- **Bukan persistence.** Persistence hanya menyaring 2.404 exceedance menjadi 1.325 titik false — masalahnya ada di skor mentahnya.

## 6. Rekomendasi

1. **Jangan menekan threshold.** Itu menukar false alarm dengan insiden yang makin tak terlihat, dan melanggar protokol (threshold hanya dari train).
2. **Jangan menambah data train dari periode test.** Itu leakage; scaler dan threshold wajib tetap berasal dari data sebelum `2013-12-10 00:00:00`.
3. **Opsi perubahan representasi (eksperimen terpisah, perlu keputusan eksplisit):** fitur level (`roll_mean_*`) membuat model menghukum pergeseran level normal. Mengurangi ketergantungan pada level absolut dapat menurunkan FAR, tetapi berisiko menghilangkan sinyal yang menangkap insiden 1–3 — harus diuji sebagai eksperimen terpisah, bukan menimpa artifact saat ini.
4. **Dokumentasikan apa adanya:** LSTM saat ini recall 75% dengan FAR 7,21%; baseline Isolation Forest lebih baik di FAR (0,53%) dengan recall yang sama. Untuk dashboard M4, ini berarti LSTM akan jauh lebih berisik daripada baseline.

## 7. Artefak diagnosis

- `data/processed/lstm_test_scores.pkl` — skor MAE seluruh sequence test (20.634 titik).
- `data/processed/lstm_false_episodes.csv` — 35 episode warning murni false.
- Model dan konfigurasi tidak diubah oleh diagnosis ini.

## 8. Tabel komparasi baseline vs LSTM

Dihitung dari artifact tersimpan (`models/iforest.pkl`, `models/lstm_ae.keras`),
dievaluasi dengan `src.evaluate.score_windows` yang sama (persistence 3, anchor `max_value_in_window`).

| Model | Window-Level Recall | Lead Time Rata-rata | Lead Time Minimum | False Alarm Rate |
|---|---|---|---|---:|
| Isolation Forest (baseline) | 75,0% (3/4) | −4j31m | −20j20m | 0,5281% |
| LSTM Autoencoder | 75,0% (3/4) | 23j06m | −0j55m | 7,2144% |

Target PRD: baseline recall ≥ 75% dan FAR < 3% (**terpenuhi**); LSTM recall 100%,
FAR < 1,5%, lead time ≥ 2 jam (**belum terpenuhi**).

Detail per insiden (lead time negatif = warning setelah puncak suhu):

| Insiden | Window | Lead time IF | Lead time LSTM | Episode IF | Episode LSTM |
|---|---|---|---:|---:|---:|
| 1 | 2013-12-15 .. 17 | −3j40m | −0j55m | 1 | 3 |
| 2 | 2014-01-27 .. 29 | +5j05m | +30j05m | 1 | 5 |
| 3 | 2014-02-07 .. 09 | +1j40m | +40j10m | 1 | 1 |
| 4 | 2014-02-17 .. 19 | N/A (tak terdeteksi) | N/A (tak terdeteksi) | 0 | 0 |

Interpretasi: LSTM memberi lead time lebih dini pada insiden 2 dan 3, tetapi membayarnya
dengan FAR 13× lebih tinggi dan lead time insiden 1 yang jauh lebih buruk. Keduanya gagal di
insiden 4. Secara keseluruhan, baseline Isolation Forest saat ini adalah model yang lebih baik
untuk dipakai operator; LSTM belum memenuhi kriteria PRD-nya.

Data mentah: `data/processed/comparison_baseline_vs_lstm.csv` dan
`data/processed/comparison_per_incident.csv`.
