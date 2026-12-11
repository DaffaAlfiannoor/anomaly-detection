# ThermoGuard

Sistem deteksi anomali suhu mesin (*predictive maintenance*) berbasis semi-supervised learning. Model dilatih hanya pada kondisi operasi normal, lalu memberi peringatan dini saat perilaku suhu menyimpang.

- **Dataset:** NAB `realKnownCause/machine_temperature_system_failure.csv` — suhu mesin interval 5 menit, 22.695 baris (2013-12-02 → 2014-02-19).
- **Label:** `data/raw/combined_windows.json` — 4 jendela insiden dari NAB.
- **Model:** Isolation Forest (baseline) dan LSTM Autoencoder (utama).
- **Aplikasi:** dashboard simulasi Streamlit.

## Struktur

```
data/
  raw/          # CSV mentah + combined_windows.json
  processed/    # dataset berlabel hasil EDA
models/         # artefak terlatih (Milestone 2-3)
notebooks/      # 01_eda.ipynb, dst.
src/            # features.py, evaluate.py, lstm_eval.py
app/            # dashboard.py (Milestone 4)
docs/           # diagnosis FAR LSTM
tests/          # unit test fitur & evaluasi
```

## Milestone

- [x] **M1** — repositori siap, dataset berlabel JSON terpetakan, laporan EDA (`notebooks/01_eda.ipynb`)
- [x] **M2** — pipeline fitur anti-leakage + baseline Isolation Forest
- [x] **M3** — LSTM Autoencoder + tabel komparasi metrik
- [x] **M4** — dashboard Streamlit + dokumentasi rilis

## Menjalankan EDA

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

## Menjalankan model

```bash
# Baseline (M2)
jupyter nbconvert --to notebook --execute --inplace notebooks/02_baseline_iforest.ipynb

# LSTM Autoencoder (M3) — butuh tensorflow, lihat requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/03_lstm_autoencoder.ipynb

# Unit test
python -m unittest discover -s tests
```

## Menjalankan dashboard (M4)

```bash
streamlit run app/dashboard.py
```

Dashboard hanya memuat artifact dari `models/` (tidak pernah melatih ulang):
pilihan model LSTM/Isolation Forest, rentang tanggal, replay play/pause dengan
jeda per titik, grafik suhu + penanda warning, grafik skor + garis threshold,
dan tabel log peringatan per episode.

## Hasil evaluasi (artifact tersimpan)

Dihitung dengan `src.evaluate.score_windows` yang sama untuk kedua model
(persistence 3 titik, anchor lead time = puncak suhu di dalam window).
Tabel komparasi lengkap ada di cell 16 [notebooks/03_lstm_autoencoder.ipynb](notebooks/03_lstm_autoencoder.ipynb)
dan di [docs/diagnosis_far_lstm.md](docs/diagnosis_far_lstm.md).

| Model | Window-Level Recall | Lead Time Rata-rata | False Alarm Rate |
|---|---|---|---:|
| Isolation Forest (baseline) | 75,0% (3/4) | −4j31m | 0,5281% |
| LSTM Autoencoder | 75,0% (3/4) | +23j06m | 7,2144% |

Target PRD: baseline recall ≥ 75% & FAR < 3% **terpenuhi**; LSTM recall 100%,
FAR < 1,5%, lead time ≥ 2 jam **belum terpenuhi**. Penyebabnya (pergeseran
distribusi suhu normal dari periode train ±7 hari) didokumentasikan di
[docs/diagnosis_far_lstm.md](docs/diagnosis_far_lstm.md).

## Keterbatasan

- Lead time diukur terhadap **proxy puncak suhu** (`max_value_in_window`),
  bukan waktu kegagalan fisik yang terverifikasi — rentang NAB tidak
  menyediakan timestamp kegagalan.
- Peringatan yang muncul **sebelum awal window insiden** tetap terhitung
  false alarm mengikuti definisi FAR PRD.
- Periode training normal hanya ±7 hari, sehingga kedua model rentan terhadap
  pergeseran rezim suhu normal (lihat diagnosis FAR di atas).
- Artifact Isolation Forest dibuat dengan scikit-learn 1.7.2; membuka model
  dengan versi lain dapat menghasilkan peringatan ketidakcocokan versi.
