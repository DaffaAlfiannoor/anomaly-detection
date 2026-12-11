"""Feature engineering ThermoGuard.

Anti-leakage: scaler dan setiap threshold hanya boleh memakai data sebelum
SPLIT. Sequence train berhenti sebelum SPLIT; sequence test boleh memakai 23
titik pre-split sebagai konteks awal.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SPLIT = pd.Timestamp("2013-12-10 00:00:00")
STEPS_PER_HOUR = 12  # cadence 5 menit
SEQ_LEN = 24  # 2 jam, sesuai PRD
FEATURE_COLS = [
    "roll_mean_1h",
    "roll_std_1h",
    "roll_mean_6h",
    "roll_std_6h",
    "diff_1",
    "diff_12",
    "hour_sin",
    "hour_cos",
]
DEFAULT_CSV = Path(__file__).resolve().parents[1] / "data" / "raw" / "machine_temperature_system_failure.csv"


def load_series(csv_path=DEFAULT_CSV):
    """Baca CSV, buang timestamp duplikat (keep='first'), dan pastikan grid 5 menit penuh."""
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df = df.drop_duplicates("timestamp", keep="first").sort_values("timestamp").reset_index(drop=True)
    assert not df["value"].isna().any(), "Terdapat nilai sensor kosong (NaN) pada kolom value"
    gaps = df["timestamp"].diff().dropna()
    assert (gaps == pd.Timedelta("5min")).all(), "grid timestamp tidak genap 5 menit"
    return df


def add_features(df):
    """Tambahkan fitur PRD; semua rolling window trailing (causal)."""
    out = df.copy()
    v = out["value"]
    out["roll_mean_1h"] = v.rolling(STEPS_PER_HOUR).mean()
    out["roll_std_1h"] = v.rolling(STEPS_PER_HOUR).std()
    out["roll_mean_6h"] = v.rolling(6 * STEPS_PER_HOUR).mean()
    out["roll_std_6h"] = v.rolling(6 * STEPS_PER_HOUR).std()
    out["diff_1"] = v.diff(1)
    out["diff_12"] = v.diff(12)
    hour = out["timestamp"].dt.hour + out["timestamp"].dt.minute / 60
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return out


def make_sequences(X, seq_len=SEQ_LEN):
    """Ubah matriks (n, fitur) menjadi (n - seq_len + 1, seq_len, fitur)."""
    idx = np.arange(len(X) - seq_len + 1)[:, None] + np.arange(seq_len)
    return X[idx]


def build_datasets(csv_path=DEFAULT_CSV, split=SPLIT, seq_len=SEQ_LEN):
    """Bangun tabel berfitur dan sequence LSTM untuk train/test tanpa leakage."""
    df = load_series(csv_path)
    feats = add_features(df)
    # Baris awal belum punya window penuh; dibuang, bukan diisi nilai palsu.
    feats = feats.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    assert feats["timestamp"].is_monotonic_increasing
    assert not feats[FEATURE_COLS].isna().any().any(), "masih ada NaN di fitur"

    train_mask = feats["timestamp"] < split
    scaler = StandardScaler().fit(feats.loc[train_mask, FEATURE_COLS])
    X = scaler.transform(feats[FEATURE_COLS])
    assert np.isfinite(X).all(), "fitur hasil scaling tidak finite"

    tab = pd.DataFrame(X, columns=FEATURE_COLS)
    tab.insert(0, "timestamp", feats["timestamp"])
    tab_train = tab.loc[train_mask].reset_index(drop=True)
    tab_test = tab.loc[~train_mask].reset_index(drop=True)

    seqs = make_sequences(X, seq_len)
    end_ts = pd.DatetimeIndex(feats["timestamp"].to_numpy()[seq_len - 1:])
    # Sequence test pertama memuat 23 baris pre-split sebagai konteks historis;
    # batas train/test ditentukan oleh timestamp akhir tiap sequence.
    seq_train_mask = end_ts < split

    assert list(tab_train.columns) == list(tab_test.columns), "kolom train dan test berbeda"
    assert tab_train["timestamp"].max() < split, "ada baris train setelah batas leakage"
    assert (end_ts[seq_train_mask] < split).all(), "sequence train memakai data test"

    return {
        "scaler": scaler,
        "feature_cols": FEATURE_COLS,
        "tab_train": tab_train,
        "tab_test": tab_test,
        "seq_train": seqs[seq_train_mask],
        "seq_test": seqs[~seq_train_mask],
        "t_seq_train": end_ts[seq_train_mask],
        "t_seq_test": end_ts[~seq_train_mask],
    }


if __name__ == "__main__":
    ds = build_datasets()
    print("tab_train:", ds["tab_train"].shape, "| tab_test:", ds["tab_test"].shape)
    print("seq_train:", ds["seq_train"].shape, "| seq_test:", ds["seq_test"].shape)
    print("batas train terakhir:", ds["tab_train"]["timestamp"].max())
    print("test pertama:", ds["tab_test"]["timestamp"].min())

    raw = load_series()
    f = add_features(raw)
    assert np.isclose(f["roll_mean_1h"].iloc[11], raw["value"].iloc[:12].mean())
    assert np.isclose(f["diff_12"].iloc[12], raw["value"].iloc[12] - raw["value"].iloc[0])
    print("causal rolling: OK")
