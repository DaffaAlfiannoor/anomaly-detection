"""Helper evaluasi LSTM Autoencoder: MAE per sequence dan threshold PRD."""
import numpy as np


def mae_per_sequence(x, recon):
    """MAE per sequence: rata-rata |x - recon| atas semua langkah waktu dan fitur."""
    x = np.asarray(x, dtype=float)
    recon = np.asarray(recon, dtype=float)
    return np.abs(x - recon).mean(axis=(1, 2))


def lstm_threshold(train_mae):
    """Threshold PRD: mean + 3*std MAE training normal. Gagal keras bila kosong."""
    train_mae = np.asarray(train_mae, dtype=float)
    if train_mae.size == 0:
        raise ValueError("train_mae kosong, threshold tidak bisa dihitung")
    return float(train_mae.mean() + 3 * train_mae.std())


def chrono_split_with_gap(seqs, seq_len, val_fraction=0.10):
    """90% pertama -> latih; buang seq_len-1 sequence; 10% terakhir -> validasi."""
    n = len(seqs)
    n_val = int(n * val_fraction)
    cut = n - n_val - (seq_len - 1)
    if cut <= 0 or n_val <= 0:
        raise ValueError("sequence terlalu sedikit untuk split kronologis")
    return seqs[:cut], seqs[cut + (seq_len - 1):]
