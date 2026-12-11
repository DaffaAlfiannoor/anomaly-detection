"""Helper evaluasi bersama: persistence, evaluasi window, artifact.

Fungsi ini juga dipakai notebook langsung agar satu aturan alert dipakai lintas model.
"""
import json
from pathlib import Path

import pandas as pd

from .features import SPLIT

WINDOW_KEY = "realKnownCause/machine_temperature_system_failure.csv"
LEAD_TIME_ANCHOR = "max_value_in_window"


def load_windows(json_path):
    """Rentang insiden NAB, batas inklusif, sebagai list (start, end)."""
    with open(json_path) as f:
        return [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in json.load(f)[WINDOW_KEY]]


def warning_active(score, threshold, points=3):
    """True mulai exceedance ke-`points`; tetap True selama skor terus di atas threshold."""
    return (score > threshold).astype(int).rolling(points).sum().ge(points)


def alert_episodes(active):
    """Satu baris per episode warning berurutan, bukan per titik."""
    group = (active != active.shift(fill_value=False)).cumsum()
    rows = []
    for _, run in active[active].groupby(group[active]):
        rows.append({
            "alert_start": run.index[0],
            "alert_end": run.index[-1],
            "n_points": len(run),
        })
    return pd.DataFrame(rows, columns=["alert_start", "alert_end", "n_points"])


def lead_time(episodes, window_start, window_end, value, window_peak=LEAD_TIME_ANCHOR):
    """Timestamp puncak suhu dan selisih ke warning pertama yang masih aktif di window.

    Konvensi tanda: positif bila warning muncul sebelum puncak suhu,
    negatif bila warning muncul setelah puncak suhu.
    Episode yang mulai sebelum window_start tetapi berlanjut masuk ke dalam
    window dihitung terdeteksi; waktu mulai efektifnya dianggap window_start.
    """
    if window_peak != "max_value_in_window":
        raise ValueError(f"anchor lead time tidak dikenal: {window_peak}")
    values = value[(value.index >= window_start) & (value.index <= window_end)]
    peak_ts = values.idxmax()
    ends = episodes["alert_end"] if "alert_end" in episodes else episodes["alert_start"]
    overlapping = episodes[
        (episodes["alert_start"] <= window_end) & (ends >= window_start)
    ]
    if len(overlapping):
        first = overlapping.iloc[0]["alert_start"]
        if first < window_start:
            first = window_start
        return peak_ts, peak_ts - first
    return peak_ts, None


def score_windows(score, threshold, points, windows, value=None, window_peak=LEAD_TIME_ANCHOR):
    """Skor -> pasangan (warning_active, episodes, lead time per window, recall, FAR)."""
    active = warning_active(score, threshold, points)
    episodes = alert_episodes(active)
    if value is None:
        value = score  # fallback: tanpa suhu mentah, puncak dinilai dari skor
    anomalies = pd.Series(False, index=score.index)
    rows = []
    for i, (start, end) in enumerate(windows, 1):
        anomalies |= (score.index >= start) & (score.index <= end)
        peak, lead = lead_time(episodes, start, end, value, window_peak)
        n = int(((episodes["alert_start"] <= end) & (episodes["alert_end"] >= start)).sum())
        rows.append({
            "insiden": i,
            "mulai": start,
            "selesai": end,
            "n_alert": n,
            "peak_temperature": peak,
            "lead_time": lead,
        })
    table = pd.DataFrame(rows)
    recall = (table["n_alert"] > 0).mean()
    far = active[~anomalies].sum() / (~anomalies).sum()
    return active, episodes, table, recall, far


def merge_config(models_dir, model, updates, split=SPLIT):
    """Gabungkan artifact per model ke config bersama tanpa menimpa bagian model lain.

    Layout: {split_timestamp, iforest: {...}, lstm: {...}}
    """
    path = Path(models_dir) / "config.json"
    config = json.loads(path.read_text()) if path.exists() else {}
    config["split_timestamp"] = split.isoformat()
    config.setdefault(model, {}).update(updates)
    path.write_text(json.dumps(config, indent=2))
    return config
