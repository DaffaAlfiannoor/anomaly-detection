"""ThermoGuard dashboard — replay stream suhu test dari artifact tersimpan.

Tidak pernah melatih ulang model. Skor dihitung dari artifact `models/`
dan konfigurasi per model di `models/config.json`, dengan helper yang sama
persis dengan notebook M2/M3 (`src.evaluate`, `src.lstm_eval`).

Jalankan: streamlit run app/dashboard.py

Desain (skill frontend-design): grafit ruang kontrol #171A1E, permukaan
#21252B, teks #E8EAE9, NORMAL #3FB27F, WARNING #E4572E, skor #6EC1D8.
Satu elemen berani — kata status besar yang terbaca dari seberang ruangan
beserta angka suhu/skor — sisanya tenang. Tanpa kartu identik, gradasi,
atau label dekoratif.
"""

import json
import sys
import time
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

# Izinkan Altair merender seluruh seri uji (~20.634 titik) tanpa batas 5.000 baris
alt.data_transformers.disable_max_rows()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import build_datasets, load_series  # noqa: E402
from src.evaluate import load_windows, score_windows, warning_active  # noqa: E402
from src.lstm_eval import mae_per_sequence  # noqa: E402

st.set_page_config(page_title="ThermoGuard", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: #171A1E; color: #E8EAE9; }
    section[data-testid="stSidebar"] { background: #1C2026; }
    .block-container { padding-top: 2.2rem; }
    h1 { font-weight: 700; letter-spacing: -0.01em; }
    h3 { font-weight: 600; }
    .status-word { font-size: 3.4rem; font-weight: 700; line-height: 1; letter-spacing: -0.02em; }
    .metric-num  { font-size: 2.1rem; font-weight: 700; line-height: 1.1; }
    .metric-lab  { color: #9AA3AD; font-size: 0.85rem; }
    .chart-legend { color: #9AA3AD; font-size: 0.82rem; margin-bottom: 0.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("ThermoGuard — monitoring suhu mesin")
st.caption("Simulasi replay stream suhu test dari artifact `models/`. Dashboard tidak pernah melatih ulang model.")


# ---------------------------------------------------------------- artifact
@st.cache_resource(show_spinner="Memuat konfigurasi...")
def load_config():
    return json.loads((ROOT / "models" / "config.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Memuat dataset...")
def load_base():
    ds = build_datasets()
    raw = load_series().set_index("timestamp")["value"]
    windows = load_windows(ROOT / "data" / "raw" / "combined_windows.json")
    return ds, raw, windows


@st.cache_data(show_spinner="Menghitung skor Isolation Forest...")
def iforest_scores(_ds):
    cfg = load_config()["iforest"]
    model = joblib.load(ROOT / "models" / "iforest.pkl")
    x = _ds["tab_test"][cfg["feature_cols"]].to_numpy()
    return (
        pd.Series(-model.score_samples(x), index=_ds["tab_test"]["timestamp"], name="iforest_score"),
        float(cfg["iforest_threshold"]),
    )


@st.cache_data(show_spinner="Menghitung skor LSTM (CPU)...")
def lstm_scores(_ds):
    import tensorflow as tf

    cfg = load_config()["lstm"]
    model = tf.keras.models.load_model(ROOT / "models" / "lstm_ae.keras")
    seqs = _ds["seq_test"]
    mae = mae_per_sequence(seqs, model.predict(seqs, batch_size=256, verbose=0))
    return pd.Series(mae, index=_ds["t_seq_test"], name="reconstruction_mae"), float(cfg["lstm_threshold"])


config = load_config()
ds, raw, windows = load_base()

# ---------------------------------------------------------------- kontrol
st.sidebar.header("Kontrol simulasi")
model_label = st.sidebar.radio("Model", ["LSTM Autoencoder (utama)", "Isolation Forest (baseline)"])
use_lstm = model_label.startswith("LSTM")

scores, threshold = lstm_scores(ds) if use_lstm else iforest_scores(ds)
cfg = config["lstm" if use_lstm else "iforest"]
persistence = int(cfg["persistence_points"])
temperature = raw.reindex(scores.index)

t_min, t_max = scores.index.min(), scores.index.max()
date_sel = st.sidebar.date_input(
    "Rentang tanggal",
    value=(t_min.date(), t_max.date()),
    min_value=t_min.date(),
    max_value=t_max.date(),
)
if isinstance(date_sel, tuple) and len(date_sel) == 2:
    start_date, end_date = date_sel
else:
    start_date = end_date = date_sel[0] if isinstance(date_sel, tuple) else date_sel

mask = (scores.index >= pd.Timestamp(start_date)) & (
    scores.index < pd.Timestamp(end_date) + pd.Timedelta(days=1)
)
scores_r = scores[mask]
temp_r = temperature[mask]
if len(scores_r) < 1:
    st.warning("Rentang tanggal kosong. Pilih rentang yang lebih luas.")
    st.stop()

# Reset posisi ke akhir rentang saat filter tanggal berubah agar grafik langsung penuh
range_key = (start_date, end_date)
if st.session_state.get("range_key") != range_key:
    st.session_state["range_key"] = range_key
    st.session_state["pos"] = len(scores_r) - 1
    st.session_state["playing"] = False

if "playing" not in st.session_state:
    st.session_state["playing"] = False
if "pos" not in st.session_state:
    st.session_state["pos"] = len(scores_r) - 1

interval = st.sidebar.slider("Jeda antar titik (detik)", 0.0, 2.0, 0.10, step=0.05)

col_btn1, col_btn2 = st.sidebar.columns(2)
with col_btn1:
    if st.button("Mulai / jeda", type="primary", use_container_width=True):
        if not st.session_state["playing"] and st.session_state["pos"] >= len(scores_r) - 1:
            st.session_state["pos"] = 0
        st.session_state["playing"] = not st.session_state["playing"]
with col_btn2:
    if st.button("Ulang awal", use_container_width=True):
        st.session_state["pos"] = 0
        st.session_state["playing"] = False

# Scrubber timeline manual untuk melompat ke titik waktu tertentu
pos = min(int(st.session_state["pos"]), len(scores_r) - 1)
scrub_pos = st.sidebar.slider(
    "Posisi stream",
    min_value=0,
    max_value=max(len(scores_r) - 1, 1),
    value=pos,
    disabled=len(scores_r) <= 1,
)
if scrub_pos != pos:
    st.session_state["pos"] = scrub_pos
    pos = scrub_pos

view_mode = st.sidebar.radio(
    "Tampilan sumbu waktu",
    ["Seluruh rentang terpilih", "Fokus ±12 jam sekitar kursor"],
)

# Lompat cepat ke masing-masing window insiden ground-truth (bila masuk rentang tanggal)
st.sidebar.caption("Lompat ke window insiden:")
inc_cols = st.sidebar.columns(2)
for idx, (w_start, w_end) in enumerate(windows, start=1):
    in_range = (scores_r.index >= w_start) & (scores_r.index <= w_end)
    with inc_cols[(idx - 1) % 2]:
        if st.button(f"Insiden {idx}", key=f"jump_inc_{idx}", disabled=not in_range.any(), use_container_width=True):
            target_idx = int(in_range.argmax())
            # Posisikan beberapa jam setelah awal window agar kurva & alert terlihat
            st.session_state["pos"] = min(target_idx + 48, len(scores_r) - 1)
            st.session_state["playing"] = False
            st.rerun()

# ---------------------------------------------------------------- replay & state
active = warning_active(scores_r, threshold, persistence)

# Potong data stream hingga posisi kursor saat ini agar grafik tumbuh bertahap
scores_stream = scores_r.iloc[: pos + 1]
temp_stream = temp_r.iloc[: pos + 1]
active_stream = active.iloc[: pos + 1]

cur_ts = scores_stream.index[-1]
cur_temp = float(temp_stream.iloc[-1])
cur_score = float(scores_stream.iloc[-1])
cur_active = bool(active_stream.iloc[-1])

# Status besar — elemen yang terbaca dari seberang ruangan.
status = "WARNING" if cur_active else "NORMAL"
status_color = "#E4572E" if status == "WARNING" else "#3FB27F"
c1, c2, c3, c4 = st.columns([2.2, 1.2, 1.4, 1.6])
with c1:
    st.markdown(f"<div class='status-word' style='color:{status_color}'>{status}</div>", unsafe_allow_html=True)
    st.markdown("<div class='metric-lab'>status mesin saat ini</div>", unsafe_allow_html=True)
with c2:
    st.markdown(f"<div class='metric-num'>{cur_temp:.1f}°C</div>", unsafe_allow_html=True)
    st.markdown("<div class='metric-lab'>suhu mesin</div>", unsafe_allow_html=True)
with c3:
    st.markdown(f"<div class='metric-num'>{cur_score:.4f}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='metric-lab'>skor (threshold {threshold:.4f})</div>", unsafe_allow_html=True)
with c4:
    st.markdown(f"<div class='metric-num'>{cur_ts.strftime('%d %b %H:%M')}</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='metric-lab'>titik {pos + 1:,} / {len(scores_r):,}</div>",
        unsafe_allow_html=True,
    )

st.markdown("")


# ---------------------------------------------------------------- visualisasi dual-panel
def build_dual_panel_chart(
    scores_s: pd.Series,
    temp_s: pd.Series,
    active_s: pd.Series,
    thresh: float,
    inc_windows: list,
    x_domain: tuple,
    cursor_color: str,
) -> alt.VConcatChart:
    """Bangun dua panel grafik tersinkronisasi: Suhu Aktual & Skor Anomali."""
    x_min, x_max = x_domain
    in_view = (scores_s.index >= x_min) & (scores_s.index <= x_max)

    df_view = pd.DataFrame(
        {
            "timestamp": scores_s.index[in_view],
            "suhu": temp_s[in_view].astype(float).to_numpy(),
            "skor": scores_s[in_view].astype(float).to_numpy(),
            "status": ["WARNING" if flag else "NORMAL" for flag in active_s[in_view]],
        }
    )
    df_warn = df_view[df_view["status"] == "WARNING"]

    cursor_df = pd.DataFrame(
        {
            "timestamp": [scores_s.index[-1]],
            "suhu": [float(temp_s.iloc[-1])],
            "skor": [float(scores_s.iloc[-1])],
        }
    )
    thresh_df = pd.DataFrame({"threshold": [float(thresh)]})

    # Klip rentang window insiden ground-truth ke viewport aktif
    win_records = []
    for idx, (w_start, w_end) in enumerate(inc_windows, start=1):
        if w_end >= x_min and w_start <= x_max:
            win_records.append(
                {
                    "start": max(w_start, x_min),
                    "end": min(w_end, x_max),
                    "insiden": f"Insiden {idx}",
                }
            )
    win_df = pd.DataFrame(win_records)

    x_scale = alt.Scale(domain=[x_min, x_max])
    common_tooltip = [
        alt.Tooltip("timestamp:T", title="Waktu", format="%Y-%m-%d %H:%M"),
        alt.Tooltip("suhu:Q", title="Suhu (°C)", format=".2f"),
        alt.Tooltip("skor:Q", title="Skor", format=".4f"),
        alt.Tooltip("status:N", title="Status"),
    ]

    # --- Panel 1: Suhu mesin aktual + titik warning ---
    p1_layers = []
    if not win_df.empty:
        p1_layers.append(
            alt.Chart(win_df)
            .mark_rect(color="#E4572E", opacity=0.11)
            .encode(x=alt.X("start:T", scale=x_scale), x2="end:T")
        )

    p1_line = (
        alt.Chart(df_view)
        .mark_line(color="#E8EAE9", strokeWidth=1.4)
        .encode(
            x=alt.X("timestamp:T", scale=x_scale, axis=alt.Axis(title=None, labels=False, ticks=False)),
            y=alt.Y("suhu:Q", scale=alt.Scale(zero=False), axis=alt.Axis(title="Suhu (°C)")),
            tooltip=common_tooltip,
        )
    )
    p1_layers.append(p1_line)

    if not df_warn.empty:
        p1_layers.append(
            alt.Chart(df_warn)
            .mark_circle(color="#E4572E", size=28, opacity=0.9)
            .encode(x=alt.X("timestamp:T", scale=x_scale), y="suhu:Q", tooltip=common_tooltip)
        )

    p1_layers.append(
        alt.Chart(cursor_df)
        .mark_rule(color="#9AA3AD", strokeWidth=1, strokeDash=[3, 3])
        .encode(x=alt.X("timestamp:T", scale=x_scale))
    )
    p1_layers.append(
        alt.Chart(cursor_df)
        .mark_circle(color=cursor_color, size=75)
        .encode(x=alt.X("timestamp:T", scale=x_scale), y="suhu:Q")
    )

    panel_temp = alt.layer(*p1_layers).properties(height=230, title="Suhu mesin aktual")

    # --- Panel 2: Skor anomali vs garis threshold putus-putus ---
    p2_layers = []
    if not win_df.empty:
        p2_layers.append(
            alt.Chart(win_df)
            .mark_rect(color="#E4572E", opacity=0.11)
            .encode(x=alt.X("start:T", scale=x_scale), x2="end:T")
        )

    p2_line = (
        alt.Chart(df_view)
        .mark_line(color="#6EC1D8", strokeWidth=1.4)
        .encode(
            x=alt.X("timestamp:T", scale=x_scale, axis=alt.Axis(title="Waktu")),
            y=alt.Y("skor:Q", scale=alt.Scale(zero=False), axis=alt.Axis(title="Skor anomali")),
            tooltip=common_tooltip,
        )
    )
    p2_layers.append(p2_line)

    p2_layers.append(
        alt.Chart(thresh_df)
        .mark_rule(color="#E4572E", strokeWidth=1.5, strokeDash=[6, 4])
        .encode(y="threshold:Q")
    )

    if not df_warn.empty:
        p2_layers.append(
            alt.Chart(df_warn)
            .mark_circle(color="#E4572E", size=26, opacity=0.9)
            .encode(x=alt.X("timestamp:T", scale=x_scale), y="skor:Q", tooltip=common_tooltip)
        )

    p2_layers.append(
        alt.Chart(cursor_df)
        .mark_rule(color="#9AA3AD", strokeWidth=1, strokeDash=[3, 3])
        .encode(x=alt.X("timestamp:T", scale=x_scale))
    )
    p2_layers.append(
        alt.Chart(cursor_df)
        .mark_circle(color=cursor_color, size=75)
        .encode(x=alt.X("timestamp:T", scale=x_scale), y="skor:Q")
    )

    panel_score = alt.layer(*p2_layers).properties(height=200, title="Skor anomali terhadap threshold")

    return (
        alt.vconcat(panel_temp, panel_score, spacing=10)
        .configure(background="#21252B", padding={"left": 14, "right": 18, "top": 12, "bottom": 10})
        .configure_view(stroke="#333A44", strokeWidth=1)
        .configure_title(color="#E8EAE9", fontSize=14, fontWeight=600, anchor="start", offset=8)
        .configure_axis(
            gridColor="#2B313A",
            domainColor="#333A44",
            tickColor="#333A44",
            labelColor="#9AA3AD",
            titleColor="#9AA3AD",
            labelFontSize=11,
            titleFontSize=11,
        )
    )


if view_mode == "Fokus ±12 jam sekitar kursor":
    x_domain = (
        max(scores_r.index.min(), cur_ts - pd.Timedelta(hours=12)),
        min(scores_r.index.max(), cur_ts + pd.Timedelta(hours=12)),
    )
else:
    x_domain = (scores_r.index.min(), scores_r.index.max())

st.markdown(
    "<div class='chart-legend'>"
    "<span style='color:#E8EAE9'>━━</span> Suhu (°C) &nbsp;&nbsp;|&nbsp;&nbsp; "
    "<span style='color:#6EC1D8'>━━</span> Skor anomali &nbsp;&nbsp;|&nbsp;&nbsp; "
    "<span style='color:#E4572E'>┄┄</span> Threshold &nbsp;&nbsp;|&nbsp;&nbsp; "
    "<span style='color:#E4572E'>●</span> Warning aktif (persistence ≥ 3) &nbsp;&nbsp;|&nbsp;&nbsp; "
    "<span style='color:#E4572E'>▮</span> Window insiden ground-truth"
    "</div>",
    unsafe_allow_html=True,
)

dual_chart = build_dual_panel_chart(
    scores_stream,
    temp_stream,
    active_stream,
    threshold,
    windows,
    x_domain,
    status_color,
)
st.altair_chart(dual_chart, use_container_width=True)

# ---------------------------------------------------------------- log alert
_, alert_log, _, _, _ = score_windows(
    scores_stream, threshold, persistence, windows, value=raw, window_peak=cfg["lead_time_anchor"]
)
show = alert_log.copy()
show["suhu_mulai"] = [temperature.loc[t] if t in temperature.index else float("nan") for t in show["alert_start"]]
show["skor_mulai"] = [scores_r.loc[t] if t in scores_r.index else float("nan") for t in show["alert_start"]]
show["selisih_vs_threshold"] = show["skor_mulai"] - threshold
st.subheader(f"Log peringatan hingga waktu simulasi ({len(show)} episode)")
st.dataframe(
    show[["alert_start", "alert_end", "n_points", "suhu_mulai", "skor_mulai", "selisih_vs_threshold"]],
    use_container_width=True,
)

st.caption(
    "Threshold dan scaler hanya berasal dari periode normal sebelum "
    "2013-12-10 00:00:00 (anti-leakage). Lead time di notebook memakai proxy "
    "puncak suhu; peringatan sebelum awal window insiden tetap terhitung false alarm."
)

# ---------------------------------------------------------------- perkembangan replay
if st.session_state["playing"]:
    upto = pos + 1
    if upto < len(scores_r):
        st.session_state["pos"] = upto
        time.sleep(float(interval))
        st.rerun()
    else:
        st.session_state["playing"] = False
        st.rerun()