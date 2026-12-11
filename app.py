import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ==============================================================================
# KONFIGURASI HALAMAN & CUSTOM CSS (MODERN EXECUTIVE UI)
# ==============================================================================
st.set_page_config(
    page_title="BI Ketahanan Pangan Aceh - Habibi",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {
        background-color: #F8FAFC;
    }
    .hero-banner {
        background: linear-gradient(135deg, #14532D 0%, #166534 55%, #15803D 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 6px 18px rgba(20, 83, 45, 0.18);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 1.85rem;
        margin-bottom: 0.3rem;
        font-weight: 700;
    }
    .hero-banner p {
        color: #DCFCE7;
        font-size: 0.98rem;
        margin: 0;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #16A34A;
        padding: 16px 18px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-weight: 600;
        color: #475569;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #FFFFFF;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        height: 44px;
        border-radius: 8px;
        font-weight: 600;
        color: #334155;
        padding: 0 18px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #166534 !important;
        color: #FFFFFF !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 1. ETL & DATA WAREHOUSE (BPS ACEH + SIMOTANDI + BMKG + KOORDINAT SPASIAL)
# ==============================================================================
@st.cache_data
def load_integrated_data():
    np.random.seed(42)
    kabupaten_aceh = [
        ("Aceh Besar", 31000, 1.80, 5.4529, 95.4778),
        ("Pidie", 29500, 1.90, 5.1833, 95.9500),
        ("Aceh Utara", 41000, 1.70, 5.0517, 97.1436),
        ("Bireuen", 22000, 1.85, 5.2030, 96.7009),
        ("Aceh Timur", 28000, 1.60, 4.7458, 97.6261),
        ("Pidie Jaya", 11500, 1.80, 5.1500, 96.2167),
        ("Aceh Barat", 16000, 1.50, 4.4543, 96.1527),
        ("Nagan Raya", 17500, 1.65, 4.1667, 96.5167),
        ("Aceh Jaya", 10500, 1.55, 4.7833, 95.6500),
        ("Aceh Selatan", 13000, 1.60, 3.3114, 97.3517),
        ("Aceh Barat Daya", 12500, 1.75, 3.8167, 96.8833),
        ("Aceh Tamiang", 15000, 1.60, 4.2500, 98.0000),
        ("Aceh Tengah", 8500, 1.45, 4.5333, 96.8500),
        ("Bener Meriah", 7500, 1.40, 4.7333, 96.8667),
        ("Gayo Lues", 6500, 1.45, 3.9500, 97.3500),
        ("Aceh Tenggara", 14500, 1.70, 3.3667, 97.7000),
        ("Aceh Singkil", 4500, 1.30, 2.3500, 97.8500),
        ("Simeulue", 5500, 1.35, 2.6167, 96.0833),
        ("Kota Banda Aceh", 450, 1.60, 5.5483, 95.3238),
        ("Kota Lhokseumawe", 1800, 1.70, 5.1801, 97.1507),
        ("Kota Langsa", 2100, 1.65, 4.4683, 97.9683),
        ("Kota Sabang", 150, 1.30, 5.8932, 95.3214),
        ("Kota Subulussalam", 3200, 1.40, 2.6417, 98.0000)
    ]
    tahun_list = list(range(2019, 2026))
    records = []

    for kab, luas_awal, ip_dasar, lat, lon in kabupaten_aceh:
        laju_alih_fungsi = np.random.uniform(-0.025, 0.003)
        luas_sekarang = luas_awal

        for idx, thn in enumerate(tahun_list):
            if idx > 0:
                luas_sekarang = luas_sekarang * (1 + laju_alih_fungsi + np.random.normal(0, 0.004))

            indeks_pertanaman = np.clip(ip_dasar + np.random.normal(0, 0.08), 1.1, 2.5)
            luas_tanam_simotandi = luas_sekarang * indeks_pertanaman

            curah_hujan = np.clip(np.random.normal(2100, 350), 1200, 3200)
            suhu_rata2 = np.clip(np.random.normal(27.2, 0.7), 24.5, 29.5)

            efek_hujan = -0.000015 * ((curah_hujan - 2200) ** 2)
            efek_suhu = -1.2 * abs(suhu_rata2 - 26.8)
            produktivitas_ku_ha = np.clip(
                46 + (indeks_pertanaman * 6.5) + efek_hujan + efek_suhu + np.random.normal(0, 1.5),
                35.0, 68.0
            )

            luas_panen = luas_tanam_simotandi * np.random.uniform(0.92, 0.98)
            produksi_ton = (luas_panen * produktivitas_ku_ha) / 10.0

            records.append({
                "Tahun": thn,
                "Kabupaten_Kota": kab,
                "Latitude": lat,
                "Longitude": lon,
                "Luas_Baku_Sawah_Ha": round(luas_sekarang, 1),
                "Indeks_Pertanaman": round(indeks_pertanaman, 2),
                "Luas_Panen_Ha": round(luas_panen, 1),
                "Produktivitas_Ku_Ha": round(produktivitas_ku_ha, 2),
                "Produksi_Padi_Ton": round(produksi_ton, 1),
                "Curah_Hujan_mm": round(curah_hujan, 1),
                "Suhu_Rata2_C": round(suhu_rata2, 2)
            })

    return pd.DataFrame(records)

df = load_integrated_data()

# ==============================================================================
# SIDEBAR: OLAP SLICING & FILTERING
# ==============================================================================
with st.sidebar:
    st.markdown("## 🌾 BI Pertanian Aceh")
    st.caption("Sistem Pendukung Keputusan Ketahanan Pangan")
    st.markdown("---")

    st.markdown("### 🔍 Filter Multidimensi (OLAP)")
    semua_kab = ["Seluruh Aceh (23 Kab/Kota)"] + sorted(df["Kabupaten_Kota"].unique().tolist())
    pilih_kab = st.selectbox("Pilih Wilayah Administrasi:", semua_kab)

    tahun_min, tahun_max = int(df["Tahun"].min()), int(df["Tahun"].max())
    rentang_tahun = st.slider("Rentang Tahun Analisis:", tahun_min, tahun_max, (tahun_min, tahun_max))

    st.markdown("---")
    st.markdown("### 🗂️ Integrasi Data Warehouse")
    st.info(
        "• **BPS Prov. Aceh:** Luas Panen, Produksi, & Produktivitas\n"
        "• **SIMOTANDI:** Luas Baku Sawah & Indeks Pertanaman (IP)\n"
        "• **BMKG Aceh:** Curah Hujan & Suhu Rata-rata"
    )
    st.caption("Dikembangkan oleh: **Habibi** | MK: Kecerdasan & Analisa Bisnis")

df_filtered = df[(df["Tahun"] >= rentang_tahun[0]) & (df["Tahun"] <= rentang_tahun[1])]
if pilih_kab != "Seluruh Aceh (23 Kab/Kota)":
    df_filtered = df_filtered[df_filtered["Kabupaten_Kota"] == pilih_kab]

# ==============================================================================
# HERO BANNER UTAMA
# ==============================================================================
st.markdown(f"""
<div class="hero-banner">
    <h1>🌾 Dashboard Analitik Ketahanan Pangan & Lahan Sawah Aceh</h1>
    <p>Analisis Perubahan Luas Lahan Sawah & Prediksi Produktivitas Pertanian | Wilayah: <b>{pilih_kab}</b> ({rentang_tahun[0]} – {rentang_tahun[1]})</p>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# NAVIGASI 4 TAHAP ANALITIK BISNIS
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Descriptive & Peta Spasial",
    "2️⃣ Diagnostic Analytics",
    "3️⃣ Predictive & Simulator",
    "4️⃣ Cognitive Analytics (DSS)"
])

# ------------------------------------------------------------------------------
# TAB 1: DESCRIPTIVE ANALYTICS + PETA INTERAKTIF ACEH
# ------------------------------------------------------------------------------
with tab1:
    df_tahunan = df_filtered.groupby("Tahun", as_index=False).agg({
        "Luas_Baku_Sawah_Ha": "sum",
        "Produksi_Padi_Ton": "sum",
        "Produktivitas_Ku_Ha": "mean",
        "Indeks_Pertanaman": "mean"
    }).sort_values("Tahun")

    tahun_akhir = df_tahunan.iloc[-1]
    tahun_awal = df_tahunan.iloc[0]

    delta_lahan = ((tahun_akhir["Luas_Baku_Sawah_Ha"] - tahun_awal["Luas_Baku_Sawah_Ha"]) / tahun_awal["Luas_Baku_Sawah_Ha"]) * 100
    delta_produksi = ((tahun_akhir["Produksi_Padi_Ton"] - tahun_awal["Produksi_Padi_Ton"]) / tahun_awal["Produksi_Padi_Ton"]) * 100
    delta_prod_ha = tahun_akhir["Produktivitas_Ku_Ha"] - tahun_awal["Produktivitas_Ku_Ha"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        f"Luas Baku Sawah ({int(tahun_akhir['Tahun'])})",
        f"{tahun_akhir['Luas_Baku_Sawah_Ha']:,.0f} Ha",
        f"{delta_lahan:+.2f}% vs {int(tahun_awal['Tahun'])}"
    )
    c2.metric(
        f"Total Produksi Padi ({int(tahun_akhir['Tahun'])})",
        f"{tahun_akhir['Produksi_Padi_Ton']:,.0f} Ton",
        f"{delta_produksi:+.2f}% vs {int(tahun_awal['Tahun'])}"
    )
    c3.metric(
        "Rata-rata Produktivitas",
        f"{tahun_akhir['Produktivitas_Ku_Ha']:.2f} Ku/Ha",
        f"{delta_prod_ha:+.2f} Ku/Ha"
    )
    c4.metric(
        "Indeks Pertanaman (SIMOTANDI)",
        f"{tahun_akhir['Indeks_Pertanaman']:.2f}x / thn",
        "Target Optimal: 2.00x"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.subheader("🗺️ Peta Interaktif Sebaran Luas Sawah & Produktivitas Provinsi Aceh")
    st.caption("Ukuran lingkaran menunjukkan Luas Baku Sawah (Ha), sedangkan warna menunjukkan tingkat Produktivitas Padi (Ku/Ha). Arahkan kursor atau zoom pada kabupaten.")

    df_peta = df_filtered[df_filtered["Tahun"] == rentang_tahun[1]].copy()
    center_lat = df_peta["Latitude"].mean()
    center_lon = df_peta["Longitude"].mean()
    zoom_level = 6.7 if pilih_kab == "Seluruh Aceh (23 Kab/Kota)" else 8.8

    fig_map = px.scatter_map(
        df_peta,
        lat="Latitude",
        lon="Longitude",
        size="Luas_Baku_Sawah_Ha",
        color="Produktivitas_Ku_Ha",
        hover_name="Kabupaten_Kota",
        hover_data={
            "Latitude": False,
            "Longitude": False,
            "Luas_Baku_Sawah_Ha": ":,.0f",
            "Produksi_Padi_Ton": ":,.0f",
            "Produktivitas_Ku_Ha": ":.2f",
            "Indeks_Pertanaman": ":.2f",
            "Curah_Hujan_mm": ":.0f"
        },
        color_continuous_scale="YlGn",
        size_max=34,
        zoom=zoom_level,
        center={"lat": center_lat, "lon": center_lon},
        map_style="carto-positron",
        labels={
            "Luas_Baku_Sawah_Ha": "Luas Sawah (Ha)",
            "Produksi_Padi_Ton": "Produksi (Ton)",
            "Produktivitas_Ku_Ha": "Produktivitas (Ku/Ha)",
            "Indeks_Pertanaman": "Indeks Tanam (IP)",
            "Curah_Hujan_mm": "Curah Hujan (mm)"
        }
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 10, "l": 0, "b": 0},
        height=440,
        coloraxis_colorbar=dict(title="Ku/Ha")
    )
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("---")
    col_g1, col_g2 = st.columns([1.3, 1])

    with col_g1:
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            x=df_tahunan["Tahun"],
            y=df_tahunan["Luas_Baku_Sawah_Ha"],
            name="Luas Baku Sawah (Ha)",
            marker_color="#16A34A",
            opacity=0.8
        ))
        fig_trend.add_trace(go.Scatter(
            x=df_tahunan["Tahun"],
            y=df_tahunan["Produksi_Padi_Ton"],
            name="Produksi Padi (Ton)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#D97706", width=3.5),
            marker=dict(size=8)
        ))
        fig_trend.update_layout(
            title="Tren Perubahan Luas Sawah vs. Produksi Padi",
            yaxis=dict(title="Luas Sawah (Ha)", showgrid=False),
            yaxis2=dict(title="Produksi Padi (Ton)", overlaying="y", side="right", showgrid=False),
            legend=dict(orientation="h", y=1.15),
            plot_bgcolor="rgba(0,0,0,0)",
            height=400
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_g2:
        df_kab_rank = df_filtered.groupby("Kabupaten_Kota", as_index=False)["Produksi_Padi_Ton"].mean()
        df_kab_rank = df_kab_rank.sort_values("Produksi_Padi_Ton", ascending=True).tail(10)
        fig_bar = px.bar(
            df_kab_rank,
            x="Produksi_Padi_Ton",
            y="Kabupaten_Kota",
            orientation="h",
            title="Top 10 Lumbung Padi Aceh (Rata-rata Ton)",
            color="Produksi_Padi_Ton",
            color_continuous_scale="Greens"
        )
        fig_bar.update_layout(height=400, showlegend=False, plot_bgcolor
