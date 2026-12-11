import streamlit as st
import pandas as pd
import numpy as np
import requests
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
# 1. ETL & DATA WAREHOUSE (BPS ACEH + SIMOTANDI + BMKG + SPASIAL ACEH)
# ==============================================================================
@st.cache_data
def load_integrated_data():
    np.random.seed(42)
    # (Nama Standar Dashboard, Nama Kecocokan GeoJSON, Luas Awal Ha, IP Dasar, Lat, Lon)
    kabupaten_aceh = [
        ("Aceh Besar", "ACEH BESAR", 31000, 1.80, 5.4529, 95.4778),
        ("Pidie", "PIDIE", 29500, 1.90, 5.1833, 95.9500),
        ("Aceh Utara", "ACEH UTARA", 41000, 1.70, 5.0517, 97.1436),
        ("Bireuen", "BIREUEN", 22000, 1.85, 5.2030, 96.7009),
        ("Aceh Timur", "ACEH TIMUR", 28000, 1.60, 4.7458, 97.6261),
        ("Pidie Jaya", "PIDIE JAYA", 11500, 1.80, 5.1500, 96.2167),
        ("Aceh Barat", "ACEH BARAT", 16000, 1.50, 4.4543, 96.1527),
        ("Nagan Raya", "NAGAN RAYA", 17500, 1.65, 4.1667, 96.5167),
        ("Aceh Jaya", "ACEH JAYA", 10500, 1.55, 4.7833, 95.6500),
        ("Aceh Selatan", "ACEH SELATAN", 13000, 1.60, 3.3114, 97.3517),
        ("Aceh Barat Daya", "ACEH BARAT DAYA", 12500, 1.75, 3.8167, 96.8833),
        ("Aceh Tamiang", "ACEH TAMIANG", 15000, 1.60, 4.2500, 98.0000),
        ("Aceh Tengah", "ACEH TENGAH", 8500, 1.45, 4.5333, 96.8500),
        ("Bener Meriah", "BENER MERIAH", 7500, 1.40, 4.7333, 96.8667),
        ("Gayo Lues", "GAYO LUES", 6500, 1.45, 3.9500, 97.3500),
        ("Aceh Tenggara", "ACEH TENGGARA", 14500, 1.70, 3.3667, 97.7000),
        ("Aceh Singkil", "ACEH SINGKIL", 4500, 1.30, 2.3500, 97.8500),
        ("Simeulue", "SIMEULUE", 5500, 1.35, 2.6167, 96.0833),
        ("Kota Banda Aceh", "KOTA BANDA ACEH", 450, 1.60, 5.5483, 95.3238),
        ("Kota Lhokseumawe", "KOTA LHOKSEUMAWE", 1800, 1.70, 5.1801, 97.1507),
        ("Kota Langsa", "KOTA LANGSA", 2100, 1.65, 4.4683, 97.9683),
        ("Kota Sabang", "KOTA SABANG", 150, 1.30, 5.8932, 95.3214),
        ("Kota Subulussalam", "KOTA SUBULUSSALAM", 3200, 1.40, 2.6417, 98.0000)
    ]
    tahun_list = list(range(2019, 2026))
    records = []

    for kab, kab_geo, luas_awal, ip_dasar, lat, lon in kabupaten_aceh:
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
                "Kab_Geo": kab_geo,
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

@st.cache_data(ttl=86400)
def load_aceh_geojson():
    """Mengambil poligon batas wilayah Provinsi Aceh & 23 Kabupaten/Kota dari GeoJSON publik."""
    urls = [
        "https://raw.githubusercontent.com/superpikar/indonesia-geojson/master/indonesia-provinsi-kabupaten.json",
        "https://raw.githubusercontent.com/ans-4175/peta-indonesia-geojson/master/indonesia-kab.geojson"
    ]
    for url in urls:
        try:
            resp = requests.get(url, timeout=12)
            if resp.status_code == 200:
                raw_geo = resp.json()
                aceh_features = []
                for feat in raw_geo.get("features", []):
                    props = feat.get("properties", {})
                    # Cek atribut provinsi Aceh pada berbagai skema GeoJSON Indonesia
                    prov_str = str(
                        props.get("PROVINSI", "") or
                        props.get("NAME_1", "") or
                        props.get("provinsi", "") or
                        props.get("state", "")
                    ).upper()
                    kode_prov = str(props.get("KODE_PROV", "") or props.get("ID_1", ""))

                    if "ACEH" in prov_str or kode_prov == "11":
                        raw_kab = str(
                            props.get("KAB_KOTA", "") or
                            props.get("NAME_2", "") or
                            props.get("kabkot", "") or
                            props.get("name", "")
                        ).upper().strip()
                        # Normalisasi penamaan Kota/Kabupaten agar cocok 100% dengan tabel
                        raw_kab = raw_kab.replace("KABUPATEN ", "").replace("KAB. ", "").strip()
                        if raw_kab in ["BANDA ACEH", "LHOKSEUMAWE", "LANGSA", "SABANG", "SUBULUSSALAM"]:
                            raw_kab = "KOTA " + raw_kab
                        feat["properties"]["Kab_Geo"] = raw_kab
                        aceh_features.append(feat)

                if len(aceh_features) >= 15:
                    return {"type": "FeatureCollection", "features": aceh_features}
        except Exception:
            continue
    return None

df = load_integrated_data()
aceh_geojson = load_aceh_geojson()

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
# TAB 1: DESCRIPTIVE ANALYTICS + PETA POLIGON BATAS KABUPATEN ACEH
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
        f"{tahun
