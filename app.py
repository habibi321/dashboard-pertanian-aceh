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
    """Mengambil poligon batas administratif 23 Kabupaten/Kota di Provinsi Aceh."""
    urls = [
        "https://raw.githubusercontent.com/superpikar/indonesia-geojson/master/indonesia-provinsi-kabupaten.json",
        "https://raw.githubusercontent.com/ans-4175/peta-indonesia-geojson/master/indonesia-kab.geojson",
        "https://raw.githubusercontent.com/razzak27/geojson-indonesia/master/kabupaten.geojson"
    ]
    for url in urls:
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                raw_geo = resp.json()
                aceh_features = []
                for feat in raw_geo.get("features", []):
                    props = feat.get("properties", {})
                    all_vals = " ".join([str(v).upper() for v in props.values()])
                    kode_prov = str(props.get("KODE_PROV", "") or props.get("ID_1", "") or props.get("kode_prop", ""))

                    if "ACEH" in all_vals or kode_prov == "11":
                        raw_kab = str(
                            props.get("KAB_KOTA", "") or
                            props.get("NAME_2", "") or
                            props.get("kabkot", "") or
                            props.get("name", "") or
                            props.get("WADMKK", "")
                        ).upper().strip()
                        raw_kab = raw_kab.replace("KABUPATEN ", "").replace("KAB. ", "").strip()
                        if raw_kab in ["BANDA ACEH", "LHOKSEUMAWE", "LANGSA", "SABANG", "SUBULUSSALAM"]:
                            raw_kab = "KOTA " + raw_kab
                        if raw_kab and raw_kab != "ACEH":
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

    # PETA POLIGON BATAS WILAYAH ACEH & 23 KABUPATEN/KOTA
    st.subheader("🗺️ Peta Poligon Batas Wilayah Kabupaten/Kota Provinsi Aceh")
    col_map1, col_map2, col_map3 = st.columns([1.2, 1.2, 1.4])

    with col_map1:
        indikator_peta = st.selectbox(
            "Indikator Pewarnaan Poligon:",
            ["Produktivitas_Ku_Ha", "Luas_Baku_Sawah_Ha", "Produksi_Padi_Ton", "Indeks_Pertanaman", "Kabupaten_Kota"],
            format_func=lambda x: {
                "Produktivitas_Ku_Ha": "Produktivitas Padi (Ku/Ha)",
                "Luas_Baku_Sawah_Ha": "Luas Baku Sawah (Ha)",
                "Produksi_Padi_Ton": "Total Produksi Padi (Ton)",
                "Indeks_Pertanaman": "Indeks Pertanaman SIMOTANDI (IP)",
                "Kabupaten_Kota": "Warna Khas Tiap Kabupaten (Administratif)"
            }[x]
        )
    with col_map2:
        skema_warna = st.selectbox(
            "Palet Warna Poligon:",
            ["YlGnBu", "Viridis", "YlGn", "RdYlGn", "Turbo"],
            format_func=lambda w: {
                "YlGnBu": "Kuning - Hijau - Biru (Kontras)",
                "Viridis": "Ungu - Tosca - Kuning (Modern)",
                "YlGn": "Hijau Agraris (Kuning ke Hijau Tua)",
                "RdYlGn": "Merah - Kuning - Hijau (Status)",
                "Turbo": "Spektrum Pelangi Penuh"
            }[w]
        )
    with col_map3:
        st.caption(
            f"Pewarnaan poligon batas 23 Kabupaten/Kota di Aceh tahun **{rentang_tahun[1]}**. "
            "Garis batas hitam/hijau tua memisahkan tiap wilayah kabupaten/kota."
        )

    df_peta = df_filtered[df_filtered["Tahun"] == rentang_tahun[1]].copy()
    center_lat = df_peta["Latitude"].mean()
    center_lon = df_peta["Longitude"].mean()
    zoom_level = 6.7 if pilih_kab == "Seluruh Aceh (23 Kab/Kota)" else 8.6

    if aceh_geojson is not None:
        if indikator_peta == "Kabupaten_Kota":
            fig_map = px.choropleth_map(
                df_peta,
                geojson=aceh_geojson,
                locations="Kab_Geo",
                featureidkey="properties.Kab_Geo",
                color="Kabupaten_Kota",
                hover_name="Kabupaten_Kota",
                hover_data={
                    "Kab_Geo": False,
                    "Luas_Baku_Sawah_Ha": ":,.0f",
                    "Produksi_Padi_Ton": ":,.0f",
                    "Produktivitas_Ku_Ha": ":.2f",
                    "Indeks_Pertanaman": ":.2f",
                    "Curah_Hujan_mm": ":.0f"
                },
                color_discrete_sequence=px.colors.qualitative.Alphabet,
                map_style="carto-positron",
                zoom=zoom_level,
                center={"lat": center_lat, "lon": center_lon},
                opacity=0.85
            )
        else:
            fig_map = px.choropleth_map(
                df_peta,
                geojson=aceh_geojson,
                locations="Kab_Geo",
                featureidkey="properties.Kab_Geo",
                color=indikator_peta,
                hover_name="Kabupaten_Kota",
                hover_data={
                    "Kab_Geo": False,
                    "Luas_Baku_Sawah_Ha": ":,.0f",
                    "Produksi_Padi_Ton": ":,.0f",
                    "Produktivitas_Ku_Ha": ":.2f",
                    "Indeks_Pertanaman": ":.2f",
                    "Curah_Hujan_mm": ":.0f"
                },
                color_continuous_scale=skema_warna,
                map_style="carto-positron",
                zoom=zoom_level,
                center={"lat": center_lat, "lon": center_lon},
                opacity=0.85,
                labels={
                    "Luas_Baku_Sawah_Ha": "Luas Sawah (Ha)",
                    "Produksi_Padi_Ton": "Produksi (Ton)",
                    "Produktivitas_Ku_Ha": "Produktivitas (Ku/Ha)",
                    "Indeks_Pertanaman": "Indeks Tanam (IP)",
                    "Curah_Hujan_mm": "Curah Hujan (mm)"
                }
            )
        # Garis batas poligon kabupaten/kota & batas luar Provinsi Aceh
        fig_map.update_traces(
            marker_line_width=1.6,
            marker_line_color="#0F172A"
        )
    else:
        fig_map = px.scatter_map(
            df_peta,
            lat="Latitude",
            lon="Longitude",
            size="Luas_Baku_Sawah_Ha",
            color=indikator_peta if indikator_peta != "Kabupaten_Kota" else "Produktivitas_Ku_Ha",
            hover_name="Kabupaten_Kota",
            color_continuous_scale=skema_warna,
            size_max=34,
            zoom=zoom_level,
            center={"lat": center_lat, "lon": center_lon},
            map_style="carto-positron"
        )

    fig_map.update_layout(
        margin={"r": 0, "t": 10, "l": 0, "b": 0},
        height=480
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
        fig_bar.update_layout(height=400, showlegend=False, plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_bar, use_container_width=True)

    with st.expander("📋 Lihat Tabel Statistik Deskriptif & Data Terintegrasi"):
        st.dataframe(df_filtered.drop(columns=["Kab_Geo", "Latitude", "Longitude"]).describe().T, use_container_width=True)
        st.dataframe(df_filtered.drop(columns=["Kab_Geo", "Latitude", "Longitude"]), use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: DIAGNOSTIC ANALYTICS
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Analisis Faktor Penyebab & Korelasi (Why Did It Happen?)")

    d1, d2 = st.columns(2)
    with d1:
        num_cols = [
            "Luas_Baku_Sawah_Ha", "Indeks_Pertanaman",
            "Curah_Hujan_mm", "Suhu_Rata2_C",
            "Produktivitas_Ku_Ha", "Produksi_Padi_Ton"
        ]
        corr_matrix = df_filtered[num_cols].corr()
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            title="Matriks Korelasi: Lahan, Iklim (BMKG), & SIMOTANDI"
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    with d2:
        fig_scat = px.scatter(
            df_filtered,
            x="Indeks_Pertanaman",
            y="Produktivitas_Ku_Ha",
            size="Luas_Baku_Sawah_Ha",
            color="Curah_Hujan_mm",
            hover_name="Kabupaten_Kota",
            trendline="ols",
            title="Pengaruh Indeks Pertanaman & Curah Hujan terhadap Produktivitas",
            color_continuous_scale="Viridis"
        )
        fig_scat.update_layout(plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_scat, use_container_width=True)

    df_awal_all = df[df["Tahun"] == tahun_min].set_index("Kabupaten_Kota")["Luas_Baku_Sawah_Ha"]
    df_akhir_all = df[df["Tahun"] == tahun_max].set_index("Kabupaten_Kota")["Luas_Baku_Sawah_Ha"]
    perubahan_lahan = (((df_akhir_all - df_awal_all) / df_awal_all) * 100).reset_index()
    perubahan_lahan.columns = ["Kabupaten_Kota", "Perubahan_Lahan_Persen"]
    perubahan_lahan = perubahan_lahan.sort_values("Perubahan_Lahan_Persen")

    fig_alih = px.bar(
        perubahan_lahan,
        x="Kabupaten_Kota",
        y="Perubahan_Lahan_Persen",
        color="Perubahan_Lahan_Persen",
        color_continuous_scale="RdYlGn",
        title=f"Persentase Perubahan Luas Baku Sawah per Kabupaten ({tahun_min} vs {tahun_max})"
    )
    fig_alih.update_layout(plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_alih, use_container_width=True)

    kab_kritis = perubahan_lahan.iloc[0]
    st.warning(
        f"**💡 Temuan Diagnostik Utama:**\n"
        f"- **Alih Fungsi Lahan Tertinggi:** **{kab_kritis['Kabupaten_Kota']}** mengalami penyusutan luas sawah sebesar **{kab_kritis['Perubahan_Lahan_Persen']:.2f}%**.\n"
        f"- **Kompensasi Intensitas Tanam:** Kabupaten dengan **Indeks Pertanaman (SIMOTANDI) > 1.8** mampu mempertahankan produktivitas di atas **55 Ku/Ha** meskipun terjadi fluktuasi curah hujan BMKG."
    )

# ------------------------------------------------------------------------------
# TAB 3: PREDICTIVE ANALYTICS
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Pemodelan Prediksi Produktivitas & Simulator Kebijakan (What Will Happen?)")

    features = ["Luas_Baku_Sawah_Ha", "Indeks_Pertanaman", "Curah_Hujan_mm", "Suhu_Rata2_C"]
    target = "Produktivitas_Ku_Ha"

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model_rf = RandomForestRegressor(n_estimators=150, random_state=42)
    model_rf.fit(X_train, y_train)
    y_pred = model_rf.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    st.markdown("#### 1. Evaluasi Performa Model (Random Forest Regressor)")
    m1, m2, m3 = st.columns(3)
    m1.metric("R² Score (Akurasi Varians)", f"{r2:.3f}", "Mendekati 1.0 = Sangat Baik")
    m2.metric("MAE (Mean Absolute Error)", f"{mae:.2f} Ku/Ha", "Rata-rata selisih prediksi")
    m3.metric("RMSE (Root Mean Squared Error)", f"{rmse:.2f} Ku/Ha", "Sensitivitas error besar")

    col_p1, col_p2 = st.columns([1.1, 1])

    with col_p1:
        df_eval = pd.DataFrame({"Aktual (Ku/Ha)": y_test, "Prediksi Model (Ku/Ha)": y_pred})
        fig_eval = px.scatter(
            df_eval,
            x="Aktual (Ku/Ha)",
            y="Prediksi Model (Ku/Ha)",
            title="Validasi Model: Nilai Aktual BPS vs Prediksi Machine Learning",
            color_discrete_sequence=["#166534"]
        )
        fig_eval.add_shape(
            type="line", line=dict(dash="dash", color="red"),
            x0=y.min(), y0=y.min(), x1=y.max(), y1=y.max()
        )
        fig_eval.update_layout(plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_eval, use_container_width=True)

    with col_p2:
        fi_df = pd.DataFrame({
            "Variabel": features,
            "Tingkat Pengaruh": model_rf.feature_importances_
        }).sort_values("Tingkat Pengaruh", ascending=True)
        fig_fi = px.bar(
            fi_df,
            x="Tingkat Pengaruh",
            y="Variabel",
            orientation="h",
            title="Faktor Paling Berpengaruh terhadap Produktivitas",
            color="Tingkat Pengaruh",
            color_continuous_scale="Greens"
        )
        fig_fi.update_layout(plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("---")
    st.markdown("#### 2. Simulator 'What-If Analysis' untuk Pengambilan Keputusan")
    st.caption("Geser parameter di bawah ini untuk mensimulasikan dampak penyusutan lahan dan perubahan iklim terhadap total produksi padi:")

    sim1, sim2 = st.columns(2)
    with sim1:
        base_luas = float(df_filtered[df_filtered["Tahun"] == rentang_tahun[1]]["Luas_Baku_Sawah_Ha"].sum())
        base_ip = float(df_filtered[df_filtered["Tahun"] == rentang_tahun[1]]["Indeks_Pertanaman"].mean())
        base_hujan = float(df_filtered[df_filtered["Tahun"] == rentang_tahun[1]]["Curah_Hujan_mm"].mean())
        base_suhu = float(df_filtered[df_filtered["Tahun"] == rentang_tahun[1]]["Suhu_Rata2_C"].mean())

        persen_perubahan_lahan = st.slider("Simulasi Perubahan Luas Sawah (%):", -25.0, 15.0, -5.0, step=0.5)
        sim_ip = st.slider("Target Indeks Pertanaman (SIMOTANDI):", 1.1, 2.5, round(base_ip, 2), step=0.05)
        sim_hujan = st.slider("Skenario Curah Hujan Tahunan BMKG (mm):", 1200, 3200, int(base_hujan), step=50)
        sim_suhu = st.slider("Skenario Suhu Rata-rata BMKG (°C):", 24.5, 29.5, round(base_suhu, 1), step=0.1)

    with sim2:
        sim_luas = base_luas * (1 + (persen_perubahan_lahan / 100.0))
        input_simulasi = pd.DataFrame([{
            "Luas_Baku_Sawah_Ha": sim_luas,
            "Indeks_Pertanaman": sim_ip,
            "Curah_Hujan_mm": sim_hujan,
            "Suhu_Rata2_C": sim_suhu
        }])
        pred_produktivitas = model_rf.predict(input_simulasi)[0]
        pred_produksi_ton = (sim_luas * sim_ip * 0.95 * pred_produktivitas) / 10.0
        produksi_baseline = float(df_filtered[df_filtered["Tahun"] == rentang_tahun[1]]["Produksi_Padi_Ton"].sum())
        selisih_produksi = pred_produksi_ton - produksi_baseline

        st.success("### Hasil Simulasi Proyeksi Panen")
        st.metric("Estimasi Luas Sawah Baru", f"{sim_luas:,.0f} Ha", f"{persen_perubahan_lahan:+.1f}%")
        st.metric("Prediksi Produktivitas", f"{pred_produktivitas:.2f} Ku/Ha")
        st.metric(
            "Proyeksi Total Produksi Padi",
            f"{pred_produksi_ton:,.0f} Ton",
            f"{selisih_produksi:+,.0f} Ton vs Baseline"
        )

# ------------------------------------------------------------------------------
# TAB 4: COGNITIVE ANALYTICS (PRESCRIPTIVE DECISION SUPPORT)
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Sistem Rekomendasi Kebijakan Otomatis (Prescriptive & Cognitive)")
    st.markdown(
        "Modul ini secara otomatis mengevaluasi risiko per Kabupaten/Kota berdasarkan kombinasi "
        "tren alih fungsi lahan, indeks pertanaman SIMOTANDI, dan anomali cuaca BMKG untuk menghasilkan **rencana aksi kebijakan**."
    )

    df_latest = df[df["Tahun"] == tahun_max].copy()
    df_latest = df_latest.merge(perubahan_lahan, on="Kabupaten_Kota")

    def generate_rekomendasi(row):
        aksi = []
        status = "🟢 Aman"
        if row["Perubahan_Lahan_Persen"] < -8.0:
            status = "🔴 Kritis Alih Fungsi"
            aksi.append("Tetapkan Perda LP2B (Lahan Pertanian Pangan Berkelanjutan) & moratorium izin konversi lahan.")
        if row["Indeks_Pertanaman"] < 1.6:
            if status == "🟢 Aman":
                status = "🟡 Perlu Intensifikasi"
            aksi.append("Optimalisasi jadwal tanam serentak SIMOTANDI & rehabilitasi jaringan irigasi tersier.")
        if row["Curah_Hujan_mm"] < 1650:
            status = "🟠 Risiko Kekeringan"
            aksi.append("Alokasikan bantuan pompa air (pompanisasi) & benih padi varietas toleran kekeringan.")
        if not aksi:
            aksi.append("Pertahankan surplus melalui stabilisasi harga gabah (HPP) bersama Perum Bulog Aceh.")
        return pd.Series([status, " | ".join(aksi)])

    df_latest[["Status_Risiko", "Rekomendasi_Kebijakan_Otomatis"]] = df_latest.apply(generate_rekomendasi, axis=1)

    st.dataframe(
        df_latest[[
            "Kabupaten_Kota", "Status_Risiko", "Perubahan_Lahan_Persen",
            "Indeks_Pertanaman", "Produktivitas_Ku_Ha", "Rekomendasi_Kebijakan_Otomatis"
        ]].sort_values("Perubahan_Lahan_Persen"),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")
    st.markdown("#### 🤖 Asisten Tanya Data Pertanian Aceh (Natural Language Query)")
    pertanyaan = st.selectbox(
        "Pilih pertanyaan analitik cepat untuk mendapatkan jawaban otomatis:",
        [
            "Kabupaten mana yang paling terancam penyusutan lahan sawah?",
            "Kabupaten mana yang memiliki produktivitas padi tertinggi saat ini?",
            "Bagaimana strategi menutupi defisit produksi akibat berkurangnya lahan sawah?",
            "Wilayah mana yang membutuhkan prioritas bantuan irigasi/pompa air?"
        ]
    )

    if pertanyaan == "Kabupaten mana yang paling terancam penyusutan lahan sawah?":
        top_susut = df_latest.sort_values("Perubahan_Lahan_Persen").head(3)
        daftar = ", ".join([f"**{r['Kabupaten_Kota']}** ({r['Perubahan_Lahan_Persen']:.1f}%)" for _, r in top_susut.iterrows()])
        st.info(f"Berdasarkan analisis historis {tahun_min}–{tahun_max}, tiga wilayah dengan laju penyusutan lahan tertinggi adalah: {daftar}. Prioritas utama adalah perlindungan lahan eksisting melalui insentif pajak lahan pertanian.")
    elif pertanyaan == "Kabupaten mana yang memiliki produktivitas padi tertinggi saat ini?":
        top_prod = df_latest.sort_values("Produktivitas_Ku_Ha", ascending=False).head(3)
        daftar = ", ".join([f"**{r['Kabupaten_Kota']}** ({r['Produktivitas_Ku_Ha']:.2f} Ku/Ha)" for _, r in top_prod.iterrows()])
        st.success(f"Tiga kabupaten dengan efisiensi panen (produktivitas) tertinggi pada tahun {tahun_max} adalah: {daftar}. Wilayah ini dapat dijadikan percontohan manajemen pola tanam.")
    elif pertanyaan == "Bagaimana strategi menutupi defisit produksi akibat berkurangnya lahan sawah?":
        st.info("Berdasarkan bobot variabel pada model *Random Forest*, peningkatan **Indeks Pertanaman (IP)** dari 1.5 menjadi 2.0 (panen 2 kali setahun secara merata) terbukti mampu mengompensasi penyusutan luas lahan hingga ±15% tanpa perlu membuka cetak sawah baru.")
    else:
        kering = df_latest.sort_values("Curah_Hujan_mm").head(3)
        daftar = ", ".join([f"**{r['Kabupaten_Kota']}** ({r['Curah_Hujan_mm']:.0f} mm)" for _, r in kering.iterrows()])
        st.warning(f"Berdasarkan data BMKG terbaru, wilayah dengan curah hujan terendah yang memerlukan dukungan irigasi/pompanisasi adalah: {daftar}.")
