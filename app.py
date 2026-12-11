import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ==============================================================================
# KONFIGURASI HALAMAN DASHBOARD
# ==============================================================================
st.set_page_config(
    page_title="BI Dashboard Pertanian Aceh - Habibi",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# 1. ETL & DATA WAREHOUSE (SIMULASI DATA GABUNGAN BPS ACEH, SIMOTANDI, BMKG)
# Catatan: Anda dapat mengganti fungsi ini dengan pd.read_csv("dataset_aceh.csv")
# ==============================================================================
@st.cache_data
def load_integrated_data():
    np.random.seed(42)
    kabupaten_aceh = [
        ("Aceh Besar", 31000, 1.8), ("Pidie", 29500, 1.9), ("Aceh Utara", 41000, 1.7),
        ("Bireuen", 22000, 1.85), ("Aceh Timur", 28000, 1.6), ("Pidie Jaya", 11500, 1.8),
        ("Aceh Barat", 16000, 1.5), ("Nagan Raya", 17500, 1.65), ("Aceh Jaya", 10500, 1.55),
        ("Aceh Selatan", 13000, 1.6), ("Aceh Barat Daya", 12500, 1.75), ("Aceh Tamiang", 15000, 1.6),
        ("Aceh Tengah", 8500, 1.45), ("Bener Meriah", 7500, 1.4), ("Gayo Lues", 6500, 1.45),
        ("Aceh Tenggara", 14500, 1.7), ("Aceh Singkil", 4500, 1.3), ("Simeulue", 5500, 1.35),
        ("Kota Banda Aceh", 450, 1.6), ("Kota Lhokseumawe", 1800, 1.7), ("Kota Langsa", 2100, 1.65),
        ("Kota Sabang", 150, 1.3), ("Kota Subulussalam", 3200, 1.4)
    ]
    tahun_list = list(range(2019, 2026))
    records = []

    for kab, luas_awal, ip_dasar in kabupaten_aceh:
        # Simulasi laju alih fungsi lahan tahunan (sebagian menyusut, sebagian stabil)
        laju_alih_fungsi = np.random.uniform(-0.025, 0.003)
        luas_sekarang = luas_awal
        
        for idx, thn in enumerate(tahun_list):
            if idx > 0:
                luas_sekarang = luas_sekarang * (1 + laju_alih_fungsi + np.random.normal(0, 0.004))
            
            # Data SIMOTANDI (Indeks Pertanaman & Fase Tanam Optimal %)
            indeks_pertanaman = np.clip(ip_dasar + np.random.normal(0, 0.08), 1.1, 2.5)
            luas_tanam_simotandi = luas_sekarang * indeks_pertanaman
            
            # Data BMKG (Curah Hujan Tahunan mm & Suhu Rata-rata C)
            curah_hujan = np.clip(np.random.normal(2100, 350), 1200, 3200)
            suhu_rata2 = np.clip(np.random.normal(27.2, 0.7), 24.5, 29.5)
            
            # Data BPS Aceh (Produktivitas Ku/Ha & Total Produksi Ton)
            # Produktivitas dipengaruhi positif oleh IP & curah hujan ideal, negatif oleh suhu ekstrem
            efek_hujan = -0.000015 * ((curah_hujan - 2200) ** 2)
            efek_suhu = -1.2 * abs(suhu_rata2 - 26.8)
            produktivitas_ku_ha = np.clip(
                46 + (indeks_pertanaman * 6.5) + efek_hujan + efek_suhu + np.random.normal(0, 1.5),
                35.0, 68.0
            )
            
            # Produksi Padi (Ton) = (Luas Panen Ha * Produktivitas Ku/Ha) / 10
            luas_panen = luas_tanam_simotandi * np.random.uniform(0.92, 0.98)
            produksi_ton = (luas_panen * produktivitas_ku_ha) / 10.0
            
            records.append({
                "Tahun": thn,
                "Kabupaten_Kota": kab,
                "Luas_Baku_Sawah_Ha": round(luas_sekarang, 1),          # SIMOTANDI / ATR-BPN
                "Indeks_Pertanaman": round(indeks_pertanaman, 2),       # SIMOTANDI
                "Luas_Panen_Ha": round(luas_panen, 1),                  # BPS Aceh
                "Produktivitas_Ku_Ha": round(produktivitas_ku_ha, 2),   # BPS Aceh
                "Produksi_Padi_Ton": round(produksi_ton, 1),            # BPS Aceh
                "Curah_Hujan_mm": round(curah_hujan, 1),                # BMKG
                "Suhu_Rata2_C": round(suhu_rata2, 2)                    # BMKG
            })
            
    return pd.DataFrame(records)

df = load_integrated_data()

# ==============================================================================
# SIDEBAR: OLAP SLICING & FILTERING
# ==============================================================================
st.sidebar.title("🌾 BI Pertanian Aceh")
st.sidebar.caption("Mata Kuliah: Kecerdasan & Analisa Bisnis")
st.sidebar.markdown("---")

st.sidebar.subheader("🔍 Filter Multidimensi (OLAP)")
semua_kab = ["Seluruh Aceh (23 Kab/Kota)"] + sorted(df["Kabupaten_Kota"].unique().tolist())
pilih_kab = st.sidebar.selectbox("Pilih Wilayah:", semua_kab)

tahun_min, tahun_max = int(df["Tahun"].min()), int(df["Tahun"].max())
rentang_tahun = st.sidebar.slider("Rentang Tahun Analisis:", tahun_min, tahun_max, (tahun_min, tahun_max))

st.sidebar.markdown("---")
st.sidebar.info(
    "**Sumber Data Terintegrasi:**\n"
    "- **BPS Prov. Aceh:** Luas Panen, Produksi, Produktivitas\n"
    "- **SIMOTANDI:** Luas Baku Sawah & Indeks Pertanaman (IP)\n"
    "- **BMKG Aceh:** Curah Hujan & Suhu Udara"
)

# Terapkan Filter Data
df_filtered = df[(df["Tahun"] >= rentang_tahun[0]) & (df["Tahun"] <= rentang_tahun[1])]
if pilih_kab != "Seluruh Aceh (23 Kab/Kota)":
    df_filtered = df_filtered[df_filtered["Kabupaten_Kota"] == pilih_kab]

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("📊 Sistem Pendukung Keputusan Ketahanan Pangan Aceh")
st.markdown(
    f"**Analisis Perubahan Luas Lahan Sawah & Prediksi Produktivitas Pertanian** | "
    f"Wilayah: **{pilih_kab}** (`{rentang_tahun[0]} - {rentang_tahun[1]}`)"
)

# ==============================================================================
# NAVIGASI 4 TAHAP ANALITIK BISNIS
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Descriptive Analytics",
    "2️⃣ Diagnostic Analytics",
    "3️⃣ Predictive Analytics",
    "4️⃣ Cognitive Analytics (DSS)"
])

# ------------------------------------------------------------------------------
# TAB 1: DESCRIPTIVE ANALYTICS
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Ringkasan Kinerja & Tren Lahan Pertanian (What Happened?)")
    
    # Agregasi per tahun untuk menghitung KPI & Delta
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

    # KPI Cards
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

    st.markdown("---")
    col_g1, col_g2 = st.columns([1.3, 1])

    with col_g1:
        # Dual-Axis Chart: Luas Lahan vs Produksi Padi
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            x=df_tahunan["Tahun"],
            y=df_tahunan["Luas_Baku_Sawah_Ha"],
            name="Luas Baku Sawah (Ha)",
            marker_color="#2E8B57",
            opacity=0.75
        ))
        fig_trend.add_trace(go.Scatter(
            x=df_tahunan["Tahun"],
            y=df_tahunan["Produksi_Padi_Ton"],
            name="Produksi Padi (Ton)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#D97706", width=3)
        ))
        fig_trend.update_layout(
            title="Tren Perubahan Luas Sawah vs. Produksi Padi",
            yaxis=dict(title="Luas Sawah (Ha)"),
            yaxis2=dict(title="Produksi Padi (Ton)", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.12),
            height=400
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_g2:
        # Top Kabupaten Lumbung Padi
        df_kab_rank = df_filtered.groupby("Kabupaten_Kota", as_index=False)["Produksi_Padi_Ton"].mean()
        df_kab_rank = df_kab_rank.sort_values("Produksi_Padi_Ton", ascending=True).tail(10)
        fig_bar = px.bar(
            df_kab_rank,
            x="Produksi_Padi_Ton",
            y="Kabupaten_Kota",
            orientation="h",
            title="Top Lumbung Padi (Rata-rata Produksi Ton)",
            color="Produksi_Padi_Ton",
            color_continuous_scale="YlGn"
        )
        fig_bar.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with st.expander("📋 Lihat Tabel Statistik Deskriptif & Data Terintegrasi"):
        st.dataframe(df_filtered.describe().T, use_container_width=True)
        st.dataframe(df_filtered, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: DIAGNOSTIC ANALYTICS
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Analisis Faktor Penyebab & Korelasi (Why Did It Happen?)")
    
    d1, d2 = st.columns(2)
    with d1:
        # Heatmap Korelasi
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
        # Scatter Plot: Indeks Pertanaman vs Produktivitas dengan warna Curah Hujan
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
        st.plotly_chart(fig_scat, use_container_width=True)

    # Analisis Perbandingan Laju Alih Fungsi Lahan antar Kabupaten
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
    st.plotly_chart(fig_alih, use_container_width=True)

    # Kotak Insight Diagnostik Otomatis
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

    # Training Model Random Forest Regressor
    features = ["Luas_Baku_Sawah_Ha", "Indeks_Pertanaman", "Curah_Hujan_mm", "Suhu_Rata2_C"]
    target = "Produktivitas_Ku_Ha"

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model_rf = RandomForestRegressor(n_estimators=150, random_state=42)
    model_rf.fit(X_train, y_train)
    y_pred = model_rf.predict(X_test)

    # Metrik Evaluasi Model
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
        # Grafik Actual vs Predicted
        df_eval = pd.DataFrame({"Aktual (Ku/Ha)": y_test, "Prediksi Model (Ku/Ha)": y_pred})
        fig_eval = px.scatter(
            df_eval,
            x="Aktual (Ku/Ha)",
            y="Prediksi Model (Ku/Ha)",
            title="Validasi Model: Nilai Aktual BPS vs Prediksi Machine Learning"
        )
        fig_eval.add_shape(
            type="line", line=dict(dash="dash", color="red"),
            x0=y.min(), y0=y.min(), x1=y.max(), y1=y.max()
        )
        st.plotly_chart(fig_eval, use_container_width=True)

    with col_p2:
        # Feature Importance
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
            color_continuous_scale="Blues"
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("---")
    st.markdown("#### 2. Simulator 'What-If Analysis' untuk Pengambilan Keputusan")
    st.caption("Geser parameter di bawah ini untuk mensimulasikan dampak penyusutan lahan dan perubahan iklim terhadap total produksi padi:")

    sim1, sim2 = st.columns(2)
    with sim1:
        # Ambil nilai baseline dari filter kabupaten saat ini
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

    # Evaluasi setiap kabupaten pada tahun terbaru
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