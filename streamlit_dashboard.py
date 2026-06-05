"""
CAKEP Capstone - Interactive Dashboard
Skin Disease Early Detection Platform

Run:
streamlit run streamlit_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
import random
from pathlib import Path


# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="CAKEP - Skin Disease Detector",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CONFIG
# ============================================================================

DATASET_STATS = {
    "Acne": {"train": 1000, "test": 200},
    "Eczema": {"train": 1000, "test": 200},
    "Psoriasis": {"train": 1000, "test": 200},
    "Tinea": {"train": 1000, "test": 200},
}

VIS_DIR = Path("visualizations")

st.image(Image.open(VIS_DIR / "1_distribusi_kelas.png"))
st.image(Image.open(VIS_DIR / "2_sample_gambar.png"))
st.image(Image.open(VIS_DIR / "3_ukuran_gambar.png"))
st.image(Image.open(VIS_DIR / "4_pixel_intensity.png"))

DISEASES = ["Acne", "Eczema", "Psoriasis", "Tinea"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

DISEASE_COLORS = {
    "Acne": "#9B59B6",
    "Eczema": "#FF6B6B",
    "Psoriasis": "#4ECDC4",
    "Tinea": "#FFE66D"
}

DISEASE_INFO = {
    "Acne": {
        "description": "Kondisi kulit yang ditandai dengan jerawat, komedo, kemerahan, atau peradangan pada permukaan kulit.",
        "characteristics": ["Jerawat", "Komedo", "Kemerahan", "Peradangan"]
    },
    "Eczema": {
        "description": "Kondisi peradangan kulit yang dapat menyebabkan kulit kering, gatal, kemerahan, dan iritasi.",
        "characteristics": ["Ruam merah", "Gatal", "Kulit kering", "Iritasi"]
    },
    "Psoriasis": {
        "description": "Kondisi kulit kronis yang umumnya ditandai dengan bercak tebal, kering, bersisik, dan kemerahan.",
        "characteristics": ["Kulit bersisik", "Bercak tebal", "Kemerahan", "Kulit kering"]
    },
    "Tinea": {
        "description": "Infeksi kulit yang umumnya disebabkan oleh jamur dan dapat menimbulkan ruam berpola tertentu.",
        "characteristics": ["Ruam melingkar", "Gatal", "Bersisik", "Infeksi jamur"]
    }
}

MODEL_METRICS = {
    "Accuracy": 87.63,
    "Sensitivity Macro": 87.75,
    "Specificity Macro": 95.78,
    "F1-score Macro": 88.02,
    "AUC Macro OvR": 96.56
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

@st.cache_data
def get_image_files(folder_path):
    if not os.path.exists(folder_path):
        return []

    return [
        f for f in os.listdir(folder_path)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ]


@st.cache_data
def count_images_in_folder(folder_path, disease_name):
    disease_folder = os.path.join(folder_path, disease_name)
    return len(get_image_files(disease_folder))


@st.cache_data
def get_dataset_stats():
    return {
        "train": {
            "Acne": 1000,
            "Eczema": 1000,
            "Psoriasis": 1000,
            "Tinea": 1000
        },
        "test": {
            "Acne": 200,
            "Eczema": 200,
            "Psoriasis": 200,
            "Tinea": 200
        }
    }


def get_image_path(split, disease, img_name):
    if split == "Train":
        return os.path.join(TRAIN_PATH, disease, img_name)
    else:
        return os.path.join(TEST_PATH, disease, img_name)


# ============================================================================
# SIDEBAR
# ============================================================================

st.sidebar.markdown("## ⚙️ Dashboard Controls")

page = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "📊 Overview",
        "📈 Class Distribution",
        "🖼️ Sample Gallery",
        "🎯 Model Performance",
        "📋 Business Questions",
        "🚀 About"
    ]
)

# ============================================================================
# PAGE 1: OVERVIEW
# ============================================================================

if page == "📊 Overview":
    st.markdown("""
    # 🏥 CAKEP - Cek Aspek Kesehatan Permukaan Kulit

    **Platform deteksi awal kondisi kulit berbasis citra menggunakan Machine Learning.**

    Sistem ini mengklasifikasikan gambar kulit ke dalam 4 kategori:

    **Acne, Eczema, Psoriasis, dan Tinea**

    ---
    """)

    stats = get_dataset_stats()

    total_train = sum(stats["train"].values())
    total_test = sum(stats["test"].values())
    total_all = total_train + total_test

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Images", f"{total_all:,}")
    with col2:
        st.metric("Training Set", f"{total_train:,}")
    with col3:
        st.metric("Test Set", f"{total_test:,}")
    with col4:
        st.metric("Total Classes", len(DISEASES))

    st.markdown("---")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📊 Training Set Composition")

        df_train = pd.DataFrame({
            "Disease": DISEASES,
            "Count": [stats["train"][d] for d in DISEASES]
        })

        fig = px.pie(
            df_train,
            values="Count",
            names="Disease",
            color="Disease",
            color_discrete_map=DISEASE_COLORS,
            title="Komposisi Data Train"
        )
        fig.update_traces(textposition="inside", textinfo="label+percent")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📋 Dataset Summary")

        st.info(f"""
        **Training Set**
        - Acne: {stats["train"]["Acne"]:,}
        - Eczema: {stats["train"]["Eczema"]:,}
        - Psoriasis: {stats["train"]["Psoriasis"]:,}
        - Tinea: {stats["train"]["Tinea"]:,}

        **Test Set**
        - Acne: {stats["test"]["Acne"]:,}
        - Eczema: {stats["test"]["Eczema"]:,}
        - Psoriasis: {stats["test"]["Psoriasis"]:,}
        - Tinea: {stats["test"]["Tinea"]:,}

        **Image Info**
        - Format: PNG
        - Size: 224×224 px
        """)

    st.markdown("---")

    st.subheader("🦠 Disease Information")

    for disease in DISEASES:
        with st.expander(f"ℹ️ {disease}"):
            st.markdown(f"### {disease}")
            st.markdown(DISEASE_INFO[disease]["description"])
            st.markdown("**Karakteristik     umum:**")
            for char in DISEASE_INFO[disease]["characteristics"]:
                st.markdown(f"- {char}")

# ============================================================================
# PAGE 2: CLASS DISTRIBUTION
# ============================================================================

elif page == "📈 Class Distribution":
    st.markdown("# 📈 Class Distribution Analysis")

    stats = get_dataset_stats()

    tab1, tab2, tab3 = st.tabs([
        "Bar Chart",
        "Table View",
        "Balance Validation"
    ])

    with tab1:
        st.subheader("📊 Distribusi Data Train dan Test")

        df_distribution = pd.DataFrame({
            "Disease": DISEASES,
            "Train": [stats["train"][d] for d in DISEASES],
            "Test": [stats["test"][d] for d in DISEASES]
        })

        df_melted = df_distribution.melt(
            id_vars="Disease",
            value_vars=["Train", "Test"],
            var_name="Split",
            value_name="Count"
        )

        fig = px.bar(
            df_melted,
            x="Disease",
            y="Count",
            color="Split",
            barmode="group",
            text="Count",
            title="Distribusi Dataset per Kelas"
        )

        fig.update_traces(textposition="outside")
        fig.update_layout(
            xaxis_title="Kategori Penyakit Kulit",
            yaxis_title="Jumlah Gambar"
        )

        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("📋 Tabel Statistik Dataset")

        df_combined = pd.DataFrame({
            "Disease": DISEASES,
            "Train Count": [stats["train"][d] for d in DISEASES],
            "Test Count": [stats["test"][d] for d in DISEASES],
        })

        df_combined["Total"] = df_combined["Train Count"] + df_combined["Test Count"]
        total_all = df_combined["Total"].sum()
        df_combined["Percentage"] = (df_combined["Total"] / total_all * 100).round(2).astype(str) + "%"

        st.dataframe(df_combined, use_container_width=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Train Images", sum(stats["train"].values()))
        with col2:
            st.metric("Total Test Images", sum(stats["test"].values()))
        with col3:
            st.metric("Total Dataset", total_all)

    with tab3:
        st.subheader("✅ Validasi Keseimbangan Dataset")

        target_train = 1000
        target_test = 200

        train_counts = [stats["train"][d] for d in DISEASES]
        test_counts = [stats["test"][d] for d in DISEASES]

        train_mean = np.mean(train_counts)
        train_std = np.std(train_counts)
        train_variance_pct = (train_std / train_mean * 100) if train_mean > 0 else 0

        test_mean = np.mean(test_counts)
        test_std = np.std(test_counts)
        test_variance_pct = (test_std / test_mean * 100) if test_mean > 0 else 0

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Target Train/Class", target_train)
        with col2:
            st.metric("Target Test/Class", target_test)
        with col3:
            st.metric("Train Variance", f"{train_variance_pct:.2f}%")
        with col4:
            st.metric("Test Variance", f"{test_variance_pct:.2f}%")

        df_balance = pd.DataFrame({
            "Disease": DISEASES,
            "Target Train": [target_train] * len(DISEASES),
            "Actual Train": train_counts,
            "Target Test": [target_test] * len(DISEASES),
            "Actual Test": test_counts
        })

        st.dataframe(df_balance, use_container_width=True)

        st.success("""
        Dataset dapat dikatakan seimbang apabila setiap kelas memiliki jumlah data yang sama atau mendekati target.
        Pada proyek ini, target yang digunakan adalah 1000 data train dan 200 data test untuk setiap kelas.
        """)

# ============================================================================
# PAGE 3: SAMPLE GALLERY
# ============================================================================

elif page == "🖼️ Sample Gallery":
    st.markdown("# 🖼️ Sample Images Gallery")

    st.write("""
    Halaman ini menampilkan contoh visual dataset yang digunakan dalam proyek CAKEP.
    Gambar ini digunakan sebagai data pendukung untuk melihat karakteristik visual
    dari setiap kelas penyakit kulit.
    """)

    VIS_DIR = Path("visualizations")

    sample_image_path = VIS_DIR / "2_sample_gambar.png"

    if sample_image_path.exists():
        st.image(
            sample_image_path,
            caption="Sample gambar per kelas: Acne, Eczema, Psoriasis, dan Tinea",
            use_container_width=True
        )
    else:
        st.warning(f"File tidak ditemukan: {sample_image_path}")

    st.markdown("---")

    st.info("""
    Catatan: Pada versi dashboard deploy, hanya sample visualisasi yang ditampilkan.
    Dataset lengkap tidak dimuat langsung ke dashboard agar aplikasi lebih ringan,
    stabil, dan mudah dideploy.
    """)
# ============================================================================
# PAGE 4: MODEL PERFORMANCE
# ============================================================================

elif page == "🎯 Model Performance":
    st.markdown("# 🎯 Model Performance")

    st.info("""
    Halaman ini menampilkan hasil evaluasi model klasifikasi citra kulit pada data test.
    Dataset test terdiri dari 800 gambar, yaitu 200 gambar untuk setiap kelas:
    Acne, Eczema, Psoriasis, dan Tinea.
    """)

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Accuracy", f"{MODEL_METRICS['Accuracy']:.2f}%")
    with col2:
        st.metric("Sensitivity Macro", f"{MODEL_METRICS['Sensitivity Macro']:.2f}%")
    with col3:
        st.metric("Specificity Macro", f"{MODEL_METRICS['Specificity Macro']:.2f}%")
    with col4:
        st.metric("F1-score Macro", f"{MODEL_METRICS['F1-score Macro']:.2f}%")
    with col5:
        st.metric("AUC Macro OvR", f"{MODEL_METRICS['AUC Macro OvR']:.2f}%")

    st.markdown("---")

    df_metrics = pd.DataFrame({
        "Metric": list(MODEL_METRICS.keys()),
        "Value": list(MODEL_METRICS.values())
    })

    fig = px.bar(
        df_metrics,
        x="Metric",
        y="Value",
        text="Value",
        title="Ringkasan Metrik Evaluasi Model"
    )

    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(
        yaxis_title="Nilai (%)",
        xaxis_title="Metrik Evaluasi",
        yaxis_range=[0, 100],
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("## 📌 Interpretasi Hasil")

    st.write("""
    Model memperoleh **accuracy sebesar 87,63%**, yang menunjukkan bahwa sebagian besar gambar pada data test
    berhasil diklasifikasikan dengan benar.
    """)

    st.write("""
    Nilai **F1-score macro sebesar 88,02%** menunjukkan bahwa performa model cukup seimbang antar kelas.
    Hal ini penting karena model tidak hanya harus unggul pada satu kelas, tetapi juga harus mampu mengenali
    Acne, Eczema, Psoriasis, dan Tinea secara adil.
    """)

    st.write("""
    Nilai **sensitivity macro sebesar 87,75%** menunjukkan bahwa model cukup baik dalam mengenali gambar yang
    benar-benar termasuk ke masing-masing kelas penyakit kulit.
    """)

    st.write("""
    Nilai **specificity macro sebesar 95,78%** menunjukkan bahwa model sangat baik dalam mengenali gambar yang
    bukan termasuk suatu kelas tertentu. Sementara itu, **AUC macro OvR sebesar 0,9656** menunjukkan bahwa model
    memiliki kemampuan yang sangat baik dalam membedakan satu kelas dengan kelas lainnya.
    """)

    st.warning("""
    Sistem ini digunakan sebagai alat bantu deteksi awal, bukan sebagai pengganti diagnosis dokter.
    Pengguna tetap disarankan berkonsultasi dengan tenaga medis profesional untuk pemeriksaan lebih lanjut.
    """)

# ============================================================================
# PAGE 5: BUSINESS QUESTIONS
# ============================================================================

elif page == "📋 Business Questions":
    st.markdown("# 📋 Business Questions & Success Metrics")

    st.info("""
    Platform CAKEP dirancang sebagai **screening tool** atau alat bantu deteksi awal,
    bukan sebagai **diagnostic tool** pengganti dokter.
    """)

    bq = {
        "BQ1: Kemampuan klasifikasi model": {
            "question": "Seberapa baik model mengklasifikasikan citra kulit ke dalam empat kategori penyakit?",
            "target": "Accuracy minimal 85%",
            "metric": "Accuracy, F1-score macro, confusion matrix",
            "result": "Model memperoleh accuracy 87,63% dan F1-score macro 88,02%, sehingga target tercapai."
        },
        "BQ2: Keseimbangan performa antar kelas": {
            "question": "Apakah model memiliki performa yang seimbang pada Acne, Eczema, Psoriasis, dan Tinea?",
            "target": "F1-score macro tinggi dan variance antar kelas rendah",
            "metric": "F1-score macro, F1 variance, F1 standard deviation",
            "result": "F1-score macro sebesar 88,02% menunjukkan performa model cukup seimbang antar kelas."
        },
        "BQ3: Kemampuan mengenali kelas positif": {
            "question": "Seberapa baik model mengenali gambar yang benar-benar termasuk ke masing-masing penyakit?",
            "target": "Sensitivity macro minimal 85%",
            "metric": "Sensitivity macro",
            "result": "Sensitivity macro sebesar 87,75%, sehingga model cukup baik dalam mengenali setiap kelas penyakit."
        },
        "BQ4: Kemampuan membedakan antar kelas": {
            "question": "Apakah model mampu membedakan satu kategori penyakit dengan kategori lainnya?",
            "target": "AUC macro OvR tinggi",
            "metric": "AUC macro One-vs-Rest",
            "result": "AUC macro OvR sebesar 0,9656 menunjukkan kemampuan diskriminasi model sangat baik."
        },
        "BQ5: Kelayakan sistem sebagai alat bantu deteksi awal": {
            "question": "Apakah model layak digunakan sebagai fitur awal pada aplikasi web?",
            "target": "Metrik evaluasi utama berada di atas target dan sistem memiliki disclaimer medis",
            "metric": "Accuracy, F1-score, sensitivity, specificity, AUC",
            "result": "Model cukup layak digunakan sebagai alat bantu deteksi awal, tetapi bukan pengganti diagnosis dokter."
        }
    }

    for bq_name, details in bq.items():
        with st.expander(f"### {bq_name}", expanded=False):
            st.markdown(f"**Pertanyaan:** {details['question']}")
            st.markdown(f"**Target:** {details['target']}")
            st.markdown(f"**Metrik:** {details['metric']}")
            st.success(details["result"])

# ============================================================================
# PAGE 6: ABOUT
# ============================================================================

elif page == "🚀 About":
    st.markdown("""
    # 🚀 About CAKEP Project

    **CAKEP** adalah Capstone Project untuk platform deteksi awal kondisi kulit berbasis AI.

    ## 🎯 Project Goal

    Membuat platform berbasis web yang dapat:

    - Menerima input gambar kulit dari pengguna
    - Menganalisis gambar menggunakan model machine learning
    - Memberikan hasil klasifikasi awal
    - Menampilkan informasi awal terkait kondisi kulit
    - Memberikan disclaimer agar pengguna tetap berkonsultasi dengan tenaga medis

    ## 🦠 Target Classes

    1. **Acne**
    2. **Eczema**
    3. **Psoriasis**
    4. **Tinea**

    ## ⚠️ Important Disclaimer

    Sistem ini adalah **alat bantu deteksi awal**, bukan alat diagnosis medis.

    Hasil prediksi dari sistem tidak boleh digunakan sebagai pengganti pemeriksaan dokter.
    """)

    stats = get_dataset_stats()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Images", sum(stats["train"].values()) + sum(stats["test"].values()))
    with col2:
        st.metric("Total Classes", len(DISEASES))
    with col3:
        st.metric("Image Size", "224×224 px")

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p style='font-size: 12px; color: #888;'>
        CAKEP Capstone Project | Early Skin Disease Detection Platform | 2026
    </p>
</div>
""", unsafe_allow_html=True)