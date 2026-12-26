import json
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).parent

st.title("🎓 Aplikasi Prediksi Kelulusan Siswa")
st.write(
    "Aplikasi analisis data dan prediksi status kelulusan siswa (**Lulus** / **Tidak Lulus**) "
    "pada mata pelajaran Bahasa Portugis berdasarkan nilai periode 1 (G1) dan periode 2 (G2)."
)

st.subheader("Latar Belakang")
st.write(
    "Deteksi dini siswa yang berisiko tidak lulus membantu sekolah memberi pendampingan "
    "sebelum ujian akhir. Aplikasi ini memanfaatkan nilai G1 dan G2 untuk memperkirakan "
    "apakah seorang siswa akan lulus (nilai akhir G3 ≥ 10 dari skala 0–20)."
)

st.subheader("Halaman Aplikasi")
st.markdown(
    "- **EDA** – eksplorasi dataset: ringkasan, statistik, dan visualisasi.\n"
    "- **Prediksi Kelulusan** – masukkan G1 dan G2, dapatkan prediksi Lulus/Tidak Lulus.\n"
    "- **Evaluasi Model** – perbandingan dua model dan hasil evaluasinya."
)

metrik_path = BASE_DIR / "metrik_model.json"
if metrik_path.exists():
    with open(metrik_path, encoding="utf-8") as f:
        info = json.load(f)
    st.info(f"Model yang digunakan aplikasi: **{info['model_terpilih']}**")

st.caption("Dataset: Student Performance (Cortez & Silva, 2008) – data mata pelajaran Bahasa Portugis.")
st.sidebar.markdown("#### Halaman Utama 🏠")
