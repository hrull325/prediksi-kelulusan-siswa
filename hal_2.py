from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_lulus.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.sidebar.markdown("#### Halaman Prediksi 💡")
st.title("Prediksi Kelulusan Siswa")
st.write("Masukkan nilai periode 1 (G1) dan periode 2 (G2) untuk memperoleh prediksi kelulusan.")

st.subheader("Input Nilai (skala 0–20)")
col1, col2 = st.columns(2)
with col1:
    g1 = st.number_input("Nilai G1 (Periode 1)", min_value=0, max_value=20, value=12, step=1)
with col2:
    g2 = st.number_input("Nilai G2 (Periode 2)", min_value=0, max_value=20, value=12, step=1)

if st.button("Prediksi Kelulusan", type="primary"):
    # Nama dan urutan kolom harus sama dengan data training
    data_baru = pd.DataFrame([{"G1": g1, "G2": g2}])

    kelas = int(model.predict(data_baru)[0])
    proba = model.predict_proba(data_baru)[0]  # urutan: [Tidak Lulus, Lulus]

    st.subheader("Hasil Prediksi")
    m1, m2, m3 = st.columns(3)
    m1.metric("Prediksi", "Lulus" if kelas == 1 else "Tidak Lulus")
    m2.metric("Probabilitas Lulus", f"{proba[1] * 100:.1f}%")
    m3.metric("Probabilitas Tidak Lulus", f"{proba[0] * 100:.1f}%")

    if kelas == 1:
        st.success("Berdasarkan nilai G1 dan G2, siswa diprediksi **LULUS**.")
    else:
        st.error("Berdasarkan nilai G1 dan G2, siswa diprediksi **TIDAK LULUS**. "
                 "Disarankan pendampingan belajar tambahan.")

    with st.expander("Lihat data yang dikirim ke model"):
        st.dataframe(data_baru)

st.caption("Hasil merupakan estimasi model berdasarkan pola pada data latih, "
           "bukan jaminan hasil akhir siswa.")
