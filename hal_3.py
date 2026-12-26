import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).parent
METRIK_PATH = BASE_DIR / "metrik_model.json"


@st.cache_data
def load_metrik():
    with open(METRIK_PATH, encoding="utf-8") as f:
        return json.load(f)


info = load_metrik()
hasil = info["hasil"]
terpilih = info["model_terpilih"]

st.sidebar.markdown("#### Halaman Evaluasi 📊")
st.title("Evaluasi Model")
st.write(
    f"Dua algoritma klasifikasi dibandingkan: **{', '.join(hasil.keys())}**. "
    f"Data dibagi menjadi {info['jumlah_data_latih']} data latih dan {info['jumlah_data_uji']} data uji "
    f"(stratified). Fitur: {', '.join(info['fitur'])}. Lulus jika G3 ≥ {info['batas_lulus']}."
)

st.subheader("Perbandingan Dua Model")
tabel = pd.DataFrame({
    nama: {
        "CV F1-macro (data latih)": m["cv_f1_macro"],
        "Accuracy": m["accuracy"],
        "Precision (Lulus)": m["precision_lulus"],
        "Recall (Lulus)": m["recall_lulus"],
        "F1-score (Lulus)": m["f1_lulus"],
        "Precision (Tidak Lulus)": m["precision_tidak_lulus"],
        "Recall (Tidak Lulus)": m["recall_tidak_lulus"],
        "F1-score (Tidak Lulus)": m["f1_tidak_lulus"],
        "F1-macro": m["f1_macro"],
    }
    for nama, m in hasil.items()
})
st.dataframe(tabel)
st.success(f"Model terpilih untuk serialisasi: **{terpilih}** "
           "(F1-macro cross-validation tertinggi).")

st.subheader("Confusion Matrix (Data Uji)")
cols = st.columns(len(hasil))
for col, (nama, m) in zip(cols, hasil.items()):
    with col:
        fig, ax = plt.subplots(figsize=(4, 3.5))
        sns.heatmap(m["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Tidak Lulus", "Lulus"],
                    yticklabels=["Tidak Lulus", "Lulus"], ax=ax)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title(nama + (" (terpilih)" if nama == terpilih else ""))
        st.pyplot(fig)
        plt.close(fig)

st.info(
    "Karena kelas tidak seimbang (siswa Lulus ≈ 85%), model dilatih dengan class_weight='balanced' "
    "dan evaluasi menekankan Recall kelas Tidak Lulus, yaitu kemampuan model mendeteksi "
    "siswa yang berisiko."
)
