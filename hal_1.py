from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "dataset" / "por2.csv"
BATAS_LULUS = 10


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data = data.drop(columns=["Unnamed: 0"], errors="ignore")
    data["Status"] = (data["G3"] >= BATAS_LULUS).map({True: "Lulus", False: "Tidak Lulus"})
    return data


df = load_data()

st.sidebar.markdown("#### Halaman EDA 🔍")
st.title("Exploratory Data Analysis")
st.write("Eksplorasi data nilai siswa (G1, G2, G3) dan status kelulusan.")

kolom_nilai = ["G1", "G2", "G3"]

# Summary card
c1, c2, c3, c4 = st.columns(4)
c1.metric("Jumlah Data", len(df))
c2.metric("Jumlah Atribut", len(df.columns) - 1)  # tidak menghitung kolom Status buatan
c3.metric("Missing Values", int(df.isna().sum().sum()))
c4.metric("Persentase Lulus", f"{(df['Status'] == 'Lulus').mean() * 100:.1f}%")

st.subheader("Sampel Data")
st.dataframe(df.head())

st.subheader("Statistik Deskriptif")
st.dataframe(df[kolom_nilai].describe().T)

# Visualisasi 1: distribusi kelas
st.subheader("1. Distribusi Status Kelulusan")
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df, x="Status", order=["Lulus", "Tidak Lulus"], ax=ax)
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
ax.set_xlabel("Status")
ax.set_ylabel("Jumlah Siswa")
st.pyplot(fig)
plt.close(fig)
st.caption("Kelas tidak seimbang: siswa Lulus jauh lebih banyak. "
           "Karena itu evaluasi tidak boleh hanya melihat Accuracy.")

# Visualisasi 2: distribusi nilai akhir
st.subheader("2. Distribusi Nilai Akhir (G3)")
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(data=df, x="G3", bins=20, kde=True, ax=ax)
ax.axvline(BATAS_LULUS, color="red", linestyle="--", label="Batas lulus (10)")
ax.set_xlabel("Nilai Akhir (G3)")
ax.set_ylabel("Frekuensi")
ax.legend()
st.pyplot(fig)
plt.close(fig)

# Visualisasi 3: G1 & G2 terhadap status
st.subheader("3. Hubungan G1 dan G2 dengan Status Kelulusan")
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=df, x="G1", y="G2", hue="Status",
                hue_order=["Lulus", "Tidak Lulus"], alpha=0.7, ax=ax)
ax.set_xlabel("Nilai G1")
ax.set_ylabel("Nilai G2")
st.pyplot(fig)
plt.close(fig)

# Visualisasi 4: boxplot nilai per status
st.subheader("4. Sebaran Nilai G1 dan G2 per Status")
long_df = df.melt(id_vars="Status", value_vars=["G1", "G2"], var_name="Periode", value_name="Nilai")
fig, ax = plt.subplots(figsize=(8, 4))
sns.boxplot(data=long_df, x="Periode", y="Nilai", hue="Status",
            hue_order=["Lulus", "Tidak Lulus"], ax=ax)
st.pyplot(fig)
plt.close(fig)

# Visualisasi 5: korelasi
st.subheader("5. Korelasi Antarvariabel")
corr = df[kolom_nilai + ["studytime", "failures", "absences"]].corr()
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="Blues", vmin=-1, vmax=1, ax=ax)
st.pyplot(fig)
plt.close(fig)
st.info("Catatan: Korelasi bukan menunjukkan hubungan sebab akibat. "
        "G1 dan G2 berkorelasi sangat kuat dengan G3, sehingga dipilih sebagai fitur model.")
