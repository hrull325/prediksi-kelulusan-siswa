import streamlit as st

# Konfigurasi halaman harus diletakkan sebelum komponen Streamlit lainnya
st.set_page_config(page_title="Prediksi Kelulusan Siswa", page_icon="🎓", layout="wide")

# Pendefinisian halaman
halaman_utama = st.Page("halaman_utama.py", title="Halaman Utama", icon="🏠")
hal_1 = st.Page("hal_1.py", title="EDA", icon="🔍")
hal_2 = st.Page("hal_2.py", title="Prediksi Kelulusan", icon="💡")
hal_3 = st.Page("hal_3.py", title="Evaluasi Model", icon="📊")

# Set up Navigation
pg = st.navigation([halaman_utama, hal_1, hal_2, hal_3])

# Jalankan halaman terpilih
pg.run()
