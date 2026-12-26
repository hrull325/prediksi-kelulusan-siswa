# Prediksi Kelulusan Siswa (Streamlit)

Aplikasi web untuk menganalisis data dan memprediksi status kelulusan siswa (Lulus / Tidak Lulus)
berdasarkan nilai G1 dan G2. Dataset: Student Performance (Cortez & Silva, 2008) – Bahasa Portugis, 649 baris.

## Struktur
- `train_model.py` – bandingkan Logistic Regression vs Random Forest, simpan model terbaik
- `streamlit_app.py` – navigasi
- `halaman_utama.py`, `hal_1.py` (EDA), `hal_2.py` (Prediksi), `hal_3.py` (Evaluasi)
- `dataset/por2.csv`, `model_lulus.pkl`, `metrik_model.json`

## Menjalankan
```
pip install -r requirements.txt
python train_model.py          # opsional, untuk melatih ulang
streamlit run streamlit_app.py
```
