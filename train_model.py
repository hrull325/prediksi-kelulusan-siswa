"""
Melatih dan membandingkan dua model klasifikasi (Logistic Regression vs Random Forest)
untuk memprediksi status kelulusan siswa (Lulus / Tidak Lulus) dari nilai G1 dan G2.
Model terbaik disimpan ke model_lulus.pkl, hasil evaluasi disimpan ke metrik_model.json.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).parent
BATAS_LULUS = 10  # G3 >= 10 -> Lulus

# 1. Membaca data
df = pd.read_csv(BASE_DIR / "dataset" / "por2.csv")
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# 2. Membuat label kelas: 1 = Lulus, 0 = Tidak Lulus
df["Status"] = (df["G3"] >= BATAS_LULUS).astype(int)

# 3. Fitur dan target
fitur = ["G1", "G2"]
X = df[fitur]
y = df["Status"]

# 4. Membagi data latih dan data uji (stratified agar proporsi kelas terjaga)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Dua model yang dibandingkan
kandidat = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=5, class_weight="balanced", random_state=42
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
hasil = {}

for nama, model in kandidat.items():
    # Cross-validation pada data latih (dipakai untuk memilih model)
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro").mean()

    # Evaluasi pada data uji
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    hasil[nama] = {
        "cv_f1_macro": round(float(cv_f1), 4),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision_lulus": round(precision_score(y_test, pred, pos_label=1), 4),
        "recall_lulus": round(recall_score(y_test, pred, pos_label=1), 4),
        "f1_lulus": round(f1_score(y_test, pred, pos_label=1), 4),
        "precision_tidak_lulus": round(precision_score(y_test, pred, pos_label=0), 4),
        "recall_tidak_lulus": round(recall_score(y_test, pred, pos_label=0), 4),
        "f1_tidak_lulus": round(f1_score(y_test, pred, pos_label=0), 4),
        "f1_macro": round(f1_score(y_test, pred, average="macro"), 4),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }

# 6. Memilih model terbaik berdasarkan rata-rata F1-macro hasil cross-validation
model_terbaik = max(hasil, key=lambda n: hasil[n]["cv_f1_macro"])

print("=== Perbandingan Model ===")
for nama, m in hasil.items():
    print(f"\n{nama}")
    for k, v in m.items():
        print(f"  {k}: {v}")
print(f"\nModel terpilih: {model_terbaik}")

# 7. Simpan model terbaik dan hasil evaluasi
joblib.dump(kandidat[model_terbaik], BASE_DIR / "model_lulus.pkl")

ringkasan = {
    "model_terpilih": model_terbaik,
    "batas_lulus": BATAS_LULUS,
    "fitur": fitur,
    "jumlah_data": int(len(df)),
    "jumlah_data_latih": int(len(X_train)),
    "jumlah_data_uji": int(len(X_test)),
    "hasil": hasil,
}
with open(BASE_DIR / "metrik_model.json", "w", encoding="utf-8") as f:
    json.dump(ringkasan, f, indent=2)

print("Model berhasil disimpan sebagai model_lulus.pkl")
print("Hasil evaluasi disimpan sebagai metrik_model.json")
