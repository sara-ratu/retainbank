"""RetainBank: prototipe web prediksi churn nasabah bank (Tugas Besar Data Science).

Jalankan:  streamlit run app.py
Pastikan file model_tugas_besar_kelompok.joblib ada di folder yang sama.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model_tugas_besar_kelompok.joblib"
DEFAULT_THRESHOLD = 0.35  # hasil analisis Tahap 4 (F2 maksimum pada data latih)

# Urutan kolom harus sama dengan X_train di notebook
FEATURES = [
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
    "IsActiveMember", "EstimatedSalary", "Geography_Germany", "Geography_Spain",
    "Gender_Male",
]

st.set_page_config(page_title="RetainBank - Prediksi Churn", page_icon="🏦", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def build_row(credit, geography, gender, age, tenure, balance, products, has_card, active, salary):
    row = {
        "CreditScore": credit,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": products,
        "HasCrCard": int(has_card),
        "IsActiveMember": int(active),
        "EstimatedSalary": salary,
        "Geography_Germany": int(geography == "Germany"),
        "Geography_Spain": int(geography == "Spain"),
        "Gender_Male": int(gender == "Male"),
    }
    return pd.DataFrame([row])[FEATURES]


def retention_actions(age, products, active, geography):
    """Saran tindak lanjut berdasarkan pola churn yang ditemukan di Tahap 5."""
    actions = []
    if 41 <= age <= 60:
        actions.append("Usia 41-60 punya tingkat churn tertinggi: hubungi lewat relationship manager "
                       "dengan penawaran simpanan jangka panjang atau perencanaan pensiun.")
    if not active:
        actions.append("Nasabah tidak aktif: jalankan kampanye reaktivasi, misalnya cashback transaksi pertama.")
    if products == 1:
        actions.append("Baru memakai 1 produk: tawarkan produk kedua (kartu, tabungan berjangka, atau asuransi).")
    if products >= 3:
        actions.append("Memakai 3-4 produk dengan churn sangat tinggi di data: lakukan survei kepuasan dan tinjau biaya layanan.")
    if geography == "Germany":
        actions.append("Nasabah Jerman: churn dua kali lipat negara lain, prioritaskan tinjauan layanan lokal.")
    if not actions:
        actions.append("Pertahankan layanan saat ini dan pantau berkala.")
    return actions


st.title("🏦 RetainBank")
st.caption("Prediksi dini nasabah berisiko pergi (churn) | Tugas Besar Data Science")

if not MODEL_PATH.exists():
    st.error(f"File model tidak ditemukan: {MODEL_PATH.name}. "
             "Letakkan model_tugas_besar_kelompok.joblib di folder yang sama dengan app.py.")
    st.stop()

model = load_model()

with st.sidebar:
    st.header("Pengaturan")
    threshold = st.slider(
        "Probability threshold", 0.10, 0.90, DEFAULT_THRESHOLD, 0.05,
        help="Nasabah dengan probabilitas churn di atas threshold ditandai BERISIKO. "
             "Threshold rendah menangkap lebih banyak nasabah churn (Recall naik) tetapi lebih banyak salah tandai.",
    )
    st.markdown(
        "**Tentang model**\n\n"
        "Random Forest + SMOTE, dioptimasi dengan GridSearchCV. "
        "Pada data uji dengan threshold 0,35: Recall churn sekitar 0,85 dan ROC-AUC sekitar 0,86."
    )

st.subheader("Data nasabah")
col1, col2 = st.columns(2)
with col1:
    geography = st.selectbox("Negara", ["France", "Germany", "Spain"])
    gender = st.selectbox("Jenis kelamin", ["Female", "Male"])
    age = st.number_input("Usia", min_value=18, max_value=100, value=45)
    tenure = st.slider("Lama jadi nasabah (tahun)", 0, 10, 3)
    credit = st.number_input("Credit score", min_value=300, max_value=900, value=600)
with col2:
    balance = st.number_input("Saldo (Balance)", min_value=0.0, value=120000.0, step=1000.0)
    salary = st.number_input("Perkiraan gaji tahunan", min_value=0.0, value=80000.0, step=1000.0)
    products = st.selectbox("Jumlah produk bank", [1, 2, 3, 4])
    has_card = st.checkbox("Punya kartu kredit", value=True)
    active = st.checkbox("Nasabah aktif", value=False)

if st.button("Prediksi", type="primary", use_container_width=True):
    X_new = build_row(credit, geography, gender, age, tenure, balance, products, has_card, active, salary)
    prob = float(model.predict_proba(X_new)[0, 1])
    risky = prob >= threshold

    st.subheader("Hasil prediksi")
    st.metric("Probabilitas churn", f"{prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))
    if risky:
        st.error(f"POSITIF (BERISIKO): probabilitas {prob:.1%} melewati threshold {threshold:.2f}.")
    else:
        st.success(f"NEGATIF (AMAN): probabilitas {prob:.1%} di bawah threshold {threshold:.2f}.")

    st.markdown("**Saran tindak lanjut**")
    for a in retention_actions(age, products, active, geography):
        st.write(f"- {a}")

    with st.expander("Data yang dikirim ke model"):
        st.dataframe(X_new)

st.divider()
st.caption("Prototipe untuk simulasi akademik. Hasil prediksi adalah hubungan statistik pada dataset latih, "
           "bukan bukti sebab-akibat.")
