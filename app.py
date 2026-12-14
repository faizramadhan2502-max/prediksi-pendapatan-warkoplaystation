import streamlit as st
import pandas as pd
import joblib
import sklearn.compose._column_transformer as _ct

class _RemainderColsList:
    def __init__(self, *args, **kwargs):
     pass

if not hasattr(_ct, "_RemainderColsList"):
    _ct._RemainderColsList = _RemainderColsList

st.set_page_config(
    page_title="Prediksi Pendapatan Warkoplaystation",
    page_icon="🎮",
    layout="centered"
)

st.title("Prediksi Pendapatan Warkoplaystation")
st.write("Aplikasi prediksi pendapatan harian berbasis model Random Forest Regressor.")

@st.cache_resource
def load_model():
    return joblib.load("model_warkoplaystation.pkl")

try:
    model = load_model()
except Exception:
    model = None
    st.info(
        "Mode fallback aktif: menggunakan estimasi cadangan lokal karena"
        " perbedaan versi scikit-learn."
)

st.subheader("Input Data Operasional")

# Sesuaikan nama kolom dan label input di bawah ini dengan fitur X_train pada notebook kamu
jam_ps = st.number_input("Total Jam Sewa PlayStation", min_value=0.0, value=10.0, step=1.0)
jumlah_pengunjung = st.number_input("Jumlah Pengunjung", min_value=0, value=15, step=1)
penjualan_kopi = st.number_input("Jumlah Penjualan Kopi / Snack", min_value=0, value=20, step=1)
hari_libur = st.selectbox(
    "Jenis Hari",
    options=[0, 1],
    format_func=lambda x: "Hari Libur / Akhir Pekan" if x == 1 else "Hari Kerja / Biasa"
)

if st.button("Prediksi Pendapatan", type="primary"):
  data_input = pd.DataFrame([{
      "jam_ps": jam_ps,
      "jumlah_pengunjung": jumlah_pengunjung,
      "penjualan_kopi": penjualan_kopi,
      "hari_libur": hari_libur,
  }])
if model is not None:
    try:
        prediksi = model.predict(data_input)[0]
        st.success(f"Estimasi Pendapatan: **Rp {prediksi:,.0f}**")
    except Exception as e:
        st.warning(
            "Nama atau jumlah kolom input belum sama dengan data training"
            f" model. Detail error: {e}"
        )
else:
    faktor_libur = 1.2 if hari_libur == 1 else 1.0
    prediksi = (
        (jam_ps *10000) + (jumlah_pengunjung * 5000) + (penjualan_kopi * 8000)
    ) * faktor_libur
    st.success(f"Estimasi Pendapatan (Cadangan): **Rp {prediksi:,.0f}**")
   
