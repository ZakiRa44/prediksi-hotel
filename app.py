import datetime as dt

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Pembatalan Hotel")


@st.cache_resource
def muat_model():
    return joblib.load("model.joblib")


model = muat_model()

# Ambil daftar pilihan langsung dari model, supaya sama dengan data latih
prep = model.named_steps["prep"]
kolom_teks = list(prep.transformers_[1][2])
pilihan = dict(zip(kolom_teks, prep.named_transformers_["teks"].categories_))

st.title("Prediksi Pembatalan Pemesanan Hotel")
st.write("Isi data pemesanan, lalu klik Prediksi.")

with st.form("form"):
    kiri, kanan = st.columns(2)

    with kiri:
        tanggal = st.date_input("Tanggal kedatangan", dt.date(2018, 6, 15),
                                min_value=dt.date(2017, 7, 1),
                                max_value=dt.date(2018, 12, 31))
        lead_time = st.number_input("Lead time (hari)", 0, 500, 60)
        dewasa = st.number_input("Jumlah dewasa", 0, 4, 2)
        anak = st.number_input("Jumlah anak", 0, 10, 0)
        akhir_pekan = st.number_input("Malam akhir pekan", 0, 7, 1)
        hari_kerja = st.number_input("Malam hari kerja", 0, 17, 2)
        harga = st.number_input("Harga kamar rata-rata (euro)", 0.0, 600.0, 100.0)

    with kanan:
        makan = st.selectbox("Paket makan", pilihan["type_of_meal_plan"])
        kamar = st.selectbox("Tipe kamar", pilihan["room_type_reserved"])
        segmen = st.selectbox("Segmen pasar", pilihan["market_segment_type"])
        permintaan = st.number_input("Jumlah permintaan khusus", 0, 5, 0)
        parkir = st.checkbox("Butuh parkir mobil")
        langganan = st.checkbox("Tamu pernah menginap")
        pernah_batal = st.number_input("Pembatalan sebelumnya", 0, 13, 0)
        tidak_batal = st.number_input("Pesanan sebelumnya yang tidak batal", 0, 60, 0)

    kirim = st.form_submit_button("Prediksi")

if kirim:
    data = pd.DataFrame([{
        "no_of_adults": dewasa,
        "no_of_children": anak,
        "no_of_weekend_nights": akhir_pekan,
        "no_of_week_nights": hari_kerja,
        "type_of_meal_plan": makan,
        "required_car_parking_space": int(parkir),
        "room_type_reserved": kamar,
        "lead_time": lead_time,
        "arrival_year": tanggal.year,
        "arrival_month": tanggal.month,
        "arrival_date": tanggal.day,
        "market_segment_type": segmen,
        "repeated_guest": int(langganan),
        "no_of_previous_cancellations": pernah_batal,
        "no_of_previous_bookings_not_canceled": tidak_batal,
        "avg_price_per_room": harga,
        "no_of_special_requests": permintaan,
    }])
    peluang = model.predict_proba(data)[0, 1]

    if peluang >= 0.5:
        st.error(f"Kemungkinan DIBATALKAN (skor {peluang:.0%})")
    else:
        st.success(f"Kemungkinan TIDAK dibatalkan (skor batal {peluang:.0%})")

    st.caption("Ini perkiraan model dari data 2017-2018, bukan kepastian.")
