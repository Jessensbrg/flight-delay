import streamlit as st
import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb
import datetime
import json

# --- 1. Konfigurasi Halaman ---
st.set_page_config(page_title="Prediksi Keterlambatan Penerbangan", layout="wide")
st.title('✈️ Prediktor Keterlambatan Penerbangan')
st.write("Aplikasi ini memprediksi apakah penerbangan Anda akan terlambat lebih dari 15 menit menggunakan LightGBM.")

# --- 2. Muat Model dan Data Pendukung (DIPERBARUI) ---
@st.cache_resource
def load_assets():
    model = joblib.load('flight_delay_model.joblib')
    weather_daily = pd.read_csv('weather_daily_processed.csv')
    model_columns = joblib.load('model_columns.joblib')
    categorical_cols = joblib.load('categorical_features.joblib')
    
    with open('lookup_maps.json', 'r') as f:
        lookup_maps = json.load(f)
    
    # Ekstrak data liburan dari kamus
    holiday_dates = set(lookup_maps['holiday_dates'])
    holiday_window = set(lookup_maps['holiday_window'])
    
    # Konversi kolom tanggal di data cuaca
    weather_daily['merge_key_date'] = pd.to_datetime(weather_daily['merge_key_date']).dt.date
    
    return model, weather_daily, model_columns, categorical_cols, lookup_maps, holiday_dates, holiday_window

model, weather_daily, model_columns, categorical_cols, lookup_maps, holiday_dates, holiday_window = load_assets()

# --- (BARU) Fungsi Helper untuk Menghitung DepTime_label ---
def get_deptime_label(hour):
    """Mengubah jam (int) menjadi label kategori (string)."""
    if 5 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 17:
        return "Afternoon"
    elif 17 <= hour < 21:
        return "Evening"
    else: # Mencakup jam 21-23 dan 0-4
        return "Night"

st.subheader("Masukkan Detail Penerbangan:")

# --- 3. Buat Form Input (UI) - (DIPERBARUI) ---
col1, col2 = st.columns(2)

with col1:
    flight_date_input = st.date_input("Tanggal Penerbangan", datetime.date(2023, 1, 15))
    
    # --- (BARU) FITUR UI: Peringatan Hari Libur ---
    # Cek apakah tanggal yang dipilih ada di set hari libur/jendela liburan
    merge_key_date_str = flight_date_input.isoformat()
    if merge_key_date_str in holiday_window:
        st.warning("⚠️ **Bandara Padat:** Anda memilih tanggal di sekitar hari libur. Perkiraan kepadatan bandara akan tinggi.")
    
    time_input = st.time_input("Jam Keberangkatan Terjadwal", datetime.time(9, 30))
    
    airline_input = st.selectbox("Maskapai (Airline)", 
                                 ['Endeavor Air', 'Frontier Airlines Inc.', 'JetBlue Airways', 
                                  'Republic Airways', 'Southwest Airlines Co.', 'Delta Air Lines Inc.'])
    
    dep_delay_input = st.number_input("Keterlambatan Keberangkatan (Dep_Delay)", 
                                      min_value=-60, max_value=300, value=0,
                                      help="Masukkan 0 jika tepat waktu, atau angka negatif jika berangkat lebih awal.")

with col2:
    dep_airport_input = st.selectbox("Bandara Keberangkatan (Dep_Airport)", 
                                     ['ATL', 'LGA', 'DFW', 'ORD', 'DEN', 'LAX'])
    
    arr_airport_input = st.selectbox("Bandara Tujuan (Arr_Airport)", 
                                     ['CVG', 'BGM', 'MSP', 'FAY', 'ORD', 'ATL'])

    duration_input = st.number_input("Durasi Penerbangan (Menit)", min_value=30, max_value=600, value=120)

    # --- (BARU) Input untuk Fitur Status ---
    delay_nas_input = st.number_input("Keterlambatan Lalu Lintas Udara (Delay_NAS)", 
                                      min_value=0, max_value=300, value=0,
                                      help="Jika diketahui ada delay NAS, masukkan di sini.")
    
    delay_last_input = st.number_input("Keterlambatan Pesawat Sblmnya (Delay_LastAircraft)", 
                                       min_value=0, max_value=300, value=0,
                                       help="Jika pesawat ini datang terlambat dari rute sebelumnya.")


# --- 4. Tombol Prediksi dan Logika Backend ---
if st.button('🚀 Prediksi Keterlambatan'):
    
    merge_key_date_obj = flight_date_input
    
    # --- 5. Lakukan Feature Engineering (Cuaca) ---
    origin_weather = weather_daily[
        (weather_daily['airport_id'] == dep_airport_input) & 
        (weather_daily['merge_key_date'] == merge_key_date_obj)
    ].copy()
    origin_rename = {col: f"origin_{col}" for col in origin_weather.columns if col not in ['airport_id', 'merge_key_date']}
    origin_weather = origin_weather.rename(columns=origin_rename)
    
    dest_weather = weather_daily[
        (weather_daily['airport_id'] == arr_airport_input) & 
        (weather_daily['merge_key_date'] == merge_key_date_obj)
    ].copy()
    dest_rename = {col: f"dest_{col}" for col in dest_weather.columns if col not in ['airport_id', 'merge_key_date']}
    dest_weather = dest_weather.rename(columns=dest_rename)

    # --- 6. Siapkan Input DataFrame untuk Model (DIPERBARUI TOTAL) ---
    
    airport_to_city_map = lookup_maps['airport_to_city_map']
    airline_map = lookup_maps['airline_map']
    default_values = lookup_maps['default_values']
    airline_info = airline_map.get(airline_input, {})
    
    departure_hour = time_input.hour
    
    input_data = {
        # --- Fitur dari UI ---
        'Airline': airline_input,
        'Dep_Airport': dep_airport_input,
        'Arr_Airport': arr_airport_input,
        'Dep_Delay': dep_delay_input,
        'Flight_Duration': duration_input,
        'Day_Of_Week': flight_date_input.weekday() + 1,
        
        # --- (BARU) Fitur Status dari UI ---
        'Delay_NAS': delay_nas_input,
        'Delay_LastAircraft': delay_last_input,
        
        # --- Fitur yang Di-engineer (Menggunakan Kamus & Fungsi) ---
        'Dep_CityName': airport_to_city_map.get(dep_airport_input, 'Unknown'),
        'Arr_CityName': airport_to_city_map.get(arr_airport_input, 'Unknown'),
        'DepTime_label': get_deptime_label(departure_hour), 
        
        # --- (BARU) Fitur Kalender yang Di-engineer ---
        'Is_Holiday': 1 if merge_key_date_str in holiday_dates else 0,
        'Is_Near_Holiday': 1 if merge_key_date_str in holiday_window else 0,
        
        # --- Fitur dari Nilai Default (jika tidak diinput) ---
        'Distance_type': default_values.get('Distance_type', 'Unknown'),
        'Manufacturer': airline_info.get('Manufacturer', default_values.get('Manufacturer', 'Unknown')),
        'Model': airline_info.get('Model', default_values.get('Model', 'Unknown')),
        'Aicraft_age': airline_info.get('Aicraft_age', default_values.get('Aicraft_age', 0))
    }

    # (Sisa kode tidak berubah)
    input_df = pd.DataFrame([input_data])
    input_df = pd.concat([
        input_df.reset_index(drop=True),
        origin_weather.reset_index(drop=True).drop(columns=['airport_id', 'merge_key_date'], errors='ignore'),
        dest_weather.reset_index(drop=True).drop(columns=['airport_id', 'merge_key_date'], errors='ignore')
    ], axis=1)
    
    # Isi NaN jika data cuaca tidak ditemukan (diisi 0 seperti di notebook)
    input_df = input_df.fillna(0)
    
    # Pastikan urutan kolom SAMA PERSIS dengan saat pelatihan
    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    # Ubah tipe data kategorikal SAMA PERSIS dengan saat pelatihan
    for col in categorical_cols:
        if col in input_df.columns:
            # Pastikan kolom adalah string sebelum diubah ke kategori
            input_df[col] = input_df[col].astype(str).astype('category')

    # --- 7. Lakukan Prediksi ---
    try:
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1] # Probabilitas delay

        st.subheader("Hasil Prediksi:")
        if prediction == 1:
            st.error(f"**Penerbangan Diprediksi TERLAMBAT** (Probabilitas: {probability*100:.2f}%)")
        else:
            st.success(f"**Penerbangan Diprediksi TEPAT WAKTU** (Probabilitas Terlambat: {probability*100:.2f}%)")
            
        with st.expander("Lihat data yang digunakan untuk prediksi (setelah feature engineering)"):
            st.dataframe(input_df)

    except Exception as e:
        st.error(f"Error saat prediksi: {e}")