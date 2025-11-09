import streamlit as st
import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb
import datetime
import json

# --- 1. Konfigurasi Halaman ---
st.set_page_config(page_title="Prediksi Keterlambatan Penerbangan", layout="wide")
st.title('✈ Prediktor Keterlambatan Penerbangan')
st.write("Aplikasi ini memprediksi apakah penerbangan Anda akan terlambat lebih dari 15 menit menggunakan LightGBM.")

# --- 2. Muat Model dan Data Pendukung ---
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

# --- Fungsi Helper untuk Menghitung DepTime_label ---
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

# --- 3. Buat Form Input (UI) ---
col1, col2 = st.columns(2)

with col1:
    flight_date_input = st.date_input("Tanggal Penerbangan", datetime.date(2023, 1, 15))
    
    # --- (DIPERBARUI) Variabel ini kita butuhkan untuk backend, tapi peringatannya kita pindah ---
    merge_key_date_str = flight_date_input.isoformat()
    # Peringatan 'st.warning' dihapus dari sini
    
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

    delay_nas_input = st.number_input("Keterlambatan Lalu Lintas Udara (Delay_NAS)", 
                                      min_value=0, max_value=300, value=0,
                                      help="Jika diketahui ada delay NAS, masukkan di sini.")
    
    delay_last_input = st.number_input("Keterlambatan Pesawat Sblmnya (Delay_LastAircraft)", 
                                       min_value=0, max_value=300, value=0,
                                       help="Jika pesawat ini datang terlambat dari rute sebelumnya.")


# --- 4. Tombol Prediksi dan Logika Backend ---
if st.button('🚀 Prediksi Keterlambatan'):
    
    merge_key_date_obj = flight_date_input
    
    # --- (BARU) Menghitung Estimasi Waktu Kedatangan (ETA) ---
    eta_calculated = False
    try:
        # 1. Gabungkan tanggal dan jam keberangkatan terjadwal
        scheduled_departure_dt = datetime.datetime.combine(flight_date_input, time_input)
        
        # 2. Hitung total delay yang sudah diketahui saat ini (delay di darat)
        total_known_delay_min = dep_delay_input + delay_nas_input + delay_last_input
        
        # 3. Hitung waktu keberangkatan aktual (terjadwal + delay di darat)
        actual_departure_dt = scheduled_departure_dt + datetime.timedelta(minutes=total_known_delay_min)
        
        # 4. Hitung estimasi waktu kedatangan (ETA)
        estimated_arrival_dt = actual_departure_dt + datetime.timedelta(minutes=duration_input)
        
        # 5. Format untuk ditampilkan
        eta_time_str = estimated_arrival_dt.strftime("%H:%M")
        eta_date_str = estimated_arrival_dt.strftime("%Y-%m-%d")
        
        # Cek apakah mendarat di hari berikutnya
        is_next_day = (estimated_arrival_dt.date() > scheduled_departure_dt.date())
        
        eta_display = f"{eta_time_str}** pada tanggal *{eta_date_str}*"
        if is_next_day:
            eta_display += " (hari berikutnya)"
            
        # Set flag bahwa kalkulasi berhasil
        eta_calculated = True

    except Exception as e:
        st.error(f"Terjadi error saat menghitung ETA: {e}")
    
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

    # --- 6. Siapkan Input DataFrame untuk Model ---
    
    airport_to_city_map = lookup_maps['airport_to_city_map']
    airline_map = lookup_maps['airline_map']
    default_values = lookup_maps['default_values']
    airline_info = airline_map.get(airline_input, {})
    
    departure_hour = time_input.hour
    
    # (Pengecekan tanggal liburan sekarang ada di sini, menggunakan variabel yang dibuat di Langkah 3)
    is_holiday_flag = 1 if merge_key_date_str in holiday_dates else 0
    is_near_holiday_flag = 1 if merge_key_date_str in holiday_window else 0
    
    input_data = {
        'Airline': airline_input,
        'Dep_Airport': dep_airport_input,
        'Arr_Airport': arr_airport_input,
        'Dep_Delay': dep_delay_input,
        'Flight_Duration': duration_input,
        'Day_Of_Week': flight_date_input.weekday() + 1,
        'Delay_NAS': delay_nas_input,
        'Delay_LastAircraft': delay_last_input,
        'Dep_CityName': airport_to_city_map.get(dep_airport_input, 'Unknown'),
        'Arr_CityName': airport_to_city_map.get(arr_airport_input, 'Unknown'),
        'DepTime_label': get_deptime_label(departure_hour), 
        'Is_Holiday': is_holiday_flag,
        'Is_Near_Holiday': is_near_holiday_flag,
        'Distance_type': default_values.get('Distance_type', 'Unknown'),
        'Manufacturer': airline_info.get('Manufacturer', default_values.get('Manufacturer', 'Unknown')),
        'Model': airline_info.get('Model', default_values.get('Model', 'Unknown')),
        'Aicraft_age': airline_info.get('Aicraft_age', default_values.get('Aicraft_age', 0))
    }

    input_df = pd.DataFrame([input_data])
    input_df = pd.concat([
        input_df.reset_index(drop=True),
        origin_weather.reset_index(drop=True).drop(columns=['airport_id', 'merge_key_date'], errors='ignore'),
        dest_weather.reset_index(drop=True).drop(columns=['airport_id', 'merge_key_date'], errors='ignore')
    ], axis=1)
    
    input_df = input_df.fillna(0)
    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    for col in categorical_cols:
        if col in input_df.columns:
            input_df[col] = input_df[col].astype(str).astype('category')

    # --- 7. Lakukan Prediksi ---
    try:
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1] # Probabilitas delay

        st.subheader("Hasil Prediksi:")
        
        # --- (DIPINDAHKAN KE SINI) ---
        # Tampilkan peringatan HANYA JIKA tombol ditekan dan tanggalnya libur
        if is_near_holiday_flag == 1:
            st.warning("⚠ Catatan: Prediksi ini memperhitungkan kepadatan bandara di sekitar hari libur.")

        if prediction == 1:
            st.error(f"*Penerbangan Diprediksi TERLAMBAT* (Probabilitas: {probability*100:.2f}%)")
        else:
            st.success(f"*Penerbangan Diprediksi TEPAT WAKTU* (Probabilitas Terlambat: {probability*100:.2f}%)")
        
        # --- (BARU) Tampilkan ETA ---
        if eta_calculated:
            st.info(f"*Estimasi Waktu Kedatangan (ETA) Anda:* {eta_display}")
            if prediction == 1:
                st.warning("Peringatan: Model memprediksi adanya tambahan keterlambatan (di luar delay yang Anda masukkan) yang dapat mempengaruhi ETA ini.")
            else:
                st.balloons() # Efek perayaan kecil untuk prediksi tepat waktu!
                
        with st.expander("Lihat data yang digunakan untuk prediksi (setelah feature engineering)"):
            st.dataframe(input_df)

    except Exception as e:
        st.error(f"Error saat prediksi: {e}")