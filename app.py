import streamlit as st
import pandas as pd
import numpy as np
import pickle
import time

# =================================================================================
# 1. PENGATURAN HALAMAN & KONFIGURASI
# =================================================================================
st.set_page_config(
    page_title="Prediksi Risiko Insomnia",
    page_icon="🩺",
    layout="wide"
)

# =================================================================================
# 2. FUNGSI UNTUK MEMUAT MODEL (MENGGUNAKAN CACHE UNTUK EFISIENSI)
# =================================================================================
@st.cache_resource
def load_model():
    """Memuat model, scaler, dan label encoder dari file pickle."""
    try:
        with open('rf_tuned_model.pkl', 'rb') as file:
            model = pickle.load(file)
        with open('scaler.pkl', 'rb') as file:
            scaler = pickle.load(file)
        with open('label_encoders.pkl', 'rb') as file:
            label_encoders = pickle.load(file)
        return model, scaler, label_encoders
    except FileNotFoundError:
        st.error("Error: File model tidak ditemukan. Pastikan 'rf_tuned_model.pkl', 'scaler.pkl', dan 'label_encoders.pkl' ada di direktori yang sama.")
        return None, None, None

# Memuat model saat aplikasi pertama kali dijalankan
model, scaler, label_encoders = load_model()

# =================================================================================
# 3. TAMPILAN ANTARMUKA (USER INTERFACE)
# =================================================================================
# Header Aplikasi
st.markdown("<h1 style='text-align: center;'>🩺 Prediksi Risiko Insomnia</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Gunakan aplikasi ini untuk memprediksi kemungkinan seseorang mengalami insomnia berdasarkan data kesehatan dan gaya hidup.</p>", unsafe_allow_html=True)
st.markdown("---")

# Input Pengguna dengan Layout Dua Kolom
st.subheader("Masukkan Data Anda")
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox('Jenis Kelamin', ('Male', 'Female'), key='gender')
    age = st.slider('Umur', 25, 60, 35, key='age')
    occupation = st.selectbox('Pekerjaan',
                              ('Software Engineer', 'Doctor', 'Sales Representative', 'Teacher', 'Nurse', 'Engineer', 'Accountant', 'Scientist', 'Lawyer', 'Salesperson', 'Manager'),
                              key='occupation')
    sleep_duration = st.slider('Durasi Tidur (jam)', 0.0, 12.0, 7.0, 0.1, key='sleep_duration')
    quality_sleep = st.slider('Kualitas Tidur (skala 1-10)', 1, 10, 7, key='quality_sleep')
    daily_steps = st.slider('Langkah Harian', 1000, 15000, 8000, key='daily_steps')

with col2:
    stress_level = st.slider('Tingkat Stres (skala 1-10)', 1, 10, 5, key='stress_level')
    bmi_category = st.selectbox('Kategori BMI', ('Normal', 'Overweight', 'Obese', 'Normal Weight'), key='bmi_category')
    systolic = st.slider('Tekanan Darah Sistolik (mmHg)', 110, 180, 120, key='systolic')
    diastolic = st.slider('Tekanan Darah Diastolik (mmHg)', 60, 120, 80, key='diastolic')
    activity_level = st.slider('Aktivitas Fisik (menit/hari)', 0, 120, 30, key='activity_level')
    heart_rate = st.slider('Detak Jantung (bpm)', 50, 100, 70, key='heart_rate')

# Mengumpulkan data input menjadi DataFrame
input_data = {
    'Gender': gender, 'Age': age, 'Occupation': occupation,
    'Sleep Duration': sleep_duration, 'Quality of Sleep': quality_sleep,
    'Physical Activity Level': activity_level, 'Stress Level': stress_level,
    'BMI Category': bmi_category, 'Heart Rate': heart_rate,
    'Daily Steps': daily_steps, 'Systolic': systolic, 'Diastolic': diastolic
}
input_df = pd.DataFrame([input_data])

st.markdown("---")

# =================================================================================
# 4. LOGIKA PREDIKSI (SAAT TOMBOL DITEKAN)
# =================================================================================
if st.button('🚀 Lakukan Prediksi', use_container_width=True):
    if model and scaler and label_encoders:
        
        # Urutan fitur HARUS sama persis dengan saat pelatihan model
        feature_order = [
            'Gender', 'Age', 'Occupation', 'Sleep Duration', 'Quality of Sleep',
            'Physical Activity Level', 'Stress Level', 'BMI Category', 'Heart Rate',
            'Daily Steps', 'Systolic', 'Diastolic'
        ]
        
        # Salin DataFrame input untuk diproses
        processed_df = input_df.copy()

        # --- LANGKAH 1: LABEL ENCODING ---
        # Mengubah fitur kategorikal (teks) menjadi angka
        for col, le in label_encoders.items():
            processed_df[col] = le.transform(processed_df[col])

        # --- LANGKAH 2: PENSKALAAN (SCALING) - [PERBAIKAN ERROR] ---
        # Terapkan scaler ke seluruh DataFrame. Scaler sudah "tahu" kolom mana yang
        # harus diubah berdasarkan proses .fit() saat pelatihan.
        original_columns = processed_df.columns
        scaled_features_array = scaler.transform(processed_df)
        processed_df = pd.DataFrame(scaled_features_array, columns=original_columns)
        
        # --- LANGKAH 3: MENYUSUN ULANG URUTAN FITUR ---
        # Pastikan DataFrame yang akan diprediksi memiliki urutan kolom yang benar
        processed_df = processed_df[feature_order]

        # --- LANGKAH 4: MELAKUKAN PREDIKSI ---
        with st.spinner('Menganalisis data Anda...'):
            time.sleep(1)
            prediction = model.predict(processed_df)
            probability = model.predict_proba(processed_df)

        # --- LANGKAH 5: MENAMPILKAN HASIL PREDIKSI ---
        st.subheader("📊 Hasil Analisis")
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            if prediction[0] == 1:
                st.image("https://cdn-icons-png.flaticon.com/512/2928/2928873.png", width=120)
            else:
                st.image("https://cdn-icons-png.flaticon.com/512/1055/1055653.png", width=120)

        with res_col2:
            if prediction[0] == 1:
                confidence = probability[0][1] * 100
                st.error(f"**Risiko Terdeteksi: INSOMNIA**", icon="⚠️")
                st.write(f"Model memprediksi adanya risiko insomnia dengan keyakinan **{confidence:.2f}%**.")
                st.progress(int(confidence))
                st.warning("Disarankan untuk berkonsultasi dengan profesional kesehatan untuk evaluasi lebih lanjut.")
            else:
                confidence = probability[0][0] * 100
                st.success(f"**Risiko Rendah: TIDAK INSOMNIA**", icon="✅")
                st.write(f"Berdasarkan data Anda, model tidak mendeteksi risiko insomnia dengan keyakinan **{confidence:.2f}%**.")
                st.progress(int(confidence))
                st.info("Pertahankan gaya hidup sehat dan pola tidur yang baik.")
    else:
        st.error("Model tidak dapat dimuat. Proses prediksi tidak dapat dilanjutkan.")

st.markdown("---")
st.caption("Aplikasi ini adalah alat bantu dan bukan pengganti diagnosis medis profesional.")