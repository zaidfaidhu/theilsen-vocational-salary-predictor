
import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Set Judul Aplikasi
st.set_page_config(page_title='Prediksi Gaji Vokasi', layout='centered')
st.title('​​​​​​​​🚀 Prediksi Gaji Awal Lulusan Pelatihan Vokasi')
st.markdown('---')

# --- 1. Memuat Model, Encoder, dan Scaler ---
@st.cache_resource
def load_resources():
    with open('theilsen_regressor_model.pkl', 'rb') as f_model:
        model = pickle.load(f_model)
    with open('label_encoders.pkl', 'rb') as f_le:
        le_dict = pickle.load(f_le)
    with open('standard_scaler.pkl', 'rb') as f_scaler:
        scaler = pickle.load(f_scaler)
    return model, le_dict, scaler

try:
    model, le_dict, scaler = load_resources()
except FileNotFoundError:
    st.error('File model (.pkl) tidak ditemukan. Pastikan Anda telah mengekspor model di notebook.')
    st.stop()

# --- 2. Input Pengguna ---
st.sidebar.header('Input Data Peserta')

pendidikan = st.sidebar.selectbox('Pendidikan Terakhir', ['SMA', 'SMK', 'D3', 'S1'])
jurusan = st.sidebar.selectbox('Jurusan Pelatihan', ['Otomotif', 'Desain Grafis', 'Teknik Las', 'Teknik Listrik', 'Administrasi'])
jenis_kelamin = st.sidebar.selectbox('Jenis Kelamin', ['Laki-laki', 'Wanita'])
status_bekerja = st.sidebar.selectbox('Status Bekerja Saat Ini', ['Belum Bekerja', 'Sudah Bekerja'])

usia = st.sidebar.number_input('Usia (Tahun)', min_value=15, max_value=60, value=25)
durasi_jam = st.sidebar.number_input('Durasi Pelatihan (Jam)', min_value=10, max_value=500, value=60)
nilai_ujian = st.sidebar.number_input('Nilai Ujian (0-100)', min_value=0.0, max_value=100.0, value=85.0)

# --- 3. Preprocessing Data Input ---
if st.button('Prediksi Gaji'):
    # Masukkan ke DataFrame
    input_df = pd.DataFrame({
        'Pendidikan': [pendidikan],
        'Jurusan': [jurusan],
        'Jenis_Kelamin': [jenis_kelamin],
        'Status_Bekerja': [status_bekerja],
        'Usia': [usia],
        'Durasi_Jam': [durasi_jam],
        'Nilai_Ujian': [nilai_ujian]
    })

    # 3.1. Label Encoding
    for col in ['Pendidikan', 'Jurusan']:
        input_df[col] = le_dict[col].transform(input_df[col])

    # 3.2. One-Hot Encoding (Manual Reconstruction agar sesuai df_final)
    # Inisialisasi kolom dummy dengan 0
    input_df['Jenis_Kelamin_Laki-laki'] = 1 if jenis_kelamin == 'Laki-laki' else 0
    input_df['Jenis_Kelamin_Wanita'] = 1 if jenis_kelamin == 'Wanita' else 0
    input_df['Status_Bekerja_Belum Bekerja'] = 1 if status_bekerja == 'Belum Bekerja' else 0
    input_df['Status_Bekerja_Sudah Bekerja'] = 1 if status_bekerja == 'Sudah Bekerja' else 0

    # 3.3. Pilih dan Urutkan Kolom sesuai scaler.feature_names_in_
    feature_cols = ['Durasi_Jam', 'Jenis_Kelamin_Laki-laki', 'Jenis_Kelamin_Wanita', 
                    'Jurusan', 'Nilai_Ujian', 'Pendidikan', 
                    'Status_Bekerja_Belum Bekerja', 'Status_Bekerja_Sudah Bekerja', 'Usia']
    
    X_input = input_df[feature_cols]

    # 3.4. Scaling
    X_scaled = scaler.transform(X_input)

    # --- 4. Prediksi ---
    prediksi = model.predict(X_scaled)[0]

    # --- 5. Tampilkan Hasil ---
    st.success(f'### Estimasi Gaji Pertama: Rp {prediksi:.2f} Juta')
    
    st.info(f'''
    **Detail Input:**
    * Pendidikan: {pendidikan}
    * Jurusan: {jurusan}
    * Usia: {usia} Tahun
    * Nilai Ujian: {nilai_ujian}
    ''')
