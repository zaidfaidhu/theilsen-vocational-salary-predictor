<div align="center">

# 🚀 Prediksi Gaji Awal Lulusan Pelatihan Vokasi

**Aplikasi Web Interaktif Berbasis *Machine Learning* untuk Mengestimasi Gaji Pertama Peserta Pelatihan Vokasi Menggunakan *Robust Regression* (Theil-Sen Regressor)**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Pipeline-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)

[Tentang Proyek](#-tentang-proyek) •
[Mengapa Theil-Sen?](#-mengapa-theil-sen-regressor) •
[Arsitektur & Pipeline](#-arsitektur--pipeline-preprocessing) •
[Spesifikasi Artefak](#-spesifikasi-artefak-model) •
[Instalasi](#-instalasi--cara-menjalankan) •
[Panduan Penggunaan](#-panduan-penggunaan-aplikasi)

</div>

---

## 📖 Tentang Proyek

Lembaga pelatihan vokasi dan balai latihan kerja sering kali membutuhkan acuan kuantitatif untuk memetakan daya saing lulusannya di pasar kerja. Namun, estimasi kompensasi awal lulusan kerap dipengaruhi oleh berbagai faktor—mulai dari latar belakang pendidikan formal, bidang kejuruan, durasi jam pelatihan, hingga capaian nilai ujian akhir.

**Prediksi Gaji Awal Lulusan Pelatihan Vokasi** adalah aplikasi web berbasis **Streamlit** yang mengemas model regresi terlatih ke dalam antarmuka yang ringkas dan mudah digunakan. Aplikasi ini memungkinkan instruktur, pengelola program pelatihan, maupun calon peserta untuk melakukan simulasi estimasi gaji pertama (dalam satuan **Juta Rupiah**) secara *real-time* berdasarkan 7 parameter profil peserta.

### 🎯 Tujuan Utama
1. **Menyediakan Simulasi Berbasis Data:** Mengubah model *machine learning* statis menjadi alat bantu keputusan interaktif bagi penyelenggara pelatihan vokasi.
2. **Menjaga Konsistensi Preprocessing:** Menjamin transformasi data input pengguna (*encoding* dan *scaling*) identik dengan pipeline saat pelatihan model sehingga terhindar dari *training-serving skew*.
3. **Ketahanan Terhadap Pencilan (*Outlier Robustness*):** Memberikan estimasi gaji yang realistis dan tidak mudah terdistorsi oleh kasus ekstrem pada data historis ketenagakerjaan.

---

## 🧠 Mengapa Theil-Sen Regressor?

Data gaji di dunia nyata sering memiliki distribusi miring (*skewed*) atau mengandung pencilan (*outliers*)—misalnya lulusan tertentu yang langsung diterima di perusahaan multinasional dengan gaji jauh di atas rata-rata, atau sebaliknya.

Pada regresi linear klasik (*Ordinary Least Squares* / OLS), keberadaan beberapa titik ekstrem saja dapat menarik garis regresi secara signifikan dan membiaskan prediksi. Oleh karena itu, proyek ini menggunakan **`TheilSenRegressor`** dari `scikit-learn`:

* **Pendekatan Non-Parametrik:** Menghitung kemiringan (*slope*) dari kombinasi sub-populasi titik data dan mengambil nilai **median** sebagai estimasi parameter akhir.
* **Tahan Terhadap Pencilan:** Memiliki *breakdown point* hingga ~29,3% pada data multivariat, sehingga tetap stabil meskipun sebagian data latih mengandung *noise* atau pencilan ekstrem.
* **Konfigurasi Model Terlatih (`theilsen_regressor_model.pkl`):**
  * `fit_intercept`: `True`
  * `max_subpopulation`: `10000`
  * `max_iter`: `300`
  * `tol`: `0.001`
  * `random_state`: `42`
  * `n_features_in_`: `9` fitur terstandarisasi

---

## ⚙️ Arsitektur & Pipeline Preprocessing

Aplikasi menerima **7 variabel mentah** dari pengguna melalui *sidebar*, kemudian mentransformasikannya menjadi **9 vektor fitur numerik** yang terurut sesuai skema `StandardScaler` sebelum masuk ke model inferensi:

```mermaid
flowchart TD
    subgraph UI ["1. Input Pengguna (Streamlit Sidebar)"]
        A1["Pendidikan & Jurusan<br/>(Kategorikal Ordinal/Nominal)"]
        A2["Jenis Kelamin & Status Bekerja<br/>(Kategorikal Biner)"]
        A3["Usia, Durasi Jam & Nilai Ujian<br/>(Numerik Kontinu/Diskrit)"]
    end

    subgraph PREP ["2. Transformasi & Rekonstruksi Fitur"]
        B1["LabelEncoder<br/>(label_encoders.pkl)"]
        B2["Manual One-Hot Encoding<br/>(4 Kolom Dummy)"]
        B3["Pengurutan 9 Fitur<br/>(Sesuai feature_names_in_)"]
    end

    subgraph MODEL ["3. Normalisasi & Inferensi"]
        C1["StandardScaler<br/>(standard_scaler.pkl)"]
        C2["TheilSenRegressor<br/>(theilsen_regressor_model.pkl)"]
        C3["Output: Estimasi Gaji Pertama<br/>(Rp XX.XX Juta)"]
    end

    A1 --> B1
    A2 --> B2
    A3 --> B3
    B1 --> B3
    B2 --> B3
    B3 --> C1
    C1 --> C2
    C2 --> C3
