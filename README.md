# Mental Health Prediction System

Sistem machine learning yang memprediksi status kesehatan mental berdasarkan pola penggunaan media sosial dan faktor gaya hidup menggunakan algoritma Random Forest.

## 🎯 Gambaran Proyek

Proyek ini bertujuan untuk memprediksi status kesehatan mental (Sehat/Risiko Sedang/Risiko Tinggi) berdasarkan berbagai faktor gaya hidup dan penggunaan media sosial. Sistem menggunakan Random Forest classifier yang dilatih dengan fitur seperti usia, penggunaan media sosial harian, kualitas tidur, tingkat stres, dan indeks kebahagiaan.

## 📊 Fitur yang Digunakan

- **Age**: Usia seseorang
- **Daily Screen Time**: Jam penggunaan layar per hari
- **Sleep Quality**: Kualitas tidur (skala 1-10)
- **Stress Level**: Tingkat stres (skala 1-10)
- **Days Without Social Media**: Hari tanpa media sosial
- **Exercise Frequency**: Frekuensi olahraga per minggu
- **Happiness Index**: Indeks kebahagiaan (skala 1-10)
- **Gender**: Jenis kelamin
- **Social Media Platform**: Platform media sosial utama

## 🏗️ Project Structure

```
mental-health-ml/
├── data/
│   ├── raw/
│   │   └── Mental_Health_and_Social_Media_Balance_Dataset.csv
│   └── processed/
├── notebooks/
│   └── 01_eda_preprocessing.ipynb
├── src/
│   ├── config.py              # Configuration settings
│   ├── features.py            # Feature preprocessing pipeline
│   ├── train.py               # Model training script
│   ├── evaluate.py            # Model evaluation script
│   └── infer.py               # Inference and prediction functions
├── app/
│   └── streamlit_app.py       # Streamlit web application
├── models/
│   ├── pipeline.joblib        # Trained model
│   └── label_mapping.json     # Label mapping
├── reports/
│   ├── figures/               # Generated plots and visualizations
│   └── metrics.txt           # Model performance metrics
├── requirements.txt
└── README.md
```

## 🚀 Cara Menjalankan Proyek

### 📋 Prasyarat

- Python 3.8 atau lebih baru
- Git (untuk clone repository)
- Internet connection (untuk download dataset)

### 1. 📥 Clone Repository

Buka terminal/command prompt dan jalankan:

```bash
git clone <url-repository-anda>
cd mental-health-ml
```

### 2. 🔧 Install Dependencies

Install semua package yang diperlukan:

```bash
pip install -r requirements.txt
```

**Catatan:** Jika ada error, coba gunakan:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. 📊 Download Dataset

Dataset akan otomatis didownload saat training. Atau download manual:

```bash
python download_dataset.py
```

### 4. 🧠 Training Model

Jalankan training untuk membuat model:

```bash
python src/train.py
```

**Output yang diharapkan:**

- Model tersimpan di `models/pipeline.joblib`
- Label mapping tersimpan di `models/label_mapping.json`
- Visualisasi tersimpan di `reports/figures/`

### 5. 🧪 Testing Model

Test model untuk memastikan tidak ada overfitting:

```bash
python simple_model_test.py
```

### 6. 🌐 Jalankan Web Application

Buka aplikasi web di browser:

```bash
streamlit run app/streamlit_app.py
```

**Aplikasi akan terbuka di:** `http://localhost:8501`

### 7. 🎯 Demo Cepat

Untuk melihat contoh prediksi:

```bash
python demo.py
```

## 📈 Performa Model

Model Random Forest mencapai performa berikut:

- **Accuracy**: 96% (sangat baik!)
- **F1-Score**: 95.5% (sangat baik!)
- **Overfitting**: TIDAK ADA (gap < 5%)
- **Stability**: SANGAT STABIL (CV std < 2%)

### 🎯 Status Model: **EXCELLENT** ✅

## 🎨 Fitur Web Application

Aplikasi Streamlit menyediakan:

- **Form Input Interaktif**: Form yang mudah digunakan untuk memasukkan data
- **Prediksi Real-time**: Prediksi status kesehatan mental secara instan
- **Skor Confidence**: Distribusi probabilitas untuk setiap kelas
- **Feature Importance**: Visualisasi fitur paling penting
- **Informasi Model**: Detail model dan metrik performa

## 🛠️ Troubleshooting

### ❌ Error yang Sering Terjadi:

**1. Error "Module not found":**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**2. Error "Model not found":**

```bash
python src/train.py
```

**3. Error Streamlit tidak bisa diakses:**

```bash
# Cek port 8501
netstat -an | findstr 8501

# Atau gunakan port lain
streamlit run app/streamlit_app.py --server.port 8502
```

**4. Error Unicode di Windows:**

- Pastikan menggunakan terminal yang support UTF-8
- Atau gunakan WSL/Linux subsystem

## 📊 Visualisasi yang Dihasilkan

Sistem menghasilkan berbagai visualisasi:

- **Confusion Matrix**: Visualisasi performa model
- **ROC Curves**: Kurva Receiver Operating Characteristic
- **Feature Importance**: Fitur paling berpengaruh
- **Class Distribution**: Distribusi target variable
- **Correlation Heatmap**: Hubungan antar fitur

## 🔍 Contoh Penggunaan

### 1. 🌐 Web Interface (Paling Mudah)

1. Buka browser ke `http://localhost:8501`
2. Klik "Load Model" di sidebar
3. Isi form dengan data yang ingin diprediksi
4. Klik "Predict Mental Health Status"
5. Lihat hasil prediksi dan confidence score

### 2. 💻 Command Line

```bash
# Demo dengan contoh data
python demo.py

# Testing model
python simple_model_test.py
```

### 3. 🐍 Python API

```python
from src.infer import MentalHealthPredictor

# Inisialisasi predictor
predictor = MentalHealthPredictor()
predictor.load_model()

# Prediksi single
result = predictor.predict_single(
    age=25,
    daily_screen_time=5.0,
    sleep_quality=7.0,
    stress_level=6.0,
    days_without_social_media=2.0,
    exercise_frequency=3.0,
    happiness_index=8.0,
    gender="Male",
    social_media_platform="Facebook"
)

print(f"Prediksi: {result['predicted_label']}")
print(f"Confidence: {result['confidence']:.1%}")
```

## 🧪 Arsitektur Model

### Pipeline Preprocessing

1. **Penanganan Missing Value**: Imputasi mean untuk fitur numerik
2. **Feature Scaling**: StandardScaler untuk fitur numerik
3. **Categorical Encoding**: OneHotEncoder untuk fitur kategorik
4. **Class Balancing**: SMOTE untuk menangani ketidakseimbangan kelas

### Model Random Forest

- **Algoritma**: Random Forest Classifier
- **Jumlah Pohon**: 300 estimators
- **Kedalaman**: Tidak terbatas (None)
- **Splitting**: Minimum 2 samples per split
- **Class Weight**: Balanced untuk menangani ketidakseimbangan kelas

## 🎯 Fitur Paling Penting

Berdasarkan analisis feature importance:

1. **Happiness Index**: 47.8% (paling penting!)
2. **Daily Screen Time**: 13.0%
3. **Stress Level**: 8.5%
4. **Sleep Quality**: 7.4%
5. **Age**: 6.2%
6. **Days Without Social Media**: 4.2%
7. **Exercise Frequency**: 4.2%

## 📋 Requirements

- Python 3.8+
- pandas >= 1.5.0
- numpy >= 1.21.0
- scikit-learn >= 1.1.0
- imbalanced-learn >= 0.9.0
- matplotlib >= 3.5.0
- seaborn >= 0.11.0
- streamlit >= 1.20.0
- plotly >= 5.10.0
- kagglehub >= 0.1.0

## ⚠️ Disclaimer Penting

Aplikasi ini **hanya untuk tujuan edukasi dan penelitian**. Prediksi tidak boleh digunakan sebagai pengganti diagnosis atau perawatan kesehatan mental profesional. Jika Anda memiliki kekhawatiran tentang kesehatan mental, silakan konsultasikan dengan tenaga kesehatan profesional yang berkualitas.

## 🚀 Quick Start Summary

**Untuk menjalankan proyek dengan cepat:**

```bash
# 1. Clone repository
git clone <url-repository>
cd mental-health-ml

# 2. Install dependencies
pip install -r requirements.txt

# 3. Training model
python src/train.py

# 4. Jalankan web app
streamlit run app/streamlit_app.py
```

**Buka browser ke:** `http://localhost:8501`

## ❓ FAQ (Frequently Asked Questions)

### Q: Apakah saya perlu install Python terlebih dahulu?

**A:** Ya, pastikan Python 3.8+ sudah terinstall. Download dari [python.org](https://python.org)

### Q: Bagaimana jika ada error saat install requirements?

**A:** Coba jalankan:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Q: Model tidak bisa di-load, kenapa?

**A:** Pastikan sudah menjalankan training terlebih dahulu:

```bash
python src/train.py
```

### Q: Streamlit tidak bisa diakses di browser?

**A:** Coba port lain:

```bash
streamlit run app/streamlit_app.py --server.port 8502
```

### Q: Apakah model ini akurat?

**A:** Model mencapai 96% accuracy dan tidak ada overfitting. Sangat baik untuk tujuan edukasi.

### Q: Bisa digunakan untuk diagnosis medis?

**A:** TIDAK! Hanya untuk edukasi dan penelitian. Konsultasi ke dokter untuk diagnosis medis.

## 🤝 Kontribusi
Kontribusi sangat diterima! Silakan submit Pull Request. Untuk perubahan besar, buka issue terlebih dahulu untuk diskusi.
## 📚 Referensi

- [Dokumentasi Scikit-learn](https://scikit-learn.org/)
- [Dokumentasi Streamlit](https://docs.streamlit.io/)
- [Dataset Mental Health dan Social Media](https://www.kaggle.com/datasets/prince7489/mental-health-and-social-media-balance-dataset)
