# Cara Menjalankan Streamlit App

## ✅ Status

Streamlit sudah siap digunakan! Model regression sudah tersimpan dan aplikasi sudah dibuat.

## 🚀 Cara Menjalankan

### 1. Pastikan Model Sudah Ada

Model regression sudah tersimpan di folder `models/`:
- `knn_k-nearest_neighbors_regressor.joblib`
- `linear_linear_regression.joblib`
- `random_forest_random_forest_regressor.joblib`

### 2. Jalankan Streamlit App

Buka terminal dan jalankan:

```bash
streamlit run app/streamlit_app_regression.py
```

Atau jika menggunakan PowerShell:

```powershell
streamlit run app\streamlit_app_regression.py
```

### 3. Buka di Browser

Aplikasi akan otomatis terbuka di browser di:
- **URL**: `http://localhost:8501`

Jika tidak terbuka otomatis, buka browser dan akses URL tersebut.

## 📱 Fitur Aplikasi

1. **Model Selection**: Pilih model regression (kNN, Linear, atau Random Forest)
2. **Input Form**: Masukkan data lifestyle:
   - Age
   - Daily Screen Time
   - Sleep Quality (1-10)
   - Stress Level (1-10)
   - Days Without Social Media
   - Exercise Frequency
   - Gender
   - Social Media Platform
3. **Prediction**: Klik "Predict Happiness Index" untuk mendapatkan prediksi
4. **Visualization**: 
   - Happiness Score Gauge
   - Feature Impact Analysis
   - Input Summary

## 🎯 Contoh Penggunaan

1. Buka aplikasi di browser
2. Di sidebar, pilih model (default: K-Nearest Neighbors)
3. Klik "Load Model"
4. Isi form dengan data:
   - Age: 25
   - Daily Screen Time: 5 hours
   - Sleep Quality: 7
   - Stress Level: 5
   - Days Without Social Media: 2
   - Exercise Frequency: 3
   - Gender: Male
   - Social Media Platform: Facebook
5. Klik "Predict Happiness Index"
6. Lihat hasil prediksi (skor 0-10) dan interpretasi

## ⚠️ Troubleshooting

### Error: "Model not found"

**Solusi**: Pastikan sudah menjalankan training terlebih dahulu:
```bash
python main.py
```

### Error: "Module not found"

**Solusi**: Install dependencies:
```bash
pip install -r requirements.txt
```

### Port sudah digunakan

**Solusi**: Gunakan port lain:
```bash
streamlit run app/streamlit_app_regression.py --server.port 8502
```

### Model tidak bisa di-load

**Solusi**: 
1. Pastikan file model ada di folder `models/`
2. Cek nama file model sesuai dengan yang dicari aplikasi
3. Jika perlu, jalankan training ulang: `python main.py`

## 📊 Model yang Tersedia

- **K-Nearest Neighbors (kNN)**: Model terbaik (RMSE: 0.92, R²: 0.64)
- **Linear Regression**: Model sederhana (RMSE: 0.96, R²: 0.61)
- **Random Forest**: Model ensemble (RMSE: 1.01, R²: 0.57)

## 🎨 Fitur Visualisasi

1. **Happiness Score Gauge**: Gauge chart menunjukkan skor happiness (0-10)
2. **Feature Impact Analysis**: Bar chart menunjukkan dampak faktor lifestyle
3. **Input Summary**: Tabel ringkasan input data

## 💡 Tips

- Gunakan model **kNN** untuk hasil terbaik
- Pastikan semua field diisi dengan benar
- Skor happiness diinterpretasikan sebagai:
  - **8-10**: Very High Happiness
  - **6-8**: High Happiness
  - **4-6**: Moderate Happiness
  - **0-4**: Low Happiness

## ⚠️ Disclaimer

Aplikasi ini untuk tujuan edukasi dan penelitian. Prediksi tidak boleh digunakan sebagai pengganti diagnosis atau perawatan kesehatan mental profesional.


