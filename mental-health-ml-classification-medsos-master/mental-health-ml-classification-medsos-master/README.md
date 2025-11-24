# Analisis Perbandingan Algoritma Regresi untuk Prediksi Happiness Index

Sistem machine learning yang memprediksi **Happiness Index** (skor kontinu 0-10) berdasarkan pola penggunaan media sosial dan faktor gaya hidup menggunakan tiga algoritma regresi: **k-Nearest Neighbors**, **Linear Regression**, dan **Random Forest**.

## 🎯 Gambaran Proyek

Proyek ini bertujuan untuk memprediksi **Happiness Index** sebagai variabel kontinu menggunakan pendekatan regresi. Sistem menggunakan feature selection berbasis statistik (Pearson Correlation, Spearman Rank Correlation, dan ANOVA F-Test) untuk memilih fitur paling relevan, kemudian membandingkan performa tiga algoritma regresi.

## 📊 Fitur yang Digunakan

### Fitur Numerik:
- **Age**: Usia seseorang
- **Daily Screen Time**: Jam penggunaan layar per hari
- **Sleep Quality**: Kualitas tidur (skala 1-10)
- **Stress Level**: Tingkat stres (skala 1-10)
- **Days Without Social Media**: Hari tanpa media sosial
- **Exercise Frequency**: Frekuensi olahraga per minggu

### Fitur Kategorikal:
- **Gender**: Jenis kelamin (Male, Female, Other)
- **Social Media Platform**: Platform media sosial utama (Facebook, LinkedIn, YouTube, X/Twitter, TikTok, Instagram)

### Target Variable:
- **Happiness Index**: Skor kontinu 0-10 (variabel target untuk regresi)

## 🏗️ Project Structure

```
mental-health-ml/
├── data/
│   ├── raw/
│   │   └── Mental_Health_and_Social_Media_Balance_Dataset.csv
│   └── processed/
│       └── merged_data.csv
├── src/
│   ├── config.py              # Configuration settings
│   ├── data_preparation.py    # Data loading, merging, and cleaning
│   ├── feature_selection.py  # Pearson, Spearman, ANOVA feature selection
│   ├── modeling.py            # kNN, Linear, Random Forest regressors
│   └── evaluation.py          # Regression metrics and visualizations
├── notebooks/
│   └── 01_eda_preprocessing.ipynb
├── models/
│   └── [trained models].joblib
├── reports/
│   ├── figures/               # Generated plots and visualizations
│   │   ├── correlation_heatmap.png
│   │   ├── anova_results.png
│   │   ├── model_comparison.png
│   │   ├── actual_vs_predicted.png
│   │   ├── residual_plots.png
│   │   └── feature_importance.png
│   └── evaluation_report.txt  # Model performance metrics
├── main.py                    # Main pipeline orchestrator
├── requirements.txt
└── README.md
```

## 🚀 Cara Menjalankan Proyek

### 📋 Prasyarat

- Python 3.8 atau lebih baru
- Git (untuk clone repository)
- Internet connection (untuk download dataset dari Kaggle, opsional)

### 1. 📥 Clone Repository

```bash
git clone <url-repository-anda>
cd mental-health-ml-classification-medsos-master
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

### 3. 📊 Data Preparation

Dataset akan otomatis di-load dari `data/raw/` jika tersedia. Untuk download dari Kaggle:

```bash
# Dataset akan otomatis didownload saat menjalankan main.py dengan --use-kaggle
python main.py --use-kaggle
```

Atau gunakan dataset lokal yang sudah ada di `data/raw/`.

### 4. 🧠 Menjalankan Complete Pipeline

Jalankan pipeline lengkap (Data Preparation → Feature Selection → Modeling → Evaluation):

```bash
# Quick run (tanpa grid search, lebih cepat)
python main.py

# Dengan grid search untuk hyperparameter tuning (lebih lama tapi lebih baik)
python main.py --grid-search

# Dengan regularization untuk Linear Regression
python main.py --regularization

# Download dataset dari Kaggle
python main.py --use-kaggle
```

**Output yang diharapkan:**

- Model tersimpan di `models/`
- Visualisasi tersimpan di `reports/figures/`
- Laporan evaluasi tersimpan di `reports/evaluation_report.txt`

## 🔬 Feature Selection Pipeline

Sistem menggunakan **3 metode feature selection** berdasarkan tipe data:

### 1. Pearson Correlation (untuk fitur numerik)
- **Kondisi**: Input numerik → Output numerik (Happiness Index)
- **Asumsi**: Hubungan LINEAR antara fitur dan target
- **Threshold**: |r| > 0.3 dan p-value < 0.05
- **Library**: `scipy.stats.pearsonr`

### 2. Spearman Rank Correlation (untuk fitur numerik)
- **Kondisi**: Input numerik → Output numerik
- **Asumsi**: Hubungan MONOTONIC (bisa non-linear)
- **Keuntungan**: Lebih robust terhadap outliers
- **Threshold**: |ρ| > 0.3 dan p-value < 0.05
- **Library**: `scipy.stats.spearmanr`

### 3. ANOVA F-Test (untuk fitur kategorikal)
- **Kondisi**: Input kategorikal → Output numerik
- **Tujuan**: Menguji apakah mean happiness berbeda signifikan antar grup
- **Threshold**: p-value < 0.05 (signifikan)
- **Library**: `scipy.stats.f_oneway`

## 🤖 Algoritma Regresi

### 1. K-Nearest Neighbors Regressor (kNN)
- **Library**: `sklearn.neighbors.KNeighborsRegressor`
- **Hyperparameters yang di-tune**:
  - `n_neighbors`: [3, 5, 7, 9, 11]
  - `weights`: ['uniform', 'distance']
  - `metric`: ['euclidean', 'manhattan']

### 2. Linear Regression
- **Library**: `sklearn.linear_model.LinearRegression`
- **Opsi**: Bisa menggunakan Ridge Regression dengan regularization
- **Hyperparameters (Ridge)**:
  - `alpha`: [0.01, 0.1, 1.0, 10.0]

### 3. Random Forest Regressor
- **Library**: `sklearn.ensemble.RandomForestRegressor`
- **Hyperparameters yang di-tune**:
  - `n_estimators`: [50, 100, 200, 300]
  - `max_depth`: [5, 10, 15, 20, None]
  - `min_samples_split`: [2, 5, 10]
  - `min_samples_leaf`: [1, 2, 4]
  - `max_features`: ['sqrt', 'log2', None]

## 📏 Evaluation Metrics

Karena ini adalah **REGRESI**, sistem menggunakan metrik berikut untuk **SEMUA** model:

| Metrik | Formula/Deskripsi | Interpretasi |
|--------|-------------------|--------------|
| **RMSE** | √(Σ(yi - ŷi)²/n) | Makin kecil makin baik. Satuan sama dengan target (0-10) |
| **MAE** | Σ\|yi - ŷi\|/n | Rata-rata error absolut. Lebih robust terhadap outliers |
| **R² Score** | 1 - (SS_res/SS_tot) | 0-1, makin tinggi makin baik. Proporsi variansi yang dijelaskan |
| **MAPE** | (100/n) × Σ\|yi - ŷi\|/yi | Persentase error rata-rata |

## 📈 Visualisasi yang Dihasilkan

Sistem menghasilkan berbagai visualisasi:

1. **Correlation Heatmap**: Visualisasi korelasi Pearson dan Spearman dengan target
2. **ANOVA Results**: Bar chart F-statistic untuk fitur kategorikal
3. **Model Comparison**: Perbandingan RMSE, MAE, R², MAPE untuk ketiga model
4. **Actual vs Predicted**: Scatter plot actual vs predicted untuk setiap model
5. **Residual Plots**: Plot residual untuk diagnosis model
6. **Feature Importance**: Bar chart feature importance dari Random Forest

## 🔄 Experiment Pipeline

Pipeline lengkap terdiri dari 5 fase:

### Phase 1: Data Preparation
1. Load dan gabungkan dataset (dari Kaggle atau lokal)
2. Eksplorasi data (EDA): distribusi, missing values, outliers
3. Handle missing values (imputation)
4. Standardisasi nama kolom
5. Buat Happiness Index jika tidak ada (synthetic)

### Phase 2: Feature Selection
1. Pisahkan fitur numerik dan kategorikal
2. **Numerik → Pearson & Spearman correlation**
3. **Kategorikal → ANOVA F-test**
4. Gabungkan hasil dan pilih fitur final

### Phase 3: Data Splitting
1. Split data: 80% train, 20% test
2. Random state = 42 untuk reproducibility

### Phase 4: Modeling
1. **Scaling**: StandardScaler untuk fitur numerik
2. **Encoding**: OneHotEncoder untuk fitur kategorikal
3. Train ketiga model (kNN, Linear, Random Forest)
4. Hyperparameter tuning dengan GridSearchCV (opsional)
5. Evaluate pada test set

### Phase 5: Comparison & Analysis
1. Bandingkan performa ketiga model
2. Visualisasi perbandingan
3. Feature importance analysis
4. Generate comprehensive report

## 🎯 Contoh Penggunaan

### 1. 💻 Command Line (Recommended)

```bash
# Quick start
python main.py

# Dengan semua opsi
python main.py --use-kaggle --grid-search --regularization
```

### 2. 🐍 Python API

```python
import sys
from pathlib import Path
sys.path.append(str(Path("src")))

from data_preparation import prepare_data
from feature_selection import perform_feature_selection
from modeling import train_all_models
from evaluation import compare_models
from sklearn.model_selection import train_test_split
from config import TEST_SIZE, RANDOM_STATE, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN

# 1. Prepare data
df = prepare_data(use_kaggle=False, save_processed=True)

# 2. Feature selection
feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
feature_cols = [col for col in feature_cols if col != TARGET_COLUMN]
X = df[feature_cols]
y = df[TARGET_COLUMN]

feature_results = perform_feature_selection(X, y)
X_selected = X[feature_results['all_selected']]

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)

# 4. Train models
models = train_all_models(X_train, y_train, X_test, y_test)

# 5. Compare
comparison_df = compare_models(models)
print(comparison_df)
```

## 📋 Requirements

- Python 3.8+
- pandas >= 1.5.0
- numpy >= 1.21.0
- scikit-learn >= 1.1.0
- scipy >= 1.7.0 (untuk statistical tests)
- matplotlib >= 3.5.0
- seaborn >= 0.11.0
- joblib >= 1.1.0
- kagglehub >= 0.1.0 (untuk download dataset dari Kaggle)

## 🛠️ Troubleshooting

### ❌ Error yang Sering Terjadi:

**1. Error "Module not found":**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**2. Error "Dataset not found":**

- Pastikan dataset ada di `data/raw/Mental_Health_and_Social_Media_Balance_Dataset.csv`
- Atau gunakan `--use-kaggle` untuk download otomatis

**3. Error "Kaggle download failed":**

- Dataset akan fallback ke dataset lokal jika tersedia
- Atau download manual dari Kaggle dan letakkan di `data/raw/`

**4. Error Unicode di Windows:**

- Pastikan menggunakan terminal yang support UTF-8
- Atau gunakan WSL/Linux subsystem

## 📊 Dataset Sources

Proyek ini dirancang untuk menggunakan dua dataset dari Kaggle:

1. **Dataset 1**: https://www.kaggle.com/code/anikethbhosale/kaggel-1-mental-health-social-media-balance
2. **Dataset 2**: https://www.kaggle.com/code/anikethbhosale/kaggel-2-mental-health-social-media-balance

Jika dataset tidak tersedia dari Kaggle, sistem akan menggunakan dataset lokal di `data/raw/`.

## ⚠️ Disclaimer Penting

Aplikasi ini **hanya untuk tujuan edukasi dan penelitian**. Prediksi tidak boleh digunakan sebagai pengganti diagnosis atau perawatan kesehatan mental profesional. Jika Anda memiliki kekhawatiran tentang kesehatan mental, silakan konsultasikan dengan tenaga kesehatan profesional yang berkualitas.

## 🚀 Quick Start Summary

**Untuk menjalankan proyek dengan cepat:**

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run complete pipeline
python main.py

# 3. Check results
# - Models: models/
# - Reports: reports/evaluation_report.txt
# - Figures: reports/figures/
```

## ❓ FAQ (Frequently Asked Questions)

### Q: Apakah saya perlu install Python terlebih dahulu?

**A:** Ya, pastikan Python 3.8+ sudah terinstall. Download dari [python.org](https://python.org)

### Q: Bagaimana jika ada error saat install requirements?

**A:** Coba jalankan:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Q: Apakah perlu download dataset dari Kaggle?

**A:** Tidak wajib. Jika dataset lokal sudah ada di `data/raw/`, sistem akan menggunakannya. Gunakan `--use-kaggle` hanya jika ingin download otomatis.

### Q: Berapa lama waktu training?

**A:** 
- Tanpa grid search: ~1-2 menit
- Dengan grid search: ~10-30 menit (tergantung ukuran dataset)

### Q: Model mana yang terbaik?

**A:** Lihat hasil di `reports/evaluation_report.txt`. Biasanya Random Forest memberikan performa terbaik untuk dataset ini.

### Q: Bisa digunakan untuk diagnosis medis?

**A:** TIDAK! Hanya untuk edukasi dan penelitian. Konsultasi ke dokter untuk diagnosis medis.

## 🤝 Kontribusi

Kontribusi sangat diterima! Silakan submit Pull Request. Untuk perubahan besar, buka issue terlebih dahulu untuk diskusi.

## 📚 Referensi

- [Dokumentasi Scikit-learn](https://scikit-learn.org/)
- [Dokumentasi Scipy](https://docs.scipy.org/)
- [Dataset Mental Health dan Social Media](https://www.kaggle.com/datasets/prince7489/mental-health-and-social-media-balance-dataset)

## 📝 Changelog

### Version 2.0 (Current)
- ✅ Transformasi dari Classification ke Regression
- ✅ Implementasi 3 metode feature selection (Pearson, Spearman, ANOVA)
- ✅ Implementasi 3 algoritma regresi (kNN, Linear, Random Forest)
- ✅ Metrik regresi lengkap (RMSE, MAE, R², MAPE)
- ✅ Visualisasi komprehensif
- ✅ Pipeline terintegrasi dengan main.py

### Version 1.0 (Previous)
- Classification dengan Random Forest
- Target: Mental Health Status (kategorikal)
