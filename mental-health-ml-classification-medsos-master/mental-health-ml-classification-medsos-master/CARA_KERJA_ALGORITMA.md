# 🤖 Cara Kerja Algoritma: kNN, Linear Regression, dan Random Forest

## 📊 Konteks: Prediksi Happiness Index (Regression)

Ketiga algoritma ini digunakan untuk **memprediksi nilai kontinu** (Happiness Index 0-10) berdasarkan fitur-fitur input seperti Sleep Quality, Stress Level, dan Daily Screen Time.

---

## 1. 🔍 K-Nearest Neighbors (kNN) Regressor

### Konsep Dasar

**kNN adalah algoritma "lazy learning"** yang tidak membuat model eksplisit, melainkan menggunakan **data training langsung** untuk prediksi.

### Cara Kerja (Step-by-Step)

#### **Step 1: Simpan Data Training**
```
Model menyimpan semua data training:
- Sample 1: [Sleep=7, Stress=5, Screen=5] → Happiness=8.0
- Sample 2: [Sleep=6, Stress=7, Screen=7] → Happiness=6.0
- Sample 3: [Sleep=8, Stress=4, Screen=4] → Happiness=9.0
- ... (400 samples total)
```

#### **Step 2: Input Data Baru**
```
Data baru yang ingin diprediksi:
[Sleep=7.5, Stress=6, Screen=5.5] → Happiness = ?
```

#### **Step 3: Hitung Jarak ke Semua Data Training**
```
Jarak dari data baru ke setiap data training menggunakan Euclidean Distance:

Jarak ke Sample 1:
√[(7.5-7)² + (6-5)² + (5.5-5)²] = √[0.25 + 1 + 0.25] = √1.5 = 1.22

Jarak ke Sample 2:
√[(7.5-6)² + (6-7)² + (5.5-7)²] = √[2.25 + 1 + 2.25] = √5.5 = 2.35

Jarak ke Sample 3:
√[(7.5-8)² + (6-4)² + (5.5-4)²] = √[0.25 + 4 + 2.25] = √6.5 = 2.55

... (hitung untuk semua 400 samples)
```

#### **Step 4: Pilih k Nearest Neighbors**
```
Jika k=5, pilih 5 samples terdekat:

1. Sample 1: Jarak=1.22, Happiness=8.0
2. Sample 15: Jarak=1.35, Happiness=7.5
3. Sample 23: Jarak=1.48, Happiness=8.2
4. Sample 7: Jarak=1.52, Happiness=7.8
5. Sample 42: Jarak=1.65, Happiness=8.1
```

#### **Step 5: Hitung Prediksi (Average)**
```
Prediksi = Rata-rata Happiness dari k neighbors:

Prediksi = (8.0 + 7.5 + 8.2 + 7.8 + 8.1) / 5
         = 39.6 / 5
         = 7.92

Jadi, Happiness Index diprediksi = 7.92
```

### Variasi: Weighted kNN

Jika menggunakan `weights='distance'`:
```
Prediksi = Σ(Happiness_i × weight_i) / Σ(weight_i)

dimana weight_i = 1 / distance_i

Sample 1: weight = 1/1.22 = 0.82
Sample 15: weight = 1/1.35 = 0.74
...

Prediksi = (8.0×0.82 + 7.5×0.74 + ...) / (0.82 + 0.74 + ...)
         = 7.95
```

**Neighbor yang lebih dekat memiliki bobot lebih besar!**

### Kelebihan kNN
- ✅ **Sederhana**: Mudah dipahami dan diimplementasi
- ✅ **Non-parametric**: Tidak membuat asumsi tentang distribusi data
- ✅ **Adaptif**: Dapat menangkap pola non-linear
- ✅ **Interpretable**: Bisa lihat neighbors yang digunakan

### Kekurangan kNN
- ❌ **Lambat untuk prediksi**: Harus hitung jarak ke semua data
- ❌ **Sensitif terhadap noise**: Outlier bisa mempengaruhi prediksi
- ❌ **Sensitif terhadap skala**: Perlu normalisasi/standardisasi
- ❌ **Pilih k optimal**: Harus tune parameter k

### Hyperparameters kNN
- **n_neighbors (k)**: Jumlah neighbors (3, 5, 7, 9, 11)
- **weights**: 'uniform' atau 'distance'
- **metric**: 'euclidean' atau 'manhattan'

---

## 2. 📈 Linear Regression

### Konsep Dasar

**Linear Regression mencari garis lurus** yang paling baik memprediksi target berdasarkan fitur.

### Cara Kerja (Step-by-Step)

#### **Step 1: Model Matematika**
```
Happiness = β₀ + β₁×Sleep + β₂×Stress + β₃×Screen + ε

dimana:
- β₀ = intercept (bias)
- β₁, β₂, β₃ = koefisien (weights)
- ε = error
```

#### **Step 2: Training - Mencari Koefisien Optimal**
```
Tujuan: Cari β₀, β₁, β₂, β₃ yang meminimalkan error

Error = Σ(Happiness_aktual - Happiness_prediksi)²

Menggunakan metode Least Squares:
- Hitung gradient
- Update koefisien iteratively
- Stop ketika error minimum
```

#### **Step 3: Hasil Training (Contoh)**
```
Setelah training, didapat koefisien:

β₀ = 2.5
β₁ = 0.8  (Sleep Quality)
β₂ = -0.6 (Stress Level, negatif karena mengurangi happiness)
β₃ = -0.4 (Screen Time, negatif karena mengurangi happiness)

Model: Happiness = 2.5 + 0.8×Sleep - 0.6×Stress - 0.4×Screen
```

#### **Step 4: Prediksi Data Baru**
```
Input baru:
Sleep = 7.5
Stress = 6
Screen = 5.5

Prediksi:
Happiness = 2.5 + 0.8×7.5 - 0.6×6 - 0.4×5.5
          = 2.5 + 6.0 - 3.6 - 2.2
          = 2.7

Tunggu, ini terlalu rendah! Mungkin perlu scaling...

Setelah scaling (StandardScaler):
Sleep_scaled = 0.5
Stress_scaled = 0.3
Screen_scaled = -0.2

Happiness = 8.0 + 1.2×0.5 - 0.8×0.3 - 0.6×(-0.2)
          = 8.0 + 0.6 - 0.24 + 0.12
          = 8.48
```

### Visualisasi

```
Happiness Index
    ↑
10  |                    ●
    |              ●
 8  |        ●
    |  ●
 6  |
    |
 4  |●
    |
 2  |
    |
 0  +----+----+----+----+----+----+----+----+----+----→ Sleep Quality
    0    2    4    6    8    10

Garis lurus = Model Linear Regression
Titik-titik = Data training
```

### Variasi: Ridge Regression

**Ridge menambahkan regularization** untuk mencegah overfitting:

```
Error = Σ(Happiness_aktual - Happiness_prediksi)² + α×Σ(βᵢ²)

α (alpha) = regularization strength
- α kecil: Model lebih fleksibel (mendekati Linear biasa)
- α besar: Model lebih sederhana (koefisien lebih kecil)
```

### Kelebihan Linear Regression
- ✅ **Cepat**: Training dan prediksi sangat cepat
- ✅ **Interpretable**: Koefisien mudah diinterpretasi
- ✅ **Efisien**: Tidak perlu menyimpan data training
- ✅ **Stable**: Tidak sensitif terhadap noise kecil

### Kekurangan Linear Regression
- ❌ **Asumsi linearitas**: Hanya bisa menangkap hubungan linear
- ❌ **Sensitif terhadap outliers**: Outlier bisa mempengaruhi garis
- ❌ **Tidak bisa non-linear**: Tidak bisa menangkap pola kompleks

### Hyperparameters Linear Regression
- **fit_intercept**: Apakah menggunakan intercept (bias)
- **normalize**: Apakah normalize fitur (sekarang deprecated, gunakan StandardScaler)

### Hyperparameters Ridge Regression
- **alpha**: Regularization strength (0.01, 0.1, 1.0, 10.0)

---

## 3. 🌳 Random Forest Regressor

### Konsep Dasar

**Random Forest adalah ensemble** dari banyak Decision Tree. Setiap tree membuat prediksi, lalu hasilnya di-average.

### Cara Kerja (Step-by-Step)

#### **Step 1: Buat Banyak Decision Trees**

```
Random Forest membuat 100-300 Decision Trees (n_estimators)

Tree 1:                    Tree 2:                    Tree 3:
    Sleep < 7?                Stress < 5?                Screen < 6?
    /      \                  /      \                  /      \
  Yes       No              Yes       No              Yes       No
  /          \              /          \              /          \
H=6.5      Stress < 6?    H=8.2      Sleep < 8?    H=7.8      H=6.2
           /      \                  /      \
         Yes       No              Yes       No
         /          \              /          \
       H=7.2      H=8.5        H=9.1      H=7.0
```

#### **Step 2: Setiap Tree Dibuat dengan Randomness**

**Bootstrap Sampling:**
```
Dari 400 samples training:
- Tree 1: Ambil 400 samples random (boleh duplikat)
- Tree 2: Ambil 400 samples random (boleh duplikat)
- Tree 3: Ambil 400 samples random (boleh duplikat)
- ...
```

**Random Feature Selection:**
```
Dari 3 fitur (Sleep, Stress, Screen):
- Tree 1: Pilih 2 fitur random (misal: Sleep, Stress)
- Tree 2: Pilih 2 fitur random (misal: Stress, Screen)
- Tree 3: Pilih 2 fitur random (misal: Sleep, Screen)
- ...
```

#### **Step 3: Training Setiap Tree**

**Decision Tree Training:**
```
Untuk setiap tree:
1. Mulai dari root node (semua data)
2. Cari split terbaik yang meminimalkan error:
   - Coba semua fitur
   - Coba semua threshold
   - Pilih yang error paling kecil
3. Split data menjadi 2 groups
4. Ulangi untuk setiap child node
5. Stop ketika:
   - Sudah mencapai max_depth
   - Atau samples terlalu sedikit (min_samples_split)
```

**Contoh Split:**
```
Node awal: 400 samples, Happiness mean = 8.0

Coba split di Sleep = 7:
- Left: Sleep < 7 → 150 samples, Happiness mean = 6.5
- Right: Sleep >= 7 → 250 samples, Happiness mean = 8.8
- Error reduction = bagus!

Coba split di Stress = 5:
- Left: Stress < 5 → 200 samples, Happiness mean = 8.5
- Right: Stress >= 5 → 200 samples, Happiness mean = 7.5
- Error reduction = kurang bagus

Pilih split di Sleep = 7!
```

#### **Step 4: Prediksi dengan Semua Trees**

```
Input baru:
[Sleep=7.5, Stress=6, Screen=5.5]

Tree 1 prediksi: 7.8
Tree 2 prediksi: 8.1
Tree 3 prediksi: 7.9
Tree 4 prediksi: 8.0
Tree 5 prediksi: 7.7
...
Tree 100 prediksi: 8.2

Final Prediction = Average dari semua trees:
= (7.8 + 8.1 + 7.9 + 8.0 + 7.7 + ... + 8.2) / 100
= 7.95
```

### Visualisasi Decision Tree

```
                    Sleep < 7?
                   /          \
              Yes /            \ No
                 /              \
          Stress < 6?        Screen < 5?
         /          \        /          \
      Yes/          \No    Yes/          \No
       /              \     /              \
    H=6.5          H=7.2  H=8.5          H=9.0
```

### Feature Importance

**Random Forest bisa menghitung feature importance:**

```
Feature Importance = Rata-rata pengurangan error dari semua trees

Sleep Quality:    0.45 (45%)  ← Paling penting!
Stress Level:     0.35 (35%)
Screen Time:      0.20 (20%)
```

### Kelebihan Random Forest
- ✅ **Powerful**: Dapat menangkap pola non-linear kompleks
- ✅ **Robust**: Tidak mudah overfitting (karena averaging)
- ✅ **Feature importance**: Bisa lihat fitur paling penting
- ✅ **Handles missing values**: Bisa handle data tidak lengkap
- ✅ **No scaling needed**: Tidak perlu normalisasi

### Kekurangan Random Forest
- ❌ **Black box**: Sulit diinterpretasi (banyak trees)
- ❌ **Lambat**: Training dan prediksi lebih lambat
- ❌ **Memory**: Butuh banyak memory untuk menyimpan trees
- ❌ **Overfitting risk**: Bisa overfit jika tidak di-tune dengan baik

### Hyperparameters Random Forest
- **n_estimators**: Jumlah trees (50, 100, 200, 300)
- **max_depth**: Kedalaman maksimal tree (5, 10, 15, 20, None)
- **min_samples_split**: Minimum samples untuk split (2, 5, 10)
- **min_samples_leaf**: Minimum samples di leaf (1, 2, 4)
- **max_features**: Jumlah fitur untuk split ('sqrt', 'log2', None)

---

## 📊 Perbandingan Ketiga Algoritma

### 1. **Kompleksitas Model**

| Algoritma | Model Complexity | Interpretability |
|-----------|-----------------|------------------|
| **kNN** | Tidak ada model (lazy) | ⭐⭐⭐ (Bisa lihat neighbors) |
| **Linear** | Sederhana (garis lurus) | ⭐⭐⭐⭐⭐ (Koefisien jelas) |
| **Random Forest** | Kompleks (banyak trees) | ⭐ (Black box) |

### 2. **Kemampuan Menangkap Pola**

| Algoritma | Linear | Non-Linear | Kompleks |
|-----------|--------|------------|----------|
| **kNN** | ✅ | ✅ | ✅ |
| **Linear** | ✅ | ❌ | ❌ |
| **Random Forest** | ✅ | ✅ | ✅✅ |

### 3. **Speed**

| Algoritma | Training | Prediction |
|-----------|----------|------------|
| **kNN** | ⚡⚡⚡⚡⚡ (Tidak ada training) | 🐌 (Hitung jarak ke semua data) |
| **Linear** | ⚡⚡⚡⚡⚡ (Sangat cepat) | ⚡⚡⚡⚡⚡ (Sangat cepat) |
| **Random Forest** | 🐌 (Butuh waktu) | 🐌 (Harus prediksi semua trees) |

### 4. **Hasil di Proyek Ini**

| Algoritma | RMSE | R² | Ranking |
|-----------|------|-----|---------|
| **kNN** | 0.9226 | 0.6417 | 🥇 **Terbaik** |
| **Linear** | 0.9637 | 0.6090 | 🥈 |
| **Random Forest** | 1.0132 | 0.5678 | 🥉 |

**Mengapa kNN terbaik?**
- Dataset kecil (500 samples) → kNN cocok
- Pola non-linear → kNN bisa menangkap
- Random Forest mungkin overfit atau terlalu kompleks

---

## 🎯 Kapan Menggunakan Masing-Masing?

### Gunakan **kNN** jika:
- ✅ Dataset kecil-medium (< 10,000 samples)
- ✅ Pola non-linear
- ✅ Perlu interpretability (lihat neighbors)
- ✅ Data sudah normalized

### Gunakan **Linear Regression** jika:
- ✅ Hubungan linear jelas
- ✅ Perlu interpretability tinggi
- ✅ Dataset besar (cepat)
- ✅ Baseline model

### Gunakan **Random Forest** jika:
- ✅ Dataset besar-medium
- ✅ Pola sangat kompleks
- ✅ Perlu feature importance
- ✅ Tidak perlu interpretability detail

---

## 💡 Kesimpulan

### Cara Kerja Singkat:

1. **kNN**: Cari k data training terdekat → Average nilai mereka
2. **Linear**: Cari garis lurus terbaik → Hitung prediksi dengan formula
3. **Random Forest**: Buat banyak decision trees → Average prediksi mereka

### Untuk Proyek Ini:

**kNN adalah pilihan terbaik** karena:
- ✅ Dataset kecil (500 samples)
- ✅ Pola non-linear
- ✅ Performa terbaik (R² = 64%)
- ✅ Cukup interpretable

---

## 📚 Referensi Visual

### kNN:
```
Data Baru (●) mencari 5 neighbors terdekat (○)
dan average nilai mereka

    Happiness
    ↑
10  |        ○
    |      ○ ● ○
 8  |    ○     ○
    |
 6  |
    +----+----+----+----→ Sleep
```

### Linear Regression:
```
Garis lurus yang paling fit dengan data

    Happiness
    ↑
10  |        ●
    |      ●
 8  |    ●     ← Garis prediksi
    |  ●
 6  |●
    +----+----+----+----→ Sleep
```

### Random Forest:
```
Banyak decision trees yang bekerja bersama

Tree 1: 7.8
Tree 2: 8.1
Tree 3: 7.9
...      ...
Tree 100: 8.2

Average = 7.95 ← Final prediction
```

---

**Semoga penjelasan ini membantu memahami cara kerja ketiga algoritma!** 🎉

