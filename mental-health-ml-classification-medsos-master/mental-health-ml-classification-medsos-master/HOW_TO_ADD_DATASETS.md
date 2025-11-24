# Cara Menambahkan Dataset Tambahan

## 📋 Informasi Saat Ini

Saat ini sistem hanya menggunakan **1 dataset** dari folder `data/raw/`:
- `Mental_Health_and_Social_Media_Balance_Dataset.csv` (500 rows)

## ✅ Solusi: Sistem Sekarang Otomatis Load Semua Dataset

Saya sudah memodifikasi kode agar **otomatis memuat semua file CSV** di folder `data/raw/` dan menggabungkannya!

## 🚀 Cara Menambahkan Dataset Tambahan

### Langkah 1: Letakkan Dataset di Folder `data/raw/`

Copy semua file CSV dataset Anda ke folder:
```
data/raw/
```

Contoh:
```
data/raw/
├── Mental_Health_and_Social_Media_Balance_Dataset.csv
├── dataset_tambahan_1.csv
├── dataset_tambahan_2.csv
└── dataset_tambahan_3.csv
```

### Langkah 2: Pastikan Format Kolom Konsisten

Dataset harus memiliki kolom yang sama atau mirip. Sistem akan otomatis:
- ✅ Standardisasi nama kolom
- ✅ Merge semua dataset
- ✅ Handle missing values
- ✅ Remove duplicates

### Langkah 3: Hapus File Processed (Opsional)

Jika ingin memproses ulang dengan dataset baru, hapus file processed:
```bash
# Windows PowerShell
Remove-Item data\processed\merged_data.csv

# Atau hapus manual dari folder
```

### Langkah 4: Jalankan Pipeline

```bash
python main.py
```

Sistem akan:
1. ✅ Otomatis menemukan semua CSV files di `data/raw/`
2. ✅ Load semua dataset
3. ✅ Merge menjadi satu dataset unified
4. ✅ Lanjutkan ke feature selection dan modeling

## 📊 Contoh Output

Ketika ada multiple datasets, output akan seperti ini:

```
[INFO] Found 3 CSV file(s) in data/raw/:
  - Loading: Mental_Health_and_Social_Media_Balance_Dataset.csv
    Shape: (500, 10), Columns: 10
  - Loading: dataset_tambahan_1.csv
    Shape: (300, 10), Columns: 10
  - Loading: dataset_tambahan_2.csv
    Shape: (200, 10), Columns: 10

============================================================
MERGING DATASETS
============================================================

Dataset 1 shape: (500, 10)
Dataset 2 shape: (300, 10)

[OK] Merged dataset shape: (800, 10)
```

## ⚠️ Catatan Penting

1. **Nama Kolom**: Pastikan kolom memiliki nama yang mirip atau sama. Sistem akan otomatis standardisasi:
   - `age` → `Age`
   - `daily_screen_time` → `Daily_Screen_Time(hrs)`
   - `happiness_index` → `Happiness_Index(1-10)`
   - dll.

2. **Format Data**: 
   - File harus dalam format CSV
   - Encoding: UTF-8 (recommended)
   - Delimiter: comma (,)

3. **Duplikat**: Sistem akan otomatis menghapus duplikat berdasarkan `User_ID` (jika ada) atau row duplicates

4. **Missing Values**: Sistem akan otomatis handle missing values dengan:
   - Numerik: Median imputation
   - Kategorikal: Mode imputation

## 🔍 Verifikasi Dataset

Untuk melihat dataset yang akan digunakan, jalankan:

```python
import sys
from pathlib import Path
sys.path.append('src')

from data_preparation import load_local_datasets

datasets = load_local_datasets()
print(f"Total datasets found: {len(datasets)}")
for i, df in enumerate(datasets, 1):
    print(f"Dataset {i}: {df.shape}")
```

## 📝 Contoh Struktur Dataset yang Didukung

Dataset harus memiliki kolom berikut (nama bisa bervariasi):

**Numerik:**
- Age / age
- Daily_Screen_Time(hrs) / daily_screen_time / screen_time
- Sleep_Quality(1-10) / sleep_quality
- Stress_Level(1-10) / stress_level
- Days_Without_Social_Media / days_without_social_media
- Exercise_Frequency(week) / exercise_frequency
- Happiness_Index(1-10) / happiness_index (TARGET)

**Kategorikal:**
- Gender / gender
- Social_Media_Platform / social_media_platform / platform

## ✅ Testing

Setelah menambahkan dataset, jalankan:

```bash
python main.py
```

Sistem akan otomatis:
1. Load semua dataset
2. Merge mereka
3. Lanjutkan ke feature selection dan modeling

Jika ada error, periksa:
- Format CSV benar
- Kolom ada dan namanya mirip
- Encoding UTF-8


