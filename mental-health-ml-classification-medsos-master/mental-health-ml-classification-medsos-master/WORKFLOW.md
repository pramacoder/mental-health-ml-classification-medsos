# Mental Health Prediction System - Workflow

## 🚀 Complete Workflow Overview

### Phase 1: Setup & Data Preparation

```
1. Project Setup
   ├── Create project structure
   ├── Install dependencies (requirements.txt)
   └── Download dataset (download_dataset.py)

2. Data Exploration
   ├── Load dataset
   ├── EDA Analysis (notebooks/01_eda_preprocessing.ipynb)
   ├── Feature analysis
   ├── Correlation analysis
   └── Data preprocessing
```

### Phase 2: Model Development

```
3. Feature Engineering
   ├── Build preprocessing pipeline (src/features.py)
   ├── Handle missing values
   ├── Feature scaling & encoding
   └── SMOTE for class balancing

4. Model Training
   ├── Split data (train/test)
   ├── Train Random Forest model (src/train.py)
   ├── Hyperparameter tuning (optional)
   └── Save model & artifacts

5. Model Evaluation
   ├── Evaluate performance (src/evaluate.py)
   ├── Generate metrics & visualizations
   ├── Confusion matrix
   └── ROC curves
```

### Phase 3: Deployment & Usage

```
6. Model Inference
   ├── Load trained model (src/infer.py)
   ├── Make predictions
   ├── Get feature importance
   └── Confidence scores

7. Web Application
   ├── Streamlit interface (app/streamlit_app.py)
   ├── User input forms
   ├── Real-time predictions
   └── Prediction logging (src/db.py)

8. Demo & Testing
   ├── Demo script (demo.py)
   ├── Pipeline runner (run_pipeline.py)
   └── End-to-end testing
```

## 📋 Step-by-Step Execution Guide

### Step 1: Initial Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset
python download_dataset.py
```

### Step 2: Data Analysis

```bash
# 3. Run EDA notebook
jupyter notebook notebooks/01_eda_preprocessing.ipynb
# Execute all cells in order
```

### Step 3: Model Training

```bash
# 4. Train the model
python src/train.py

# 5. Evaluate the model
python src/evaluate.py
```

### Step 4: Testing & Demo

```bash
# 6. Test inference
python demo.py

# 7. Run complete pipeline
python run_pipeline.py
```

### Step 5: Web Application

```bash
# 8. Launch Streamlit app
streamlit run app/streamlit_app.py
```

## 🔄 Detailed Workflow Diagram

```mermaid
graph TD
    A[Start] --> B[Setup Project Structure]
    B --> C[Install Dependencies]
    C --> D[Download Dataset]
    D --> E[EDA Analysis]
    E --> F[Data Preprocessing]
    F --> G[Feature Engineering]
    G --> H[Train-Test Split]
    H --> I[Model Training]
    I --> J[Model Evaluation]
    J --> K[Save Model & Artifacts]
    K --> L[Create Inference Module]
    L --> M[Build Web Application]
    M --> N[Test & Demo]
    N --> O[Deploy & Use]

    E --> E1[Load Data]
    E1 --> E2[Data Overview]
    E2 --> E3[Target Analysis]
    E3 --> E4[Feature Analysis]
    E4 --> E5[Correlation Analysis]
    E5 --> E6[Data Quality Check]

    I --> I1[Random Forest Training]
    I1 --> I2[Hyperparameter Tuning]
    I2 --> I3[Cross Validation]

    J --> J1[Accuracy Metrics]
    J1 --> J2[F1 Score]
    J2 --> J3[ROC AUC]
    J3 --> J4[Confusion Matrix]
    J4 --> J5[Feature Importance]

    M --> M1[User Interface]
    M1 --> M2[Input Forms]
    M2 --> M3[Prediction Display]
    M3 --> M4[Results Logging]
```

## 📁 File Structure & Purpose

```
mental-health-ml/
├── 📊 data/
│   ├── raw/                    # Original dataset
│   └── processed/              # Cleaned data
├── 📓 notebooks/
│   └── 01_eda_preprocessing.ipynb  # EDA & analysis
├── 🔧 src/
│   ├── config.py              # Configuration
│   ├── features.py            # Feature engineering
│   ├── train.py               # Model training
│   ├── evaluate.py            # Model evaluation
│   ├── infer.py               # Model inference
│   └── db.py                  # Database operations
├── 🌐 app/
│   └── streamlit_app.py       # Web application
├── 🤖 models/
│   ├── pipeline.joblib         # Trained model
│   └── label_mapping.json     # Label mapping
├── 📈 reports/
│   └── figures/               # Generated plots
├── 📋 requirements.txt        # Dependencies
├── 🚀 run_pipeline.py         # Complete pipeline
├── 🎯 demo.py                 # Demo script
└── 📖 README.md               # Documentation
```

## ⚡ Quick Start Commands

### For Development:

```bash
# 1. Setup
pip install -r requirements.txt
python download_dataset.py

# 2. Analysis
jupyter notebook notebooks/01_eda_preprocessing.ipynb

# 3. Training
python src/train.py

# 4. Testing
python demo.py

# 5. Web App
streamlit run app/streamlit_app.py
```

### For Production:

```bash
# Complete pipeline
python run_pipeline.py
```

## 🎯 Key Features

### Data Processing:

- ✅ Automatic dataset download
- ✅ Comprehensive EDA analysis
- ✅ Missing value handling
- ✅ Feature scaling & encoding
- ✅ Class balancing with SMOTE

### Model Training:

- ✅ Random Forest classifier
- ✅ Cross-validation
- ✅ Hyperparameter tuning
- ✅ Feature importance analysis
- ✅ Model persistence

### Evaluation:

- ✅ Accuracy, F1-score, ROC-AUC
- ✅ Confusion matrix
- ✅ Classification report
- ✅ Visualization plots

### Deployment:

- ✅ Streamlit web interface
- ✅ Real-time predictions
- ✅ Prediction logging
- ✅ User-friendly forms

## 🔧 Configuration

All settings are centralized in `src/config.py`:

- Dataset paths
- Feature columns
- Model parameters
- File paths
- Database settings

## 📊 Expected Outputs

### After EDA:

- Data quality report
- Feature distributions
- Correlation analysis
- Preprocessing recommendations

### After Training:

- Trained model (pipeline.joblib)
- Label mapping (label_mapping.json)
- Performance metrics
- Visualization plots

### After Deployment:

- Web application running
- Real-time predictions
- Prediction logs
- User interface

## 🚨 Troubleshooting

### Common Issues:

1. **Dataset not found**: Run `python download_dataset.py`
2. **Import errors**: Check `requirements.txt` installation
3. **Model not found**: Run `python src/train.py` first
4. **Port conflicts**: Change port in Streamlit command

### Debug Commands:

```bash
# Check dataset
python -c "import pandas as pd; print(pd.read_csv('data/raw/Mental_Health_and_Social_Media_Balance_Dataset.csv').shape)"

# Test imports
python -c "from src.config import *; print('Config loaded successfully')"

# Check model
python -c "import joblib; print('Model exists:', joblib.load('models/pipeline.joblib') is not None)"
```

## 🎉 Success Indicators

### ✅ System Ready When:

- Dataset downloaded successfully
- EDA notebook runs without errors
- Model training completes
- Demo script works
- Web app launches successfully
- Predictions are generated

This workflow ensures a complete, production-ready mental health prediction system!
