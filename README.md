# 🧠 Mental Health Risk Classifier

A clean, modular machine learning pipeline that predicts mental health consequences in the tech industry using survey data. Built entirely with `sklearn`, `pandas`, and `matplotlib`, this project emphasizes explainability and simulation — no NLP required.

## 📊 Dataset
- **Source**: [Mental Health in Tech Survey – Kaggle](https://www.kaggle.com/datasets/osmi/mental-health-in-tech-survey)
- Contains responses from tech professionals about mental health, workplace support, and stigma.

## 🧱 Pipeline Overview
1. **Data Cleaning**
   - Dropped noisy columns (`comments`, `state`, `Timestamp`)
   - Filled missing values with mode
   - Encoded categorical features using `LabelEncoder`

2. **Exploratory Data Analysis (EDA)**
   - Age distribution
   - Mental health consequence by tech company status
   - Remote work vs seeking help
   - Correlation heatmap

3. **Modeling**
   - Target: `mental_health_consequence`
   - Features: age, gender, role, remote work, company size, etc.
   - Model: `RandomForestClassifier`
   - Evaluation: Accuracy, precision, recall, classification report

4. **Explainability**
   - Permutation importance to rank feature impact
   - Partial dependence plots for key features (`Age`, `work_interfere`, `remote_work`)



## 📦 Tech Stack
- Python 3.11
- pandas, numpy
- scikit-learn
- matplotlib, seaborn

