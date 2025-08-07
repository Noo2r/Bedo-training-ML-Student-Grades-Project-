# 🎓 Student Grades Prediction using Machine Learning

A complete machine learning project to **predict university students' final grades (A, B, C, D, F)** based on their academic, behavioral, and personal features.

---

## 📌 Project Objectives

- Predict student letter grades using ML classifiers.
- Identify students at risk early to support academic improvement.
- Apply real-world data preprocessing, EDA, modeling, and deployment workflows.

---

## 🧠 Dataset Description

- 📁 File: `data/raw/Students_Grading_Dataset.csv`
- 📊 Features: 
  - Academic: `Midterm_Score`, `Final_Score`, `Assignments_Avg`, ...
  - Behavioral: `Attendance (%)`, `Participation_Score`, `Study_Hours`, ...
  - Demographic: `Gender`, `Department`, `Family_Income_Level`, ...

---

## 🧹 Project Structure

```
ML_Student_Grades_Project/
├── data/
│   ├── raw/                   # Original datasets
│   └── cleaned/               # Cleaned data and prediction outputs
├── models/                    # Trained ML model
├── scripts/
│   ├── preprocessing.py       # Cleans and encodes raw data
│   ├── train.py               # Trains the ML model
│   └── predict.py             # Predicts grades for new students
├── notebooks/
│   └── eda.ipynb              # Exploratory data analysis
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## ⚙️ How to Run the Project

### 1. 📦 Install requirements

```bash
pip install -r requirements.txt
```

### 2. 🧹 Clean the dataset

```bash
python scripts/preprocessing.py
```

### 3. 🤖 Train the ML model

```bash
python scripts/train.py
```

### 4. 📈 Predict new students' grades

Prepare a new file like `data/raw/new_students_data.csv`  
(Ensure it's encoded and matches training features)

```bash
python scripts/predict.py
```

Predictions will be saved to `data/cleaned/predictions_output.csv`

---

## 🧪 Model Used

- **RandomForestClassifier**
- Evaluation metrics: `Accuracy`, `F1-score`, `Confusion Matrix`

---

## 🔧 Future Improvements

- Use pipelines for preprocessing + modeling
- Save label encoders for consistent encoding
- Add web dashboard or Streamlit app
- Improve feature selection & add explainability (SHAP)

------------------------------------------------------------------------------------------------------------------

