import pandas as pd
import joblib
import os
from sklearn.preprocessing import LabelEncoder

# === 1. Load the trained XGBoost model ===
model_path = "models/student_grade_model_xgboost.pkl"
if not os.path.exists(model_path):
    raise FileNotFoundError("❌ Model file not found. Please train the XGBoost model first.")

model = joblib.load(model_path)
print("✅ XGBoost model loaded successfully.")

# === 2. Load new student data ===
input_path = "data/raw/new_students_data.csv"
new_data = pd.read_csv(input_path)

# === 3. Drop unnecessary columns if they exist ===
columns_to_drop = ['Student_ID', 'First_Name', 'Last_Name', 'Email', 'Grade']
new_data = new_data.drop(columns=[col for col in columns_to_drop if col in new_data.columns])

# === 4. Encode categorical columns ===
categorical_cols = ['Gender', 'Department', 'Extracurricular_Activities',
                    'Internet_Access_at_Home', 'Parent_Education_Level',
                    'Family_Income_Level']

for col in categorical_cols:
    if col in new_data.columns:
        le = LabelEncoder()
        new_data[col] = le.fit_transform(new_data[col])

# === 5. Make predictions ===
predictions = model.predict(new_data)
new_data["Predicted_Grade"] = predictions

# === 6. Show and save predictions ===
print("\n🎯 Predicted Grades:")
print(new_data[["Predicted_Grade"]])

output_path = "data/cleaned/predictions_output_xgboost.csv"
new_data.to_csv(output_path, index=False)
print(f"\n✅ Predictions saved to: {output_path}")