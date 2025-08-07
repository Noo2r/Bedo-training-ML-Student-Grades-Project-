import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

# Paths
RAW_DATA_PATH = "data/raw/Students_Grading_Dataset.csv"
CLEANED_DATA_PATH = "data/cleaned/cleaned_dataset.csv"

# Load data
df = pd.read_csv(RAW_DATA_PATH)

# Drop unneeded columns
df.drop(columns=["Student_ID", "First_Name", "Last_Name", "Email"], inplace=True)

# Handle missing values (drop rows with any null for now)
df.dropna(inplace=True)

# Encode categorical columns
label_encoders = {}
categorical_cols = ['Gender', 'Department', 'Extracurricular_Activities',
                    'Internet_Access_at_Home', 'Parent_Education_Level',
                    'Family_Income_Level', 'Grade']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Save cleaned data
os.makedirs("data/cleaned", exist_ok=True)
df.to_csv(CLEANED_DATA_PATH, index=False)

print(f"✅ Cleaned data saved to: {CLEANED_DATA_PATH}")
