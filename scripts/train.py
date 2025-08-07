import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb

# === 1. Load the cleaned dataset ===
df = pd.read_csv("data/cleaned/cleaned_dataset.csv")
X = df.drop("Grade", axis=1)
y = df["Grade"]

# === 2. Apply SMOTE to fix class imbalance ===
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# === 3. Split data into training and test sets ===
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
)

# === 4. Train the XGBoost classifier ===
model = xgb.XGBClassifier(
    use_label_encoder=False,
    eval_metric="mlogloss",
    random_state=42
)
model.fit(X_train, y_train)

# === 5. Evaluate the model ===
y_pred = model.predict(X_test)

print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))

print("🔍 Confusion Matrix:")
conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix (XGBoost + SMOTE)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# === 6. Save the trained model ===
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/student_grade_model_xgboost.pkl")
print("✅ Improved model saved to: models/student_grade_model_xgboost.pkl")
