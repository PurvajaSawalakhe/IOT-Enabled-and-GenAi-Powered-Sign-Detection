import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import joblib

# --- 1. Load Data ---
# We are loading the final, expert dataset with all 6 classes
DATA_FILE = "final_expert_dataset_full.csv"

print("Loading expert data...")
try:
    df = pd.read_csv(DATA_FILE)
except FileNotFoundError:
    print(f"Error: '{DATA_FILE}' not found.")
    print("Please make sure your dataset is in the same folder.")
    exit()

print(f"Data loaded successfully. Found {len(df)} samples.")
print(f"Found {len(df.columns)-1} features per sample.")
print("Samples per class:")
print(df['word'].value_counts())

# --- 2. Preprocessing & Splitting ---
print("Preparing data for training...")
X = df.drop("word", axis=1)
y = df["word"]
le = LabelEncoder()
y_encoded = le.fit_transform(y)
CLASS_NAMES = le.classes_
print(f"Found {len(CLASS_NAMES)} classes: {CLASS_NAMES}")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# --- 3. Scaling ---
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 4. Model Selection (GridSearchCV) ---
print("\n--- Finding the BEST model (GridSearchCV) ---")
print("This may take a minute...")

# Define models and the parameters we want to test
param_grid = [
    {
        'model': [RandomForestClassifier(random_state=42)],
        'model__n_estimators': [50, 100],
        'model__max_depth': [10, 20, None],
    },
    {
        'model': [SVC(probability=True)], # Enable probability for confidence
        'model__C': [1, 10, 50],
        'model__kernel': ['rbf', 'linear'],
    }
]

from sklearn.pipeline import Pipeline
pipe = Pipeline([('model', SVC())]) 

grid = GridSearchCV(pipe, param_grid, cv=5, n_jobs=-1, verbose=2)
grid.fit(X_train_scaled, y_train)

# --- 5. Evaluate Best Model ---
print("\n--- Model Training Complete! ---")
print(f"\nBest Model Found: {grid.best_estimator_['model']}")
print(f"Best Parameters: {grid.best_params_}")

y_pred = grid.predict(X_test_scaled)
y_pred_train = grid.predict(X_train_scaled)
train_accuracy = accuracy_score(y_train, y_pred_train)
test_accuracy = accuracy_score(y_test, y_pred)

print(f"\nTraining Accuracy: {train_accuracy * 100:.2f}%")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# --- 6. Detailed Reports ---
print("\n--- Classification Report (Test Set) ---")
y_test_text = le.inverse_transform(y_test)
y_pred_text = le.inverse_transform(y_pred)
print(classification_report(y_test_text, y_pred_text, target_names=CLASS_NAMES))

print("\n--- Confusion Matrix (Test Set) ---")
cm = confusion_matrix(y_test_text, y_pred_text, labels=CLASS_NAMES)
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
)
plt.title("Confusion Matrix")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.savefig("confusion_matrix_expert.png")
print("Saved 'confusion_matrix_expert.png'")

# --- 7. Save the Final Model, Scaler, and Encoder ---
print("\n--- Saving final models to disk ---")
joblib.dump(grid.best_estimator_, "sign_model.joblib")
joblib.dump(scaler, "scaler.joblib")
joblib.dump(le, "label_encoder.joblib")
print("Successfully saved 'sign_model.joblib', 'scaler.joblib', and 'label_encoder.joblib'")
print("\n--- Process Complete! ---")