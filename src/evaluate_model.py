import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Paths
MODEL_DIR = Path(r"C:\Users\User\Desktop\AI in NIDS\project\models")
OUTPUT_DIR = Path(r"C:\Users\User\Desktop\AI in NIDS\project\outputs")

print("Loading test data and model...")
X_test = np.load(MODEL_DIR / "X_test.npy")
y_test = np.load(MODEL_DIR / "y_test.npy")

# Load the model and the label encoder
rf_model = joblib.load(MODEL_DIR / "random_forest_model.pkl")
le = joblib.load(MODEL_DIR / "label_encoder.pkl")

print("Making predictions on the test set... (This might take a minute)")
y_pred = rf_model.predict(X_test)

# 1. Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nOverall Accuracy: {accuracy * 100:.2f}%")

# 2. Generate a Classification Report
# We use le.inverse_transform to turn the numbers (0, 1, 2) back into text (BENIGN, DDoS, etc.)
y_test_labels = le.inverse_transform(y_test)
y_pred_labels = le.inverse_transform(y_pred)

print("\nClassification Report:")
print(classification_report(y_test_labels, y_pred_labels, zero_division=0))

# 3. Generate a Confusion Matrix
print("Generating Confusion Matrix plot...")
cm = confusion_matrix(y_test_labels, y_pred_labels, labels=le.classes_)

plt.figure(figsize=(14, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix - Random Forest')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

# Save the plot
plot_path = OUTPUT_DIR / "confusion_matrix.png"
plt.savefig(plot_path)
print(f"Saved Confusion Matrix to {plot_path}")