import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
import time

# Paths
MODEL_DIR = Path(r"C:\Users\User\Desktop\AI in NIDS\project\models")

print("Loading processed training data...")
X_train = np.load(MODEL_DIR / "X_train.npy")
y_train = np.load(MODEL_DIR / "y_train.npy")

print(f"Training data shape: {X_train.shape}")

# Initialize the Random Forest
# n_estimators=100 means we are building 100 decision trees
# n_jobs=-1 tells it to use ALL of your computer's CPU cores to go faster
print("\nInitializing Random Forest model...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

print("Training the model... (This will take a few minutes. Grab a coffee!)")
start_time = time.time()

# Train the model
rf_model.fit(X_train, y_train)

end_time = time.time()
print(f"\nTraining completed in {(end_time - start_time) / 60:.2f} minutes!")

# Save the trained model
print("Saving model to disk...")
joblib.dump(rf_model, MODEL_DIR / "random_forest_model.pkl")
print("Model saved successfully! Ready for evaluation.")