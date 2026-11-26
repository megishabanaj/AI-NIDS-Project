import numpy as np
import joblib
import random
import time
from pathlib import Path

MODEL_DIR = Path(r"C:\Users\User\Desktop\AI in NIDS\project\models")

print("Booting up NIDS Live Monitor...")
# Load the original model, scaler, and label encoder
model = joblib.load(MODEL_DIR / "random_forest_model.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")
le = joblib.load(MODEL_DIR / "label_encoder.pkl")

# Load the test data (which the model has never seen during training)
X_test = np.load(MODEL_DIR / "X_test.npy")
y_test = np.load(MODEL_DIR / "y_test.npy")

print("Monitor Active. Press Ctrl+C to stop.\n")
time.sleep(1)

try:
    while True:
        # Pick a random row from the test set to simulate a live packet
        idx = random.randint(0, len(X_test) - 1)
        
        # Reshape the single row so the model can read it
        packet = X_test[idx].reshape(1, -1)
        actual_label = le.inverse_transform([y_test[idx]])[0]

        # Make a prediction
        prediction = model.predict(packet)[0]
        predicted_label = le.inverse_transform([prediction])[0]

        # Print the result with cool terminal colors
        if predicted_label == "BENIGN":
            print(f"✅ SAFE: Traffic analyzed. Predicted: \033[92m{predicted_label}\033[0m")
        else:
            print(f"🚨 ALERT: Malicious traffic detected! Predicted: \033[91m{predicted_label}\033[0m (Actual: {actual_label})")

        # Wait 1 second before the next "packet" arrives
        time.sleep(1)

except KeyboardInterrupt:
    print("\n\nMonitor shutting down. Goodbye!")