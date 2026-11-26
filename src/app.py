from flask import Flask, render_template, jsonify
import numpy as np
import joblib
import random
from pathlib import Path

app = Flask(__name__, template_folder='../templates')

# Paths
MODEL_DIR = Path(r"C:\Users\User\Desktop\AI in NIDS\project\models")

print("Loading AI Model and Data...")
model = joblib.load(MODEL_DIR / "random_forest_model.pkl")
le = joblib.load(MODEL_DIR / "label_encoder.pkl")
X_test = np.load(MODEL_DIR / "X_test.npy")
y_test = np.load(MODEL_DIR / "y_test.npy")
print("Model loaded successfully!")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/predict')
def predict():
    # Pick a random packet from the test set
    idx = random.randint(0, len(X_test) - 1)
    packet = X_test[idx].reshape(1, -1)
    
    # Get actual label and prediction
    actual_label = le.inverse_transform([y_test[idx]])[0]
    prediction = model.predict(packet)[0]
    predicted_label = le.inverse_transform([prediction])[0]
    
    # Determine if it's an attack
    is_attack = predicted_label != "BENIGN"
    
    # Send the result back to the website as JSON
    return jsonify({
        "prediction": predicted_label,
        "actual": actual_label,
        "is_attack": is_attack
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)