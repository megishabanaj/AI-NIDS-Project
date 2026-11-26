import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

# Paths
DATA_FILE = Path(r"C:\Users\User\Desktop\AI in NIDS\project\data\cleaned_cicids2017.csv")
MODEL_DIR = Path(r"C:\Users\User\Desktop\AI in NIDS\project\models")

print("Loading data...")
df = pd.read_csv(DATA_FILE, low_memory=False)

# 1. Separate Features (X) and Labels (y)
X = df.drop(columns=['Label'])
y = df['Label']

# 2. Encode Labels (Text -> Numbers)
print("Encoding labels...")
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Save the label encoder so we can decode predictions later
joblib.dump(le, MODEL_DIR / "label_encoder.pkl")

# 3. Train/Test Split (80% train, 20% test)
print("Splitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# 4. Scale Features
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save the scaler for later use
joblib.dump(scaler, MODEL_DIR / "scaler.pkl")

# 5. Save the processed arrays so we don't have to do this again
print("Saving processed data...")
np.save(MODEL_DIR / "X_train.npy", X_train_scaled)
np.save(MODEL_DIR / "X_test.npy", X_test_scaled)
np.save(MODEL_DIR / "y_train.npy", y_train)
np.save(MODEL_DIR / "y_test.npy", y_test)

print("Data preparation complete! Ready for training.")