import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Paths
DATA_FILE = Path(r"C:\Users\User\Desktop\AI in NIDS\project\data\cleaned_cicids2017.csv")
OUTPUT_DIR = Path(r"C:\Users\User\Desktop\AI in NIDS\project\outputs")

print("Loading cleaned dataset...")
df = pd.read_csv(DATA_FILE, low_memory=False)
print(f"Dataset shape: {df.shape}")

# 1. Check for missing values (should be 0 since we cleaned it)
print(f"\nMissing values: {df.isnull().sum().sum()}")

# 2. Look at the class distribution (The 'Label' column)
print("\nClass Distribution:")
print(df['Label'].value_counts())

# 3. Plot the distribution
plt.figure(figsize=(12, 6))
sns.countplot(y='Label', data=df, order=df['Label'].value_counts().index, palette='viridis')
plt.title('Distribution of Attack Types in CICIDS2017')
plt.xlabel('Number of Records')
plt.ylabel('Attack Type')
plt.tight_layout()

# Save the plot
plot_path = OUTPUT_DIR / "class_distribution.png"
plt.savefig(plot_path)
print(f"\nSaved plot to {plot_path}")