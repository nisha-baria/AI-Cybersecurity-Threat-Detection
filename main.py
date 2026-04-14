import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import joblib
import os

os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

print("🚀 Starting Professional Visualization...")

# 1. Load Data
data = pd.read_csv("data/cicids.csv")
if len(data) > 50000:
    data = data.sample(n=50000, random_state=42)

# Cleaning
data.columns = data.columns.str.strip()
data.replace([np.inf, -np.inf], np.nan, inplace=True)
data.dropna(inplace=True)

# 2. Train Model
X = data.drop('Label', axis=1).select_dtypes(include=['float64', 'int64'])
y = data['Label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# --- GRAPH 1: Confusion Matrix  ---
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
plt.title('Cybersecurity Threat Detection - Confusion Matrix')
plt.ylabel('Actual Attack Type')
plt.xlabel('Predicted Attack Type')
plt.savefig('outputs/confusion_matrix.png') 
print("✅ Confusion Matrix Graph saved!")

# --- GRAPH 2: Attack Distribution  ---
plt.figure(figsize=(10, 6))
data['Label'].value_counts().plot(kind='bar', color=['skyblue', 'salmon', 'lightgreen'])
plt.title('Distribution of Network Traffic Types')
plt.xlabel('Traffic Type')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('outputs/attack_distribution.png')
print("✅ Attack Distribution Graph saved!")

# Save Model
joblib.dump(model, "models/cybersecurity_model.pkl")
print(f"🔥 Final Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")