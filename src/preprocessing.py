import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path):
    data = pd.read_csv(path, nrows=10000)
    return data

def preprocess_data(data):
    data = data.dropna()

    # Label column check
    if "Label" in data.columns:
        y = data["Label"]
        X = data.drop("Label", axis=1)
    else:
        y = data.iloc[:, -1]
        X = data.iloc[:, :-1]

    X = pd.get_dummies(X)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)