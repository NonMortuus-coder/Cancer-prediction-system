import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Load the data
data = pd.read_csv("breast-cancer.csv")

# Prepare X and y (Matching your previous logic)
X = data.drop(["id", "diagnosis"], axis=1) 
y = data["diagnosis"].map({"M": 1, "B": 0})

# Scale and Train
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42)
model.fit(X_scaled, y)

# SAVE THE FILES
joblib.dump(model, "cancer_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Brain files (pkl) created successfully!")