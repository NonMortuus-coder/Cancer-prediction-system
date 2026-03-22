import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# 1. Load your new dataset
df = pd.read_csv("brca.csv")

# 2. Clean the column names (Remove 'x.' prefix)
df.columns = [col.replace('x.', '') for col in df.columns]

# 3. Identify features and label
# 'y' is the diagnosis in brca.csv, 'Unnamed: 0' is the ID
X = df.drop(columns=['Unnamed: 0', 'y'])
y = df['y'].map({'M': 1, 'B': 0})

# 4. Scale and Train
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42)
model.fit(X_scaled, y)

# 5. SAVE THE BRAIN FILES
joblib.dump(model, "cancer_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Success! 'cancer_model.pkl' and 'scaler.pkl' have been created.")