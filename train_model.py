import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
data = pd.read_csv("theft_dataset.csv")

# Features (inputs)
X = data[['motion_intensity','unlock_attempts','sim_change','location_jump','unusual_usage']]

# Target (output)
y = data['label']

# Split dataset
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

# Create model
model = RandomForestClassifier()

# Train model
model.fit(X_train,y_train)

# Test prediction
prediction = model.predict([[6,10,1,1,1]])

print("Prediction:",prediction)

# Save model
joblib.dump(model,"theft_detection_model.pkl")

print("Model saved successfully")