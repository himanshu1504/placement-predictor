import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load Dataset
df = pd.read_csv("data/placementdata.csv")

print(df.head())
print(df.info())

# Encoding
df["PlacementStatus"] = df["PlacementStatus"].map({
    "NotPlaced": 0,
    "Placed": 1
})

df["ExtracurricularActivities"] = df["ExtracurricularActivities"].map({
    "No": 0,
    "Yes": 1
})

df["PlacementTraining"] = df["PlacementTraining"].map({
    "No": 0,
    "Yes": 1
})

# Remove StudentID
df.drop("StudentID", axis=1, inplace=True)

print(df.head())

# Features and Target
X = df.drop("PlacementStatus", axis=1)
y = df["PlacementStatus"]

print(X.shape)
print(y.shape)

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Model Trained Successfully")

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Feature Importance
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

print(
    importance_df.sort_values(
        by="Importance",
        ascending=False
    )
)

# Save Model
joblib.dump(model, "model.pkl")

print("Model Saved")

# Sample Prediction
sample = pd.DataFrame({
    "CGPA": [8.5],
    "Internships": [2],
    "Projects": [3],
    "Workshops/Certifications": [2],
    "AptitudeTestScore": [85],
    "SoftSkillsRating": [4.5],
    "ExtracurricularActivities": [1],
    "PlacementTraining": [1],
    "SSC_Marks": [85],
    "HSC_Marks": [90]
})

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Prediction: Placed")
else:
    print("Prediction: Not Placed")