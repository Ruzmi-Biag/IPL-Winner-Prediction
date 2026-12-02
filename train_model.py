
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import os

print("====================================")
print(" IPL WINNING TEAM PREDICTION SYSTEM ")
print("====================================")

# Step 1: Load IPL dataset
data = pd.read_csv("dataset/matches.csv")

print("\nDataset loaded successfully!")
print("Total matches:", len(data))

# Step 2: Select required columns
required_columns = [
    "team1",
    "team2",
    "venue",
    "toss_winner",
    "toss_decision",
    "winner"
]

data = data[required_columns].dropna().copy()

# Step 3: Keep matches with valid winners
data = data[
    (data["winner"] == data["team1"]) |
    (data["winner"] == data["team2"])
].copy()

print("Valid matches:", len(data))

# Check sufficient records
if len(data) < 10:
    raise ValueError("Not enough valid matches to train the model.")

# Step 4: Prepare input and output
X = data[
    ["team1", "team2", "venue", "toss_winner", "toss_decision"]
]

y = data["winner"]

# Step 5: Convert categorical values into numbers
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            ["team1", "team2", "venue", "toss_winner",
             "toss_decision"]
        )
    ]
)

# Step 6: Create Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ))
])

# Step 7: Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Step 8: Train the model
print("\nTraining Machine Learning model...")

model.fit(X_train, y_train)

print("Model training completed!")

# Step 9: Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Evaluation")
print("----------------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Step 10: Generate teams.csv
teams = sorted(
    set(data["team1"]) | set(data["team2"])
)

pd.DataFrame({
    "team": teams
}).to_csv("dataset/teams.csv", index=False)

# Step 11: Generate venues.csv
venues = sorted(data["venue"].unique())

pd.DataFrame({
    "venue": venues
}).to_csv("dataset/venues.csv", index=False)

# Step 12: Generate model_results.csv
results = pd.DataFrame({
    "actual_winner": y_test.values,
    "predicted_winner": predictions
})

results.to_csv(
    "dataset/model_results.csv",
    index=False
)

print("\nCSV files generated successfully!")
print("1. teams.csv")
print("2. venues.csv")
print("3. model_results.csv")

print("\nIPL MODEL TRAINING COMPLETED!")
print("====================================")
