import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

print("Starting model training...")

# Check dataset file
if not os.path.exists("dataset/disease_data.csv"):
    print("Dataset file not found!")
    exit(1)

try:
    # Load dataset
    df = pd.read_csv("dataset/disease_data.csv")
    print("Dataset loaded successfully")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Check for missing values
    if df.isnull().sum().sum() > 0:
        print("Warning: Dataset contains missing values. Filling with 0.")
        df = df.fillna(0)
    
    # Check target column exists
    if "disease" not in df.columns:
        print("Error: 'disease' column not found in dataset")
        exit(1)
    
    # Split data
    X = df.drop("disease", axis=1)
    y = df["disease"]
    
    # Check if we have enough data
    if len(df) < 2:
        print("Error: Not enough data for training")
        exit(1)
    
    # For small datasets, use a simple split (but note it's not ideal)
    if len(df) >= 10:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        print("Using train-test split")
    else:
        X_train, X_test, y_train, y_test = X, X, y, y  # For very small data, use same data
        print("Warning: Dataset too small for proper train-test split")
    
    # Train model
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    print("Model trained successfully")
    
    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.2f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    # Save model
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/disease_model.pkl")
    print("Model saved successfully in model folder")
    
except Exception as e:
    print(f"Error during training: {e}")
    exit(1)