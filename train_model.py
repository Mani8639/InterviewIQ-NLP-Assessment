import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from utils.preprocess import preprocess
import os

# Load dataset
data = pd.read_csv("data/interview_dataset.csv")

# Combine question + answer (IMPORTANT UPDATE)
data["combined"] = data["question"] + " " + data["answer"]

# Clean text
data["clean_text"] = data["combined"].apply(preprocess)

# Vectorization
vectorizer = TfidfVectorizer(max_features=1000)
X = vectorizer.fit_transform(data["clean_text"])
y = data["label"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Better Model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluation
pred = model.predict(X_test)
print("\nModel Performance:\n")
print(classification_report(y_test, pred))

# Create folder if not exists
os.makedirs("saved_model", exist_ok=True)

# Save
pickle.dump(model, open("saved_model/model.pkl", "wb"))
pickle.dump(vectorizer, open("saved_model/vectorizer.pkl", "wb"))

print("\nModel trained and saved successfully!")