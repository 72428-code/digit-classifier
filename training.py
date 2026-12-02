from pathlib import Path
import joblib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# Load digits dataset
digits = load_digits()
X = digits.images.reshape(len(digits.images), -1)
y = digits.target

# Split dataset
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Create Pipeline
pipeline = Pipeline([
    ("scale", StandardScaler()),
    ("svm", SVC(kernel="linear", C=1.0)),
])

# Train model
pipeline.fit(X_dev, y_dev)

# Predictions
predicted = pipeline.predict(X_test)

# Evaluate model
print("Test accuracy:", accuracy_score(y_test, predicted))

cm = confusion_matrix(y_test, predicted)
print("Confusion matrix:")
print(cm)

# Save model
WEEK = Path(__file__).resolve().parent
model_path = WEEK / "digit_pipeline.joblib"

joblib.dump(pipeline, model_path)

# Reload model
loaded = joblib.load(model_path)

# Verify predictions
assert np.array_equal(predicted, loaded.predict(X_test))

print("Saved Pipeline:", model_path)
print("Reload check passed.")