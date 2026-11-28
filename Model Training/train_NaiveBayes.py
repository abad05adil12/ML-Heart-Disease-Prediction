import pandas as pd
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    average_precision_score,
    RocCurveDisplay,
    PrecisionRecallDisplay
)
from recommendations import generate_suggestions

BASE_DIR = Path(__file__).resolve().parent

df = pd.read_csv(BASE_DIR / "dataset" / "trained_data.csv")
df = df.dropna(subset=["cardio"])

x = df.drop(
    columns=[
        "cardio",
        "id",
        "exam_date",
        "hospital_code",
        "bp_reading"
    ],
    errors="ignore"
)

y = df["cardio"].astype(int)

x = pd.get_dummies(x, drop_first=True, dtype=int)

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(x_train),
    columns=x_train.columns,
    index=x_train.index
)

X_test = pd.DataFrame(
    imputer.transform(x_test),
    columns=x_test.columns,
    index=x_test.index
)

model = GaussianNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

confusion = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = confusion.ravel()

#percentage of total correct predictions out of all predictions.
print("Accuracy: {:.2f}%".format(
    accuracy_score(y_test, y_pred) * 100
))

#how many were actually sick.
print("Precision: {:.2f}%".format(
    precision_score(y_test, y_pred, zero_division=0) * 100
))

#how many were correctly identified by the model.
print("Recall: {:.2f}%".format(
    recall_score(y_test, y_pred, zero_division=0) * 100
))

#how many were correctly identified as healthy.
print("Specificity: {:.2f}%".format(
    tn / (tn + fp) * 100 if (tn + fp) > 0 else 0
))

print("F1 Score: {:.2f}%".format(
    f1_score(y_test, y_pred, zero_division=0) * 100
))

#measures how well model separates disease from no disease.
print("ROC-AUC: {:.4f}".format(
    roc_auc_score(y_test, y_prob)
))

#measures precision recall balance across all thresholds
print("PR-AUC: {:.4f}".format(
    average_precision_score(y_test, y_prob)
))
#Confusion Matrix
ConfusionMatrixDisplay(
    confusion_matrix=confusion,
    display_labels=["No Disease", "Disease"]
).plot()

plt.title("Naive Bayes Confusion Matrix")
plt.tight_layout()
plt.show()

RocCurveDisplay.from_predictions(
    y_test,
    y_prob,
    name="Naive Bayes"
)

plt.title("Naive Bayes ROC Curve")
plt.tight_layout()
plt.show()

PrecisionRecallDisplay.from_predictions(
    y_test,
    y_prob,
    name="Naive Bayes"
)

plt.title("Naive Bayes Precision-Recall Curve")
plt.tight_layout()
plt.show()

prediction = model.predict(X_test.iloc[[0]])[0]

# Replace these example values with the original, unscaled
# measurements belonging to the same patient.
patient = {
    "ap_hi": 160,
    "cholesterol": 3,
    "gluc": 2,
    "bmi": 31
}

result, suggestions = generate_suggestions(
    patient,
    prediction
)

print("Prediction:", result)

print("\nPersonalized Suggestions:")

for suggestion in suggestions:
    print("-", suggestion)

print("\nNote: This prediction is not a medical diagnosis.")

joblib.dump(
    model,
    BASE_DIR / "naive_bayes_model.pkl"
)

joblib.dump(
    imputer,
    BASE_DIR / "naive_bayes_imputer.pkl"
)

joblib.dump(
    list(x.columns),
    BASE_DIR / "naive_bayes_columns.pkl"
)
