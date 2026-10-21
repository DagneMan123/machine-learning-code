import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

online_url = "https://raw.githubusercontent.com/campusx-official/decision-trees/master/Social_Network_Ads.csv"
df = pd.read_csv(online_url)

X = df[['Age', 'EstimatedSalary']].values.tolist()
y = df['Purchased'].map({0: "No", 1: "Yes"}).tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"The number of samples in the training set: {len(X_train)}")
print(f"The number of samples in the test set: {len(X_test)}\n")

model = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier(n_neighbors=3))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Predicted labels for test set:", list(y_pred))
print("Actual labels for test set:   ", list(y_test))

labels = ["No", "Yes"]

print("\n--- Model Evaluation ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, labels=labels, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred, labels=labels))

cm = confusion_matrix(y_test, y_pred, labels=labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
disp.plot(cmap=plt.cm.Blues)
plt.title("Car Purchase Prediction - Confusion Matrix")
plt.show()

new_customer = [[46, 92000]]
prediction = model.predict(new_customer)
print(f"\nለአዲሱ ደንበኛ የተገመተው ውጤት (መኪና ይገዛል/አይገዛም?): {prediction[0]}")