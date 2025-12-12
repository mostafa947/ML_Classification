import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

params = {
    "C": [0.1, 1, 10, 100],
    "gamma": ["scale", 0.001, 0.01, 0.1, 1],
    "kernel": ["rbf"]
}

grid = GridSearchCV(SVC(), params, cv=5, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)

model = grid.best_estimator_

print("Best parameters:", grid.best_params_)
print(f"Train CV accuracy: {grid.best_score_ * 100:.2f}%")

y_pred = model.predict(X_test)
print(f"Test accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

print("\nEnter flower measurements:")
vals = []
names = ["Sepal Length (4.3–7.9)", "Sepal Width (2.0–4.4)", "Petal Length (1.0–6.9)", "Petal Width (0.1–2.5)"]

for n in names:
    vals.append(float(input(f"{n}: ")))

user_scaled = scaler.transform([vals])

pred = model.predict(user_scaled)[0]
scores = model.decision_function(user_scaled)[0]

print("\nPrediction:", iris.target_names[pred].upper())

print("\nConfidence scores:")
for i, name in enumerate(iris.target_names):
    stars = "★★★★★" if i == pred else "☆☆☆☆☆"
    print(f"{name:12} : {scores[i]:6.3f}  {stars}")

margin = scores[pred] - sorted(scores)[-2]
print("\nConfidence level:",
      "VERY HIGH" if margin > 1 else
      "HIGH" if margin > 0.5 else
      "MODERATE")