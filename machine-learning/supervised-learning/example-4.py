import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "attendance": [40, 45, 50, 55, 60, 65, 70, 75, 80, 90],
    "previous_marks": [30, 35, 40, 45, 50, 55, 60, 65, 70, 80],
    "result": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

X = df[["study_hours", "attendance", "previous_marks"]]

y = df["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Actual Results:", list(y_test))
print("Predicted Results:", y_pred)
print("Model Accuracy:", accuracy)

new_student = pd.DataFrame({
    "study_hours": [6],
    "attendance": [75],
    "previous_marks": [65]
})

prediction = model.predict(new_student)

if prediction[0] == 1:
    print("Student Result: Pass")
else:
    print("Student Result: Fail")