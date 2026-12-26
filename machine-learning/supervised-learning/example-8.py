from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

X = [[1], [2], [3], [4], [5], [6]]
y = [0, 0, 0, 1, 1, 1]

model = DecisionTreeClassifier(random_state=42)

model.fit(X, y)

y_pred = model.predict(X)

accuracy = accuracy_score(y, y_pred)

print("Actual:", y)
print("Predicted:", y_pred)
print("Accuracy:", accuracy)