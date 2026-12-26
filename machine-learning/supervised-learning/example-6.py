import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    "hours": [1, 2, 3, 4, 5],
    "attendance": [50, 60, 70, 80, 90],
    "marks": [20, 30, 40, 50, 60]
}

df = pd.DataFrame(data)

X = df[["hours", "attendance"]]
y = df["marks"]

model = LinearRegression()

model.fit(X, y)

prediction = model.predict(
    pd.DataFrame({"hours": [6], "attendance": [95]})
)

print("Predicted Marks:", prediction[0])