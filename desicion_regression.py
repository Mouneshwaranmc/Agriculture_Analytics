import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#load dataset
df = pd.read_csv("agriculture_analytics.csv")
print(df)
#data understanding
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
df.info()
print(df.describe())
print(df["Yield"].describe())

# Data cleaning
print(df.isnull().sum())
print(df.duplicated().sum())

#remove column
df = df.drop(columns=["Suitability"])
#categorical to numerical
df = pd.get_dummies(df, columns=["Crop"], dtype=int)
print(df)
print(df.columns)
print(df.shape)

#visualization
#histogram
sns.histplot(data=df, x="Yield", bins=20, kde=True)
plt.title("Crop Yield Distribution")
plt.xlabel("Crop Yield")
plt.ylabel("Frequency")
plt.show()

#scatterplot
sns.scatterplot(x="Rainfall", y="Yield", data=df)
plt.title("Rainfall vs Crop Yield")
plt.xlabel("Rainfall")
plt.ylabel("Crop Yield")
plt.show()

#scatterplot
sns.scatterplot(x="Temperature", y="Yield", data=df)
plt.title("Temperature vs Crop Yield")
plt.xlabel("Temperature")
plt.ylabel("Crop Yield")
plt.show()

#correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

#input and output
x = df[["Nitrogen", "Phosphorus", "Potassium",
        "Temperature", "Humidity", "pH", "Rainfall",
        "Crop_Cotton", "Crop_Maize", "Crop_Rice",
        "Crop_Sugarcane", "Crop_Wheat"]]

y = df["Yield"]
print("Input:\n", x)
print("Output:\n", y)

#train test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42
)
print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)

#create model
model = DecisionTreeRegressor(
    criterion="squared_error",
    max_depth=5,
    random_state=42
)
#train model
model.fit(x_train, y_train)

#prediction
y_pred = model.predict(x_test)
print("Actual values:\n", y_test.values)
print("Predicted values:\n", y_pred)

#model evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)

#actual vs Predicted
result = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})
print(result)

#Scatterplot
plt.scatter(y_test, y_pred, color="blue")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    color="red"
)
plt.title("Actual vs Predicted Crop Yield")
plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")
plt.show()

#decision Tree visualization
plt.figure(figsize=(25, 15))
plot_tree(
    model,
    feature_names=x.columns,
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=10
)
plt.title("Crop Yield Prediction Decision Tree")
plt.tight_layout()
plt.show()