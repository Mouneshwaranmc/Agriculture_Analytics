import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("agriculture_analytics.csv")
print(df)

#understand
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
df.info()
print(df.describe())
print(df["Suitability"].value_counts())

#data cleaning
print(df.isnull().sum())
print(df.duplicated().sum())

#catageriocal to numerical
df["Suitability"] = df["Suitability"].map({
    "Suitable": 1,
    "Not Suitable": 0
})
print(df)

#one hot encoding
df = pd.get_dummies(df, columns=["Crop"], dtype=int)

#visualization
#count
sns.countplot(x="Suitability", data=df)
plt.title("Crop Suitability Distribution")
plt.xlabel("Suitability")
plt.ylabel("Count")
plt.show()
#scatter
sns.scatterplot(
    x="Temperature",
    y="Rainfall",
    hue="Suitability",
    data=df
)
plt.title("Temperature vs Rainfall")
plt.xlabel("Temperature")
plt.ylabel("Rainfall")
plt.show()
#box
sns.boxplot(
    x="Suitability",
    y="pH",
    data=df
)
plt.title("Soil pH vs Crop Suitability")
plt.xlabel("Suitability")
plt.ylabel("Soil pH")
plt.show()

#heat
plt.figure(figsize=(12, 8))
sns.heatmap(
    df.drop(columns=["Yield"]).corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.show()

#input and output
x = df[["Nitrogen", "Phosphorus", "Potassium",
        "Temperature", "Humidity", "pH", "Rainfall",
        "Crop_Cotton", "Crop_Maize", "Crop_Rice",
        "Crop_Sugarcane", "Crop_Wheat"]]

y = df["Suitability"]
print("Original columns:", df.columns)
print("Input columns:", x.columns)
print("Output column:", y.name)

#train test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("x_train:", x_train.shape)
print("x_test:", x_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

#create model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    random_state=42
)
#train model
model.fit(x_train, y_train)

#prediction
y_pred = model.predict(x_test)
print("Predicted values:\n", y_pred)
print("Actual values:\n", y_test.values)

#actual vs Predicted
result = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})
print(result)

#model evaluation
#accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print("Accuracy Percentage:", accuracy * 100)

#confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

#classification report
print("Classification Report:\n")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Not Suitable", "Suitable"]
))

#confusion matrix visualization
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Suitable", "Suitable"],
    yticklabels=["Not Suitable", "Suitable"]
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Decision Tree visualization
plt.figure(figsize=(25, 15))

plot_tree(
    model,
    feature_names=x.columns,
    class_names=["Not Suitable", "Suitable"],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8
)

plt.title("Crop Suitability Decision Tree")
plt.tight_layout()
plt.show()