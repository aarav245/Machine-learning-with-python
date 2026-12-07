import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

data = {
    "Age": [16, 17, 16, 18, 17, 16, 18, 17, 16, 18,17, 16, 18, 17, 16, 18, 17, 16, 18, 17],
    "Study_Hours": [1, 5, 4, 2, 6, 3, 1, 5, 4, 2,6, 3, 1, 5, 4, 2, 6, 3, 1, 5],
    "Attendance": [40, 90, 80, 45, 95, 70, 35, 85, 75, 50,95, 65, 30, 90, 80, 40, 98, 70, 35, 88],
    "Previous_Marks": [35, 85, 75, 40, 95, 65, 30, 90, 80, 45,92, 60, 25, 88, 78, 38, 96, 68, 32, 87],
    "Gender": ["Male", "Female", "Female", "Male", "Male","Female", "Male", "Female", "Female", "Male","Male", "Female", "Male", "Female", "Female","Male", "Male", "Female", "Male", "Female"],
    "Result": ["Fail", "Pass", "Pass", "Fail", "Pass","Pass", "Fail", "Pass", "Pass", "Fail","Pass", "Pass", "Fail", "Pass", "Pass","Fail", "Pass", "Pass", "Fail", "Pass"]
}

df = pd.DataFrame(data)
print(df.head())
print(df.info())
print(df.describe())

df["Gender"] = df["Gender"].map({
    "Male":0,
    "Female":1
})

df["Result"] = df["Result"].map({
    "Fail":0,
    "Pass":1
})

X = df.drop("Result",axis=1)
Y = df["Result"]

xtrain,ytrain,xtest,ytest = train_test_split(
    X,Y,
    test_size=0.2,
    random_state=42,
    stratify=Y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(xtrain,ytrain)

ypred = model.predict(xtest)

print("Accuracy: ",accuracy_score(ytest,ypred))

print(classification_report(ytest,ypred))

cm = confusion_matrix(ytest,ypred)

sns.heatmap(cm,annot=True,fmt="d",cmap = "Blues")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()

plt.figure(figsize=(10,5))

plt.plot(ytest.values,label = "Actual",marker = "o")
plt.plot(ypred,label="Predicted",marker = "x")

plt.xlabel("Student number")
plt.ylabel("Result")

plt.title("Actual vs predicted results")

plt.legend()
plt.show()