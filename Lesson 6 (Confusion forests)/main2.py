import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("student-mat.csv")

print(data.head())
print(data.describe())
print(data.info())

from sklearn import preprocessing

labelencoder = preprocessing.LabelEncoder()

data["school"] = labelencoder.fit_transform(data["school"])
data["sex"] = labelencoder.fit_transform(data["sex"])
data["address"] = labelencoder.fit_transform(data["address"])
data["famsize"] = labelencoder.fit_transform(data["famsize"])
data["Pstatus"] = labelencoder.fit_transform(data["Pstatus"])
data["Mjob"] = labelencoder.fit_transform(data["Mjob"])
data["Fjob"] = labelencoder.fit_transform(data["Fjob"])
data["reason"] = labelencoder.fit_transform(data["reason"])
data["guardian"] = labelencoder.fit_transform(data["guardian"])
data["schoolsup"] = labelencoder.fit_transform(data["schoolsup"])
data["famsup"] = labelencoder.fit_transform(data["famsup"])
data["paid"] = labelencoder.fit_transform(data["paid"])
data["activities"] = labelencoder.fit_transform(data["activities"])
data["nursery"] = labelencoder.fit_transform(data["nursery"])
data["higher"] = labelencoder.fit_transform(data["higher"])
data["internet"] = labelencoder.fit_transform(data["internet"])
data["romantic"] = labelencoder.fit_transform(data["romantic"])

data.drop("G1", axis = 1, inplace=True)
data.drop("G2", axis = 1, inplace=True)

print(data.select_dtypes(include="object").columns)

X = data[
    [
        "school",
        "sex",
        "age",
        "address",
        "famsize",
        "Pstatus",
        "Medu",
        "Fedu",
        "Mjob",
        "Fjob",
        "reason",
        "guardian",
        "traveltime",
        "studytime",
        "failures",
        "schoolsup",
        "famsup",
        "paid",
        "activities",
        "nursery",
        "higher",
        "internet",
        "romantic",
        "famrel",
        "freetime",
        "goout",
        "Dalc",
        "Walc",
        "health",
        "absences",
    ]
]

Y = data["G3"]

from sklearn.model_selection import train_test_split

xtrain,xtest,ytrain,ytest = train_test_split(X,Y,train_size=.2,random_state=5)

from sklearn.ensemble import RandomForestClassifier

classifier = RandomForestClassifier(n_estimators=100)

classifier.fit(xtrain,ytrain)

ypred = classifier.predict(xtest)

print(ypred)

from sklearn.metrics import classification_report, confusion_matrix

matrix = confusion_matrix(ytest,ypred)

sns.heatmap(matrix,annot=True,fmt="d")

plt.title("Confusion matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()
print(classification_report(ytest,ypred))
