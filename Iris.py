import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load Dataset(from kaggle)
df = pd.read_csv("C:\\Users\\PMYLS\\OneDrive\\Desktop\\ML Algorithms\\Iris ML\\Iris.csv")

# Data Preprocessing
df = df.drop("Id",axis=1)
X = df.drop("Species",axis=1)
y = df["Species"]

# Train,Test,Split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = LogisticRegression()
model.fit(X_train,y_train)

# Prediction
y_pred = model.predict(X_test)
print("Predicted: ",y_pred[10])
print("Actual Output: ",y_test.iloc[10])

# Accuracy Score
acc_score = accuracy_score(y_test,y_pred)
print("Accuracy Score: ",acc_score)

#  New FLower prediction
new_flower = [[6.3, 3.3, 6.0, 2.5]]
prediction = model.predict(new_flower)
print("Prediction of New Flower: ",prediction[0])
