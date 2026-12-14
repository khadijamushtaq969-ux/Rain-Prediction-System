import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier, BaggingClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv('weather_forecast_data.csv')
df.info()
df.head(3)

x = df[['Temperature', 'Humidity', 'Wind_Speed', 'Cloud_Cover', 'Pressure']]
y = df['Rain']

x_train, x_test, y_train, y_test = train_test_split(
    x,y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

lr = LogisticRegression(max_iter=1000)
dt = DecisionTreeClassifier(random_state=42)
svm = SVC(kernel='rbf', C=1.0, gamma=100)
voting_model= VotingClassifier(
    estimators=[
        ('LR', lr),
        ('DT', dt),
        ('SVM', svm)
    ],
    voting='hard'
)

voting_model.fit(x_train_scaled, y_train)

y_pred_voting = voting_model.predict(x_test_scaled)

voting_accuracy = accuracy_score(y_test, y_pred_voting)
print("Voting Classifier Accuracy:", voting_accuracy *100, "%")

base_model = DecisionTreeClassifier(random_state=42)

bagging_model = BaggingClassifier(
    estimator=base_model,
    n_estimators=5,
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

bagging_model.fit(x_train_scaled, y_train)

y_pred_bagging = bagging_model.predict(x_test_scaled)

bagging_accuracy= accuracy_score(y_test, y_pred_bagging)
print("Bagging Classifier Accuracy:", bagging_accuracy*100, "%")

models=['Voting Classifier', 'Bagging Classifier']
accuracies=[voting_accuracy*100, bagging_accuracy*100]

plt.figure(figsize=(8,5))
plt.bar(models, accuracies)
plt.xlabel('Classifier')
plt.ylabel('Accuracy(%)')
plt.title('Voting vs Bagging Classifier Accuracy')
plt.ylim(0, 100)
plt.show()