import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import pickle

df = pd.read_csv("train.csv")

X = df.drop("Cover_Type", axis=1)
y = df["Cover_Type"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lg = LogisticRegression(max_iter=1000, solver='lbfgs')
lg.fit(X_train, y_train)
lg_pred = lg.predict(X_test)

dtc = DecisionTreeClassifier()
dtc.fit(X_train, y_train)
dtc_pred = dtc.predict(X_test)

rfc = RandomForestClassifier(n_estimators=100, random_state=42)
rfc.fit(X_train, y_train)
rfc_pred = rfc.predict(X_test)

models = ['Logistic Regression', 'Decision Tree', 'Random Forest']
accuracies = [
    accuracy_score(y_test, lg_pred),
    accuracy_score(y_test, dtc_pred),
    accuracy_score(y_test, rfc_pred)
]

plt.figure(figsize=(8, 5))
sns.barplot(x=models, y=accuracies, palette='viridis')
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy Score")
plt.xlabel("Model")
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, rfc_pred), annot=True, fmt="d", cmap="coolwarm")
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

plt.figure(figsize=(8, 5))
sns.countplot(x=y, palette='Set2')
plt.title("Distribution of Cover Types")
plt.xlabel("Cover Type")
plt.ylabel("Count")
plt.show()

feature_importances = pd.Series(rfc.feature_importances_, index=X.columns).sort_values(ascending=False)[:10]
plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importances.values, y=feature_importances.index, palette='cool')
plt.title("Top 10 Important Features - Random Forest")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()

print("Classification Report:\n", classification_report(y_test, rfc_pred))

user_input = (101, 2998, 45, 8, 351, 16, 5842, 223, 222, 134, 3721, 1, 0, 0,
              0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
              0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
              0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
features = np.array(user_input).reshape(1, -1)
features = scaler.transform(features)
prediction = rfc.predict(features)
print("Predicted Cover_Type:", prediction)

pickle.dump(rfc, open("forest_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
