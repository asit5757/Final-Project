import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
import streamlit as st
import pickle
import shap
#Data import
df=pd.read_csv("bank-full.csv",sep=';')
df.head()
df.info()
df['y']=df['y'].map({'yes':'1','no':'0'}).astype(int)
df.head()
df['y'].value_counts()

for col in df.select_dtypes(include='object').columns:
    print(col, df[col].value_counts().get('unknown', 0))
df.replace('unknown', 'other', inplace=True)
(df == 'unknown').sum().sum()
X=df.drop('y',axis=1)
y=df['y']
# ordinal encoding
X['education'] = X['education'].map({
    'primary': 1,
    'secondary': 2,
    'tertiary': 3,
    'other': 0
})

#  one-hot encoding
X = pd.get_dummies(X, drop_first=True)

plt.figure(figsize=(10,8))
sns.heatmap(X.corr(),cmap='coolwarm')
plt.title("Correlation heatmap")
plt.show()
num_cols = X.select_dtypes(include=['int64','float64']).columns

print(X[num_cols].skew())
for col in num_cols:
    plt.figure(figsize=(5,3))
    sns.histplot(X[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()
rf = RandomForestClassifier(random_state=42)
rf.fit(X, y)

importance = pd.Series(rf.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)

print(importance.head(10))
importance.head(10).plot(kind='bar')
plt.title("Top 10 Important Features")
plt.show()
X=X.drop('duration',axis=1)
X.info()
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42,stratify=y)
model = LogisticRegression(max_iter=1000)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
RF_Model= RandomForestClassifier(n_estimators=100,max_depth=None,random_state=42,class_weight='balanced')
RF_Model.fit(X_train,y_train)
Y_pred_RF=RF_Model.predict(X_test)
print(confusion_matrix(y_test, Y_pred_RF))
print(classification_report(y_test, Y_pred_RF))
XGB_Model = XGBClassifier(n_estimators=100,learning_rate=0.1,max_depth=5,random_state=42)

XGB_Model.fit(X_train, y_train)

y_pred_xgb = XGB_Model.predict(X_test)
print(confusion_matrix(y_test, y_pred_xgb))
print(classification_report(y_test, y_pred_xgb))
sm = SMOTE(random_state=42)

X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)
XGB_sm = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)

XGB_sm.fit(X_train_sm, y_train_sm)

y_pred_sm = XGB_sm.predict(X_test)
print(confusion_matrix(y_test, y_pred_sm))
print(classification_report(y_test, y_pred_sm))
explainer = shap.Explainer(XGB_sm)
shap_values = explainer(X_test)
shap.plots.bar(shap_values)
shap.summary_plot(shap_values, X_test)
shap.plots.waterfall(shap_values[0])
shap.initjs()
shap.plots.force(shap_values[0])
pickle.dump(XGB_sm, open("model.pkl", "wb"))
pickle.dump(X.columns, open("columns.pkl", "wb"))


