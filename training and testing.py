import pandas as pd
from sklearn.ensemble import RandomForestClassifier
#ensemble:a sub-module in scikitlearn library that is holding algorithms that combine multiple models.
#RandomForestClassifier:a collection of decison trees working together

from sklearn.model_selection import train_test_split
#model_selection: contians tools that selects and evaluate models.
#train_test_split: for training and testing ghe ml model that we created.

from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
# metrics: measurements that used to judge model performance
#accuracy_score: tells us how many predictions were correct
#classification_report: more detailed report for each crop.
#confusion_matrix: a table used to evaluate a classification model's performance by comparing its predicted labels against the actual labels

df=pd.read_csv("Crop_recommendation.csv")
print(df)
print(df.info())
# .info() gives us the information about the csv file.
# info that includes index range, column names,no-null counts,data types,and memory usage

x=df.drop('label',axis=1)
y=df['label']
print(x)
print(y)

x1,x2,y1,y2=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
print(x1)
print(y1)

model = RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(x1,y1)

y_pred=model.predict(x2)
accuracy=accuracy_score(y2,y_pred)
print(accuracy*100)

a=[[95,40,43,24.84,82.002744,7.533,278.9536]]
pre=model.predict(a)
print(pre)
