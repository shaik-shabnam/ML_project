import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


df=pd.read_csv('diabetes.csv')
#print(df.head(10))
print(df.info())

df.drop_duplicates()
print(df.info())

df.isnull()
print("the null values in BMI ",df[df['BMI']==0].shape[0])
print("the null values in glucose ",df[df['Glucose']==0].shape[0])

df['Glucose']=df['Glucose'].replace(0,df['Glucose'].mean())
df['BMI']=df['BMI'].replace(0,df['BMI'].mean())

df.isnull()
print("the null values in BMI ",df[df['BMI']==0].shape[0])
print("the null values in glucose ",df[df['Glucose']==0].shape[0])

x=df.drop(columns='Outcome',axis=1)
y=df['Outcome']
print(x.head())
print(y.head())

s=StandardScaler()
s.fit(x)
s_data=s.transform(x)
print(s_data)


x_train,x_test,y_train,y_test=train_test_split(x,y, test_size=0.2,random_state=7)

from sklearn.linear_model import LogisticRegression
lr_model=LogisticRegression(solver='liblinear',multi_class='ovr')
lr_model.fit(x_train, y_train)

lr_preds=lr_model.predict(x_test)

print('accuracy logistic regression',round(accuracy_score(y_test,lr_preds)*100,2))


from sklearn.neighbors import KNeighborsClassifier
knn_model=KNeighborsClassifier()
knn_model.fit(x_train, y_train)

knn_preds=knn_model.predict(x_test)

print('accuracy KNeighborsClassifier',round(accuracy_score(y_test,knn_preds)*100,2))

from sklearn.svm import SVC
svm_model=SVC()
svm_model.fit(x_train, y_train)

svm_preds=svm_model.predict(x_test)

print('accuracy svm',round(accuracy_score(y_test,svm_preds)*100,2))

from sklearn.ensemble import RandomForestClassifier
rf_model=RandomForestClassifier()
rf_model.fit(x_train, y_train)

rf_preds=rf_model.predict(x_test)

print('accuracy RandomForestClassifier',round(accuracy_score(y_test,rf_preds)*100,2))


import pickle

pickle.dump(s,open('scaler.pkl','wb'))

pickle.dump(lr_model,open('lr_model.pkl','wb'))

print("create ")








