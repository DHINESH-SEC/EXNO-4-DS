# EXNO:4-DS
# AIM:
To read the given data and perform Feature Scaling and Feature Selection process and save the
data to a file.

# ALGORITHM:
STEP 1:Read the given Data.

STEP 2:Clean the Data Set using Data Cleaning Process.

STEP 3:Apply Feature Scaling for the feature in the data set.

STEP 4:Apply Feature Selection for the feature in the data set.

STEP 5:Save the data to the file.

# FEATURE SCALING:
1. Standard Scaler: It is also called Z-score normalization. It calculates the z-score of each value and replaces the value with the calculated Z-score. The features are then rescaled with x̄ =0 and σ=1
   
2. MinMaxScaler: It is also referred to as Normalization. The features are scaled between 0 and 1. Here, the mean value remains same as in Standardization, that is,0.

3. Maximum absolute scaling: Maximum absolute scaling scales the data to its maximum value; that is,it divides every observation by the maximum value of the variable.The result of the preceding transformation is a distribution in which the values vary approximately within the range of -1 to 1.
   
4. RobustScaler: RobustScaler transforms the feature vector by subtracting the median and then dividing by the interquartile range (75% value — 25% value).

# FEATURE SELECTION:
Feature selection is to find the best set of features that allows one to build useful models. Selecting the best features helps the model to perform well.
The feature selection techniques used are:
1.Filter Method

2.Wrapper Method

3.Embedded Method

# CODING AND OUTPUT:

# Developed By: Chiiradeep R
# Register no: 212224240028

```
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
data=pd.read_csv("/content/income(1) (1).csv",na_values=[ " ?"])
data
```
<img width="1753" height="747" alt="image" src="https://github.com/user-attachments/assets/0e21c17a-b5ea-438c-abca-298d0b98bd85" />

```
data.isnull().sum()
```
<img width="420" height="629" alt="image" src="https://github.com/user-attachments/assets/5202b16b-2d6e-4a73-bb18-8e4e8d8769ab" />

```
missing=data[data.isnull().any(axis=1)]
missing
```
<img width="1724" height="546" alt="image" src="https://github.com/user-attachments/assets/96a692d8-2365-4edd-900d-af65e24a2dec" />

```
data2=data.dropna(axis=0)
data2
```
<img width="1730" height="736" alt="image" src="https://github.com/user-attachments/assets/a8a752d4-10f6-431f-93cd-c8a42cd56749" />

```
sal=data["SalStat"]
data2["SalStat"]=data["SalStat"].map({' less than or equal to 50,000':0,' greater than 50,000':1})
print(data2['SalStat'])
```
<img width="585" height="288" alt="image" src="https://github.com/user-attachments/assets/d952ef0a-8d06-4c1c-897c-35ba4c12223e" />

```
sal2=data2['SalStat']
dfs=pd.concat([sal,sal2],axis=1)
dfs
```
<img width="524" height="518" alt="image" src="https://github.com/user-attachments/assets/683c6459-9b71-4910-ba1e-2dd7df0fd843" />

```
data2
```
<img width="1755" height="533" alt="image" src="https://github.com/user-attachments/assets/8bc60c6e-c43b-47bb-981b-35807ebeca63" />

```
new_data=pd.get_dummies(data2, drop_first=True)
new_data
```
<img width="1784" height="576" alt="image" src="https://github.com/user-attachments/assets/e5b6b856-b702-4454-9602-63a7f5515691" />

```
columns_list=list(new_data.columns)
print(columns_list)
```
<img width="1563" height="56" alt="image" src="https://github.com/user-attachments/assets/633dd7b7-cb20-49bb-8e2e-2c1ff9b14e86" />

```
features=list(set(columns_list)-set(['SalStat']))
print(features)
```
<img width="1803" height="53" alt="image" src="https://github.com/user-attachments/assets/7a8680ea-5fb7-4f5e-bd15-fff072e86f96" />

```
y=new_data['SalStat'].values
print(y)
```
<img width="293" height="46" alt="image" src="https://github.com/user-attachments/assets/e2b88742-eb7f-451e-b48c-53c68cbd23d4" />

```
x=new_data[features].values
print(x)
```
<img width="515" height="179" alt="image" src="https://github.com/user-attachments/assets/89f54633-a7c1-4e4c-8257-8212789a6f2a" />

```
train_x,test_x,train_y,test_y=train_test_split(x,y,test_size=0.3,random_state=0)
KNN_classifier=KNeighborsClassifier(n_neighbors = 5)
KNN_classifier.fit(train_x,train_y)
```
<img width="451" height="98" alt="image" src="https://github.com/user-attachments/assets/8ce2c3a5-24f9-491c-8c23-d81ba3653d52" />

```
prediction=KNN_classifier.predict(test_x)
confusionMatrix=confusion_matrix(test_y, prediction)
print(confusionMatrix)
```
<img width="254" height="66" alt="image" src="https://github.com/user-attachments/assets/eb99253a-3b8a-4128-8cda-33c20813ab9b" />

```
accuracy_score=accuracy_score(test_y,prediction)
print(accuracy_score)
```
<img width="315" height="39" alt="image" src="https://github.com/user-attachments/assets/7ce367a8-40bf-4c58-96a0-6b6066872eed" />

```
print("Misclassified Samples : %d" % (test_y !=prediction).sum())
```
<img width="346" height="47" alt="image" src="https://github.com/user-attachments/assets/4fc8fffe-3faf-4e20-95ed-09529aa2eb77" />

```
data.shape
```
<img width="202" height="32" alt="image" src="https://github.com/user-attachments/assets/27f27d5a-3fd3-4ec4-83ca-2167ee3c87f9" />

```
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif, f_classif
data={
'Feature1': [1,2,3,4,5],
'Feature2': ['A','B','C','A','B'],
'Feature3': [0,1,1,0,1],
'Target' : [0,1,1,0,1]
}
df=pd.DataFrame(data)
x=df[['Feature1','Feature3']]
y=df[['Target']]
selector=SelectKBest(score_func=mutual_info_classif,k=1)
x_new=selector.fit_transform(x,y)
selected_feature_indices=selector.get_support(indices=True)
selected_features=x.columns[selected_feature_indices]
print("Selected Features:")
print(selected_features)
```
<img width="391" height="86" alt="image" src="https://github.com/user-attachments/assets/55b687dc-e85a-493b-ad63-b97ffb38626e" />

```
import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
import seaborn as sns
tips=sns.load_dataset('tips')
tips.head()
```
<img width="725" height="281" alt="image" src="https://github.com/user-attachments/assets/a0cf9654-11ac-4b1b-a122-29cd20bcc647" />

```
tips.time.unique()
```
<img width="478" height="62" alt="image" src="https://github.com/user-attachments/assets/4b0f8b30-b200-467b-a0e1-6e4139133c13" />

```
contingency_table=pd.crosstab(tips['sex'],tips['time'])
print(contingency_table)
```
<img width="381" height="120" alt="image" src="https://github.com/user-attachments/assets/ccc08bae-9718-482f-898e-a074af66cfae" />

```
chi2,p,_,_=chi2_contingency(contingency_table)
print(f"Chi-Square Statistics: {chi2}")
print(f"P-Value: {p}")
```
<img width="474" height="77" alt="image" src="https://github.com/user-attachments/assets/69354bde-047b-4568-bde6-97dfdfffc122" />

# RESULT:
   Thus the program to read the given data and perform Feature Scaling and Feature Selection process and
save the data to a file is been executed.   
