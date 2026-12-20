import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from pathlib import Path
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import RandomizedSearchCV
from imblearn import pipeline as imbPipeline

path=Path(__file__).resolve().parent.parent / "Data" / "diabetes_BRFSS2015.csv"
df=pd.read_csv(path)
print(df.head())
print("Shape : ",df.shape)
ValNA=df.isna().sum()
print("\nMissing values:\n",ValNA)
# DupVal=df.duplicated().sum()
# print("\nDuplicate rows:\n",DupVal)
# df=df.drop_duplicates()
print(df.describe())

target="Diabetes_012"
categorical_cols=["HighBP","HighChol","CholCheck","Smoker","Stroke","HeartDiseaseorAttack",
    "PhysActivity","Fruits","Veggies","HvyAlcoholConsump","AnyHealthcare","NoDocbcCost","GenHlth",	
    "DiffWalk","Sex","Age","Education","Income"]

print(df[target].value_counts(normalize=True))
for i in df.columns:
    print(f"{i} relation to Diabetes : ",df.groupby(target)[i].mean())
    print("\n")

X=df.drop(target,axis=1)
Y=df[target]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)

print("\n Individual value count: \n",df.groupby(target).size())


Scaler=StandardScaler()
X_train_Scaler=Scaler.fit_transform(X_train)
X_test_Scaler=Scaler.transform(X_test)

smote=SMOTE()
smote_X,smote_y=smote.fit_resample(X_train_Scaler,Y_train)
print(smote_y.value_counts())

# logisticModel=LogisticRegression(max_iter=3000,random_state=42)
# logisticModel.fit(smote_X,smote_y)
# Accuracy_score_logisticModel=logisticModel.score(X_test_Scaler,Y_test)
# print("Logistic Model accuracy: ",Accuracy_score_logisticModel)
# Y_predict_lm=logisticModel.predict(X_test_Scaler)
# print("Classification report: ",classification_report(Y_test,Y_predict_lm))
# # cm_lm=confusion_matrix(Y_test,Y_predict_lm)
# # print(cm_lm)
# # disp=ConfusionMatrixDisplay(confusion_matrix=cm_lm)
# # disp.plot(cmap="Blues")
# # plt.title("Logistic Regression confusion metrics")
# # plt.savefig("cm_logistic.png")

# randomForest=RandomForestClassifier(random_state=42,n_jobs=1)
# smote_rf=SMOTE(random_state=42)
# smote_X_rf,smote_Y_rf=smote_rf.fit_resample(X_train,Y_train)
# randomForest.fit(smote_X_rf,smote_Y_rf)
# Accuracy_score_randomForest=randomForest.score(X_test,Y_test)
# print("Randon forest accuracy: ",Accuracy_score_randomForest)
# Y_predict_rf=randomForest.predict(X_test)
# print("Classification report: ",classification_report(Y_test,Y_predict_rf))
# # cm_rf=confusion_matrix(Y_test,Y_predict_rf)
# # print(cm_rf)
# # disp_rf=ConfusionMatrixDisplay(confusion_matrix=cm_rf)
# # disp_rf.plot(cmap="Blues")
# # plt.title("Random Forest confusion metrics")
# # plt.savefig("cm_rm.png")

XGB_model=XGBClassifier( objective="multi:softprob", num_class=3, eval_metric="mlogloss", random_state=42, n_jobs=1)
xgb_pipeline=imbPipeline.Pipeline([
    ('smote',SMOTE(random_state=42)),
    ('xgb',XGB_model)
])
param_grid = {
    'xgb__n_estimators': [100, 200, 300],
    'xgb__max_depth': [10, 20, 30],
    'xgb__learning_rate': [0.01,0.05,0.1],
    'xgb__subsample': [0.8,1.0],
    'xgb__colsample_bytree': [0.8,1.0],
    'xgb__min_child_weight': [1,3,5],
    'xgb__gamma': [0,0.1,0.3]
}
rm_XGB=RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=param_grid,
    n_iter=5,
    cv=3,
    n_jobs=-1,
    random_state=42,
    scoring="f1_macro",
    verbose=1
)

rm_XGB.fit(X_train,Y_train.astype(int))
best_XGB_model=rm_XGB.best_estimator_
print("Best parameters", rm_XGB.best_params_)
print("Best score ",rm_XGB.best_score_)
# Accuracy_score_XGB=XGB_model.score(X_test,Y_test)
# print("XGboost accuracy: ",Accuracy_score_XGB)
Y_predict_XGB=best_XGB_model.predict(X_test)
print("Classification report: ",classification_report(Y_test,Y_predict_XGB,zero_division=0))
cm_XGB=confusion_matrix(Y_test,Y_predict_XGB)
print(cm_XGB)
disp_XGB=ConfusionMatrixDisplay(confusion_matrix=cm_XGB)
disp_XGB.plot(cmap="Blues")
plt.title("XG Boost confusion metrics")
plt.savefig("cm_XGB.png")
