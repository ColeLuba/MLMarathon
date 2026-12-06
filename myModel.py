#%%
import pandas as pd
import numpy as np
import sklearn as skl
import matplotlib.pyplot as plt

# %%
data = pd.read_csv("data/MarathonData.csv")

#%%
data.head()
data.shape
data.info()
data.describe()
data.isna().sum()
# %%
#Filter/clean data
copy = data.copy()
copy = copy.drop(columns=["id", "Name", "Marathon"])
copy["sp4week"].describe()
copy["km4week"].describe()
# %%
#Use rule of thumb for cross training: 10min of cross training = 1.6km of running
XCBonus = []
for i, runner in copy.iterrows():
    if pd.isna(runner["CrossTraining"]):
        hours = 0
    else:
        #clean string to get int value of hours
        runner["CrossTraining"] = runner["CrossTraining"].replace("ciclista ", "")
        runner["CrossTraining"] = runner["CrossTraining"].replace("h", "")
        hours = float(runner["CrossTraining"])
    XCBonus.append(hours * 1.6 * 6)
copy["km4week"] = copy["km4week"] + XCBonus
copy["km4week"].describe()
copy = copy.drop(columns=["CrossTraining"])
copy = copy.drop(columns=["Wall21"])
copy = copy.drop(columns=["CATEGORY"])
copy = copy.dropna(subset=["Category"])
copy = pd.get_dummies(copy, columns=["Category"], drop_first=True)
# %%
#Split data into X and y
y = copy["MarathonTime"]
X = copy.drop(columns=["MarathonTime"])
print(X.shape, y.shape)
print(X.columns.tolist())

X_train, X_test, y_train, y_test = skl.model_selection.train_test_split(
    X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)
# %%
#Standardize data for Ridge and Lasso regression
scaler = skl.preprocessing.StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# %%
#Fit Models
ols = skl.linear_model.LinearRegression()
ridge = skl.linear_model.Ridge(alpha=1.0)
lasso = skl.linear_model.Lasso(alpha=0.1)
enet = skl.linear_model.ElasticNet(alpha=0.1, l1_ratio=0.5)

ols.fit(X_train_s, y_train)
ridge.fit(X_train_s, y_train)
lasso.fit(X_train_s, y_train)
enet.fit(X_train_s, y_train)

# %% Predict and evaluate models
ols_pred = ols.predict(X_test_s)
ridge_pred = ridge.predict(X_test_s)
lasso_pred = lasso.predict(X_test_s)
enet_pred = enet.predict(X_test_s)

print("OLS RMSE: " + str(np.sqrt(skl.metrics.mean_squared_error(y_test, ols_pred))) + " R^2: " + str(skl.metrics.r2_score(y_test, ols_pred)))
print("Ridge RMSE: " + str(np.sqrt(skl.metrics.mean_squared_error(y_test, ridge_pred))) + " R^2: " + str(skl.metrics.r2_score(y_test, ridge_pred)))
print("Lasso RMSE: " + str(np.sqrt(skl.metrics.mean_squared_error(y_test, lasso_pred))) + " R^2: " + str(skl.metrics.r2_score(y_test, lasso_pred)))
print("Elastic Net RMSE: " + str(np.sqrt(skl.metrics.mean_squared_error(y_test, enet_pred))) + " R^2: " + str(skl.metrics.r2_score(y_test, enet_pred)))


# %%
