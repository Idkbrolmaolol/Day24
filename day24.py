import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/day24_selection.csv")

y = df["target"]
X = df.drop(columns=["target"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model_before = LogisticRegression(max_iter=1000)
model_before.fit(X_train, y_train)
pred_before = model_before.predict(X_test)
acc_before = accuracy_score(y_test, pred_before)

selector = VarianceThreshold(threshold=0.01)
X_var = selector.fit_transform(X)

kept_cols = X.columns[selector.get_support()]
X_var_df = pd.DataFrame(X_var, columns=kept_cols)

corr = X_var_df.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.9)]

X_reduced = X_var_df.drop(columns=to_drop)

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X_reduced, y, test_size=0.2, random_state=42
)

model_after = LogisticRegression(max_iter=1000)
model_after.fit(X_train2, y_train2)
pred_after = model_after.predict(X_test2)
acc_after = accuracy_score(y_test2, pred_after)

print(acc_before)
print(acc_after)