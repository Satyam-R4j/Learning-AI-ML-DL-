import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from MyKnn import Knn

def main():
    csv_path = os.path.join(os.path.dirname(__file__), 'Social_Network_Ads.csv')
    df = pd.read_csv(csv_path)

    X = df.iloc[:, [2, 3]].values
    y = df.iloc[:, -1].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("=== Social Network Ads Dataset Overview ===")
    print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

    k = 5

    print(f"\n--- 1. Testing Scikit-Learn KNN (k={k}) ---")
    sklearn_knn = KNeighborsClassifier(n_neighbors=k)
    sklearn_knn.fit(X_train, y_train)
    y_pred_sklearn = sklearn_knn.predict(X_test)
    acc_sklearn = accuracy_score(y_test, y_pred_sklearn)
    print(f"Sklearn Predictions : {y_pred_sklearn}")
    print(f"Sklearn Accuracy    : {acc_sklearn * 100:.2f}%")

    print(f"\n--- 2. Testing Custom KNN (k={k}) ---")
    my_knn = Knn(k=k)
    my_knn.fit(X_train, y_train)
    y_pred_custom = my_knn.predict(X_test)

    if y_pred_custom is not None:
        try:
            acc_custom = accuracy_score(y_test, y_pred_custom)
            print(f"Custom Predictions  : {y_pred_custom}")
            print(f"Custom Accuracy     : {acc_custom * 100:.2f}%")
        except Exception as e:
            print("Note: Custom KNN prediction formatting issue:", e)
    else:
        print("Custom KNN `predict` method returned None. Implement `predict` logic in MyKnn.py to compare.")

if __name__ == "__main__":
    main()
