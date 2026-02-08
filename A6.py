import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

def load_project_data(path):
    df = pd.read_excel(path)

    df = df[["rms_mean", "zcr_mean", "label"]]
    df = df.dropna()

    classes = df["label"].unique()[:2]
    df = df[df["label"].isin(classes)]

    X = df[["rms_mean", "zcr_mean"]].values
    y = df["label"].values

    return X, y

def generate_test_grid(X):
    x_min, x_max = X[:,0].min() - 1, X[:,0].max() + 1
    y_min, y_max = X[:,1].min() - 1, X[:,1].max() + 1

    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, 0.01),
        np.arange(y_min, y_max, 0.01)
    )

    return np.c_[xx.ravel(), yy.ravel()], xx, yy

def plot_knn_project(X, y, k):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X, y)

    grid, xx, yy = generate_test_grid(X)
    Z = model.predict(grid)
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.4)
    plt.scatter(X[:,0], X[:,1], c=y, edgecolor="k")
    plt.xlabel("rms_mean")
    plt.ylabel("zcr_mean")
    plt.title(f"kNN on Project Data (k = {k})")
    plt.show()

if __name__ == "__main__":
    X, y = load_project_data(
        "C:/Users/nunna/OneDrive/Desktop/4th semester/Machine learning/features_with_labels.xlsx"
    )

    plot_knn_project(X, y, k=3)
