import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

def load_data(path):
    df = pd.read_excel(path)
    y = df["label"].values
    X = df.drop(columns=["label"])
    X = X.select_dtypes(include=["int64", "float64"])
    X = X.fillna(X.mean())
    return X.values, y

if __name__ == "__main__":
    X, y = load_data(
        "C:/Users/nunna/OneDrive/Desktop/4th semester/Machine learning/features_with_labels.xlsx"
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

    param_grid = {"n_neighbors": list(range(1, 15))}
    grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5)
    grid.fit(X_train, y_train)

    print("Best k:", grid.best_params_["n_neighbors"])
    print("Best CV Accuracy:", grid.best_score_)
