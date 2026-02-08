import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

def load_data(path):
    df = pd.read_excel(path)

    y = df["label"].values

    X = df.drop(columns=["label"])
    X = X.select_dtypes(include=["int64", "float64"])
    X = X.fillna(X.mean())

    return X.values, y

def train_knn(X_train, y_train, k):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model

def evaluate(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    p = precision_score(y_true, y_pred, average="weighted")
    r = recall_score(y_true, y_pred, average="weighted")
    f = f1_score(y_true, y_pred, average="weighted")
    return cm, p, r, f

if __name__ == "__main__":
    X, y = load_data(
        "C:/Users/nunna/OneDrive/Desktop/4th semester/Machine learning/features_with_labels.xlsx"
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

    model = train_knn(X_train, y_train, k=3)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    cm_train, p_train, r_train, f_train = evaluate(y_train, train_pred)
    cm_test, p_test, r_test, f_test = evaluate(y_test, test_pred)

    print("Train Confusion Matrix:\n", cm_train)
    print("Train Precision:", p_train)
    print("Train Recall:", r_train)
    print("Train F1:", f_train)

    print("\nTest Confusion Matrix:\n", cm_test)
    print("Test Precision:", p_test)
    print("Test Recall:", r_test)
    print("Test F1:", f_test)
