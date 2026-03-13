#%%
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
#%%
class IrisRandomForest:
    def __init__(self, n_estimators):
        self.n_estimators = n_estimators
        self.model = RandomForestClassifier(n_estimators=self.n_estimators, random_state=0)

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def test(self, X_test, y_test):
        preds = self.model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        return acc, preds
#%%
def print_result(param_name, param_value, acc):
    print(f"Tested {param_name}={param_value} | Accuracy: {round(acc, 4)}")
#%%
def load_X_y(csv_path):
    df = pd.read_csv(csv_path)
    drop_cols = [c for c in ["target", "flower_name"] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df["target"]
    return X, y
#%%
def main():
    X, y = load_X_y("iris_clean.csv")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

    n_values = [10, 50, 100, 200]
    best_acc = -1.0
    best_n = None

    for n in n_values:
        clf = IrisRandomForest(n_estimators=n)
        clf.train(X_train, y_train)
        acc, _ = clf.test(X_test, y_test)
        print_result("n_estimators", n, acc)

        if acc > best_acc:
            best_acc = acc
            best_n = n

    printed = 0
    while printed < 1:
        print("Best n_estimators:", best_n)
        print("Best Accuracy:", round(best_acc, 4))
        printed += 1

if __name__ == "__main__":
    main()