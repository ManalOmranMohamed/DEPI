import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score


def run_models(csv_path: str) -> None:
    df = pd.read_csv(csv_path)

    if 'target' not in df.columns:
        raise ValueError("The dataset must contain a 'target' column.")

    X = df.drop(columns=['target'])
    y = df['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print('Task Name: Paramedic and Non-Paramedic Models G1')
    print('=' * 60)

    # 1) Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    y_pred_nb = nb.predict(X_test)

    print('===== Naive Bayes =====')
    print('Accuracy:', round(accuracy_score(y_test, y_pred_nb), 4))
    print(classification_report(y_test, y_pred_nb, digits=4))

    # 2) KNN (Different K values)
    k_values = [3, 5, 7, 11]
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        y_pred_knn = knn.predict(X_test)

        print(f'\n===== KNN (K={k}) =====')
        print('Accuracy:', round(accuracy_score(y_test, y_pred_knn), 4))
        print(classification_report(y_test, y_pred_knn, digits=4))

    # 3) SVC (RBF Kernel)
    svc = SVC(kernel='rbf', C=1.0, gamma='scale')
    svc.fit(X_train, y_train)
    y_pred_svc = svc.predict(X_test)

    print('\n===== SVC (RBF Kernel) =====')
    print('Accuracy:', round(accuracy_score(y_test, y_pred_svc), 4))
    print(classification_report(y_test, y_pred_svc, digits=4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run Naive Bayes, KNN (different K), and SVC (RBF) on heart disease dataset.'
    )
    parser.add_argument(
        '--csv',
        default=r'c:\Users\Microsoft\Desktop\Heart_Disease_Prediction_Dataset.csv',
        help='Path to the dataset CSV file.'
    )
    args = parser.parse_args()

    run_models(args.csv)
