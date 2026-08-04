from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score


def load_data():
    """Load the Iris dataset (150 samples, 3 classes, 4 features)."""
    iris = load_iris()
    X = iris.data          
    y = iris.target       
    class_names = iris.target_names
    return X, y, class_names


def prepare_data(X, y):
    """Split into train/test sets, then scale features.

    Scaling matters here because KNN uses distance -- without it,
    a feature with a bigger numeric range would unfairly dominate
    the distance calculation.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train) 

    return X_train_scaled, X_test_scaled, y_train, y_test


def train_model(X_train, y_train, k=5):
    """Instantiate and fit a KNN classifier."""
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, class_names):
    """Predict on the held-out test set and print evaluation metrics."""
    predictions = model.predict(X_test)

    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")
    print(f"F1 Score (macro avg): {f1_score(y_test, predictions, average='macro'):.2f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nFull Classification Report:")
    print(classification_report(y_test, predictions, target_names=class_names))

    return predictions


def main():
    X, y, class_names = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = train_model(X_train_scaled, y_train, k=5)
    evaluate_model(model, X_test_scaled, y_test, class_names)

    sample_scaled = scaler.transform(sample)
    prediction = model.predict(sample_scaled)
    print(f"\nSample prediction for {sample}: {class_names[prediction[0]]}")


if __name__ == "__main__":
    main()
