import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def train_and_evaluate(X_train_tfidf, X_test_tfidf, y_train, y_test):
    """Train Logistic Regression and display evaluation results."""
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    print("\nModel Training Completed!")

    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)

    print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=["pos", "neg"],
                                target_names=["Positive", "Negative"],
                                zero_division=0))

    # Confusion matrix visualization
    cm = confusion_matrix(y_test, y_pred, labels=["pos", "neg"])

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Positive", "Negative"],
        yticklabels=["Positive", "Negative"]
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Sentiment")
    plt.ylabel("Actual Sentiment")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.show()

    return model
