from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


def extract_features(X, y):
    """Split the data and convert text into TF-IDF features."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining Samples:", len(X_train))
    print("Testing Samples:", len(X_test))

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))

    # Fit only on training text to avoid test-data leakage
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print("\nTF-IDF Feature Extraction Completed!")
    print("Training Feature Shape:", X_train_tfidf.shape)
    print("Testing Feature Shape:", X_test_tfidf.shape)

    return X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer
