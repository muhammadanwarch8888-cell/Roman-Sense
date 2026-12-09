# RomanSense: Roman Urdu Sentiment Classification
# Main program: loads data, cleans it, visualizes it, trains the model, and predicts new reviews.

from data_loading import load_dataset
from data_cleaning import clean_dataset
from feature_extraction import extract_features
from model_training import train_and_evaluate
from prediction import prediction_loop
from visualizations import create_charts


def main():
    file_name = "RUSAD_Cleaned.csv"

    # 1. Load dataset
    df = load_dataset(file_name)

    # 2. Clean dataset
    cleaned_df = clean_dataset(df)
    cleaned_df.to_csv("RomanSense_Cleaned.csv", index=False)
    print("\nCleaned dataset saved as RomanSense_Cleaned.csv")
    print("\nClean Dataset Shape:", cleaned_df.shape)
    print("\nSentiment Counts:")
    print(cleaned_df["sentiment"].value_counts())

    # 3. Create charts
    create_charts(cleaned_df)

    # 4. Separate text and labels
    X = cleaned_df["review"]
    y = cleaned_df["sentiment"]

    # 5. TF-IDF feature extraction
    X_train_tfidf, X_test_tfidf, y_train, y_test, vectorizer = extract_features(X, y)

    # 6. Train and evaluate model
    model = train_and_evaluate(X_train_tfidf, X_test_tfidf, y_train, y_test)

    # 7. Predict new comments
    prediction_loop(model, vectorizer)


if __name__ == "__main__":
    main()
