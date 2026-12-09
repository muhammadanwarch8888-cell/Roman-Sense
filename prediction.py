def prediction_loop(model, vectorizer):
    """Ask the user for reviews and predict positive or negative sentiment."""
    print("\n--- RomanSense Review Prediction ---")
    print("Type 'exit' to stop.")

    while True:
        review = input("\nEnter a Roman Urdu review: ")

        if review.strip().lower() == "exit":
            print("Program ended.")
            break

        if not review.strip():
            print("Please enter a review.")
            continue

        review_tfidf = vectorizer.transform([review.lower().strip()])
        prediction = model.predict(review_tfidf)[0]

        # Confidence is an estimate from the trained classifier
        probabilities = model.predict_proba(review_tfidf)[0]
        confidence = max(probabilities) * 100

        if prediction == "pos":
            print("Predicted Sentiment: Positive")
        else:
            print("Predicted Sentiment: Negative")

        print("Model confidence:", round(confidence, 2), "%")
