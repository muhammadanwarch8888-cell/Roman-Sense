import pandas as pd


def clean_dataset(df):
    """Clean reviews and sentiment labels; check nulls, duplicates, and review length."""
    df = df[["review", "sentiment"]].copy()

    print("\nNull Values Before Cleaning:")
    print(df.isnull().sum())

    # Remove missing reviews or labels
    df = df.dropna(subset=["review", "sentiment"])

    # Normalize text and labels
    df["review"] = df["review"].astype(str).str.lower().str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()

    # Remove empty reviews and labels outside the two expected classes
    df = df[df["review"] != ""]
    df = df[df["sentiment"].isin(["pos", "neg"])]

    print("\nNull Values After Cleaning:")
    print(df.isnull().sum())

    # Duplicate review check and removal
    print("\nDuplicates Before:", df.duplicated(subset=["review"]).sum())
    df = df.drop_duplicates(subset=["review"])
    print("Duplicates After:", df.duplicated(subset=["review"]).sum())

    # Review length check
    df["review_length"] = df["review"].str.split().str.len()

    print("\nReview Length Statistics:")
    print(df["review_length"].describe())
    print("Reviews shorter than 2 words:", (df["review_length"] < 2).sum())
    print("Reviews longer than 100 words:", (df["review_length"] > 100).sum())

    # Remove very short reviews (less than two words)
    df = df[df["review_length"] >= 2].copy()

    print("\nClean Dataset Shape:", df.shape)

    return df
