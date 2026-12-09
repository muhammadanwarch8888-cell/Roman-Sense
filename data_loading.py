import pandas as pd


def load_dataset(file_name):
    """Load the CSV dataset and display basic information."""
    df = pd.read_csv(file_name)

    print("Original Dataset:")
    print(df.head())
    print("\nDataset Shape:", df.shape)
    print("\nAvailable Columns:", list(df.columns))

    required_columns = ["review", "sentiment"]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            f"Dataset must contain these columns: {required_columns}. "
            f"Missing: {missing_columns}"
        )

    return df
