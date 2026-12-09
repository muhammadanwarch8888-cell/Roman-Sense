# RomanSense: Roman Urdu Sentiment Classification

RomanSense is a Python machine-learning project that classifies Roman Urdu reviews as positive (`pos`) or negative (`neg`).

## Features
- Reads a CSV dataset with `review` and `sentiment` columns.
- Checks and removes missing values.
- Normalizes text and sentiment labels.
- Removes duplicate reviews and reviews shorter than two words.
- Checks review length statistics.
- Creates sentiment bar and pie charts.
- Splits data into training and testing sets.
- Converts text to numerical features using TF-IDF.
- Trains a Logistic Regression classifier.
- Displays accuracy, classification report, and confusion matrix.
- Predicts sentiment for new user-entered reviews.

## Dataset
Place `RUSAD_Cleaned.csv` in the same folder as `main.py`.
The CSV must contain these columns:
- `review`: Roman Urdu text
- `sentiment`: `pos` or `neg`

Make sure your final report identifies the dataset's actual source and license/permission details.

## Requirements
Python 3.9 or newer is recommended.

Install packages:
```bash
pip install -r requirements.txt
```

## How to Run
1. Open this folder in VS Code.
2. Make sure `RUSAD_Cleaned.csv` is in the project folder.
3. Open the VS Code terminal.
4. Run:
```bash
python main.py
```
5. After the evaluation, enter a Roman Urdu review at the prompt.
6. Type `exit` to stop prediction.

## Output Files
The program creates:
- `RomanSense_Cleaned.csv`
- `sentiment_bar_chart.png`
- `sentiment_pie_chart.png`
- `confusion_matrix.png`

## Workflow
CSV Dataset -> Data Cleaning -> Charts -> Train/Test Split -> TF-IDF -> Logistic Regression -> Evaluation -> New Review Prediction

## Limitations
The model can make mistakes, especially on spelling variations, sarcasm, mixed sentiments, or words not represented well in the training dataset. Its accuracy depends on dataset quality and coverage.

## Future Improvements
- Add more Roman Urdu spelling variations and examples.
- Expand and balance the dataset.
- Compare additional machine-learning models.
- Improve preprocessing and evaluation.
