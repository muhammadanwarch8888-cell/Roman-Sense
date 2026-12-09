import matplotlib.pyplot as plt
import seaborn as sns


def create_charts(df):
    """Create and save sentiment-count bar chart and pie chart."""
    sentiment_counts = df["sentiment"].value_counts().reindex(
        ["pos", "neg"], fill_value=0
    )

    # Bar chart using Seaborn
    plt.figure(figsize=(6, 4))
    sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values)
    plt.title("Positive and Negative Reviews")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Reviews")
    plt.xticks(ticks=[0, 1], labels=["Positive", "Negative"], rotation=0)
    plt.tight_layout()
    plt.savefig("sentiment_bar_chart.png", dpi=300)
    plt.show()

    # Pie chart using Matplotlib
    plt.figure(figsize=(6, 5))
    sentiment_counts.plot(
        kind="pie",
        autopct="%1.1f%%",
        labels=["Positive", "Negative"]
    )
    plt.title("Sentiment Distribution")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig("sentiment_pie_chart.png", dpi=300)
    plt.show()
