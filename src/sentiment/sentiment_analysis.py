
import pandas as pd
from textblob import TextBlob

tags = pd.read_csv("data/raw/tags.csv")

tags = tags.dropna(subset=["tag"])
tags["tag"] = tags["tag"].astype(str)

def analyse_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0:
        sentiment = "Positive"
    elif polarity < 0:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return pd.Series([polarity, sentiment])

tags[["sentiment_score", "sentiment"]] = tags["tag"].apply(analyse_sentiment)

sentiment_summary = tags["sentiment"].value_counts()

print("Movie Tag Sentiment Analysis Completed!")
print("\nSentiment Distribution:")
print(sentiment_summary)

movie_sentiment = tags.groupby("movieId").agg(
    average_sentiment=("sentiment_score", "mean"),
    total_tags=("tag", "count")
).reset_index()

movies = pd.read_csv("data/processed/processed_movies.csv")

movie_sentiment = movie_sentiment.merge(
    movies[["movieId", "title", "genres", "average_rating"]],
    on="movieId",
    how="left"
)

movie_sentiment.to_csv(
    "data/processed/movie_sentiment.csv",
    index=False
)

print("\nMovie Sentiment Dataset Saved Successfully!")
print(movie_sentiment.head(10).to_string(index=False))
