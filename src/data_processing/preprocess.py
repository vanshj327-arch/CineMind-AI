
import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

mongo_uri = os.getenv("MONGO_URI")
client = MongoClient(mongo_uri)

db = client["cinemind"]

print("Successfully connected to MongoDB!")

movies = pd.DataFrame(list(db["movies"].find({}, {"_id": 0})))
ratings = pd.DataFrame(list(db["ratings"].find({}, {"_id": 0})))
tags = pd.DataFrame(list(db["tags"].find({}, {"_id": 0})))

print("\nData Loaded Successfully!")

print("Movies:", movies.shape)
print("Ratings:", ratings.shape)
print("Tags:", tags.shape)

print("\nMissing Values:")
print("Movies:\n", movies.isnull().sum())
print("Ratings:\n", ratings.isnull().sum())
print("Tags:\n", tags.isnull().sum())

print("\nDuplicate Records:")
print("Movies:", movies.duplicated().sum())
print("Ratings:", ratings.duplicated().sum())
print("Tags:", tags.duplicated().sum())

movies["title"] = movies["title"].str.strip()
movies["genres"] = movies["genres"].str.strip()

movies["genres_list"] = movies["genres"].apply(
    lambda x: x.split("|") if x != "(no genres listed)" else []
)

movies["genres_text"] = movies["genres_list"].apply(
    lambda x: " ".join(x).replace("-", " ")
)

movie_stats = ratings.groupby("movieId").agg(
    average_rating=("rating", "mean"),
    rating_count=("rating", "count")
).reset_index()

movies = movies.merge(movie_stats, on="movieId", how="left")

movies["average_rating"] = movies["average_rating"].fillna(0)
movies["rating_count"] = movies["rating_count"].fillna(0).astype(int)

print("\nMovie Rating Analysis Completed!")

print(
    movies[["title", "average_rating", "rating_count"]]
    .sort_values(by="rating_count", ascending=False)
    .head(10)
)


print("\nGenre Cleaning Completed!")
print(movies[["title", "genres", "genres_text"]].head(10))

os.makedirs("data/processed", exist_ok=True)

movies.to_csv(
    "data/processed/processed_movies.csv",
    index=False
)

print("\nProcessed dataset saved successfully!")
print("Total movies:", len(movies))
print("Total columns:", len(movies.columns))


client.close()
