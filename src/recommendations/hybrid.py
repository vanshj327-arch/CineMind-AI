
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

movies = pd.read_csv("data/processed/processed_movies.csv")
ratings = pd.read_csv("data/raw/ratings.csv")
tags = pd.read_csv("data/raw/tags.csv")

tag_features = tags.groupby("movieId")["tag"].apply(
    lambda x: " ".join(x.astype(str))
).reset_index()

movies = movies.merge(tag_features, on="movieId", how="left")
movies["tag"] = movies["tag"].fillna("")

movies["combined_features"] = (
    movies["genres_text"].fillna("") + " " + movies["tag"]
)

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["combined_features"])

content_similarity = cosine_similarity(tfidf_matrix)

user_movie_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
).fillna(0)

user_similarity = cosine_similarity(user_movie_matrix)
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index
)

def recommend_hybrid(user_id, movie_title, number_of_recommendations=10):
    movie_match = movies[
        movies["title"].str.contains(movie_title, case=False, na=False)
    ]

    if movie_match.empty:
        print("Movie not found.")
        return

    movie_index = movie_match.index[0]
    target_movie_id = movies.loc[movie_index, "movieId"]

    content_scores = list(enumerate(content_similarity[movie_index]))

    content_scores = sorted(
        content_scores,
        key=lambda x: x[1],
        reverse=True
    )

    content_scores = {
        movies.iloc[index]["movieId"]: score
        for index, score in content_scores
    }

    if user_id not in user_movie_matrix.index:
        print("User ID not found.")
        return

    similar_users = user_similarity_df[user_id].sort_values(
        ascending=False
    ).iloc[1:11]

    collaborative_scores = {}

    for similar_user, similarity in similar_users.items():
        user_ratings = user_movie_matrix.loc[similar_user]

        for movie_id, rating in user_ratings.items():
            if rating >= 4 and user_movie_matrix.loc[user_id, movie_id] == 0:
                collaborative_scores[movie_id] = (
                    collaborative_scores.get(movie_id, 0)
                    + similarity * rating
                )

    results = []

    for movie_id, content_score in content_scores.items():
        if movie_id == target_movie_id:
            continue

        collaborative_score = collaborative_scores.get(movie_id, 0)

        final_score = (
            0.4 * content_score
            + 0.6 * (collaborative_score / 5)
        )

        results.append((movie_id, final_score))

    recommendations = pd.DataFrame(
        results,
        columns=["movieId", "hybrid_score"]
    )

    recommendations = recommendations.merge(
        movies[["movieId", "title", "genres", "average_rating"]],
        on="movieId",
        how="left"
    )

    recommendations = recommendations.sort_values(
        "hybrid_score",
        ascending=False
    )

    print(f"\nHybrid Recommendations for User {user_id}")
    print(f"Based on: {movies.loc[movie_index, 'title']}\n")
    print(recommendations.head(number_of_recommendations).to_string(index=False))


if __name__ == "__main__":
    recommend_hybrid(user_id=1, movie_title="Toy Story", number_of_recommendations=10)
