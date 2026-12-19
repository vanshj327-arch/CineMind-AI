
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("data/processed/processed_movies.csv")
tags = pd.read_csv("data/raw/tags.csv")

movies["genres_text"] = movies["genres_text"].fillna("")

tags["tag"] = tags["tag"].fillna("").str.lower().str.strip()

movie_tags = tags.groupby("movieId")["tag"].apply(
    lambda x: " ".join(x)
).reset_index()

movies = movies.merge(movie_tags, on="movieId", how="left")

movies["tag"] = movies["tag"].fillna("")

movies["combined_features"] = (
    movies["genres_text"] + " " + movies["tag"]
)

tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(
    movies["combined_features"]
)

cosine_sim = cosine_similarity(
    tfidf_matrix,
    tfidf_matrix
)

def recommend_movies(movie_title, number_of_recommendations=10):
    matches = movies[
        movies["title"].str.contains(
            movie_title, case=False, regex=False
        )
    ]

    if matches.empty:
        print("Movie not found!")
        return

    movie_index = matches.index[0]

    similarity_scores = list(
        enumerate(cosine_sim[movie_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similarity_scores = similarity_scores[
        1:number_of_recommendations + 1
    ]

    recommendations = []

    for index, similarity in similarity_scores:
        recommendations.append({
            "title": movies.iloc[index]["title"],
            "genres": movies.iloc[index]["genres"],
            "average_rating": round(
                movies.iloc[index]["average_rating"], 2
            ),
            "similarity_score": round(float(similarity), 3)
        })

    return pd.DataFrame(recommendations)

print("Genre + Tag Recommendation Model Created Successfully!")

print("\nRecommended Movies:")
print(recommend_movies("Toy Story (1995)"))
