
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ratings = pd.read_csv("data/raw/ratings.csv")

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

print("User-Movie Matrix Shape:", user_movie_matrix.shape)
print("User Similarity Matrix Shape:", user_similarity.shape)
print("Collaborative Filtering Model Created Successfully!")

def recommend_for_user(user_id, number_of_recommendations=10):

    if user_id not in user_movie_matrix.index:
        print("User not found!")
        return

    user_index = user_movie_matrix.index.get_loc(user_id)

    similar_users = user_similarity[user_index]

    similar_users_indices = similar_users.argsort()[::-1][1:11]

    similar_users_ids = user_movie_matrix.index[similar_users_indices]

    user_ratings = user_movie_matrix.loc[user_id]

    recommendations = {}

    for similar_user_id in similar_users_ids:
        similarity_score = user_similarity_df.loc[user_id, similar_user_id]

        similar_user_ratings = user_movie_matrix.loc[similar_user_id]

        for movie_id, rating in similar_user_ratings.items():
            if user_ratings[movie_id] == 0 and rating >= 4:
                recommendations[movie_id] = (
                    recommendations.get(movie_id, 0)
                    + rating * similarity_score
                )

    if not recommendations:
        print("No recommendations found!")
        return

    top_movies = sorted(
        recommendations.items(),
        key=lambda x: x[1],
        reverse=True
    )[:number_of_recommendations]

    movie_details = pd.read_csv("data/raw/movies.csv")

    results = movie_details[
        movie_details["movieId"].isin(
            [movie_id for movie_id, score in top_movies]
        )
    ].copy()

    results["recommendation_score"] = results["movieId"].map(
        dict(top_movies)
    )

    return results.sort_values(
        by="recommendation_score",
        ascending=False
    )

print("\nPersonalized Recommendations for User 1:")
print(recommend_for_user(1))
