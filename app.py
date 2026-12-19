
import html
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel

from src.tmdb_api import (
    search_movies,
    get_popular_movies,
    get_movie_trailer,
    get_poster_url
)

st.set_page_config(
    page_title="CineMind AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #090b10;
    color: #f5f6fa;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background: #10131b;
    border-right: 1px solid #292f3b;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb;
}

.stApp h1, .stApp h2, .stApp h3 {
    color: white;
    font-weight: 800;
}

.stApp p, .stApp label {
    color: #c1c6d0;
}

.hero {
    background: linear-gradient(110deg, #25131a, #171923 55%, #10131b);
    border: 1px solid #39252d;
    border-radius: 20px;
    padding: 35px;
    margin-bottom: 28px;
}

.hero h1 {
    font-size: 40px;
    color: white;
}

.eyebrow {
    color: #ff626b;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.metric-card, .movie-card {
    background: #151a24;
    border: 1px solid #292f3b;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 12px;
}

.metric-label {
    color: #9ca3af;
    font-size: 13px;
}

.metric-value {
    color: white;
    font-size: 27px;
    font-weight: 800;
}

.stButton > button {
    background: #e50914;
    color: white;
    border: 1px solid #e50914;
    border-radius: 9px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #b80710;
    color: white;
}

hr {
    border-color: #292f3b;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    movies = pd.read_csv("data/processed/processed_movies.csv")
    ratings = pd.read_csv("data/raw/ratings.csv")
    tags = pd.read_csv("data/raw/tags.csv")
    sentiment = pd.read_csv("data/processed/movie_sentiment.csv")

    movies["genres"] = movies["genres"].fillna("")
    movies["genres_text"] = movies["genres_text"].fillna("")
    movies["average_rating"] = movies["average_rating"].fillna(0)
    movies["rating_count"] = movies["rating_count"].fillna(0)

    return movies, ratings, tags, sentiment


try:
    movies, ratings, tags, sentiment = load_data()
except Exception as error:
    st.error(f"Could not load project datasets: {error}")
    st.stop()


@st.cache_resource
def build_content_model(movie_data, tag_data):
    tag_features = (
        tag_data.groupby("movieId")["tag"]
        .apply(lambda x: " ".join(x.astype(str)))
        .reset_index()
    )

    data = movie_data.merge(tag_features, on="movieId", how="left")
    data["tag"] = data["tag"].fillna("")

    data["combined_features"] = (
        data["genres_text"].fillna("") + " " + data["tag"]
    )

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(data["combined_features"])

    return data, matrix


@st.cache_data
def build_user_matrix(rating_data):
    matrix = rating_data.pivot_table(
        index="userId",
        columns="movieId",
        values="rating"
    ).fillna(0)

    similarity = cosine_similarity(matrix)

    similarity_df = pd.DataFrame(
        similarity,
        index=matrix.index,
        columns=matrix.index
    )

    return matrix, similarity_df


def content_recommendations(movie_title, number=10):
    data, matrix = build_content_model(movies, tags)

    selected = data[data["title"] == movie_title]

    if selected.empty:
        return pd.DataFrame()

    index = selected.index[0]
    scores = linear_kernel(matrix[index], matrix).flatten()

    results = data.copy()
    results["similarity_score"] = scores
    results = results[results["movieId"] != data.loc[index, "movieId"]]

    return results.sort_values(
        "similarity_score",
        ascending=False
    ).head(number)


def collaborative_recommendations(user_id, number=10):
    user_matrix, similarity_df = build_user_matrix(ratings)

    if user_id not in user_matrix.index:
        return pd.DataFrame()

    similar_users = similarity_df[user_id].drop(user_id).nlargest(10)

    watched = set(
        user_matrix.loc[user_id][user_matrix.loc[user_id] > 0].index
    )

    scores = {}

    for similar_user, similarity in similar_users.items():
        user_ratings = user_matrix.loc[similar_user]

        for movie_id, rating in user_ratings.items():
            if rating >= 4 and movie_id not in watched:
                scores[movie_id] = (
                    scores.get(movie_id, 0) + similarity * rating
                )

    if not scores:
        return pd.DataFrame()

    result = pd.DataFrame(
        list(scores.items()),
        columns=["movieId", "recommendation_score"]
    )

    result = result.merge(movies, on="movieId", how="left")

    return result.sort_values(
        "recommendation_score",
        ascending=False
    ).head(number)


def hybrid_recommendations(user_id, movie_title, number=10):
    content = content_recommendations(movie_title, 100)
    collaborative = collaborative_recommendations(user_id, 100)

    if content.empty or collaborative.empty:
        return pd.DataFrame()

    content_scores = dict(
        zip(content["movieId"], content["similarity_score"])
    )

    collab_max = collaborative["recommendation_score"].max()

    if collab_max > 0:
        collaborative_scores = dict(
            zip(
                collaborative["movieId"],
                collaborative["recommendation_score"] / collab_max
            )
        )
    else:
        collaborative_scores = {}

    all_ids = set(content_scores) | set(collaborative_scores)

    results = []

    for movie_id in all_ids:
        final_score = (
            0.4 * content_scores.get(movie_id, 0)
            + 0.6 * collaborative_scores.get(movie_id, 0)
        )
        results.append((movie_id, final_score))

    result = pd.DataFrame(
        results,
        columns=["movieId", "hybrid_score"]
    )

    result = result.merge(movies, on="movieId", how="left")

    return result.sort_values(
        "hybrid_score",
        ascending=False
    ).head(number)


def show_movie_cards(data, score_column=None):
    if data.empty:
        st.warning("No recommendations found for this selection.")
        return

    columns = st.columns(2)

    for index, (_, movie) in enumerate(data.iterrows()):
        title = html.escape(str(movie["title"]))
        genres = html.escape(str(movie.get("genres", "Unknown")))
        rating = float(movie.get("average_rating", 0) or 0)

        score_text = ""

        if score_column and score_column in movie:
            score_text = (
                f'<p style="color:#ff626b;font-weight:bold;">'
                f'{score_column.replace("_", " ").title()}: '
                f'{float(movie[score_column]):.3f}</p>'
            )

        with columns[index % 2]:
            st.markdown(
                f"""
                <div class="movie-card">
                    <h4>🎬 {title}</h4>
                    <p>{genres}</p>
                    <p>⭐ Average rating: {rating:.2f}/5</p>
                    {score_text}
                </div>
                """,
                unsafe_allow_html=True
            )


def metric_card(column, label, value):
    column.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.sidebar.markdown("# 🎬 CineMind AI")
st.sidebar.caption("INTELLIGENT MOVIE DISCOVERY")
st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Explore Movies",
        "Recommendations",
        "Sentiment Analysis"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Powered by Machine Learning")
st.sidebar.caption("MovieLens Dataset")


if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">AI MOVIE DISCOVERY PLATFORM</div>
        <h1>Welcome to CineMind AI 🎬</h1>
        <p>Discover your next favourite movie with intelligent recommendations.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    metric_card(col1, "TOTAL MOVIES", f"{len(movies):,}")
    metric_card(col2, "TOTAL RATINGS", f"{len(ratings):,}")
    metric_card(col3, "AVERAGE RATING", f"{ratings['rating'].mean():.2f}/5")
    metric_card(col4, "ACTIVE USERS", f"{ratings['userId'].nunique():,}")

    st.divider()
    st.subheader("⭐ Top Rated Movies")

    top_movies = movies[movies["rating_count"] >= 20].sort_values(
        "average_rating",
        ascending=False
    ).head(10)

    show_movie_cards(top_movies)

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Rating Distribution")

        fig = px.histogram(
            ratings,
            x="rating",
            color_discrete_sequence=["#e50914"],
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="#090b10",
            plot_bgcolor="#141821",
            font_color="white"
        )

        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Popular Genres")

        genre_counts = (
            movies["genres"]
            .str.split("|")
            .explode()
            .value_counts()
            .head(10)
            .reset_index()
        )

        genre_counts.columns = ["Genre", "Movies"]

        fig = px.bar(
            genre_counts,
            x="Movies",
            y="Genre",
            orientation="h",
            color_discrete_sequence=["#e50914"],
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="#090b10",
            plot_bgcolor="#141821",
            font_color="white"
        )

        st.plotly_chart(fig, width="stretch")


elif page == "Explore Movies":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">TMDB MOVIE COLLECTION</div>
        <h1>Explore Movies 🍿</h1>
        <p>Discover movies with real posters, ratings and available trailers.</p>
    </div>
    """, unsafe_allow_html=True)

    search_query = st.text_input(
        "🔎 Search movies",
        placeholder="Search Inception, Avatar, Interstellar..."
    )

    try:
        if search_query.strip():
            tmdb_movies = search_movies(search_query.strip())
            section_title = "Search Results"
        else:
            tmdb_movies = get_popular_movies()
            section_title = "Popular Movies"

        st.subheader(section_title)

        if not tmdb_movies:
            st.info("No movies found. Try another title.")
        else:
            columns = st.columns(4)

            for index, movie in enumerate(tmdb_movies[:20]):
                with columns[index % 4]:

                    poster_url = get_poster_url(movie.get("poster_path"))

                    if poster_url:
                        st.image(poster_url, width="stretch")
                    else:
                        st.info("Poster unavailable")

                    st.markdown(f"**{movie.get('title', 'Unknown title')}**")

                    release_date = (
                        movie.get("release_date") or "Release date unavailable"
                    )

                    rating = float(movie.get("vote_average") or 0)

                    st.caption(f"📅 {release_date}")
                    st.caption(f"⭐ {rating:.1f}/10")

                    with st.expander("Movie details"):
                        st.write(
                            movie.get("overview") or "No description available."
                        )

                    if st.button(
                        "▶ Watch Trailer",
                        key=f"trailer_{movie['id']}",
                        width="stretch"
                    ):
                        try:
                            trailer_url = get_movie_trailer(movie["id"])

                            if trailer_url:
                                st.video(trailer_url)
                            else:
                                st.warning(
                                    "No YouTube trailer available for this movie."
                                )

                        except Exception as trailer_error:
                            st.error(f"Trailer error: {trailer_error}")

    except Exception as error:
        st.error(f"TMDB could not load movies: {error}")
        st.info("Check your internet connection and TMDB API key in .env.")


elif page == "Recommendations":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">PERSONALIZED DISCOVERY</div>
        <h1>AI Recommendations 🤖</h1>
        <p>Find movies using three machine learning recommendation techniques.</p>
    </div>
    """, unsafe_allow_html=True)

    model = st.selectbox(
        "Choose Recommendation Model",
        [
            "Content-Based Filtering",
            "Collaborative Filtering",
            "Hybrid Recommendation"
        ]
    )

    movie_title = st.selectbox(
        "Select a movie",
        sorted(movies["title"].tolist())
    )

    user_id = st.number_input(
        "Enter User ID",
        min_value=1,
        max_value=int(ratings["userId"].max()),
        value=1
    )

    number = st.slider(
        "Number of recommendations",
        5,
        20,
        10
    )

    if st.button("Generate Recommendations", width="stretch"):

        with st.spinner("Finding your recommendations..."):

            if model == "Content-Based Filtering":
                result = content_recommendations(movie_title, number)
                score_column = "similarity_score"

            elif model == "Collaborative Filtering":
                result = collaborative_recommendations(int(user_id), number)
                score_column = "recommendation_score"

            else:
                result = hybrid_recommendations(
                    int(user_id),
                    movie_title,
                    number
                )
                score_column = "hybrid_score"

        st.divider()
        st.subheader("Your Recommended Movies")

        if result.empty:
            st.warning("No recommendations available. Try another selection.")
        else:
            show_movie_cards(result, score_column)


elif page == "Sentiment Analysis":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">TEXT ANALYTICS</div>
        <h1>Sentiment Intelligence 💬</h1>
        <p>Explore positive, negative and neutral sentiment from MovieLens tags.</p>
    </div>
    """, unsafe_allow_html=True)

    sentiment["sentiment_category"] = sentiment["average_sentiment"].apply(
        lambda value: (
            "Positive" if value > 0
            else "Negative" if value < 0
            else "Neutral"
        )
    )

    counts = sentiment["sentiment_category"].value_counts()

    col1, col2, col3 = st.columns(3)

    metric_card(col1, "POSITIVE MOVIES", f"{counts.get('Positive', 0):,}")
    metric_card(col2, "NEUTRAL MOVIES", f"{counts.get('Neutral', 0):,}")
    metric_card(col3, "NEGATIVE MOVIES", f"{counts.get('Negative', 0):,}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Sentiment Distribution")

        fig = px.pie(
            names=counts.index,
            values=counts.values,
            hole=0.55,
            color_discrete_sequence=[
                "#22c55e",
                "#64748b",
                "#e50914"
            ],
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="#090b10",
            font_color="white"
        )

        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Sentiment Score Distribution")

        fig = px.histogram(
            sentiment,
            x="average_sentiment",
            nbins=25,
            color_discrete_sequence=["#e50914"],
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="#090b10",
            plot_bgcolor="#141821",
            font_color="white"
        )

        st.plotly_chart(fig, width="stretch")

    st.subheader("Movie Sentiment Details")

    st.dataframe(
        sentiment[
            [
                "title",
                "average_sentiment",
                "total_tags",
                "average_rating"
            ]
        ].sort_values(
            "average_sentiment",
            ascending=False
        ),
        width="stretch",
        hide_index=True
    )


st.markdown("---")

st.markdown(
    "<p style='text-align:center;color:#747b89;font-size:12px;'>"
    "CINEMIND AI · INTELLIGENT MOVIE RECOMMENDATION SYSTEM · 2026"
    "</p>",
    unsafe_allow_html=True
)
