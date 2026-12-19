
import os
import requests
from dotenv import load_dotenv

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
BASE_URL = "https://api.themoviedb.org/3"
IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"


def search_movies(query):
    if not TMDB_API_KEY:
        raise ValueError("TMDB API key is missing in .env")

    response = requests.get(
        f"{BASE_URL}/search/movie",
        params={"api_key": TMDB_API_KEY, "query": query},
        timeout=20
    )
    response.raise_for_status()
    return response.json().get("results", [])


def get_popular_movies():
    if not TMDB_API_KEY:
        raise ValueError("TMDB API key is missing in .env")

    response = requests.get(
        f"{BASE_URL}/movie/popular",
        params={"api_key": TMDB_API_KEY, "language": "en-US", "page": 1},
        timeout=20
    )
    response.raise_for_status()
    return response.json().get("results", [])


def get_movie_details(movie_id):
    response = requests.get(
        f"{BASE_URL}/movie/{movie_id}",
        params={"api_key": TMDB_API_KEY},
        timeout=20
    )
    response.raise_for_status()
    return response.json()


def get_movie_trailer(movie_id):
    response = requests.get(
        f"{BASE_URL}/movie/{movie_id}/videos",
        params={"api_key": TMDB_API_KEY},
        timeout=20
    )
    response.raise_for_status()

    videos = response.json().get("results", [])

    for video in videos:
        if video.get("site") == "YouTube" and video.get("type") == "Trailer":
            return f"https://www.youtube.com/watch?v={video['key']}"

    return None


def get_poster_url(poster_path):
    if poster_path:
        return f"{IMAGE_BASE_URL}{poster_path}"
    return None
