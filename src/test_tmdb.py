from tmdb_api import search_movies

results = search_movies("Inception")

if results:
    print("TMDB API Connected Successfully!")

    for movie in results[:5]:
        print(movie["title"], movie.get("release_date", ""))
else:
    print("No movies found.")
    def get_popular_movies(page=1):
    url = f"{BASE_URL}/movie/popular"

    params = {
        "api_key": TMDB_API_KEY,
        "page": page
    }

    response = requests.get(url, params=params, timeout=15)
    response.raise_for_status()

    return response.json().get("results", [])