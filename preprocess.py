import ast
import pickle

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load data
movies = pd.read_csv("movie-recommender/tmdb_5000_movies.csv")
credits = pd.read_csv("movie-recommender/tmdb_5000_credits.csv")
movies = movies.merge(credits, on="title")

movies = movies[
    ["movie_id", "title", "overview", "genres", "keywords", "cast", "crew"]
].dropna()


def convert(text):
    return [i["name"] for i in ast.literal_eval(text)]


def convert_cast(text):
    return [i["name"] for i in ast.literal_eval(text)[:3]]


def fetch_director(text):
    for i in ast.literal_eval(text):
        if i["job"] == "Director":
            return [i["name"]]
    return []


movies["genres"] = movies["genres"].apply(convert)
movies["keywords"] = movies["keywords"].apply(convert)
movies["cast"] = movies["cast"].apply(convert_cast)
movies["crew"] = movies["crew"].apply(fetch_director)
movies["overview"] = movies["overview"].apply(lambda x: x.split())

for col in ["genres", "keywords", "cast", "crew"]:
    movies[col] = movies[col].apply(lambda x: [i.replace(" ", "") for i in x])

movies["tags"] = (
    movies["overview"]
    + movies["genres"]
    + movies["keywords"]
    + movies["cast"]
    + movies["crew"]
)
movies["tags"] = movies["tags"].apply(lambda x: " ".join(x))

final_df = movies[["movie_id", "title", "tags"]]

cv = CountVectorizer(max_features=5000, stop_words="english")
vectors = cv.fit_transform(final_df["tags"]).toarray()
similarity = cosine_similarity(vectors)

pickle.dump(final_df, open("movies.pkl", "wb"))
pickle.dump(similarity, open("similarity.pkl", "wb"))

print("Preprocessing completed.")
