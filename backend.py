from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import os
import pickle
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()

# --------------------
# Load CSVs
# --------------------
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")
links = pd.read_csv("links.csv")

# Merge links into movies for extra data
movies = movies.merge(links, on="movieId", how="left")

# Create movie-user rating matrix
movie_user_matrix = ratings.pivot(index="movieId", columns="userId", values="rating").fillna(0)

# Content-based: genre similarity
movies["genres"] = movies["genres"].apply(lambda x: x.replace("|", " "))
genre_matrix = movies["genres"].str.get_dummies(sep=" ")
genre_similarity = cosine_similarity(genre_matrix)

# Collaborative filtering similarity
collab_similarity = cosine_similarity(movie_user_matrix)

# --------------------
# Models
# --------------------
class RecommendationRequest(BaseModel):
    user_id: int
    top_n: int = 10

def hybrid_recommend(user_id, top_n):
    # Movies rated by user
    user_ratings = ratings[ratings["userId"] == user_id]
    seen_movies = user_ratings["movieId"].tolist()

    # Collaborative filtering part
    collab_scores = np.zeros(len(movies))
    for movie_id in seen_movies:
        idx = movies[movies["movieId"] == movie_id].index[0]
        collab_scores += collab_similarity[idx] * user_ratings[user_ratings["movieId"] == movie_id]["rating"].values[0]

    # Content-based part
    content_scores = np.zeros(len(movies))
    for movie_id in seen_movies:
        idx = movies[movies["movieId"] == movie_id].index[0]
        content_scores += genre_similarity[idx]

    # Hybrid score
    scores = 0.6 * collab_scores + 0.4 * content_scores
    scores = scores / np.max(scores)

    # Exclude already seen movies
    movies_df = movies.copy()
    movies_df["score"] = scores
    recommendations = movies_df[~movies_df["movieId"].isin(seen_movies)].sort_values("score", ascending=False).head(top_n)

    return recommendations[["movieId", "title", "genres", "imdbId", "tmdbId", "score"]].to_dict(orient="records")

@app.post("/recommend")
def recommend(request: RecommendationRequest):
    return {"recommendations": hybrid_recommend(request.user_id, request.top_n)}

@app.post("/rate")
def rate_movie(user_id: int, movie_id: int, rating: float):
    global ratings
    new_row = {"userId": user_id, "movieId": movie_id, "rating": rating, "timestamp": pd.Timestamp.now().timestamp()}
    ratings = pd.concat([ratings, pd.DataFrame([new_row])], ignore_index=True)
    ratings.to_csv("ratings.csv", index=False)
    return {"status": "success", "message": f"Rating saved for movie {movie_id}"}
