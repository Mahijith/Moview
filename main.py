import os
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime
import random

# Base directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load model
MODEL_PATH = os.path.join(MODEL_DIR, "surprise_svd_model.pkl")
model = joblib.load(MODEL_PATH)

# Load datasets
movies = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))
links = pd.read_csv(os.path.join(DATA_DIR, "links.csv"))
movie_features = pd.read_csv(os.path.join(DATA_DIR, "movie_features.csv"))
watched_sessions = pd.read_csv(os.path.join(DATA_DIR, "watched_sessions.csv"))

# Merge links for navigation info
movies = movies.merge(links, on="movieId", how="left")

app = FastAPI(title="Moview API")

class WatchRequest(BaseModel):
    user_id: int
    movie_id: int
    rating: float = None

def get_recommendations(user_id: int, top_n: int = 10):
    watched = watched_sessions[watched_sessions["userId"] == user_id]["movieId"].tolist()
    unwatched_movies = movies[~movies["movieId"].isin(watched)]

    predictions = []
    for movie_id in unwatched_movies["movieId"]:
        try:
            # Ensure user_id and movie_id as str if your model expects so
            est = model.predict(str(user_id), str(movie_id)).est
        except:
            est = 0
        predictions.append((movie_id, est))

    top_predictions = sorted(predictions, key=lambda x: x[1], reverse=True)[:top_n]

    result = []
    for movie_id, est in top_predictions:
        row = movies[movies["movieId"] == movie_id].iloc[0]
        imdb_link = f"https://www.imdb.com/title/tt{int(row['imdbId']):07d}" if not pd.isna(row['imdbId']) else None
        tmdb_link = f"https://www.themoviedb.org/movie/{int(row['tmdbId'])}" if not pd.isna(row['tmdbId']) else None
        result.append({
            "movieId": int(row["movieId"]),
            "title": row["title"],
            "genres": row["genres"],
            "predicted_rating": round(est, 2),
            "imdb_link": imdb_link,
            "tmdb_link": tmdb_link
        })

    return result

@app.get("/")
def root():
    return {"message": "Moview API is running!"}

@app.get("/recommendations/{user_id}")
def recommendations(user_id: int, top_n: int = 10):
    if user_id not in watched_sessions["userId"].unique():
        raise HTTPException(status_code=404, detail="User not found.")
    recs = get_recommendations(user_id, top_n)
    return recs

@app.post("/watch")
def mark_as_watched(request: WatchRequest):
    global watched_sessions
    new_entry = {
        "userId": request.user_id,
        "movieId": request.movie_id,
        "rating": request.rating if request.rating is not None else round(random.uniform(2.5, 5.0), 1),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    watched_sessions = pd.concat([watched_sessions, pd.DataFrame([new_entry])], ignore_index=True)
    watched_sessions.to_csv(os.path.join(DATA_DIR, "watched_sessions.csv"), index=False)
    return {"message": f"Movie {request.movie_id} marked as watched for user {request.user_id}."}


