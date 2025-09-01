import os
import pandas as pd
from threading import Lock

DATA_DIR = "data"
WATCHED_CSV = os.path.join(DATA_DIR, "watched_sessions.csv")

# Thread lock for safe concurrent access
lock = Lock()

def load_watched():
    if not os.path.exists(WATCHED_CSV):
        return pd.DataFrame(columns=['userId', 'movieId'])
    return pd.read_csv(WATCHED_CSV)

def save_watched(df):
    df.to_csv(WATCHED_CSV, index=False)

def get_watched_for_user(user_id):
    df = load_watched()
    user_watched = df[df['userId'] == user_id]['movieId'].tolist()
    return user_watched

def add_watched(user_id, movie_id):
    with lock:
        df = load_watched()
        # Prevent duplicates
        if not ((df['userId'] == user_id) & (df['movieId'] == movie_id)).any():
            df = pd.concat([df, pd.DataFrame({'userId':[user_id], 'movieId':[movie_id]})], ignore_index=True)
            save_watched(df)

def clear_watched(user_id):
    with lock:
        df = load_watched()
        df = df[df['userId'] != user_id]
        save_watched(df)
