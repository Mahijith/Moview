import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import time
import random
from datetime import datetime

# Paths
BASE_DIR = r"C:\Users\punna\OneDrive\Desktop\Moview"
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "models", "surprise_svd_model.pkl")
WATCHED_CSV = os.path.join(DATA_DIR, "watched_sessions.csv")

# Load CSVs
@st.cache_data(ttl=3600)
def load_data():
    movies = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))
    ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))
    tags = pd.read_csv(os.path.join(DATA_DIR, "tags.csv"))
    user_features = pd.read_csv(os.path.join(DATA_DIR, "user_features.csv"))
    user_genre_prefs = pd.read_csv(os.path.join(DATA_DIR, "user_genre_preferences.csv"))
    movie_features = pd.read_csv(os.path.join(DATA_DIR, "movie_features.csv"))
    movie_genres = pd.read_csv(os.path.join(DATA_DIR, "movie_genres.csv"))
    links = pd.read_csv(os.path.join(DATA_DIR, "links.csv"))
    if os.path.exists(WATCHED_CSV):
        watched_sessions = pd.read_csv(WATCHED_CSV)
    else:
        watched_sessions = pd.DataFrame(columns=["userId", "movieId", "timestamp"])
    return movies, ratings, tags, user_features, user_genre_prefs, movie_features, movie_genres, links, watched_sessions

movies, ratings, tags, user_features, user_genre_prefs, movie_features, movie_genres, links, watched_sessions = load_data()

# Load recommendation model
@st.cache_resource(ttl=3600)
def load_model():
    return joblib.load(MODEL_PATH)
model = load_model()

# Helper functions

def rerun():
    # Trick to force rerun by changing query params
    st.experimental_set_query_params(refresh=str(random.random()))

def get_movie_links(movie_id):
    link_row = links[links['movieId'] == movie_id]
    if link_row.empty:
        return None, None
    imdb_id = link_row['imdbId'].values[0]
    tmdb_id = link_row['tmdbId'].values[0]
    imdb_link = f"https://www.imdb.com/title/tt{int(imdb_id):07d}" if pd.notna(imdb_id) else None
    tmdb_link = f"https://www.themoviedb.org/movie/{int(tmdb_id)}" if pd.notna(tmdb_id) else None
    return imdb_link, tmdb_link

def save_watched_session(user_id, movie_id):
    global watched_sessions
    timestamp = int(time.time())
    new_entry = {"userId": user_id, "movieId": movie_id, "timestamp": timestamp}
    watched_sessions = pd.concat([watched_sessions, pd.DataFrame([new_entry])], ignore_index=True)
    watched_sessions.to_csv(WATCHED_CSV, index=False)

def clear_user_history(user_id):
    global watched_sessions
    watched_sessions = watched_sessions[watched_sessions['userId'] != user_id]
    watched_sessions.to_csv(WATCHED_CSV, index=False)

def get_user_history(user_id):
    watched = watched_sessions[watched_sessions['userId'] == user_id]
    history = []
    for _, row in watched.iterrows():
        movie_id = row['movieId']
        title_row = movies[movies['movieId'] == movie_id]
        if title_row.empty:
            continue
        title = title_row['title'].values[0]
        timestamp = datetime.fromtimestamp(row['timestamp']).strftime('%Y-%m-%d')
        imdb_link, tmdb_link = get_movie_links(movie_id)
        try:
            predicted_rating = model.predict(user_id, movie_id).est
        except:
            predicted_rating = None
        history.append({
            'movieId': movie_id,
            'title': title,
            'watched_on': timestamp,
            'predicted_rating': predicted_rating,
            'imdb_link': imdb_link,
            'tmdb_link': tmdb_link
        })
    return history

def recommend_movies_for_user(user_id, n=10):
    # Get all movies user hasn't watched
    watched_movie_ids = watched_sessions[watched_sessions['userId'] == user_id]['movieId'].tolist()
    all_movie_ids = movies['movieId'].tolist()
    candidate_movies = [mid for mid in all_movie_ids if mid not in watched_movie_ids]

    preds = []
    for movie_id in candidate_movies:
        try:
            pred = model.predict(user_id, movie_id).est
        except:
            pred = 0  # fallback
        movie_row = movies[movies['movieId'] == movie_id]
        genres = movie_row['genres'].values[0] if not movie_row.empty else "N/A"
        movie_feat_row = movie_features[movie_features['movieId'] == movie_id]
        avg_rating = movie_feat_row['movie_avg_rating'].values[0] if not movie_feat_row.empty else np.nan
        preds.append({
            "movieId": movie_id,
            "title": movie_row['title'].values[0] if not movie_row.empty else "Unknown",
            "genres": genres,
            "pred_rating": pred,
            "avg_rating": avg_rating
        })

    preds_sorted = sorted(preds, key=lambda x: x['pred_rating'], reverse=True)
    return preds_sorted[:n]

def generate_new_user_id():
    existing_ids = set(user_features['userId'].unique()).union(watched_sessions['userId'].unique())
    new_id = max(existing_ids) + 1 if existing_ids else 1
    return new_id

# Initialize session state
if "user_id" not in st.session_state:
    st.session_state.user_id = None
if "recommendations" not in st.session_state:
    st.session_state.recommendations = []
if "watched_history" not in st.session_state:
    st.session_state.watched_history = []

# Streamlit UI starts here
st.title("🎬 Moview - Your Personalized Movie Streaming Service")

# User selection / creation
st.sidebar.header("User Options")

if st.sidebar.button("Create New User"):
    new_id = generate_new_user_id()
    st.session_state.user_id = new_id
    st.success(f"Your new User ID is {new_id}")
    st.session_state.recommendations = recommend_movies_for_user(new_id)
    st.session_state.watched_history = get_user_history(new_id)

user_input_id = st.sidebar.text_input("Or enter existing User ID:")

if user_input_id:
    try:
        user_id = int(user_input_id)
        # Check if user exists
        if user_id in user_features['userId'].values or user_id in watched_sessions['userId'].values:
            st.session_state.user_id = user_id
            st.session_state.recommendations = recommend_movies_for_user(user_id)
            st.session_state.watched_history = get_user_history(user_id)
        else:
            st.warning("User ID not found. Please create a new user.")
    except:
        st.error("Please enter a valid integer User ID.")

if st.session_state.user_id:
    st.write(f"## Welcome User {st.session_state.user_id}!")
    st.write("### Recommended Movies For You:")
    for rec in st.session_state.recommendations:
        imdb_link, tmdb_link = get_movie_links(rec['movieId'])
        with st.expander(f"{rec['title']} [{rec['genres']}]"):
            st.write(f"Predicted Rating: {rec['pred_rating']:.2f}")
            st.write(f"Average Rating: {rec['avg_rating']:.2f}")
            if imdb_link:
                st.markdown(f"[IMDb Link]({imdb_link})")
            if tmdb_link:
                st.markdown(f"[TMDb Link]({tmdb_link})")

            if st.button(f"Mark as Watched - {rec['title']}", key=f"watch_{rec['movieId']}"):
                save_watched_session(st.session_state.user_id, rec['movieId'])
                st.success(f"Marked '{rec['title']}' as watched.")
                # Refresh recommendations and history
                st.session_state.recommendations = recommend_movies_for_user(st.session_state.user_id)
                st.session_state.watched_history = get_user_history(st.session_state.user_id)
                rerun()

    # Watched History Section
    st.write("### Your Watched History")
    history = st.session_state.watched_history
    if history:
        for h in history:
            line = f"**{h['title']}** - Watched on {h['watched_on']}"
            if h['predicted_rating']:
                line += f" - Suggested Rating: {h['predicted_rating']:.2f}"
            st.write(line)
            if h['imdb_link']:
                st.markdown(f"[IMDb Link]({h['imdb_link']})")
            if h['tmdb_link']:
                st.markdown(f"[TMDb Link]({h['tmdb_link']})")
    else:
        st.write("You haven't watched any movies yet.")

    # Clear history button
    if st.button("Clear History"):
        clear_user_history(st.session_state.user_id)
        st.session_state.recommendations = recommend_movies_for_user(st.session_state.user_id)
        st.session_state.watched_history = []
        st.success("History cleared and you are treated as a fresh user.")
        rerun()

else:
    st.info("Create a new user or enter an existing User ID from the sidebar to get started.")
