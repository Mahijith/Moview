# data_prep.py
import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

BASE = r"C:\Users\punna\OneDrive\Desktop\Moview"
RATINGS = os.path.join(BASE, "ratings.csv")  # userId,movieId,rating,timestamp
MOVIES  = os.path.join(BASE, "movies.csv")   # movieId,title,genres
TAGS    = os.path.join(BASE, "tags.csv")     # userId,movieId,tag,timestamp

ARTIFACT_DIR = os.path.join(BASE, "artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# 1. Load files
ratings = pd.read_csv(RATINGS)
movies = pd.read_csv(MOVIES)
tags = pd.read_csv(TAGS) if os.path.exists(TAGS) else pd.DataFrame(columns=["userId","movieId","tag","timestamp"])

# 2. Normalize column names (ensure ints)
ratings['userId'] = ratings['userId'].astype(int)
ratings['movieId'] = ratings['movieId'].astype(int)
ratings['rating'] = ratings['rating'].astype(float)
movies['movieId'] = movies['movieId'].astype(int)

# 3. Build movie textual field: genres + top tags concatenated
movies['genres'] = movies['genres'].fillna('')
# collect tags per movie: join top tags by frequency
if not tags.empty:
    top_tags = tags.groupby(['movieId','tag']).size().reset_index(name='count')
    top_tags_sorted = top_tags.sort_values(['movieId','count'], ascending=[True, False])
    # aggregate tags per movie (take up to top 10 tags)
    aggregated = top_tags_sorted.groupby('movieId')['tag'].apply(lambda s: " ".join(s.iloc[:10].astype(str))).reset_index()
    movies = movies.merge(aggregated, on='movieId', how='left')
    movies['tag'] = movies['tag'].fillna('')
else:
    movies['tag'] = ''

movies['content_text'] = (movies['genres'].str.replace('|', ' ') + ' ' + movies['tag']).str.strip()

# 4. Build TF-IDF vectorizer over content_text (genres+tags)
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
movie_texts = movies['content_text'].astype(str).values
tfidf_matrix = tfidf.fit_transform(movie_texts)  # shape (n_movies, n_features)

# 5. Save artifacts: movies.csv (enriched), tfidf, tfidf_matrix (sparse)
movies.to_csv(os.path.join(ARTIFACT_DIR, "movies_enriched.csv"), index=False)
joblib.dump(tfidf, os.path.join(ARTIFACT_DIR, "tfidf_vectorizer.joblib"))
joblib.dump(tfidf_matrix, os.path.join(ARTIFACT_DIR, "tfidf_matrix.joblib"))  # careful: large but OK for MovieLens small

# 6. Compute simple popularity metrics from ratings and save
movie_stats = ratings.groupby('movieId').agg(movie_avg_rating=('rating','mean'), movie_rating_count=('rating','count')).reset_index()
movie_stats.to_csv(os.path.join(ARTIFACT_DIR, "movie_stats.csv"), index=False)

print("Data prep done. Artifacts saved to:", ARTIFACT_DIR)
