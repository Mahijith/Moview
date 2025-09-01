import pandas as pd
import os

# Output directory
output_dir = r"C:\Users\punna\OneDrive\Desktop\Moview"
os.makedirs(output_dir, exist_ok=True)

# Load raw CSVs
movies = pd.read_csv(r"C:\Users\punna\OneDrive\Desktop\Moview\movies.csv")
ratings = pd.read_csv(r"C:\Users\punna\OneDrive\Desktop\Moview\ratings.csv")
tags = pd.read_csv(r"C:\Users\punna\OneDrive\Desktop\Moview\tags.csv")

# 1️⃣ User Features
user_features = ratings.groupby('userId').agg(
    user_avg_rating=('rating', 'mean'),
    user_rating_count=('rating', 'count')
).reset_index()

# User genre preferences
movies['genres_list'] = movies['genres'].str.split('|')
ratings_movies = ratings.merge(movies[['movieId', 'genres_list']], on='movieId')

user_genre_pref = (
    ratings_movies.explode('genres_list')
    .groupby(['userId', 'genres_list'])['rating']
    .mean()
    .reset_index()
    .rename(columns={'genres_list': 'genre', 'rating': 'avg_rating_for_genre'})
)

# 2️⃣ Movie Features
movie_features = ratings.groupby('movieId').agg(
    movie_avg_rating=('rating', 'mean'),
    movie_rating_count=('rating', 'count')
).reset_index()

movie_features = movie_features.merge(movies[['movieId', 'title']], on='movieId')

# Movie genres expanded
movie_genres = movies.explode('genres_list')[['movieId', 'genres_list']]

# 3️⃣ User-Item Matrix
user_item_matrix = ratings.pivot_table(
    index='userId',
    columns='movieId',
    values='rating'
)

# Save all for ML
user_features.to_csv(os.path.join(output_dir, "user_features.csv"), index=False)
user_genre_pref.to_csv(os.path.join(output_dir, "user_genre_preferences.csv"), index=False)
movie_features.to_csv(os.path.join(output_dir, "movie_features.csv"), index=False)
movie_genres.to_csv(os.path.join(output_dir, "movie_genres.csv"), index=False)
user_item_matrix.to_csv(os.path.join(output_dir, "user_item_matrix.csv"))

print(f"Feature CSVs saved to: {output_dir}")
