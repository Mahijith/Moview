# build_hybrid.py
import os, joblib, pandas as pd, numpy as np
from sklearn.preprocessing import MinMaxScaler

BASE = r"C:\Users\punna\OneDrive\Desktop\Moview"
ART = os.path.join(BASE,"artifacts")
movies = pd.read_csv(os.path.join(ART,"movies_enriched.csv"))
movie_stats = pd.read_csv(os.path.join(ART,"movie_stats.csv"))

m = movies.merge(movie_stats, on='movieId', how='left').fillna({'movie_avg_rating':0,'movie_rating_count':0})
# normalize popularity (rating count) and mean rating
scaler = MinMaxScaler()
m['pop_norm'] = scaler.fit_transform(m[['movie_rating_count']].replace(np.nan,0))

# Normalize movie_avg_rating to 0-1
rating_scaler = MinMaxScaler()
m['rating_norm'] = rating_scaler.fit_transform(m[['movie_avg_rating']].replace(np.nan,0))

m.to_csv(os.path.join(ART,"movies_for_hybrid.csv"), index=False)
joblib.dump({'movies_df':m, 'scalers': {'pop':scaler, 'rating':rating_scaler}}, os.path.join(ART,'hybrid_artifacts.joblib'))
print("Hybrid artifacts saved.")
