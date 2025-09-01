import pandas as pd
from surprise import Dataset, Reader, SVD
import joblib
import os

DATA_DIR = "data"
MODEL_DIR = "models"

ratings_path = os.path.join(DATA_DIR, "ratings.csv")
ratings_df = pd.read_csv(ratings_path)

# Surprise needs only userId, movieId, rating
reader = Reader(rating_scale=(0.5, 5.0))
data = Dataset.load_from_df(ratings_df[['userId', 'movieId', 'rating']], reader)

# Build full trainset
trainset = data.build_full_trainset()

# Train SVD model (you can tune params)
model = SVD(n_factors=50, n_epochs=20, verbose=True)
model.fit(trainset)

# Save model and trainset info
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump((model, trainset), os.path.join(MODEL_DIR, "surprise_svd_model.pkl"))

print("Model trained and saved successfully!")
