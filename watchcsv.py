import pandas as pd
import os

DATA_DIR = r"C:\Users\punna\OneDrive\Desktop\Moview\data"  # Adjust path if needed
WATCHED_CSV_PATH = os.path.join(DATA_DIR, "watched_sessions.csv")
RATINGS_CSV_PATH = os.path.join(DATA_DIR, "ratings.csv")

def create_watched_sessions():
    # Load ratings data
    ratings = pd.read_csv(RATINGS_CSV_PATH)
    
    # Select necessary columns for watched_sessions
    watched_df = ratings[['userId', 'movieId', 'timestamp']].copy()

    # Optional: Convert timestamp to readable datetime (if needed)
    # watched_df['timestamp'] = pd.to_datetime(watched_df['timestamp'], unit='s')

    # Remove duplicates just in case
    watched_df = watched_df.drop_duplicates(subset=['userId', 'movieId'])
    
    # Save to watched_sessions.csv
    watched_df.to_csv(WATCHED_CSV_PATH, index=False)
    print(f"Created watched_sessions.csv with {len(watched_df)} records at {WATCHED_CSV_PATH}")

if __name__ == "__main__":
    create_watched_sessions()
