SELECT COUNT(*) AS total_movies FROM movies;

SELECT COUNT(*) AS total_ratings FROM ratings;

SELECT COUNT(*) AS total_tags FROM tags;

SELECT COUNT(*) AS null_titles FROM movies WHERE title IS NULL;

SELECT COUNT(*) AS null_ratings FROM ratings WHERE rating IS NULL;

SELECT user_id, movie_id, timestamp, COUNT(*)
FROM ratings
GROUP BY user_id, movie_id, timestamp
HAVING COUNT(*) > 1;

SELECT rating, COUNT(*) AS count
FROM ratings
GROUP BY rating
ORDER BY rating;

SELECT 
    m.title,
    COUNT(r.rating) AS num_ratings,
    ROUND(AVG(r.rating), 2) AS avg_rating
FROM ratings r
JOIN movies m ON r.movie_id = m.movieid
GROUP BY m.title
HAVING COUNT(r.rating) >= 50
ORDER BY avg_rating DESC, num_ratings DESC
LIMIT 10;

SELECT 
    m.title,
    r.movie_id,
    COUNT(*) AS num_ratings
FROM ratings r
JOIN movies m 
    ON r.movie_id = m.movieid
GROUP BY m.title, r.movie_id
ORDER BY num_ratings DESC
LIMIT 10;

SELECT 
    genre,
    COUNT(*) AS num_movies,
    ROUND(AVG(r.rating), 2) AS avg_rating
FROM movies m
JOIN ratings r ON m.movieid = r.movie_id,
LATERAL unnest(string_to_array(m.genres, '|')) AS genre
GROUP BY genre
ORDER BY avg_rating DESC;

SELECT user_id, COUNT(*) AS total_ratings
FROM ratings
GROUP BY user_id
ORDER BY total_ratings DESC
LIMIT 10;

SELECT user_id, ROUND(AVG(rating), 2) AS avg_rating
FROM ratings
GROUP BY user_id
ORDER BY avg_rating DESC;


