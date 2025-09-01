create table movies(
movieid int primary key,
title text,
genres text
);

create table ratings(
user_id int,
movie_id int,
rating numeric(2,1),
timestamp bigint,
primary key (user_id,movie_id,timestamp),
foreign key (movie_id) references movies(movieid)
);

create table tags(
userid int,
movieid int,
tag text,
timestamp bigint,
foreign key(movieid) references movies(movieid)
);

create table links(
movieid int primary key,
imdb_id text,
tmb_id text,
foreign key(movieid) references movies(movieid)
);
