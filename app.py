from flask import Flask,render_template,request
import pickle
import numpy as np


piv = pickle.load(open('piv.pkl','rb'))
movies_cf = pickle.load(open('movies.pkl','rb'))
movies_cb = pickle.load(open('movies_cb.pkl','rb'))
similarity_cf = pickle.load(open('similarity_cf.pkl','rb'))
similarity_cb = pickle.load(open('similarity_cb.pkl','rb'))

import pickle
import pandas as pd

def rec_cb(movie):
  movie_index=cbf_df[cbf_df['title']==movie].index[0]
  distances=similarity_cb[movie_index]
  movie_list=sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]
  for i in movie_list:
    print(cbf_df.iloc[i[0]].title)

def rec_cf(movie_title):
    movie_id = new_movies.loc[new_movies['title'] == movie_title, 'movieId'].iloc[0]
    if movie_id in piv.index:
        movie_index = piv.index.get_loc(movie_id)
        similar_items = sorted(list(enumerate(similarity_cf[movie_index])), key=lambda x: x[1], reverse=True)[1:6]
        for i in similar_items:
            print(new_movies.loc[new_movies['movieId'] == piv.index[i[0]], 'title'].iloc[0])
    else:
        print(f"Movie '{movie_title}' not found in the dataset.")

def hybrid_recommendation(movie_title, alpha=0.7):
    """
    alpha: weight factor (0.7 = 70% content-based, 0.3 = 30% collaborative)
    """
    # Load necessary data from pickle files
    # This makes sure you have access to the data
    new_movies = pd.read_csv('movie1.csv')  
    similarity_cf = pickle.load(open('similarity_cf.pkl', 'rb'))
    piv = pickle.load(open('piv_cf.pkl', 'rb'))
    cbf_df = pickle.load(open('cbf_df.pkl', 'rb'))
    similarity_cb = pickle.load(open('similarity_cb.pkl', 'rb'))

    movie_scores = {}

    # Get CF-based recommendations (30% weight)
    try:
        movie_id = new_movies.loc[new_movies['title'] == movie_title, 'movieId'].iloc[0]
        if movie_id in piv.index:
            movie_index = piv.index.get_loc(movie_id)
            similar_items_cf = sorted(list(enumerate(similarity_cf[movie_index])), key=lambda x: x[1], reverse=True)[1:6]

            for i in similar_items_cf:
                similar_movie = new_movies.loc[new_movies['movieId'] == piv.index[i[0]], 'title'].iloc[0]
                movie_scores[similar_movie] = movie_scores.get(similar_movie, 0) + (1 - alpha)  # CF contribution (30%)

    except IndexError:
        print(f"Movie '{movie_title}' not found in the collaborative dataset.")

    # Get CBF-based recommendations (70% weight)
    try:
        movie_index_cb = cbf_df[cbf_df['title'] == movie_title].index[0]
        distances = similarity_cb[movie_index_cb]
        similar_items_cb = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

        for i in similar_items_cb:
            similar_movie = cbf_df.iloc[i[0]].title
            movie_scores[similar_movie] = movie_scores.get(similar_movie, 0) + alpha  # CBF contribution (70%)

    except IndexError:
        print(f"Movie '{movie_title}' not found in the content-based dataset.")

    # Sort movies by highest score
    sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)

    return [movie[0] for movie in sorted_movies]