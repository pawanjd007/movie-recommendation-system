import streamlit as st
import pandas as pd
from model import recommend

movies = pd.read_csv("data/movies.csv")

st.title("Movie Recommendation System")

selected_movie = st.selectbox(
    "Select a movie:",
    movies['title'].values
)

if st.button("Recommend"):
    recommendations = recommend(selected_movie)
    for movie in recommendations:
        st.write(movie)
