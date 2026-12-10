import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load Dataset
df = pd.read_csv("C:/Users/Shiva S R/OneDrive/Desktop/imdb_movies_2024(2) - imdb_movies_2024(2).csv.csv")

# Remove Nulls
df = df.dropna()

# TF-IDF
tfidf = TfidfVectorizer(
    stop_words="english"
)

tfidf_matrix = tfidf.fit_transform(
    df["Storyline"]
)

# Title
st.title("🎬 IMDB Movie Recommendation System")

st.write(
    "Enter a movie storyline and get Top 5 similar movie recommendations"
)

# User Storyline Input
user_story = st.text_area(
    "Enter Storyline"
)

# Recommendation Button
if st.button("Recommend Movies"):

    if user_story.strip() != "":

        user_vector = tfidf.transform(
            [user_story]
        )

        similarity_scores = cosine_similarity(
            user_vector,
            tfidf_matrix
        )

        top_indices = (
            similarity_scores
            .argsort()[0][-5:][::-1]
        )

        st.success(
            "Top 5 Recommended Movies"
        )

        for idx in top_indices:

            st.subheader(
                df.iloc[idx]["Movie_Title"]
            )

            st.write(
                df.iloc[idx]["Storyline"]
            )

            st.write("---")

    else:

        st.warning(
            "Please enter a Storyline."
        )