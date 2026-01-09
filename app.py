import streamlit as st
from recommender import load_model, recommend

# -------------------------------
# App Configuration
# -------------------------------
st.set_page_config(page_title="Movie Recommender", layout="centered")

st.title("🎬 Movie Recommendation System")
st.write(
    "Content-based movie recommendations using cosine similarity "
    "on the TMDB 5000 Movie Dataset."
)

# -------------------------------
# Load Data
# -------------------------------
movies, _ = load_model()
movie_titles = movies["title"].values


# -------------------------------
# UI
# -------------------------------
selected_movie = st.selectbox("Select a movie:", movie_titles)

k = st.slider("Number of recommendations", min_value=3, max_value=10, value=5)

# -------------------------------
# Recommendation Trigger
# -------------------------------
if st.button("Recommend"):
    recommendations = recommend(selected_movie, k=k)

    st.subheader("Recommended Movies")

    for idx, movie in enumerate(recommendations, start=1):
        st.markdown(f"**{idx}. {movie}**")
