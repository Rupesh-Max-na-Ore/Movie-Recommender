# 🎬 Movie Recommendation System (Content-Based, Cosine Similarity)

This project implements a **content-based movie recommendation system** using the **TMDB 5000 Movie Dataset** and deploys it as an **offline Streamlit web application**.
The system recommends movies based on **semantic similarity of content** rather than user ratings or collaborative data.

---

## 📌 Project Overview

Each movie is represented as a **feature vector** derived from its textual metadata (overview, genres, keywords, cast, and director).
Using **cosine similarity**, the system identifies movies that are most similar to a selected movie and recommends them accordingly.

The application is:

* Fully **offline**
* **Fast and deterministic**
* Easy to run locally or deploy on Streamlit Cloud
* Designed for **education, demos, and interviews**

---

## ✨ Features

* 🎥 Content-based movie recommendations
* 📐 Cosine similarity–based ranking
* ⚡ Precomputed similarity matrix for fast inference
* 🧠 Interpretable recommendations (based on shared content)
* 🖥️ Simple and clean Streamlit UI
* 🌐 No external APIs or internet required at runtime

---

## 🧠 Recommendation Approach (Theory)

### Content-Based Filtering

Instead of learning from user behavior, the system recommends movies based on **content similarity**.

Let:

* ( m_i ) be a movie
* ( \phi(m_i) \in \mathbb{R}^d ) be its feature vector

Movies are compared using cosine similarity:

[
\text{cosine_similarity}(m_i, m_j)
==================================

\frac{\phi(m_i) \cdot \phi(m_j)}
{|\phi(m_i)|_2 ; |\phi(m_j)|_2}
]

This measures the **angle** between vectors, not their magnitude, making it ideal for high-dimensional sparse text data.

---

## 🏗️ Feature Engineering

Each movie’s feature vector is built from:

* **Overview** (plot summary)
* **Genres**
* **Keywords**
* **Top 3 cast members**
* **Director**

Steps:

1. Textual fields are tokenized and cleaned
2. Tokens are merged into a single `tags` field
3. A **Bag-of-Words** model (`CountVectorizer`) converts text into vectors
4. Cosine similarity is computed pairwise between all movies

---

## 🗂️ Project Structure

```
movie-recommender/
│
├── app.py              # Streamlit application
├── recommender.py      # Recommendation logic
│__ preprocess.py       # Run this once if you want to 
|                          # train model on your own
├── movies.pkl          # Preprocessed movie metadata
├── similarity.pkl      # Cosine similarity matrix
│
├── requirements.txt    # Dependencies
└── README.md
```

---

## ⚙️ How the App Works (Architecture)

1. **Offline preprocessing** (done once):

   * Dataset cleaning
   * Feature extraction
   * Vectorization
   * Similarity matrix computation

2. **Runtime (Streamlit app)**:

   * User selects a movie
   * Similarity scores are looked up
   * Top-N most similar movies are displayed

No heavy computation happens at runtime.

---

## ▶️ How to Run the App Locally

### 1. Create and activate a Conda environment

```bash
conda create -n movie-recommender python=3.10
conda activate movie-recommender
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run app.py
```

The app will open at:

```
http://localhost:8501
```

---

## 🚀 Deployment (Streamlit Cloud)

This app can be deployed easily on **Streamlit Community Cloud**:

1. Push the repository to GitHub
2. Go to [https://share.streamlit.io](https://share.streamlit.io)
3. Select:

   * Repository
   * Branch (`main`)
   * Entry point (`app.py`)
4. Click **Deploy**

No secrets or environment variables are required.

---

## 📦 Dependencies

* `streamlit`
* `pandas`
* `numpy`
* `scikit-learn`

All dependencies are listed in `requirements.txt`.

---

## 🧪 Limitations & Design Choices

* ❌ No user personalization (no collaborative filtering)
* ❌ No live movie posters or ratings (offline-first design)
* ✔ Highly interpretable recommendations
* ✔ Robust to network restrictions
* ✔ Suitable as a strong baseline recommender

---

## 🎓 Educational Value

This project demonstrates:

* Practical use of cosine similarity
* Feature engineering for NLP
* High-dimensional vector similarity
* Separation of preprocessing and inference
* Offline-first system design

It is ideal for:

* Machine learning beginners
* Data science coursework
* Interview demonstrations
* Portfolio projects

---

## 🔮 Possible Extensions

* Replace Bag-of-Words with **TF–IDF**
* Add **explanations** (shared genres / keywords)
* Hybridize with collaborative filtering
* Dimensionality reduction (SVD)
* UI enhancements (search, filters)

---

## 📄 License

This project is for **educational and demonstration purposes**.
The TMDB dataset is publicly available for non-commercial use.

---

## 🙌 Acknowledgements

* TMDB 5000 Movie Dataset
* Scikit-learn
* Streamlit

---

