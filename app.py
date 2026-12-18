import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="BookWise - Smart Book Recommender", page_icon="📚", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv('books.csv')
    meta = pd.read_csv('books_meta.csv')
    # Merge titles on book_id
    df = df.merge(meta[['book_id','title','authors']], on='book_id', how='left')
    embeddings = np.load('item_embeddings.npy')
    return df, embeddings

df, embeddings = load_data()

st.title("📚 BookWise")
st.markdown("### Your Personal AI Book Recommender")
st.markdown("Discover your next favourite book based on what you love. Powered by a Two-Tower Neural Network.")
st.divider()

st.sidebar.header("⚙️ How it works")
st.sidebar.write("1. Pick 2 books you love")
st.sidebar.write("2. Our AI finds books with similar taste")
st.sidebar.write("3. Get Top 10 personalized picks")

st.subheader("Step 1: Pick 2 books you loved ❤️")
book_titles = df['title'].tolist()

col1, col2 = st.columns(2)
with col1:
    book1 = st.selectbox("First Book", book_titles, index=0)
with col2:
    book2 = st.selectbox("Second Book", book_titles, index=1)

if st.button("✨ Get My Recommendations", use_container_width=True):
    idx1 = df[df['title'] == book1].index[0]
    idx2 = df[df['title'] == book2].index[0]
    user_vec = (embeddings[idx1] + embeddings[idx2]) / 2
    norms = np.linalg.norm(embeddings, axis=1)
    user_norm = np.linalg.norm(user_vec)
    scores = embeddings.dot(user_vec) / (norms * user_norm + 1e-8)
    top_idx = np.argsort(scores)[::-1]
    top_idx = [i for i in top_idx if i not in [idx1, idx2]][:10]
    st.subheader(f"Because you liked *{book1}* and *{book2}*, you'll love:")
    for rank, i in enumerate(top_idx, 1):
        row = df.iloc[i]
        st.write(f"**{rank}. {row['title']}** — by {row['authors']} ⭐ {row['book_avg']:.1f} | Match: {scores[i]*100:.1f}%")
    st.success("Done! Pick 2 more books to try again.")