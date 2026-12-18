# 📚 BookWise - Smart Book Recommender

A Two-Tower Neural Recommender that suggests books based on 2 books you love.

**How it works:**
1. Pick 2 books you loved
2. App averages their embeddings to build your taste vector
3. Returns Top 10 most similar books using Cosine Similarity

**Training:**
- Dataset: Goodbooks-10k (10,000 books, 6M ratings)
- Model: Two-Tower (User Embedding + Book Embedding)
- Loss: 1.46 -> 0.61
- Built with: TensorFlow, Pandas, NumPy, Streamlit

**Files:**
- `app.py` - Streamlit app
- `books.csv` - Book stats
- `books_meta.csv` - Titles + Authors
- `item_embeddings.npy` - Trained book embeddings