"""
data.py
Book dataset for RAG chatbot.

STRATEGY: Use Kaggle dataset (103,063 books with 68% descriptions)
- Download from: https://www.kaggle.com/datasets/elvinrustam/books-dataset
- File: BooksDataset.csv
- Handles 32% null descriptions by filtering them out
"""

"""
data.py
Load book data from Kaggle dataset.
"""

import os
from data_loader import load_from_kaggle_csv, load_sample_books

# Prefer the extended Open Library dataset if available (run scripts/fetch_books.py to generate it).
# Falls back to the Kaggle CSV, then to a tiny sample set.
_EXTENDED = "books_extended.csv"
_KAGGLE   = "BooksDataset.csv"

if os.path.exists(_EXTENDED):
    print(f"📚 Found {_EXTENDED} — using extended dataset")
    documents = load_from_kaggle_csv(filepath=_EXTENDED, limit=1000)
else:
    documents = load_from_kaggle_csv(
        filepath=_KAGGLE,
        limit=500,  # BooksDataset.csv has 103k rows; Qdrant free tier holds 250k+ vectors
    )

if not documents:
    print("⚠️  Using fallback sample books\n")
    documents = load_sample_books()

print(f"✅ Data module ready: {len(documents)} books loaded\n")