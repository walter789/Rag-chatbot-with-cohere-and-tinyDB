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

from data_loader import load_from_kaggle_csv, load_sample_books

# Load from Kaggle CSV (strict null filtering)
documents = load_from_kaggle_csv(
    filepath="BooksDataset.csv",
    limit=90 # Load up to 90 books
)

# Fallback to sample if loading failed
if not documents:
    print("⚠️  Using fallback sample books\n")
    documents = load_sample_books()

print(f"✅ Data module ready: {len(documents)} books loaded\n")