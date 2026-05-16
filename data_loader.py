"""
data_loader.py - Kaggle Dataset Loader
Loads books from Kaggle CSV with strict null validation.

Dataset: BooksDataset.csv (103,063 books)
Columns: Title, Authors, Description, Publish Date
Mapping: Title→name, Authors→author, Description→description, Publish Date→year
Strategy: Skip ANY entry with null/empty in required columns
"""

import csv
import os
from typing import List, Dict


def load_from_kaggle_csv(filepath: str = "BooksDataset.csv", limit: int = 1000) -> List[Dict]:
    """
    Load books from Kaggle CSV.
    
    Strict validation: Skips ANY row with null/empty in:
    - Title, Authors, Description, Publish Date
    
    Args:
        filepath: Path to BooksDataset.csv
        limit: Maximum books to load
    
    Returns:
        List[Dict] with: name, author, description, year
    """
    
    print(f"📚 Loading from Kaggle: {filepath}")
    print(f"   Filtering: Null/empty values in Title, Authors, Description, Publish Date\n")
    
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        print("   Download: https://www.kaggle.com/datasets/elvinrustam/books-dataset\n")
        return []
    
    books = []
    skipped = 0
    
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                if len(books) >= limit:
                    break
                
                # Extract fields
                title = row.get("Title", "").strip()
                authors = row.get("Authors", "").strip()
                description = row.get("Description", "").strip()
                # publish_date = row.get("Publish Date", "").strip()

                year_str = row.get("Publish Date (Year)", "").strip()
                
                # STRICT: Skip if ANY field is null/empty
                if not (title and authors and description and year_str):
                    skipped += 1
                    continue
                
                # Extract year (YYYY from "YYYY-MM-DD" or "YYYY-MM")
                try:
                    # year = int(publish_date.split('-')[0])
                    year = int(year_str)
                except (ValueError, IndexError):
                    skipped += 1
                    continue
                
                # Add book with proper mapping
                books.append({
                    "name": title,
                    "author": authors,
                    "description": description,
                    "year": year
                })
        
        print(f"✅ Loaded {len(books)} books")
        print(f"   Skipped {skipped} entries (null/empty fields)\n")

        for book in books[:10]:
            print(f"  {book['name']} by {book['author']} ({book['year']})")
            print(f"    Description: {book['description'][:60]}...\n")
        return books
    
    except Exception as e:
        print(f"❌ Error: {str(e)}\n")
        return []


def load_sample_books() -> List[Dict]:
    """Fallback sample data"""
    return [
        {"name": "The Time Machine", "author": "H.G. Wells", "description": "Time travel adventure.", "year": 1895},
        {"name": "Ender's Game", "author": "Orson Scott Card", "description": "Child military genius.", "year": 1985},
        {"name": "Dune", "author": "Frank Herbert", "description": "Desert planet politics.", "year": 1965},
        {"name": "Foundation", "author": "Isaac Asimov", "description": "Predicting humanity's future.", "year": 1951},
        {"name": "Neuromancer", "author": "William Gibson", "description": "Cyberpunk hacker adventure.", "year": 1984},
    ]


if __name__ == "__main__":
    books = load_from_kaggle_csv("BooksDataset.csv", limit=90)
    print(f"Total: {len(books)} books")
    if books:
        print(f"\nFirst book:")
        for key, val in books[0].items():
            print(f"  {key}: {val}")