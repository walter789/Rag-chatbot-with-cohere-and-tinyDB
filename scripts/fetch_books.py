"""
scripts/fetch_books.py
Fetches 400-600 books from Open Library API across multiple subjects.
Saves to books_extended.csv in the same format as BooksDataset.csv.

Run ONCE before starting the server:
    python scripts/fetch_books.py

The server will auto-prefer books_extended.csv over BooksDataset.csv.
No API key required — Open Library is fully free and open.
"""

import csv
import os
import time
import requests

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "..", "books_extended.csv")
MIN_DESC_LENGTH = 80
BOOKS_PER_SUBJECT = 100
REQUEST_DELAY = 0.3  # seconds between API calls — be polite

SUBJECTS = [
    "science_fiction",
    "biography",
    "history",
    "technology",
    "philosophy",
    "psychology",
    "economics",
    "science",
    "mystery",
    "thriller",
    "fantasy",
    "historical_fiction",
]


def fetch_subject(subject: str, limit: int = 100) -> list:
    """Fetch books for a subject using Open Library search API."""
    url = "https://openlibrary.org/search.json"
    params = {
        "subject": subject,
        "fields": "key,title,author_name,first_publish_year,first_sentence,subject",
        "limit": limit,
        "language": "eng",
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        return resp.json().get("docs", [])
    except Exception as e:
        print(f"  Warning: could not fetch '{subject}': {e}")
        return []


def parse_doc(doc: dict) -> dict | None:
    """Extract and validate a book dict from an Open Library search result."""
    title = (doc.get("title") or "").strip()
    if not title:
        return None

    authors = doc.get("author_name") or []
    author = authors[0].strip() if authors else "Unknown"

    year = doc.get("first_publish_year") or 0
    if not isinstance(year, int) or year < 1000 or year > 2030:
        return None

    # first_sentence can be a list of strings or a plain string
    raw_desc = doc.get("first_sentence") or ""
    if isinstance(raw_desc, list):
        raw_desc = " ".join(raw_desc) if raw_desc else ""
    elif isinstance(raw_desc, dict):
        raw_desc = raw_desc.get("value", "")
    desc = raw_desc.strip()

    if len(desc) < MIN_DESC_LENGTH:
        return None

    return {
        "Title": title,
        "Authors": author,
        "Description": desc[:800],  # cap at 800 chars for consistent embedding quality
        "Publish Date (Year)": year,
    }


def main():
    seen_titles: set = set()
    books: list = []

    for subject in SUBJECTS:
        print(f"  Fetching '{subject}'…", end=" ", flush=True)
        docs = fetch_subject(subject, BOOKS_PER_SUBJECT)
        added = 0
        for doc in docs:
            parsed = parse_doc(doc)
            if parsed is None:
                continue
            key = parsed["Title"].lower()
            if key in seen_titles:
                continue
            seen_titles.add(key)
            books.append(parsed)
            added += 1
        print(f"{added} new books (total: {len(books)})")
        time.sleep(REQUEST_DELAY)

    # Write CSV in BooksDataset.csv-compatible format
    out = os.path.normpath(OUTPUT_FILE)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["Title", "Authors", "Description", "Publish Date (Year)"],
        )
        writer.writeheader()
        writer.writerows(books)

    print(f"\n✅  Saved {len(books)} books → {out}")
    print("   Restart the server to re-index with the extended dataset.")


if __name__ == "__main__":
    print("📚 Fetching books from Open Library API…\n")
    main()
