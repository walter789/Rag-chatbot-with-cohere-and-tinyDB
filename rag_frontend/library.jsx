// LibraryView — book explorer.
// Grid/list toggle, search, sort, detail drawer. Data fetched from /api/books.

const { useState: useStateLib, useEffect: useEffectLib, useMemo: useMemoLib } = React;

function BookCover({ book, size = 'm' }) {
  const hash = (book.author + book.title).split('').reduce((s, c) => s + c.charCodeAt(0), 0);
  const hue = hash % 60 + 20;
  const isAncient = book.year > 0 && book.year < 1900;
  const initials = book.author.split(/\s+/).map((x) => x[0]).slice(-2).join('');
  return (
    <div className={`cover cover-${size}`} style={{
      background: `linear-gradient(160deg, oklch(0.32 0.05 ${hue}) 0%, oklch(0.22 0.04 ${hue + 20}) 100%)`,
    }}>
      <div className="cover-frame">
        <div className="cover-title">{book.title}</div>
        <div className="cover-foot">
          <span className="cover-author">{book.author}</span>
          <span className="cover-year">{book.year > 0 ? book.year : (book.year < 0 ? `${-book.year} BC` : '')}</span>
        </div>
        {isAncient && <div className="cover-stamp">ANCIENT</div>}
        <div className="cover-monogram">{initials}</div>
      </div>
    </div>
  );
}

function BookCard({ book, onOpen, view }) {
  if (view === 'list') {
    return (
      <button className="book-row" onClick={() => onOpen(book.id)}>
        <BookCover book={book} size="s" />
        <div className="book-row-meta">
          <div className="book-row-title">{book.title}</div>
          <div className="book-row-byline">
            {book.author}{book.year > 0 ? ` · ${book.year}` : ''}
          </div>
          <div className="book-row-desc">{book.desc}</div>
        </div>
      </button>
    );
  }
  return (
    <button className="book-card" onClick={() => onOpen(book.id)}>
      <BookCover book={book} size="m" />
      <div className="book-card-meta">
        <div className="book-card-title">{book.title}</div>
        <div className="book-card-author">{book.author}</div>
        <div className="book-card-foot">
          <span className="book-card-year">{book.year > 0 ? book.year : (book.year < 0 ? `${-book.year} BC` : '')}</span>
        </div>
      </div>
    </button>
  );
}

function BookDetail({ book, onClose, onAskAbout }) {
  if (!book) return null;
  return (
    <div className="book-detail">
      <button className="book-detail-close" onClick={onClose}>
        <IconClose size={14} />
      </button>
      <div className="book-detail-hero">
        <BookCover book={book} size="l" />
        <div className="book-detail-hero-meta">
          <h2 className="book-detail-title">{book.title}</h2>
          <div className="book-detail-author">{book.author}</div>
          <dl className="book-detail-facts">
            {book.year > 0 && <div><dt>Published</dt><dd>{book.year}</dd></div>}
          </dl>
        </div>
      </div>
      <div className="book-detail-section">
        <div className="book-detail-eyebrow">Description</div>
        <p className="book-detail-desc">{book.desc}</p>
      </div>
      <div className="book-detail-foot">
        <button className="primary-btn" onClick={() => onAskAbout(book)}>
          <IconChat size={13} /> Ask about this book
        </button>
      </div>
    </div>
  );
}

function LibraryView({ openBookId, setOpenBookId, onAskAbout, onBooksLoaded }) {
  const [books, setBooks] = useStateLib([]);
  const [loading, setLoading] = useStateLib(true);
  const [error, setError] = useStateLib(null);
  const [view, setView] = useStateLib('grid');
  const [query, setQuery] = useStateLib('');
  const [sort, setSort] = useStateLib('title');

  useEffectLib(() => {
    let cancelled = false;
    async function load() {
      try {
        const data = await window.apiGetBooks();
        if (cancelled) return;
        // Map API shape {name, author, year, description} → internal shape
        const mapped = data.map((b) => ({
          id: b.name,
          title: b.name,
          author: b.author,
          year: b.year || 0,
          desc: b.description,
        }));
        setBooks(mapped);
        onBooksLoaded?.(mapped.length);
      } catch (e) {
        if (!cancelled) setError(e.message);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => { cancelled = true; };
  }, []);

  const filtered = useMemoLib(() => {
    const q = query.toLowerCase();
    let list = books.filter((b) => {
      return !q || b.title.toLowerCase().includes(q) ||
        b.author.toLowerCase().includes(q) ||
        b.desc.toLowerCase().includes(q);
    });
    if (sort === 'year') list = [...list].sort((a, b) => b.year - a.year);
    else if (sort === 'title') list = [...list].sort((a, b) => a.title.localeCompare(b.title));
    else if (sort === 'author') list = [...list].sort((a, b) =>
      a.author.split(' ').pop().localeCompare(b.author.split(' ').pop()));
    return list;
  }, [books, query, sort]);

  const openBook = openBookId ? books.find((b) => b.id === openBookId) : null;

  if (loading) {
    return (
      <div className="library-view">
        <div className="library-header">
          <div className="library-eyebrow">The corpus</div>
          <h1 className="library-title">Loading books…</h1>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="library-view">
        <div className="library-header">
          <div className="library-eyebrow">The corpus</div>
          <h1 className="library-title">Could not load books</h1>
          <p className="library-sub">{error} — make sure the API server is running on port 8000.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="library-view">
      <div className="library-header">
        <div>
          <div className="library-eyebrow">The corpus</div>
          <h1 className="library-title">{books.length} books, fully embedded</h1>
          <p className="library-sub">
            Each work has been chunked at semantic boundaries and vectorised with Cohere embed-english-v3.0.
            Browse, filter, or open any volume to inspect its description.
          </p>
        </div>
        <div className="library-stats">
          <div className="lib-stat">
            <div className="lib-stat-n">{books.length}</div>
            <div className="lib-stat-l">books</div>
          </div>
        </div>
      </div>

      <div className="library-controls">
        <div className="library-search">
          <IconSearch size={14} />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search titles, authors, descriptions…"
          />
        </div>
        <div className="library-filters">
          <select value={sort} onChange={(e) => setSort(e.target.value)} className="library-select">
            <option value="title">Title A→Z</option>
            <option value="year">Newest first</option>
            <option value="author">Author A→Z</option>
          </select>
          <div className="library-view-toggle">
            <button className={view === 'grid' ? 'on' : ''} onClick={() => setView('grid')}>
              <IconGrid size={13} />
            </button>
            <button className={view === 'list' ? 'on' : ''} onClick={() => setView('list')}>
              <IconList size={13} />
            </button>
          </div>
        </div>
      </div>

      <div className="library-result-bar">
        <span className="library-count">{filtered.length} result{filtered.length === 1 ? '' : 's'}</span>
        {query && (
          <button className="library-clear" onClick={() => setQuery('')}>
            <IconClose size={11} /> clear filters
          </button>
        )}
      </div>

      <div className={`library-grid library-${view}`}>
        {filtered.map((b) => (
          <BookCard key={b.id} book={b} view={view} onOpen={setOpenBookId} />
        ))}
      </div>

      {openBook && (
        <>
          <div className="book-detail-scrim" onClick={() => setOpenBookId(null)} />
          <BookDetail
            book={openBook}
            onClose={() => setOpenBookId(null)}
            onAskAbout={(book) => {
              onAskAbout(`Tell me about "${book.title}" by ${book.author}.`);
              setOpenBookId(null);
            }}
          />
        </>
      )}
    </div>
  );
}

Object.assign(window, { LibraryView, BookCover });
