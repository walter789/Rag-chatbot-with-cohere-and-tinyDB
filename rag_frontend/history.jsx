// HistoryView — conversation timeline with search and clear.
// Data fetched from /api/conversations.

const { useState: useStateHist, useEffect: useEffectHist, useMemo: useMemoHist } = React;

function fmtDate(iso) {
  const d = new Date(iso);
  const today = new Date();
  const diff = (today - d) / (1000 * 60 * 60 * 24);
  if (diff < 1) return 'Today, ' + d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
  if (diff < 2) return 'Yesterday, ' + d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
  return d.toLocaleDateString([], { month: 'short', day: 'numeric' }) + ', ' +
    d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
}

function HistoryView({ onResume, onClear, onHistoryLoaded }) {
  const [conversations, setConversations] = useStateHist([]);
  const [loading, setLoading] = useStateHist(true);
  const [error, setError] = useStateHist(null);
  const [query, setQuery] = useStateHist('');
  const [searching, setSearching] = useStateHist(false);

  useEffectHist(() => {
    let cancelled = false;
    async function load() {
      try {
        const data = await window.apiGetHistory();
        if (cancelled) return;
        setConversations(data);
        onHistoryLoaded?.(data.length);
      } catch (e) {
        if (!cancelled) setError(e.message);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    load();
    return () => { cancelled = true; };
  }, []);

  // Debounced search: when query changes, fetch from API or reload all
  useEffectHist(() => {
    let cancelled = false;
    const timer = setTimeout(async () => {
      if (cancelled) return;
      setSearching(true);
      try {
        const data = query.trim()
          ? await window.apiSearchHistory(query.trim())
          : await window.apiGetHistory();
        if (!cancelled) setConversations(data);
      } catch (_) {
        // keep current list on search error
      } finally {
        if (!cancelled) setSearching(false);
      }
    }, 350);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [query]);

  async function handleClearAll() {
    try {
      await window.apiClearHistory();
      setConversations([]);
      onHistoryLoaded?.(0);
      onClear?.();
    } catch (e) {
      console.error('Clear failed:', e);
    }
  }

  const groups = useMemoHist(() => {
    const g = {};
    for (const c of conversations) {
      const d = new Date(c.timestamp);
      const key = d.toLocaleDateString([], { weekday: 'long', month: 'short', day: 'numeric' });
      (g[key] = g[key] || []).push(c);
    }
    return Object.entries(g);
  }, [conversations]);

  if (loading) {
    return (
      <div className="history-view">
        <div className="history-header">
          <div className="history-eyebrow">Memory</div>
          <h1 className="history-title">Loading history…</h1>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="history-view">
        <div className="history-header">
          <div className="history-eyebrow">Memory</div>
          <h1 className="history-title">Could not load history</h1>
          <p className="history-sub">{error} — make sure the API server is running on port 8000.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="history-view">
      <div className="history-header">
        <div>
          <div className="history-eyebrow">Memory</div>
          <h1 className="history-title">Conversation history</h1>
          <p className="history-sub">
            Every question and answer, kept in persistent memory and searchable by keyword.
            Resume a thread to continue from where you left off.
          </p>
        </div>
        <div className="history-stats">
          <div className="hist-stat">
            <div className="hist-stat-n">{conversations.length}</div>
            <div className="hist-stat-l">threads</div>
          </div>
        </div>
      </div>

      <div className="history-grid">
        <div className="history-main">
          <div className="history-search-row">
            <div className="history-search">
              <IconSearch size={14} />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search past questions and answers…"
              />
            </div>
            <button className="ghost-btn" onClick={handleClearAll}>
              <IconClose size={13} /> Clear all
            </button>
          </div>

          {searching && <div className="history-empty">Searching…</div>}

          {!searching && groups.length === 0 && (
            <div className="history-empty">
              {query ? `No threads match "${query}".` : 'No conversation history yet.'}
            </div>
          )}

          {!searching && groups.map(([day, items]) => (
            <div key={day} className="history-group">
              <div className="history-day">{day}</div>
              <div className="history-list">
                {items.map((c) => (
                  <button key={c.id} className="history-row" onClick={() => onResume(c)}>
                    <div className="history-time">{fmtDate(c.timestamp).split(', ').pop()}</div>
                    <div className="history-content">
                      <div className="history-q">{c.question}</div>
                      <div className="history-preview">
                        → {c.answer.length > 80 ? c.answer.slice(0, 80) + '…' : c.answer}
                      </div>
                    </div>
                    <div className="history-resume"><IconArrowR size={13} /></div>
                  </button>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

Object.assign(window, { HistoryView });
