// App shell — navigation, layout, top-level state.

const { useState: useStateApp, useEffect: useEffectApp } = React;

const TWEAK_DEFAULTS = /*EDITMODE-BEGIN*/{
  "accent": "amber",
  "density": "regular",
  "showStatusBar": true
}/*EDITMODE-END*/;

const ACCENT_PALETTES = {
  amber:    { h: 70,  name: 'Amber' },
  emerald:  { h: 165, name: 'Emerald' },
  ink:      { h: 250, name: 'Ink' },
};

function NavItem({ icon, label, active, onClick, badge }) {
  return (
    <button className={`nav-item ${active ? 'nav-item-active' : ''}`} onClick={onClick}>
      <span className="nav-item-icon">{icon}</span>
      <span className="nav-item-label">{label}</span>
      {badge != null && badge > 0 && <span className="nav-item-badge">{badge}</span>}
    </button>
  );
}

function Sidebar({ view, setView, messagesCount, booksCount, historyCount }) {
  return (
    <aside className="sidebar" data-screen-label="Sidebar">
      <div className="sidebar-brand">
        <div className="brand-mark">A</div>
        <div className="brand-meta">
          <div className="brand-name">Athenaeum</div>
          <div className="brand-sub">RAG · v1.0.0</div>
        </div>
      </div>

      <div className="sidebar-section">
        <div className="sidebar-eyebrow">Workspace</div>
        <nav className="sidebar-nav">
          <NavItem icon={<IconChat size={16} />}  label="Conversation" active={view === 'chat'}    onClick={() => setView('chat')}    badge={messagesCount > 0 ? messagesCount : null} />
          <NavItem icon={<IconBook size={16} />}  label="Library"      active={view === 'library'} onClick={() => setView('library')} badge={booksCount || null} />
          <NavItem icon={<IconClock size={16} />} label="History"      active={view === 'history'} onClick={() => setView('history')} badge={historyCount || null} />
          <NavItem icon={<IconPulse size={16} />} label="System"       active={view === 'status'}  onClick={() => setView('status')} />
        </nav>
      </div>

      <div className="sidebar-foot">
        <div className="foot-user">
          <div className="foot-avatar">U</div>
          <div>
            <div className="foot-user-name">Your Corpus</div>
            <div className="foot-user-sub">Personal RAG instance</div>
          </div>
        </div>
      </div>
    </aside>
  );
}

function StatusBar() {
  const [s, setS] = useStateApp(null);

  useEffectApp(() => {
    let cancelled = false;
    async function load() {
      try {
        const data = await window.apiGetStatus();
        if (!cancelled) setS(data);
      } catch (_) {}
    }
    load();
    const id = setInterval(load, 30000);
    return () => { cancelled = true; clearInterval(id); };
  }, []);

  if (!s) {
    return (
      <div className="status-bar">
        <div className="status-bar-l">
          <div className="status-bar-item">
            <span className="status-bar-sub">connecting to API…</span>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="status-bar">
      <div className="status-bar-l">
        <div className="status-bar-item">
          <PingDot ok={s.db_connected} />
          <span>vector-db</span>
        </div>
        <div className="status-bar-item">
          <IconBook size={11} />
          <span>{s.books_indexed} books</span>
        </div>
        <div className="status-bar-item">
          <IconSparkles size={11} />
          <span>{s.status}</span>
        </div>
      </div>
      <div className="status-bar-r">
        <div className="status-bar-item">
          <span className="status-bar-sub">api</span>
          <span>v{s.api_version}</span>
        </div>
      </div>
    </div>
  );
}

function App() {
  const [t, setTweak] = useTweaks(TWEAK_DEFAULTS);
  const [view, setView] = useStateApp('chat');
  const [messages, setMessages] = useStateApp([]);
  const [selectedTurnIdx, setSelectedTurnIdx] = useStateApp(null);
  const [openBookId, setOpenBookId] = useStateApp(null);
  const [booksCount, setBooksCount] = useStateApp(0);
  const [historyCount, setHistoryCount] = useStateApp(0);
  // Pre-fill chat draft from library "Ask about this book"
  const [chatDraft, setChatDraft] = useStateApp('');

  useEffectApp(() => {
    const h = ACCENT_PALETTES[t.accent]?.h ?? 70;
    document.documentElement.style.setProperty('--accent-h', h);
  }, [t.accent]);

  useEffectApp(() => {
    document.documentElement.dataset.density = t.density;
  }, [t.density]);

  function handleOpenBook(id) {
    setView('library');
    setOpenBookId(id);
  }

  function handleAskAbout(prompt) {
    setView('chat');
    setChatDraft(prompt);
  }

  // Resume a conversation from history (loads Q&A as messages, no API call needed)
  function handleResume(c) {
    setView('chat');
    setMessages([
      { role: 'user', text: c.question, t: c.timestamp },
      {
        role: 'assistant',
        text: c.answer,
        sources: [],
        t: c.timestamp,
        queryMs: null,
        turnIdx: 1,
      },
    ]);
    setSelectedTurnIdx(1);
  }

  function handleClearMessages() {
    setMessages([]);
    setSelectedTurnIdx(null);
  }

  return (
    <div className="app">
      <Sidebar
        view={view}
        setView={setView}
        messagesCount={messages.length}
        booksCount={booksCount}
        historyCount={historyCount}
      />
      <div className="app-main">
        {view === 'chat' && (
          <ChatView
            messages={messages}
            setMessages={setMessages}
            onOpenBook={handleOpenBook}
            selectedTurnIdx={selectedTurnIdx}
            setSelectedTurnIdx={setSelectedTurnIdx}
            onOpenHistory={() => setView('history')}
            externalDraft={chatDraft}
            onExternalDraftConsumed={() => setChatDraft('')}
          />
        )}
        {view === 'library' && (
          <LibraryView
            openBookId={openBookId}
            setOpenBookId={setOpenBookId}
            onAskAbout={handleAskAbout}
            onBooksLoaded={setBooksCount}
          />
        )}
        {view === 'history' && (
          <HistoryView
            onResume={handleResume}
            onClear={handleClearMessages}
            onHistoryLoaded={setHistoryCount}
          />
        )}
        {view === 'status' && <StatusView />}
        {t.showStatusBar && <StatusBar />}
      </div>

      <TweaksPanel>
        <TweakSection label="Theme" />
        <AccentPicker value={t.accent} onChange={(v) => setTweak('accent', v)} />
        <TweakSection label="Layout" />
        <TweakRadio
          label="Density"
          value={t.density}
          options={['compact', 'regular', 'comfy']}
          onChange={(v) => setTweak('density', v)}
        />
        <TweakToggle
          label="Status bar"
          value={t.showStatusBar}
          onChange={(v) => setTweak('showStatusBar', v)}
        />
        <TweakSection label="Session" />
        <TweakButton label="Reset conversation" secondary onClick={() => {
          setMessages([]);
          setSelectedTurnIdx(null);
          setView('chat');
        }} />
      </TweaksPanel>
    </div>
  );
}

function AccentPicker({ value, onChange }) {
  return (
    <TweakRow label="Accent">
      <div className="twk-chips" role="radiogroup">
        {Object.entries(ACCENT_PALETTES).map(([k, p]) => {
          const on = k === value;
          const color = `oklch(0.58 0.12 ${p.h})`;
          return (
            <button key={k} type="button" className="twk-chip"
                    data-on={on ? '1' : '0'} title={p.name}
                    style={{ background: color }}
                    onClick={() => onChange(k)}>
              {on && (
                <svg viewBox="0 0 14 14" style={{ position: 'absolute', top: 6, left: 6, width: 13, height: 13 }}>
                  <path d="M3 7.2 5.8 10 11 4.2" fill="none" strokeWidth="2.2"
                        strokeLinecap="round" strokeLinejoin="round" stroke="#fff" />
                </svg>
              )}
            </button>
          );
        })}
      </div>
    </TweakRow>
  );
}

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(<App />);
