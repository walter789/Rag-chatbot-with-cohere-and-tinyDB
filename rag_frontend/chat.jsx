// ChatView — main conversational surface.
// Layout: messages column + collapsible sources panel on the right.

const { useState, useEffect, useRef, useMemo } = React;

// Render markdown-ish: *italic*, **bold**, `code`, line breaks → paragraphs.
function renderRich(text) {
  const paras = text.split(/\n\n+/);
  return paras.map((p, i) => (
    <p key={i} dangerouslySetInnerHTML={{
      __html: p
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
        .replace(/\*(.+?)\*/g, '<em>$1</em>')
        .replace(/`(.+?)`/g, '<code>$1</code>')
        .replace(/\n/g, '<br/>'),
    }} />
  ));
}

function fmtTime(iso) {
  const d = new Date(iso);
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });
}

function scoreColor(score) {
  const t = Math.max(0, Math.min(1, (score - 0.5) * 2));
  const l = 0.72 - t * 0.20;
  const c = 0.06 + t * 0.10;
  return `oklch(${l} ${c} 70)`;
}

// source shape: {title, author, year, similarity_score, description}
function SourceCard({ source, onOpen }) {
  const [open, setOpen] = useState(false);
  const pct = Math.round(source.similarity_score * 100);

  return (
    <div className={`src-card ${open ? 'src-card-open' : ''}`}>
      <button className="src-card-head" onClick={() => setOpen(!open)}>
        <div className="src-card-rank">
          <span className="src-card-pct" style={{ color: scoreColor(source.similarity_score) }}>
            {pct}<span className="src-card-pct-sym">%</span>
          </span>
          <span className="src-card-rank-label">match</span>
        </div>
        <div className="src-card-meta">
          <div className="src-card-title">{source.title}</div>
          <div className="src-card-byline">
            <span>{source.author}</span>
            {source.year > 0 && <>
              <span className="src-card-dot">·</span>
              <span>{source.year}</span>
            </>}
          </div>
        </div>
        <div className={`src-card-chev ${open ? 'rot' : ''}`}><IconChevronD size={14} /></div>
      </button>
      <div className="src-card-bar">
        <div className="src-card-bar-fill" style={{
          width: `${pct}%`,
          background: scoreColor(source.similarity_score),
        }} />
      </div>
      {open && (
        <div className="src-card-body">
          <p className="src-card-desc">{source.description}</p>
          <button className="src-card-link" onClick={() => onOpen && onOpen(source.title)}>
            Open in library <IconArrowR size={12} />
          </button>
        </div>
      )}
    </div>
  );
}

function SourcesPanel({ message, onOpenBook }) {
  if (!message || !message.sources || message.role !== 'assistant') {
    return (
      <div className="sources-empty">
        <div className="sources-empty-inner">
          <div className="sources-empty-eyebrow">Retrieval</div>
          <div className="sources-empty-title">Sources will appear here</div>
          <div className="sources-empty-body">
            Each answer is grounded in passages from the indexed corpus. Select an
            assistant turn to inspect which books were retrieved and the similarity score.
          </div>
        </div>
      </div>
    );
  }
  const sources = message.sources || [];
  if (sources.length === 0) {
    return (
      <div className="sources-empty">
        <div className="sources-empty-inner">
          <div className="sources-empty-eyebrow">Retrieval · turn #{message.turnIdx}</div>
          <div className="sources-empty-title">No sources recorded</div>
          <div className="sources-empty-body">This turn was resumed from history.</div>
        </div>
      </div>
    );
  }
  const avg = sources.reduce((s, x) => s + x.similarity_score, 0) / sources.length;
  return (
    <div className="sources-panel">
      <div className="sources-head">
        <div className="sources-head-l">
          <div className="sources-eyebrow">Retrieval · turn #{message.turnIdx}</div>
          <div className="sources-title">{sources.length} sources</div>
        </div>
        <div className="sources-head-r">
          <div className="sources-stat-label">avg match</div>
          <div className="sources-stat-val">{Math.round(avg * 100)}%</div>
        </div>
      </div>
      <div className="sources-list">
        {sources.map((s, i) => (
          <SourceCard key={i} source={s} onOpen={onOpenBook} />
        ))}
      </div>
      <div className="sources-foot">
        <span className="sources-foot-k">query · </span>
        <span className="sources-foot-v">k=3</span>
        <span className="sources-foot-sep">·</span>
        <span className="sources-foot-k">model · </span>
        <span className="sources-foot-v">embed-multilingual-v3.0</span>
        <span className="sources-foot-sep">·</span>
        <span className="sources-foot-k">metric · </span>
        <span className="sources-foot-v">cosine</span>
      </div>
    </div>
  );
}

// Shows a language code pill (FR, DE, ES…) when the query was non-English.
function LanguageBadge({ code }) {
  if (!code || code === 'en') return null;
  const labels = {
    fr: 'FR', de: 'DE', es: 'ES', it: 'IT', pt: 'PT',
    nl: 'NL', pl: 'PL', ru: 'RU', ja: 'JA', ko: 'KO',
    ar: 'AR', tr: 'TR', sv: 'SV', da: 'DA', fi: 'FI',
    no: 'NO', cs: 'CS', ro: 'RO', hu: 'HU',
  };
  const label = labels[code] || code.slice(0, 2).toUpperCase();
  return (
    <span style={{
      display: 'inline-block', fontSize: '10px', fontWeight: 600,
      padding: '1px 6px', borderRadius: '4px', marginLeft: '6px',
      background: 'oklch(0.88 0.07 250)', color: 'oklch(0.35 0.10 250)',
      letterSpacing: '0.04em', verticalAlign: 'middle',
    }}>
      {label}
    </span>
  );
}

// Shows compact eval metrics below a completed assistant message.
function EvalBadge({ metrics }) {
  if (!metrics) return null;
  const pct = (v) => (v != null ? `${Math.round(v * 100)}%` : '—');
  const faithColors = {
    faithful:   'oklch(0.50 0.12 145)',
    partial:    'oklch(0.52 0.12 70)',
    unfaithful: 'oklch(0.50 0.12 25)',
  };
  const faithColor = faithColors[metrics.faithfulness] || 'oklch(0.55 0.04 70)';
  return (
    <div style={{
      display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center',
      marginTop: '6px', fontSize: '11px', color: 'oklch(0.55 0.04 70)',
    }}>
      <span title="Context Relevance — avg Qdrant similarity score">
        ctx {pct(metrics.context_relevance)}
      </span>
      <span style={{ opacity: 0.4 }}>·</span>
      <span title="Answer Relevance — cosine similarity between question and answer">
        ans {pct(metrics.answer_relevance)}
      </span>
      <span style={{ opacity: 0.4 }}>·</span>
      <span style={{ color: faithColor }} title="Faithfulness — LLM judge">
        {metrics.faithfulness || '—'}
      </span>
    </div>
  );
}

function MessageThinking() {
  return (
    <div className="msg msg-assistant">
      <div className="msg-avatar msg-avatar-a">A</div>
      <div className="msg-body">
        <div className="msg-meta">
          <span className="msg-role">Athenaeum</span>
          <span className="msg-dot">·</span>
          <span className="msg-status">retrieving</span>
        </div>
        <div className="msg-thinking">
          <div className="thinking-step thinking-done">
            <IconCheck size={11} /> Embed query · 1024-d
          </div>
          <div className="thinking-step thinking-active">
            <span className="thinking-spinner" /> Vector search · Qdrant
          </div>
          <div className="thinking-step thinking-pending">
            <span className="thinking-bullet" /> Generate response
          </div>
        </div>
      </div>
    </div>
  );
}

function Message({ msg, selected, onSelect, onOpenBook }) {
  const isUser = msg.role === 'user';
  if (isUser) {
    return (
      <div className="msg msg-user">
        <div className="msg-body">
          <div className="msg-meta msg-meta-r">
            <span className="msg-time">{fmtTime(msg.t)}</span>
            <span className="msg-dot">·</span>
            <span className="msg-role">You</span>
          </div>
          <div className="msg-bubble msg-bubble-user">
            {msg.text}
          </div>
        </div>
        <div className="msg-avatar msg-avatar-u">Y</div>
      </div>
    );
  }
  const sources = msg.sources || [];
  return (
    <div className={`msg msg-assistant ${selected ? 'msg-selected' : ''}`} onClick={onSelect}>
      <div className="msg-avatar msg-avatar-a">A</div>
      <div className="msg-body">
        <div className="msg-meta">
          <span className="msg-role">Athenaeum</span>
          {msg.detectedLanguage && msg.detectedLanguage !== 'en' && (
            <LanguageBadge code={msg.detectedLanguage} />
          )}
          <span className="msg-dot">·</span>
          <span className="msg-time">{fmtTime(msg.t)}</span>
          {msg.queryMs && <>
            <span className="msg-dot">·</span>
            <span className="msg-perf">{msg.queryMs}ms</span>
          </>}
          {msg.streaming && <>
            <span className="msg-dot">·</span>
            <span className="msg-status">streaming…</span>
          </>}
        </div>
        <div className="msg-bubble msg-bubble-assistant">
          {msg.text ? renderRich(msg.text) : <span className="msg-status">…</span>}
        </div>
        {!msg.streaming && (
          <div className="msg-actions">
            <button className="msg-action" title="Copy">
              <IconCopy size={13} /> <span>Copy</span>
            </button>
            <button className="msg-action" title="Bookmark">
              <IconBookmark size={13} /> <span>Bookmark</span>
            </button>
            {sources.length > 0 && (
              <div className="msg-sources-pill">
                <span className="msg-sources-dot" />
                grounded in <strong>{sources.length}</strong> sources
              </div>
            )}
          </div>
        )}
        {!msg.streaming && msg.evalMetrics && (
          <EvalBadge metrics={msg.evalMetrics} />
        )}
      </div>
    </div>
  );
}

function ChatView({ messages, setMessages, onOpenBook, selectedTurnIdx, setSelectedTurnIdx, onOpenHistory, externalDraft, onExternalDraftConsumed }) {
  const [draft, setDraft] = useState('');
  const [thinking, setThinking] = useState(false);
  const scrollRef = useRef(null);

  // Pre-fill draft from library "Ask about this book"
  useEffect(() => {
    if (externalDraft) {
      setDraft(externalDraft);
      onExternalDraftConsumed?.();
    }
  }, [externalDraft]);

  const selectedMsg = useMemo(() => {
    return messages.find((m) => m.role === 'assistant' && m.turnIdx === selectedTurnIdx)
      || [...messages].reverse().find((m) => m.role === 'assistant');
  }, [messages, selectedTurnIdx]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, thinking]);

  function submit() {
    const text = draft.trim();
    if (!text || thinking) return;

    const now = new Date().toISOString();
    const turnIdx = messages.filter((m) => m.role === 'assistant').length + 1;
    const userMsg = { role: 'user', text, t: now };
    const streamingMsg = {
      role: 'assistant',
      text: '',
      sources: [],
      t: new Date().toISOString(),
      queryMs: null,
      turnIdx,
      streaming: true,
      detectedLanguage: null,
      evalMetrics: null,
    };

    setMessages((m) => [...m, userMsg, streamingMsg]);
    setDraft('');
    setThinking(true);

    const startTime = Date.now();
    // Use plain objects (not refs) — closure is created once per submit call
    let accumulatedText = '';
    let sources = [];
    let detectedLang = 'en';
    let evalData = null;
    let firstToken = true;

    window.apiChatStream(
      text,
      (metadata) => {
        sources = metadata.sources || [];
        detectedLang = metadata.detected_language || 'en';
      },
      (token) => {
        if (firstToken) {
          firstToken = false;
          setThinking(false);
        }
        accumulatedText += token;
        const snap = accumulatedText;
        setMessages((prev) => prev.map((msg) =>
          (msg.streaming && msg.turnIdx === turnIdx)
            ? { ...msg, text: snap }
            : msg
        ));
      },
      () => {
        const queryMs = Date.now() - startTime;
        const finalText = accumulatedText;
        const finalSources = sources;
        setMessages((prev) => prev.map((msg) =>
          (msg.streaming && msg.turnIdx === turnIdx)
            ? {
                ...msg,
                text: finalText,
                sources: finalSources,
                queryMs,
                streaming: false,
                detectedLanguage: detectedLang,
                evalMetrics: evalData,
              }
            : msg
        ));
        setSelectedTurnIdx(turnIdx);
        setThinking(false);
      },
      (error) => {
        setMessages((prev) => prev.map((msg) =>
          (msg.streaming && msg.turnIdx === turnIdx)
            ? { ...msg, text: `Error: ${error}`, sources: [], streaming: false }
            : msg
        ));
        setThinking(false);
      },
      (evalResult) => {
        evalData = evalResult;
      }
    );
  }

  const suggestions = [
    'What books are in your collection?',
    'Recommend books about technology and innovation.',
    'Which books discuss leadership and management?',
    'What science fiction books do you have?',
  ];

  return (
    <div className="chat-view">
      <div className="chat-col">
        <div className="chat-header">
          <div className="chat-header-l">
            <div className="chat-eyebrow">Session · live</div>
            <div className="chat-title">A conversation, grounded</div>
          </div>
          <div className="chat-header-r">
            <button className="ghost-btn" onClick={onOpenHistory}>
              <IconClock size={13} /> History
            </button>
            <button className="ghost-btn" onClick={() => { setMessages([]); setThinking(false); }}>
              <IconPlus size={13} /> New thread
            </button>
          </div>
        </div>

        <div className="chat-scroll" ref={scrollRef}>
          <div className="chat-stream">
            {messages.length === 0 && (
              <div className="chat-empty">
                <div className="chat-empty-mark">A</div>
                <h2 className="chat-empty-title">Ask the corpus.</h2>
                <p className="chat-empty-sub">
                  Every answer is grounded in your indexed books and cites the sources it used.
                </p>
                <div className="chat-empty-suggest">
                  {suggestions.map((s, i) => (
                    <button key={i} className="suggest-btn" onClick={() => setDraft(s)}>
                      {s}
                      <IconArrowR size={12} />
                    </button>
                  ))}
                </div>
              </div>
            )}
            {messages.map((m, i) => (
              <Message
                key={i}
                msg={m}
                selected={m.role === 'assistant' && m.turnIdx === selectedMsg?.turnIdx}
                onSelect={() => m.role === 'assistant' && setSelectedTurnIdx(m.turnIdx)}
                onOpenBook={onOpenBook}
              />
            ))}
            {thinking && <MessageThinking />}
          </div>
        </div>

        <div className="chat-input">
          <div className="chat-input-shell">
            <textarea
              value={draft}
              placeholder="Ask the corpus a question…"
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(); }
              }}
              rows={1}
            />
            <div className="chat-input-foot">
              <div className="chat-input-hint">
                <kbd>↵</kbd> to send · <kbd>⇧</kbd><kbd>↵</kbd> newline · markdown supported
              </div>
              <button className={`send-btn ${draft.trim() ? 'send-btn-active' : ''}`}
                      onClick={submit} disabled={!draft.trim() || thinking}>
                <span>Send</span> <IconSend size={13} />
              </button>
            </div>
          </div>
        </div>
      </div>

      <div className="sources-col">
        <SourcesPanel message={selectedMsg} onOpenBook={onOpenBook} />
      </div>
    </div>
  );
}

Object.assign(window, { ChatView });
