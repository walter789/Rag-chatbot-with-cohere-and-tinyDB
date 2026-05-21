// StatusView — system status dashboard.
// Data fetched from /api/system/status, refreshed every 10 seconds.

const { useState: useStateStat, useEffect: useEffectStat, useRef: useRefStat } = React;

function StatBlock({ label, value, unit, sub, accent }) {
  return (
    <div className={`stat-block ${accent ? 'stat-block-accent' : ''}`}>
      <div className="stat-block-label">{label}</div>
      <div className="stat-block-value">
        {value}{unit && <span className="stat-block-unit">{unit}</span>}
      </div>
      {sub && <div className="stat-block-sub">{sub}</div>}
    </div>
  );
}

function PingDot({ ok }) {
  return (
    <span className={`ping-dot ${ok ? 'ping-ok' : 'ping-err'}`}>
      <span className="ping-pulse" />
    </span>
  );
}

function fmtUptime(seconds) {
  if (seconds == null) return '—';
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.floor(seconds % 60);
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

// RAGAS evaluation panel — button + polling + results display
function RagasPanel() {
  const [evalStatus, setEvalStatus] = useStateStat(null);  // null = not fetched yet
  const [error, setEvalError] = useStateStat(null);
  const pollRef = useRefStat(null);

  // Fetch current eval status once on mount
  useEffectStat(() => {
    window.apiGetRagasStatus().then(setEvalStatus).catch(() => {});
    return () => { if (pollRef.current) clearInterval(pollRef.current); };
  }, []);

  // Poll every 5s while running
  useEffectStat(() => {
    if (evalStatus && evalStatus.status === 'running') {
      pollRef.current = setInterval(async () => {
        try {
          const s = await window.apiGetRagasStatus();
          setEvalStatus(s);
          if (s.status !== 'running') clearInterval(pollRef.current);
        } catch (_) {}
      }, 5000);
    } else {
      if (pollRef.current) clearInterval(pollRef.current);
    }
  }, [evalStatus && evalStatus.status]);

  async function startEval() {
    setEvalError(null);
    setEvalStatus({ status: 'running' });  // optimistic UI — clears previous error/result immediately
    try {
      await window.apiStartRagasEval(10);
      const s = await window.apiGetRagasStatus();
      setEvalStatus(s);
    } catch (e) {
      setEvalError(e.message);
      setEvalStatus({ status: 'idle' });
    }
  }

  const running = evalStatus && evalStatus.status === 'running';
  const done    = evalStatus && evalStatus.status === 'done';
  const result  = done ? evalStatus.result : null;

  function pct(v) { return v != null ? `${Math.round(v * 100)}%` : '—'; }

  return (
    <div className="services-card" style={{ marginTop: '16px' }}>
      <div className="services-head">
        <div>
          <div className="services-eyebrow">RAGAS</div>
          <div className="services-title">Batch evaluation</div>
        </div>
        <button
          className="ghost-btn"
          onClick={startEval}
          disabled={running}
          style={{ opacity: running ? 0.5 : 1 }}
        >
          {running ? '⏳ Running…' : '▶ Run evaluation'}
        </button>
      </div>

      {error && (
        <div style={{ padding: '0 16px 12px', fontSize: '12px', color: 'oklch(0.50 0.12 25)' }}>
          {error}
        </div>
      )}

      {running && (
        <div style={{ padding: '0 16px 16px', fontSize: '12px', color: 'oklch(0.55 0.04 70)' }}>
          Evaluating last 10 conversations with RAGAS (Faithfulness + Answer Relevancy)…
          <br />This takes 30–120 seconds. Results will appear automatically.
        </div>
      )}

      {result && (
        <div>
          <div className="status-row" style={{ padding: '0 16px 8px' }}>
            <StatBlock
              label="Faithfulness"
              value={pct(result.avg_faithfulness)}
              sub="LLM judge · grounded"
              accent={result.avg_faithfulness != null && result.avg_faithfulness >= 0.7}
            />
            <StatBlock
              label="Answer Relevancy"
              value={pct(result.avg_answer_relevancy)}
              sub="embedding cosine sim"
              accent={result.avg_answer_relevancy != null && result.avg_answer_relevancy >= 0.7}
            />
            <StatBlock
              label="Samples"
              value={result.num_samples}
              sub="turns evaluated"
            />
          </div>
          {result.scores && result.scores.length > 0 && (
            <div style={{ padding: '0 16px 16px' }}>
              <div style={{ fontSize: '11px', color: 'oklch(0.55 0.04 70)', marginBottom: '8px' }}>
                Per-turn breakdown
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                {result.scores.map((s, i) => (
                  <div key={i} style={{
                    fontSize: '11px', padding: '6px 8px', borderRadius: '6px',
                    background: 'oklch(0.97 0.01 70)',
                  }}>
                    <div style={{ fontWeight: 500, marginBottom: '2px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {s.question}
                    </div>
                    <div style={{ color: 'oklch(0.55 0.04 70)' }}>
                      faith {pct(s.faithfulness)} · rel {pct(s.answer_relevancy)}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {evalStatus && evalStatus.status === 'error' && (
        <div style={{ padding: '0 16px 16px', fontSize: '12px', color: 'oklch(0.45 0.14 25)' }}>
          <strong>Evaluation failed:</strong> {evalStatus.error || 'Unknown error'}
          <br />
          <span style={{ color: 'oklch(0.60 0.04 70)' }}>
            Make sure RAGAS dependencies are installed and you have at least one conversation saved.
          </span>
        </div>
      )}

      {!running && !result && evalStatus && evalStatus.status === 'idle' && (
        <div style={{ padding: '0 16px 16px', fontSize: '12px', color: 'oklch(0.60 0.04 70)' }}>
          Click "Run evaluation" to measure Faithfulness and Answer Relevancy
          across your last 10 conversations using the RAGAS framework.
        </div>
      )}
    </div>
  );
}

function StatusView() {
  const [status, setStatus] = useStateStat(null);
  const [error, setError] = useStateStat(null);
  const [lastChecked, setLastChecked] = useStateStat(null);
  const [evalStats, setEvalStats] = useStateStat(null);

  useEffectStat(() => {
    let cancelled = false;
    async function load() {
      try {
        const [data, evalData] = await Promise.all([
          window.apiGetStatus(),
          window.apiGetEvalHistory(20).catch(() => null),
        ]);
        if (cancelled) return;
        setStatus(data);
        setEvalStats(evalData);
        setError(null);
        setLastChecked(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false }));
      } catch (e) {
        if (!cancelled) setError(e.message);
      }
    }
    load();
    const id = setInterval(load, 10000);
    return () => { cancelled = true; clearInterval(id); };
  }, []);

  if (error && !status) {
    return (
      <div className="status-view">
        <div className="status-header">
          <div>
            <div className="status-eyebrow">System</div>
            <h1 className="status-title">Cannot reach API server</h1>
            <p className="status-sub">{error} — make sure the server is running on port 8000.</p>
          </div>
          <div className="status-overall">
            <PingDot ok={false} />
            <div>
              <div className="status-overall-label">status</div>
              <div className="status-overall-val">offline</div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (!status) {
    return (
      <div className="status-view">
        <div className="status-header">
          <div>
            <div className="status-eyebrow">System</div>
            <h1 className="status-title">Connecting…</h1>
          </div>
        </div>
      </div>
    );
  }

  const healthy = status.status === 'healthy';

  return (
    <div className="status-view">
      <div className="status-header">
        <div>
          <div className="status-eyebrow">System</div>
          <h1 className="status-title">
            {healthy ? 'All systems operational' : 'System degraded'}
          </h1>
          <p className="status-sub">
            Live readout from the RAG stack. Refreshes every 10 seconds.
            {lastChecked && ` Last checked ${lastChecked}.`}
          </p>
        </div>
        <div className="status-overall">
          <PingDot ok={healthy} />
          <div>
            <div className="status-overall-label">status</div>
            <div className="status-overall-val">{status.status}</div>
          </div>
        </div>
      </div>

      <div className="status-row">
        <StatBlock
          label="Books indexed"
          value={status.books_indexed}
          sub={status.vector_db_ready ? 'vector db ready' : 'vector db not ready'}
        />
        <StatBlock
          label="Conversations"
          value={status.conversations_count}
          sub="stored in TinyDB"
        />
        <StatBlock
          label="Uptime"
          value={fmtUptime(status.uptime_seconds)}
          sub={`API v${status.api_version}`}
        />
        <StatBlock
          label="Vector DB"
          value={status.db_connected ? 'Connected' : 'Disconnected'}
          sub="Qdrant"
          accent={status.db_connected}
        />
      </div>

      <div className="status-2col">
        <div className="services-card">
          <div className="services-head">
            <div>
              <div className="services-eyebrow">Stack</div>
              <div className="services-title">Service health</div>
            </div>
            <div className="services-meta">
              {lastChecked ? `checked ${lastChecked}` : 'checking…'}
            </div>
          </div>
          <div className="services-list">
            <div className="service-row">
              <PingDot ok={status.db_connected} />
              <div className="service-meta">
                <div className="service-name">Qdrant (vector store)</div>
                <div className="service-host">qdrant cloud · cosine similarity · 1024-dim</div>
              </div>
            </div>
            <div className="service-row">
              <PingDot ok={healthy} />
              <div className="service-meta">
                <div className="service-name">RAG Pipeline</div>
                <div className="service-host">Cohere embed-multilingual-v3.0 · Groq llama-3.3-70b</div>
              </div>
            </div>
            <div className="service-row">
              <PingDot ok={status.vector_db_ready} />
              <div className="service-meta">
                <div className="service-name">Document store</div>
                <div className="service-host">TinyDB · conversations.json</div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {evalStats && evalStats.total_evaluated > 0 && (
        <div className="services-card" style={{ marginTop: '16px' }}>
          <div className="services-head">
            <div>
              <div className="services-eyebrow">Lightweight eval (per-turn)</div>
              <div className="services-title">Recent quality metrics</div>
            </div>
            <div className="services-meta">{evalStats.total_evaluated} turns</div>
          </div>
          <div className="status-row" style={{ padding: '0 16px 16px' }}>
            <StatBlock
              label="Avg Context Rel."
              value={evalStats.avg_context_relevance != null
                ? `${Math.round(evalStats.avg_context_relevance * 100)}%` : '—'}
              sub="mean Qdrant score"
            />
            <StatBlock
              label="Avg Answer Rel."
              value={evalStats.avg_answer_relevance != null
                ? `${Math.round(evalStats.avg_answer_relevance * 100)}%` : '—'}
              sub="cosine sim Q↔A"
            />
            <StatBlock
              label="Faithful"
              value={evalStats.faithfulness_breakdown
                ? (evalStats.faithfulness_breakdown.faithful || 0)
                : 0}
              sub="of evaluated turns"
              accent={true}
            />
          </div>
        </div>
      )}

      <RagasPanel />
    </div>
  );
}

Object.assign(window, { StatusView });
