// StatusView — system status dashboard.
// Data fetched from /api/system/status, refreshed every 10 seconds.

const { useState: useStateStat, useEffect: useEffectStat } = React;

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

function StatusView() {
  const [status, setStatus] = useStateStat(null);
  const [error, setError] = useStateStat(null);
  const [lastChecked, setLastChecked] = useStateStat(null);

  useEffectStat(() => {
    let cancelled = false;
    async function load() {
      try {
        const data = await window.apiGetStatus();
        if (cancelled) return;
        setStatus(data);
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
                <div className="service-host">Cohere embed-english-v3.0 · Groq llama-3.3-70b</div>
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
    </div>
  );
}

Object.assign(window, { StatusView });
