// API utilities — all backend communication goes through these functions.

const API_BASE = 'http://localhost:8000';

async function apiGetBooks() {
  const res = await fetch(`${API_BASE}/api/books`);
  if (!res.ok) throw new Error(`Books fetch failed: ${res.status}`);
  return res.json(); // Array of {name, author, year, description}
}

async function apiGetHistory() {
  const res = await fetch(`${API_BASE}/api/conversations`);
  if (!res.ok) throw new Error(`History fetch failed: ${res.status}`);
  return res.json(); // Array of {id, question, answer, timestamp}
}

async function apiSearchHistory(keyword) {
  const res = await fetch(`${API_BASE}/api/conversations/search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ keyword }),
  });
  if (!res.ok) throw new Error(`Search failed: ${res.status}`);
  return res.json();
}

async function apiClearHistory() {
  const res = await fetch(`${API_BASE}/api/conversations`, { method: 'DELETE' });
  if (!res.ok) throw new Error(`Clear failed: ${res.status}`);
  return res.json();
}

async function apiGetStatus() {
  const res = await fetch(`${API_BASE}/api/system/status`);
  if (!res.ok) throw new Error(`Status fetch failed: ${res.status}`);
  return res.json();
}

// Streams a chat response via SSE (POST fetch + ReadableStream).
// Calls onMetadata({sources, detected_language}), onToken(str), onComplete(), onError(str), onEval({...}).
async function apiChatStream(question, onMetadata, onToken, onComplete, onError, onEval) {
  try {
    const res = await fetch(`${API_BASE}/api/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question }),
    });
    if (!res.ok) {
      onError(`Request failed: ${res.status}`);
      return;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        try {
          const msg = JSON.parse(line.slice(6));
          if (msg.type === 'metadata') onMetadata(msg.data);
          else if (msg.type === 'token') onToken(msg.data);
          else if (msg.type === 'eval') { if (onEval) onEval(msg.data); }
          else if (msg.type === 'complete') onComplete();
          else if (msg.error) onError(msg.error);
        } catch (_) {
          // skip malformed line
        }
      }
    }
  } catch (err) {
    onError(err.message);
  }
}

async function apiGetEvalHistory(limit = 20) {
  const res = await fetch(`${API_BASE}/api/eval/history?limit=${limit}`);
  if (!res.ok) throw new Error(`Eval history fetch failed: ${res.status}`);
  return res.json();
}

async function apiStartRagasEval(limit = 10) {
  const res = await fetch(`${API_BASE}/api/eval/batch`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ limit }),
  });
  if (res.status === 409) throw new Error('Evaluation already running');
  if (!res.ok) throw new Error(`Start eval failed: ${res.status}`);
  return res.json();
}

async function apiGetRagasStatus() {
  const res = await fetch(`${API_BASE}/api/eval/status`);
  if (!res.ok) throw new Error(`Eval status fetch failed: ${res.status}`);
  return res.json();
}

Object.assign(window, {
  API_BASE,
  apiGetBooks,
  apiGetHistory,
  apiSearchHistory,
  apiClearHistory,
  apiGetStatus,
  apiChatStream,
  apiGetEvalHistory,
  apiStartRagasEval,
  apiGetRagasStatus,
});
