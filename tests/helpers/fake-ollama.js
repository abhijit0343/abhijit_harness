import http from 'node:http';

export function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

/** Stream an Ollama-style NDJSON chat response. */
export function sendNdjson(res, chunks) {
  res.writeHead(200, { 'Content-Type': 'application/x-ndjson; charset=utf-8' });
  for (const chunk of chunks) res.write(`${JSON.stringify(chunk)}\n`);
  res.end();
}

/** Build NDJSON chunks for a simple assistant reply. */
export function replyChunks(content, { thinking = '', usage = {} } = {}) {
  const chunks = [];
  if (thinking) chunks.push({ message: { role: 'assistant', thinking }, done: false });
  if (content) chunks.push({ message: { role: 'assistant', content }, done: false });
  chunks.push({
    done: true,
    prompt_eval_count: usage.prompt ?? 20,
    eval_count: usage.eval ?? 8,
    total_duration: (usage.durationMs ?? 12) * 1e6,
  });
  return chunks;
}

/** A model entry shaped like an item from Ollama's GET /api/tags. */
export function fakeModel({
  name,
  capabilities = ['completion'],
  contextLength = 8192,
  parameterSize = '2B',
  quantization = 'Q4_K_M',
  size = 400_000_000,
}) {
  return {
    name,
    model: name,
    size,
    details: {
      family: 'llama',
      parameter_size: parameterSize,
      quantization_level: quantization,
      context_length: contextLength,
    },
    capabilities,
  };
}

/**
 * Start a tiny fake Ollama server for tests.
 * `chat(body, res, index, requests)` handles POST /api/chat calls.
 */
export async function startFakeOllama({ models = [], chat, show = {} } = {}) {
  const requests = [];
  const server = http.createServer(async (req, res) => {
    let raw = '';
    for await (const chunk of req) raw += chunk;
    let body = null;
    if (raw) {
      try {
        body = JSON.parse(raw);
      } catch {
        body = raw;
      }
    }
    const url = new URL(req.url, 'http://127.0.0.1');

    if (req.method === 'GET' && url.pathname === '/api/tags') {
      sendJson(res, 200, { models });
      return;
    }
    if (req.method === 'POST' && url.pathname === '/api/show') {
      const extra = typeof show === 'function' ? show(body?.model) : show[body?.model] || {};
      sendJson(res, 200, { capabilities: ['completion'], model_info: {}, ...extra });
      return;
    }
    if (req.method === 'POST' && url.pathname === '/api/chat') {
      const index = requests.length;
      requests.push(body);
      try {
        if (typeof chat === 'function') await chat(body, res, index, requests);
        else sendJson(res, 500, { error: 'No chat handler configured.' });
      } catch (error) {
        if (!res.headersSent) sendJson(res, 500, { error: String(error?.message || error) });
        else if (!res.writableEnded) res.end();
      }
      return;
    }
    sendJson(res, 404, { error: 'Not found' });
  });

  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', resolve);
  });
  const { port } = server.address();
  return {
    url: `http://127.0.0.1:${port}`,
    requests,
    server,
    close: () =>
      new Promise((resolve) => {
        server.closeAllConnections?.();
        server.close(() => resolve());
      }),
  };
}
