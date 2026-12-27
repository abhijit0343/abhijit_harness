export const OLLAMA_PROBE_URLS = [
  'http://127.0.0.1:11434',
  'http://127.0.0.1:11435',
  'http://127.0.0.1:11436',
];

export class OllamaError extends Error {
  constructor(message, { status = 0, cause } = {}) {
    super(message);
    this.name = 'OllamaError';
    this.status = status;
    if (cause) this.cause = cause;
  }
}

export function normalizeOllamaUrl(input) {
  let value = String(input || '').trim();
  if (!value) return '';
  value = value.replace(/^ollama:\/\//i, 'http://');
  if (!/^https?:\/\//i.test(value)) value = `http://${value}`;
  try {
    const url = new URL(value);
    if (['0.0.0.0', '::', '[::]'].includes(url.hostname)) url.hostname = '127.0.0.1';
    url.pathname = url.pathname.replace(/\/+$/, '');
    return url.toString().replace(/\/+$/, '');
  } catch {
    return value.replace(/\/+$/, '');
  }
}

function errorDetailFromBody(text, status) {
  const raw = String(text || '').trim();
  if (!raw) return `Ollama returned HTTP ${status}.`;
  try {
    const parsed = JSON.parse(raw);
    const detail = parsed?.error ?? parsed?.message;
    if (typeof detail === 'string' && detail.trim()) return detail.trim();
  } catch {
    // Not JSON; fall through to raw text (trimmed).
  }
  return raw.slice(0, 600);
}

async function fetchJson(url, { method = 'GET', body, timeout = 5000 } = {}) {
  const headers = body !== undefined ? { 'Content-Type': 'application/json' } : undefined;
  let response;
  try {
    response = await fetch(url, {
      method,
      headers,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: AbortSignal.timeout(timeout),
    });
  } catch (error) {
    throw new OllamaError(`Can't reach Ollama at ${new URL(url).origin}. Is it running?`, { cause: error });
  }
  if (!response.ok) {
    let text = '';
    try {
      text = await response.text();
    } catch {
      // ignore
    }
    throw new OllamaError(errorDetailFromBody(text, response.status), { status: response.status });
  }
  try {
    return await response.json();
  } catch (error) {
    throw new OllamaError('Ollama returned an unreadable response.', { cause: error });
  }
}

/**
 * Pick the Ollama endpoint to talk to.
 * Priority: YANTRA_OLLAMA_URL -> OLLAMA_HOST -> probe common localhost ports,
 * preferring the first one that actually has models.
 */
export async function discoverOllamaUrl(env = process.env) {
  const endpoint = env.YANTRA_OLLAMA_URL || env.ABHI_OLLAMA_URL;
  if (endpoint) return normalizeOllamaUrl(endpoint);
  if (env.OLLAMA_HOST) return normalizeOllamaUrl(env.OLLAMA_HOST);

  const probes = await Promise.all(
    OLLAMA_PROBE_URLS.map(async (url) => {
      try {
        const tags = await fetchJson(`${url}/api/tags`, { timeout: 1200 });
        return { url, models: Array.isArray(tags.models) ? tags.models : [] };
      } catch {
        return null;
      }
    }),
  );
  let firstAlive = null;
  for (const probe of probes) {
    if (!probe) continue;
    if (!firstAlive) firstAlive = probe.url;
    if (probe.models.length > 0) return probe.url;
  }
  return firstAlive || OLLAMA_PROBE_URLS[0];
}

function contextLengthFromShow(show) {
  const info = show?.model_info;
  if (info && typeof info === 'object') {
    for (const [key, value] of Object.entries(info)) {
      if ((key === 'context_length' || key.endsWith('.context_length')) && Number(value) > 0) {
        return Number(value);
      }
    }
  }
  const detail = Number(show?.details?.context_length);
  return detail > 0 ? detail : null;
}

export async function listModels(baseUrl, { timeout = 8000 } = {}) {
  let tags;
  try {
    tags = await fetchJson(`${baseUrl}/api/tags`, { timeout });
  } catch (error) {
    if (error instanceof OllamaError) throw error;
    throw new OllamaError(`Can't reach Ollama at ${baseUrl}. Is it running?`, { cause: error });
  }

  const rawModels = Array.isArray(tags.models) ? tags.models : [];
  const models = await Promise.all(
    rawModels.map(async (item) => {
      let capabilities = Array.isArray(item.capabilities) ? [...item.capabilities] : null;
      let contextLength = Number(item.details?.context_length) || null;
      let show = null;

      if (!capabilities || !contextLength) {
        try {
          show = await fetchJson(`${baseUrl}/api/show`, {
            method: 'POST',
            body: { model: item.model || item.name },
            timeout: 6000,
          });
        } catch {
          // Model metadata is best-effort; the model still shows up.
        }
      }
      if (!capabilities) capabilities = Array.isArray(show?.capabilities) ? [...show.capabilities] : [];
      if (!contextLength) contextLength = contextLengthFromShow(show);

      const capabilitiesSet = new Set([...capabilities, 'completion']);
      const details = item.details || {};
      const cloud = Boolean(item.remote_host || item.remote_model || /-cloud\b/i.test(item.name || ''));

      return {
        name: item.name || item.model,
        size: Number(item.size) || 0,
        digest: item.digest || '',
        modifiedAt: item.modified_at || null,
        family: details.family || '',
        parameterSize: details.parameter_size || '',
        quantization: details.quantization_level || '',
        contextLength,
        capabilities: [...capabilitiesSet],
        cloud,
        remoteHost: item.remote_host || null,
      };
    }),
  );

  return { models, ollamaUrl: baseUrl };
}

/**
 * Stream one /api/chat call. Calls onChunk for every parsed NDJSON chunk.
 * Throws OllamaError with the server's error text when Ollama rejects the request.
 */
export async function streamChat({ baseUrl, payload, signal, onChunk }) {
  const controller = new AbortController();
  const abortFromCaller = () => controller.abort(signal?.reason);
  if (signal) {
    if (signal.aborted) abortFromCaller();
    else signal.addEventListener('abort', abortFromCaller, { once: true });
  }

  let response;
  try {
    response = await fetch(`${baseUrl}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
  } catch (error) {
    signal?.removeEventListener('abort', abortFromCaller);
    if (signal?.aborted) throw error;
    throw new OllamaError(`Can't reach Ollama at ${baseUrl}. Is it running?`, { cause: error });
  }

  if (!response.ok) {
    let text = '';
    try {
      text = await response.text();
    } catch {
      // ignore
    }
    signal?.removeEventListener('abort', abortFromCaller);
    throw new OllamaError(errorDetailFromBody(text, response.status), { status: response.status });
  }
  if (!response.body) {
    signal?.removeEventListener('abort', abortFromCaller);
    throw new OllamaError('Ollama returned an empty stream.');
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newlineIndex;
      while ((newlineIndex = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, newlineIndex).trim();
        buffer = buffer.slice(newlineIndex + 1);
        if (line) emitLine(line);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) emitLine(buffer.trim());
  } finally {
    signal?.removeEventListener('abort', abortFromCaller);
  }

  function emitLine(line) {
    let chunk;
    try {
      chunk = JSON.parse(line);
    } catch {
      return;
    }
    if (chunk?.error) throw new OllamaError(String(chunk.error));
    onChunk(chunk);
  }
}
