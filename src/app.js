import fs from 'node:fs/promises';
import http from 'node:http';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { APP_NAME, APP_VERSION, createConfigStore, defaultWorkspaceCandidates, resolveAppHome } from './config.js';
import { OLLAMA_PROBE_URLS, OllamaError, discoverOllamaUrl, listModels, normalizeOllamaUrl } from './ollama.js';
import {
  applyProposals,
  atomicWriteFile,
  backupBeforeWrite,
  buildWorkspaceTree,
  getWorkspaceInfo,
  isDirectory,
  pickFolder,
  resolveWorkspaceInput,
  resolveWorkspaceOutput,
  restoreRun,
} from './workspace.js';
import { deleteDraft, markDraftSaved, pruneDrafts, readDraft } from './pdfs.js';
import { MAX_PROMPT_CHARS, parseEffort, runAgent } from './agent.js';
import { MAX_VOICE_UPLOAD_BYTES, VoiceError, createVoiceService } from './voice.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.resolve(__dirname, '..', 'public');

const STATIC_FILES = new Map([
  ['/', 'index.html'],
  ['/index.html', 'index.html'],
  ['/app.js', 'app.js'],
  ['/style.css', 'style.css'],
  ['/icon.svg', 'icon.svg'],
  ['/favicon.ico', 'icon.svg'],
]);
const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
};

class HttpError extends Error {
  constructor(status, message, extra = {}) {
    super(message);
    this.name = 'HttpError';
    this.status = status;
    this.extra = extra;
  }
}

function sendJson(res, status, payload) {
  if (res.writableEnded || res.destroyed) return;
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
  });
  res.end(body);
}

function decodeRouteParam(value) {
  try {
    return decodeURIComponent(value);
  } catch {
    return '';
  }
}

function readJsonBody(req, limit = 64 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let tooLarge = false;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > limit) {
        tooLarge = true;
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      if (tooLarge) {
        reject(new HttpError(413, 'Request is too large.'));
        return;
      }
      if (chunks.length === 0) {
        resolve({});
        return;
      }
      try {
        const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
          reject(new HttpError(400, 'Request body must be a JSON object.'));
          return;
        }
        resolve(parsed);
      } catch {
        reject(new HttpError(400, 'Request body is not valid JSON.'));
      }
    });
    req.on('error', reject);
  });
}

function readRawBody(req, limit) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let tooLarge = false;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > limit) {
        tooLarge = true;
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      if (tooLarge) {
        reject(new HttpError(413, 'That recording is too long. Keep voice prompts under 3 minutes.'));
        return;
      }
      if (!chunks.length) {
        reject(new HttpError(400, 'No audio was received. Try recording again.'));
        return;
      }
      resolve(Buffer.concat(chunks));
    });
    req.on('error', reject);
  });
}

function friendlyAgentError(error) {
  if (!error) return 'Something went wrong.';
  if (error.name === 'AbortError') return null;
  if (error instanceof HttpError || error instanceof OllamaError) return error.message;
  const message = String(error.message || error);
  if (/fetch failed/i.test(message)) return 'Lost the connection to Ollama. Make sure it is still running.';
  return message || 'Something went wrong.';
}

export async function createYantraServer(options = {}) {
  const env = options.env || process.env;
  const appHome = options.appHome ? path.resolve(options.appHome) : resolveAppHome(env);
  const config = createConfigStore(appHome);
  const ollamaExplicit = Boolean(options.ollamaUrl || (env.YANTRA_OLLAMA_URL || env.ABHI_OLLAMA_URL) || env.OLLAMA_HOST);
  let ollamaUrl = options.ollamaUrl ? normalizeOllamaUrl(options.ollamaUrl) : await discoverOllamaUrl(env);
  let modelsCache = null;
  let workspace = null;
  const voice = options.voice || createVoiceService({ appHome, env });

  async function resolveInitialWorkspace() {
    if (config.workspace) {
      try {
        return await resolveWorkspaceInput(config.workspace);
      } catch {
        // Saved folder is gone; fall through to defaults.
      }
    }
    for (const candidate of defaultWorkspaceCandidates()) {
      if (await isDirectory(candidate)) {
        try {
          return await resolveWorkspaceInput(candidate);
        } catch {
          // try next
        }
      }
    }
    return null;
  }
  workspace = await resolveInitialWorkspace();
  if (workspace) config.setWorkspace(workspace);
  pruneDrafts(appHome).catch(() => {});

  async function loadModels({ refresh = false } = {}) {
    if (!refresh && modelsCache && modelsCache.ollamaUrl === ollamaUrl && Date.now() - modelsCache.at < 3000) {
      return modelsCache;
    }

    const primary = ollamaUrl;
    let primaryResult = null;
    let primaryError = null;
    try {
      primaryResult = await listModels(primary);
    } catch (error) {
      primaryError = error;
    }
    if (primaryResult && primaryResult.models.length > 0) {
      modelsCache = { ...primaryResult, at: Date.now() };
      return modelsCache;
    }

    let fallback = null;
    if (!ollamaExplicit) {
      const alternatives = OLLAMA_PROBE_URLS.filter((url) => url !== primary);
      for (const url of alternatives) {
        try {
          const result = await listModels(url);
          if (result.models.length > 0) {
            ollamaUrl = url;
            modelsCache = { ...result, at: Date.now() };
            return modelsCache;
          }
          if (!fallback) fallback = result;
        } catch {
          // try next probe
        }
      }
    }

    if (primaryResult) {
      modelsCache = { ...primaryResult, at: Date.now() };
      return modelsCache;
    }
    if (fallback) {
      ollamaUrl = fallback.ollamaUrl;
      modelsCache = { ...fallback, at: Date.now() };
      return modelsCache;
    }
    throw primaryError || new OllamaError(`Can't reach Ollama at ${primary}.`);
  }

  async function findModel(name) {
    if (!modelsCache || modelsCache.ollamaUrl !== ollamaUrl || Date.now() - modelsCache.at > 30000) {
      await loadModels({ refresh: true });
    }
    let model = modelsCache.models.find((item) => item.name === name);
    if (!model) {
      await loadModels({ refresh: true });
      model = modelsCache.models.find((item) => item.name === name);
    }
    if (!model) {
      throw new HttpError(400, `Model "${name}" is not available in Ollama. Refresh the model list and try again.`);
    }
    return model;
  }

  async function workspacePayload() {
    const recent = config.recent;
    if (!workspace) return { workspace: null, tree: [], totalFiles: 0, truncated: false, recent };
    const tree = await buildWorkspaceTree(workspace);
    return {
      workspace: await getWorkspaceInfo(workspace),
      ...tree,
      recent,
    };
  }

  async function setWorkspaceFromInput(input) {
    const real = await resolveWorkspaceInput(input);
    workspace = real;
    config.setWorkspace(real);
    return workspacePayload();
  }

  async function serveStatic(res, fileName) {
    let data;
    try {
      data = await fs.readFile(path.join(PUBLIC_DIR, fileName));
    } catch {
      return false;
    }
    const type = MIME_TYPES[path.extname(fileName)] || 'application/octet-stream';
    res.writeHead(200, {
      'Content-Type': type,
      'Content-Length': data.length,
      'Cache-Control': 'no-cache',
      'X-Content-Type-Options': 'nosniff',
    });
    res.end(data);
    return true;
  }

  function handleChat(req, res, body) {
    if (typeof body.model !== 'string' || !body.model.trim()) throw new HttpError(400, 'Select a model first.');
    if (typeof body.prompt !== 'string' || !body.prompt.trim()) throw new HttpError(400, 'Type a prompt first.');
    if (body.prompt.trim().length > MAX_PROMPT_CHARS) {
      throw new HttpError(413, `That prompt is too long. Keep it under ${MAX_PROMPT_CHARS.toLocaleString('en-US')} characters.`);
    }
    if (!workspace) throw new HttpError(409, 'Open a folder first.');
    const modelName = body.model.trim();
    const effort = parseEffort(body.effort);
    const prompt = body.prompt.trim();
    const files = Array.isArray(body.files) ? body.files.filter((item) => typeof item === 'string') : [];
    const history = Array.isArray(body.history)
      ? body.history
          .filter(
            (item) =>
              item &&
              (item.role === 'user' || item.role === 'assistant') &&
              typeof item.content === 'string',
          )
          .slice(-60)
      : [];
    const runWorkspace = workspace;

    return (async () => {
      let model;
      try {
        model = await findModel(modelName);
      } catch (error) {
        if (error instanceof HttpError) throw error;
        throw new HttpError(502, friendlyAgentError(error));
      }

      res.writeHead(200, {
        'Content-Type': 'application/x-ndjson; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
        'X-Accel-Buffering': 'no',
        'X-Content-Type-Options': 'nosniff',
      });
      res.flushHeaders?.();

      let finished = false;
      const controller = new AbortController();
      res.on('close', () => {
        if (!finished) controller.abort();
      });
      const send = (event) => {
        if (!res.writableEnded && !res.destroyed) res.write(`${JSON.stringify(event)}\n`);
      };

      const runId = randomUUID();
      const state = { runId, changed: new Set() };
      const started = Date.now();
      send({ type: 'start', runId, model: model.name, effort: effort.key, startedAt: new Date(started).toISOString() });

      try {
        const result = await runAgent({
          baseUrl: ollamaUrl,
          model,
          effort,
          workspace: runWorkspace,
          files,
          prompt,
          pdfId: typeof body.pdfId === 'string' ? body.pdfId : undefined,
          history,
          onEvent: send,
          signal: controller.signal,
          appHome,
          runId,
          state,
        });
        if (!finished && !controller.signal.aborted) {
          send({
            type: 'done',
            runId,
            changed: result.changed,
            proposals: result.proposals.map((item) => ({ path: item.path, lines: item.lines, chars: item.content.length })),
            pdfs: result.pdfs,
            usage: result.usage,
            steps: result.steps,
            durationMs: Date.now() - started,
          });
        }
      } catch (error) {
        if (!finished && !controller.signal.aborted) {
          const message = friendlyAgentError(error);
          if (message) {
            send({ type: 'error', message, runId, changed: [...state.changed] });
          }
        }
      } finally {
        finished = true;
        if (!res.writableEnded && !res.destroyed) res.end();
      }
    })();
  }

  async function handle(req, res) {
    const url = new URL(req.url || '/', 'http://127.0.0.1');
    const pathname = url.pathname;
    const method = req.method || 'GET';

    // Static frontend.
    if (method === 'GET' && STATIC_FILES.has(pathname)) {
      const served = await serveStatic(res, STATIC_FILES.get(pathname));
      if (served) return;
    }

    if (pathname === '/api/status' && method === 'GET') {
      const hasWorkspace = Boolean(workspace);
      sendJson(res, 200, {
        ok: true,
        name: APP_NAME,
        version: APP_VERSION,
        ollamaUrl,
        workspace: hasWorkspace ? await getWorkspaceInfo(workspace) : null,
      });
      return;
    }

    if (pathname === '/api/models' && method === 'GET') {
      try {
        const result = await loadModels({ refresh: url.searchParams.has('refresh') });
        sendJson(res, 200, {
          models: result.models,
          ollamaUrl: result.ollamaUrl,
          count: result.models.length,
          explicit: ollamaExplicit,
        });
      } catch (error) {
        const status = error instanceof OllamaError && error.status ? 502 : 502;
        throw new HttpError(status, friendlyAgentError(error), { ollamaUrl });
      }
      return;
    }

    if (pathname === '/api/workspace' && method === 'GET') {
      sendJson(res, 200, await workspacePayload());
      return;
    }

    if (pathname === '/api/workspace' && method === 'POST') {
      const body = await readJsonBody(req);
      if (typeof body.path !== 'string' || !body.path.trim()) throw new HttpError(400, 'Enter a folder path.');
      try {
        sendJson(res, 200, await setWorkspaceFromInput(body.path));
      } catch (error) {
        if (error instanceof HttpError) throw error;
        throw new HttpError(error.status || 400, error.message || 'Could not open that folder.');
      }
      return;
    }

    if (pathname === '/api/workspace/pick' && method === 'POST') {
      let picked;
      try {
        picked = await pickFolder(workspace, env);
      } catch (error) {
        if (error.code === 'PICKER_UNAVAILABLE') {
          throw new HttpError(501, 'Folder picker is not available here. Type the folder path instead.', {
            code: 'PICKER_UNAVAILABLE',
          });
        }
        throw new HttpError(error.status || 500, error.message || 'Could not open the folder picker.');
      }
      if (!picked) {
        sendJson(res, 200, { cancelled: true });
        return;
      }
      try {
        const payload = await setWorkspaceFromInput(picked);
        sendJson(res, 200, { cancelled: false, ...payload });
      } catch (error) {
        throw new HttpError(400, error.message || 'Could not open that folder.');
      }
      return;
    }

    // Local voice dictation: status, model warmup, and WAV transcription.
    if (pathname === '/api/voice/status' && method === 'GET') {
      sendJson(res, 200, await voice.status());
      return;
    }

    if (pathname === '/api/voice/warmup' && method === 'POST') {
      await readJsonBody(req);
      sendJson(res, 200, await voice.warmup());
      return;
    }

    if (pathname === '/api/voice/transcribe' && method === 'POST') {
      const contentType = String(req.headers['content-type'] || '').toLowerCase();
      if (!contentType.startsWith('audio/') && !contentType.startsWith('application/octet-stream')) {
        throw new HttpError(415, 'Send the recording as audio/wav.');
      }
      const audio = await readRawBody(req, MAX_VOICE_UPLOAD_BYTES);
      try {
        sendJson(res, 200, await voice.transcribe(audio));
      } catch (error) {
        if (error instanceof VoiceError) {
          throw new HttpError(error.status || 400, error.message, { code: error.code });
        }
        throw error;
      }
      return;
    }

    if (pathname === '/api/chat' && method === 'POST') {
      const body = await readJsonBody(req, 3 * 1024 * 1024);
      await handleChat(req, res, body);
      return;
    }

    // PDF preview drafts: view inline, download into the workspace, or discard.
    const pdfViewMatch = pathname.match(/^\/api\/pdf\/([^/]+)$/);
    if (method === 'GET' && pdfViewMatch) {
      const draft = await readDraft(appHome, decodeRouteParam(pdfViewMatch[1]));
      if (!draft) throw new HttpError(404, 'That PDF preview is no longer available.');
      const safeName = String(draft.meta.name || 'document.pdf').replace(/[^\x20-\x7e]|["\\]/g, '_');
      res.writeHead(200, {
        'Content-Type': 'application/pdf',
        'Content-Length': draft.buffer.length,
        'Content-Disposition': `inline; filename="${safeName}"`,
        'Cache-Control': 'no-store',
        'X-Content-Type-Options': 'nosniff',
      });
      res.end(draft.buffer);
      return;
    }

    const pdfActionMatch = pathname.match(/^\/api\/pdf\/([^/]+)\/(save|discard)$/);
    if (method === 'POST' && pdfActionMatch) {
      await readJsonBody(req);
      const id = decodeRouteParam(pdfActionMatch[1]);
      const action = pdfActionMatch[2];
      const draft = await readDraft(appHome, id);
      if (!draft) throw new HttpError(404, 'That PDF preview is no longer available.');
      const { meta, buffer } = draft;

      if (action === 'discard') {
        await deleteDraft(appHome, id);
        sendJson(res, 200, { ok: true });
        return;
      }

      let target;
      try {
        target = await resolveWorkspaceOutput(meta.workspace, meta.path, { extensions: ['.pdf'] });
      } catch (error) {
        if (error instanceof HttpError) throw error;
        throw new HttpError(error.status || 400, error.message || 'Could not save the PDF into the folder.');
      }
      try {
        await backupBeforeWrite({ appHome, runId: meta.runId, workspace: meta.workspace, rel: target.rel });
        await fs.mkdir(path.dirname(target.abs), { recursive: true });
        await atomicWriteFile(target.abs, buffer);
        await markDraftSaved(appHome, id, target.rel);
      } catch (error) {
        if (error instanceof HttpError) throw error;
        throw new HttpError(error.status || 400, error.message || 'Could not save the PDF into the folder.');
      }
      sendJson(res, 200, {
        ok: true,
        path: target.rel,
        workspace: meta.workspace,
        runId: meta.runId,
        size: buffer.length,
      });
      return;
    }

    if (pathname === '/api/undo' && method === 'POST') {
      const body = await readJsonBody(req);
      if (typeof body.runId !== 'string' || !body.runId) throw new HttpError(400, 'Missing runId.');
      try {
        const result = await restoreRun({ appHome, runId: body.runId });
        sendJson(res, 200, { ok: true, files: result.files });
      } catch (error) {
        throw new HttpError(error.status || 400, error.message || 'Could not undo changes.');
      }
      return;
    }

    if (pathname === '/api/apply' && method === 'POST') {
      const body = await readJsonBody(req);
      if (typeof body.runId !== 'string' || !body.runId) throw new HttpError(400, 'Missing runId.');
      try {
        const result = await applyProposals({ appHome, runId: body.runId });
        sendJson(res, 200, { ok: true, files: result.files });
      } catch (error) {
        throw new HttpError(error.status || 400, error.message || 'Could not apply the proposed changes.');
      }
      return;
    }

    if (pathname.startsWith('/api/')) {
      throw new HttpError(404, 'Not found.');
    }
    if (method === 'GET' && STATIC_FILES.has(pathname)) {
      throw new HttpError(404, 'Not found.');
    }
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Not found');
  }

  const server = http.createServer((req, res) => {
    handle(req, res).catch((error) => {
      const status = error instanceof HttpError ? error.status : 500;
      const message = error instanceof Error ? error.message : 'Something went wrong.';
      if (!(error instanceof HttpError)) console.error('[yantra] request failed:', error);
      if (res.headersSent) {
        if (!res.writableEnded) res.end();
        return;
      }
      sendJson(res, status, { error: message, ...(error instanceof HttpError ? error.extra : {}) });
    });
  });

  return {
    server,
    get ollamaUrl() {
      return ollamaUrl;
    },
    get workspace() {
      return workspace;
    },
    appHome,
  };
}
