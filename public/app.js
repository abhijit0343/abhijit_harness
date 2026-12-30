const MAX_SELECTED_FILES = 40;
const PROMPT_LIMIT = 20000;
const VOICE_MAX_SECONDS = 120;
const MODEL_KEY = 'abhi.model';
const EFFORT_KEY = 'abhi.effort';
const WEB_KEY = 'abhi.web';
const TERMINAL_KEY = 'abhi.terminal';
const VOICE_PARSE_KEY = 'abhi.voiceParse';
const CONTEXT_KEY = 'abhi.context';
const CONTEXT_VALUES = new Set(['auto', '8192', '16384', '32768', '65536', '131072']);

function flagEnabled(key, fallback = true) {
  const raw = storageGet(key);
  if (raw === '1') return true;
  if (raw === '0') return false;
  return fallback;
}

const EFFORT_INFO = {
  low: { label: 'Low', hint: 'Fast and direct — no thinking, fewer tool steps.' },
  medium: { label: 'Medium', hint: 'Balanced — brief thinking and targeted tool use.' },
  high: { label: 'High', hint: 'Thorough — more thinking and a larger tool-step budget.' },
};

const ICONS = {
  chevron:
    '<svg viewBox="0 0 24 24" width="12" height="12" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 6 6 6-6 6"/></svg>',
  folder:
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 7.5A1.5 1.5 0 0 1 4.5 6h5l2 2.5h8A1.5 1.5 0 0 1 21 10v7.5a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 17.5Z"/></svg>',
  file:
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z"/><path d="M14 3v5h5"/></svg>',
  arrowUp:
    '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5"/><path d="m5 12 7-7 7 7"/></svg>',
  stop:
    '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>',
  mic:
    '<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0"/><path d="M12 17.5V21"/><path d="M8.5 21h7"/></svg>',
  spinner:
    '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M12 3a9 9 0 1 0 9 9"/></svg>',
  maximize:
    '<svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><rect x="2" y="2" width="8" height="8" rx="0.8" fill="none" stroke="currentColor" stroke-width="1.2"/></svg>',
  restore:
    '<svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path d="M3.5 3.5V2h6.5v6.5H8.5" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/><rect x="2" y="3.5" width="6.5" height="6.5" rx="0.8" fill="none" stroke="currentColor" stroke-width="1.2"/></svg>',
};

const state = {
  workspace: null,
  tree: [],
  allFiles: [],
  dirFiles: new Map(),
  totalFiles: 0,
  treeTruncated: false,
  recent: [],
  workspaceError: null,
  expandedDirs: new Set(),
  selectedFiles: new Set(),
  searchQuery: '',
  models: [],
  modelsError: null,
  modelsLoading: true,
  ollamaUrl: '',
  explicit: false,
  selectedModel: storageGet(MODEL_KEY),
  effort: EFFORT_INFO[storageGet(EFFORT_KEY)] ? storageGet(EFFORT_KEY) : 'medium',
  context: CONTEXT_VALUES.has(storageGet(CONTEXT_KEY)) ? storageGet(CONTEXT_KEY) : 'auto',
  webEnabled: flagEnabled(WEB_KEY, true),
  terminalEnabled: flagEnabled(TERMINAL_KEY, true),
  voiceParseEnabled: flagEnabled(VOICE_PARSE_KEY, true),
  messages: [],
  running: false,
  runStartedAt: 0,
  runTimer: null,
  abortController: null,
  active: null,
  paintFrame: null,
  pickerWaiting: false,
  modalBusy: false,
  pulling: false,
  pullAbort: null,
  searchTimer: null,
  previewPdf: null,
  stick: true,
  lastPaintMs: 0,
  voice: {
    checked: false,
    available: false,
    supported: false,
    ready: false,
    status: 'idle',
    model: '',
    error: null,
    mediaRecorder: null,
    stream: null,
    chunks: [],
    timer: null,
    maxTimer: null,
    startedAt: 0,
    abortController: null,
    warmupRequested: false,
  },
};

const els = {};
let toastTimer = null;

function storageGet(key) {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function storageSet(key, value) {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // storage unavailable or full; ignore
  }
}

function storageRemove(key) {
  try {
    window.localStorage.removeItem(key);
  } catch {
    // ignore
  }
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function newId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return `m-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

function capitalize(value) {
  const text = String(value || '');
  return text ? text[0].toUpperCase() + text.slice(1) : '';
}

function formatBytes(bytes) {
  const value = Number(bytes) || 0;
  if (value <= 0) return '';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let index = 0;
  let n = value;
  while (n >= 1024 && index < units.length - 1) {
    n /= 1024;
    index += 1;
  }
  return `${n >= 100 || index === 0 ? Math.round(n) : n.toFixed(1)} ${units[index]}`;
}

function formatDuration(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  if (s < 60) return `${s}s`;
  return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s`;
}

function formatUsage(usage) {
  if (!usage || typeof usage !== 'object') return '';
  const bits = [];
  const prompt = Number(usage.promptTokens);
  const output = Number(usage.outputTokens);
  if (Number.isFinite(prompt) && prompt > 0) bits.push(`${prompt.toLocaleString('en-US')} in`);
  if (Number.isFinite(output) && output > 0) bits.push(`${output.toLocaleString('en-US')} out`);
  const ms = Number(usage.totalDurationMs);
  if (Number.isFinite(ms) && ms > 0) bits.push(ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`);
  return bits.join(' · ');
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function toast(message) {
  if (!els.toast) return;
  els.toast.textContent = message;
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toast.hidden = true;
  }, 3200);
}

/* ---------- Markdown ---------- */

function renderInline(raw) {
  const text = String(raw || '');
  const parts = text.split(/(`[^`\n]+`)/g);
  return parts
    .map((part) => {
      if (part.length >= 2 && part.startsWith('`') && part.endsWith('`')) {
        return `<code>${escapeHtml(part.slice(1, -1))}</code>`;
      }
      let out = escapeHtml(part);
      out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_match, label, url) => {
        return `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
      });
      out = out.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
      out = out.replace(/__([^_\n]+)__/g, '<strong>$1</strong>');
      out = out.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
      return out;
    })
    .join('');
}

function safeLang(lang) {
  return String(lang || '').replace(/[^A-Za-z0-9_+#.-]/g, '');
}

export function renderMarkdown(raw) {
  const lines = String(raw || '').replace(/\r\n?/g, '\n').split('\n');
  let html = '';
  let paragraph = [];
  let listType = null;
  let listItems = [];
  let quoteLines = [];
  let code = null;

  const flushParagraph = () => {
    if (paragraph.length) {
      html += `<p>${paragraph.map(renderInline).join('<br>')}</p>`;
      paragraph = [];
    }
  };
  const flushList = () => {
    if (listType) {
      html += `<${listType}>${listItems.map((item) => `<li>${renderInline(item)}</li>`).join('')}</${listType}>`;
      listType = null;
      listItems = [];
    }
  };
  const flushQuote = () => {
    if (quoteLines.length) {
      html += `<blockquote>${quoteLines.map(renderInline).join('<br>')}</blockquote>`;
      quoteLines = [];
    }
  };
  const flushAll = () => {
    flushParagraph();
    flushList();
    flushQuote();
  };

  for (const line of lines) {
    if (code) {
      if (/^\s*`{3,}\s*$/.test(line)) {
        html += `<pre><code${code.lang ? ` class="language-${safeLang(code.lang)}"` : ''}>${escapeHtml(code.lines.join('\n'))}</code></pre>`;
        code = null;
      } else {
        code.lines.push(line);
      }
      continue;
    }

    const fence = line.match(/^\s*`{3,}\s*([\w.+#-]*)\s*$/);
    if (fence) {
      flushAll();
      code = { lang: fence[1] || '', lines: [] };
      continue;
    }

    if (!line.trim()) {
      flushAll();
      continue;
    }

    const heading = line.match(/^\s{0,3}(#{1,4})\s+(.+?)\s*#*\s*$/);
    if (heading) {
      flushAll();
      const level = heading[1].length;
      html += `<h${level}>${renderInline(heading[2])}</h${level}>`;
      continue;
    }

    if (/^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/.test(line)) {
      flushAll();
      html += '<hr>';
      continue;
    }

    const quote = line.match(/^\s*>\s?(.*)$/);
    if (quote) {
      flushParagraph();
      flushList();
      quoteLines.push(quote[1]);
      continue;
    }

    const unordered = line.match(/^\s*[-*+]\s+(.+)$/);
    if (unordered) {
      flushParagraph();
      flushQuote();
      if (listType && listType !== 'ul') flushList();
      listType = 'ul';
      listItems.push(unordered[1]);
      continue;
    }

    const ordered = line.match(/^\s*\d+[.)]\s+(.+)$/);
    if (ordered) {
      flushParagraph();
      flushQuote();
      if (listType && listType !== 'ol') flushList();
      listType = 'ol';
      listItems.push(ordered[1]);
      continue;
    }

    flushList();
    flushQuote();
    paragraph.push(line);
  }

  if (code) {
    html += `<pre><code${code.lang ? ` class="language-${safeLang(code.lang)}"` : ''}>${escapeHtml(code.lines.join('\n'))}</code></pre>`;
  }
  flushAll();
  return html;
}

const PROPOSAL_BLOCK_RE =
  /(?:^|\n)[ \t]*<file\s+path=(?:"([^"\n]+)"|'([^'\n]+)')[ \t]*>[ \t]*\r?\n[\s\S]*?\r?\n[ \t]*<\/file>[ \t]*(?=\r?\n|$)/g;

function stripProposalBlocks(text) {
  return String(text || '')
    .replace(PROPOSAL_BLOCK_RE, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

/* ---------- Models & effort ---------- */

function getSelectedModel() {
  return state.models.find((model) => model.name === state.selectedModel) || null;
}

async function loadModels({ refresh = false } = {}) {
  state.modelsLoading = true;
  state.modelsError = null;
  renderModels();
  updateConnStatus();
  try {
    const response = await fetch(`/api/models${refresh ? '?refresh=1' : ''}`, { cache: 'no-store' });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `Could not load models (HTTP ${response.status}).`);
    state.models = Array.isArray(data.models) ? data.models : [];
    state.ollamaUrl = data.ollamaUrl || state.ollamaUrl || '';
    state.explicit = Boolean(data.explicit);
    if (!state.models.some((model) => model.name === state.selectedModel)) {
      state.selectedModel = state.models[0]?.name || null;
    }
    if (state.selectedModel) storageSet(MODEL_KEY, state.selectedModel);
    else storageRemove(MODEL_KEY);
  } catch (error) {
    state.modelsError = error.message || 'Could not reach Ollama.';
    state.models = [];
    state.selectedModel = null;
  } finally {
    state.modelsLoading = false;
    renderModels();
    updateConnStatus();
    updateComposerState();
    updateStatusLine();
  }
}

function modelMeta(model) {
  return [
    model.parameterSize,
    model.quantization,
    model.cloud ? 'cloud' : formatBytes(model.size),
  ]
    .filter(Boolean)
    .join(' · ');
}

function formatContext(tokens) {
  const value = Number(tokens) || 0;
  if (value <= 0) return '';
  if (value >= 1024 && value % 1024 === 0) return `${value / 1024}K`;
  return value.toLocaleString('en-US');
}

function renderContext() {
  if (!els.contextSelect) return;
  const model = getSelectedModel();
  els.contextSelect.value = state.context;
  const cloud = Boolean(model?.cloud);
  els.contextSelect.disabled = state.running || cloud;
  const max = Number(model?.contextLength) || 0;
  const selected = state.context === 'auto' ? null : Number(state.context);
  if (!model) {
    els.contextHint.textContent = 'Choose a model to set its context window.';
  } else if (cloud) {
    els.contextHint.textContent = 'Cloud models use their hosted context window.';
  } else if (selected && max) {
    els.contextHint.textContent = `Model supports up to ${formatContext(max)} tokens; request ${formatContext(Math.min(selected, max))}. Uses more RAM when larger.`;
  } else if (selected) {
    els.contextHint.textContent = `Requesting ${formatContext(selected)} tokens when the model allows it.`;
  } else if (max) {
    els.contextHint.textContent = `Auto uses up to ${formatContext(max)} tokens. Larger values use more RAM/VRAM.`;
  } else {
    els.contextHint.textContent = 'Auto sizes to the model; larger values use more RAM/VRAM.';
  }
}

function renderModels() {
  if (!els.modelList) return;
  renderContext();
  els.modelList.replaceChildren();

  if (state.modelsError) {
    const box = el('div', 'model-empty');
    box.append(el('div', '', state.modelsError));
    const retry = el('button', '', 'Retry');
    retry.type = 'button';
    retry.dataset.action = 'retry-models';
    box.append(retry);
    els.modelList.append(box);
    return;
  }

  if (!state.models.length) {
    const box = el('div', 'model-empty');
    box.textContent = state.modelsLoading
      ? 'Loading models…'
      : 'No models found in Ollama. Pull one (for example: ollama pull qwen2.5:7b), then refresh.';
    els.modelList.append(box);
    return;
  }

  for (const model of state.models) {
    const caps = new Set(Array.isArray(model.capabilities) ? model.capabilities : []);
    const selected = model.name === state.selectedModel;
    const button = el('button', `model-item${selected ? ' selected' : ''}`);
    button.type = 'button';
    button.dataset.model = model.name;
    button.setAttribute('role', 'option');
    button.setAttribute('aria-selected', selected ? 'true' : 'false');
    button.disabled = state.running;
    const titleBits = [];
    if (model.contextLength) titleBits.push(`context ${Number(model.contextLength).toLocaleString('en-US')} tokens`);
    if (model.cloud) titleBits.push('Ollama cloud model');
    if (!caps.has('tools')) titleBits.push('chat only (no file edits)');
    button.title = `${model.name}${titleBits.length ? ` — ${titleBits.join(', ')}` : ''}`;

    button.append(el('span', 'model-radio'));
    const main = el('span', 'model-main');
    main.append(el('span', 'model-name', model.name));
    const meta = modelMeta(model);
    if (meta) main.append(el('span', 'model-meta', meta));

    const capsRow = el('span', 'model-caps');
    if (caps.has('tools')) capsRow.append(el('span', 'cap', 'tools'));
    else capsRow.append(el('span', 'cap plain', 'chat only'));
    if (caps.has('thinking')) capsRow.append(el('span', 'cap', 'thinking'));
    if (caps.has('vision')) capsRow.append(el('span', 'cap', 'vision'));
    if (model.cloud) capsRow.append(el('span', 'cap cloud', 'cloud'));
    main.append(capsRow);
    button.append(main);
    els.modelList.append(button);
  }
}

function updateConnStatus() {
  if (!els.connStatus) return;
  els.connStatus.classList.remove('offline', 'empty', 'loading');
  if (state.modelsError) {
    els.connStatus.classList.add('offline');
    els.connText.textContent = 'Ollama offline';
    els.connStatus.title = `${state.modelsError}${state.ollamaUrl ? ` (${state.ollamaUrl})` : ''}`;
  } else if (state.modelsLoading) {
    els.connStatus.classList.add('loading');
    els.connText.textContent = 'Connecting…';
    els.connStatus.title = state.ollamaUrl || 'Checking Ollama';
  } else {
    if (!state.models.length) els.connStatus.classList.add('empty');
    els.connText.textContent = `Ollama · ${state.models.length}`;
    els.connStatus.title = `${state.ollamaUrl || 'Ollama'}${state.explicit ? ' (from environment)' : ''} — ${state.models.length} model${state.models.length === 1 ? '' : 's'}`;
  }
}

function renderEffort() {
  if (!els.effortControl) return;
  for (const button of els.effortControl.querySelectorAll('button[data-effort]')) {
    const active = button.dataset.effort === state.effort;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', active ? 'true' : 'false');
    button.disabled = state.running;
  }
  els.effortHint.textContent = EFFORT_INFO[state.effort].hint;
}

/* ---------- Workspace & files ---------- */

function buildIndex(tree) {
  const allFiles = [];
  const dirFiles = new Map();
  const visit = (nodes) => {
    const collected = [];
    for (const node of nodes || []) {
      if (node.type === 'file') {
        allFiles.push(node);
        collected.push(node);
      } else {
        collected.push(...visit(node.children));
        dirFiles.set(node.path, collected);
      }
    }
    return collected;
  };
  visit(tree || []);
  return { allFiles, dirFiles };
}

function currentWorkspacePath() {
  return state.workspace?.path || null;
}

function chatStorageKey(wsPath) {
  return `abhi.chat.v1:${wsPath}`;
}

function filesStorageKey(wsPath) {
  return `abhi.files.v1:${wsPath}`;
}

function saveSelectedFiles() {
  const wsPath = currentWorkspacePath();
  if (!wsPath) return;
  storageSet(filesStorageKey(wsPath), JSON.stringify([...state.selectedFiles]));
}

function restoreSelectedFiles() {
  state.selectedFiles = new Set();
  const wsPath = currentWorkspacePath();
  if (!wsPath) return;
  let stored = [];
  try {
    stored = JSON.parse(storageGet(filesStorageKey(wsPath)) || '[]');
  } catch {
    stored = [];
  }
  if (!Array.isArray(stored)) return;
  const existing = new Set(state.allFiles.map((file) => file.path));
  for (const filePath of stored) {
    if (existing.has(filePath) && state.selectedFiles.size < MAX_SELECTED_FILES) state.selectedFiles.add(filePath);
  }
}

function updateExportButton() {
  if (!els.exportChatBtn) return;
  els.exportChatBtn.disabled = state.running || state.messages.length === 0;
}

function saveChat() {
  const wsPath = currentWorkspacePath();
  if (!wsPath) return;
  if (!state.messages.length) {
    storageRemove(chatStorageKey(wsPath));
    return;
  }
  const serializable = state.messages.slice(-40).map((message) => {
    if (message.role === 'user') {
      return { id: message.id, role: 'user', content: message.content };
    }
    const thinking = typeof message.thinking === 'string' ? message.thinking.slice(0, 16000) : '';
    return {
      id: message.id,
      role: 'assistant',
      content: message.content || '',
      thinking,
      thinkingTruncated: Boolean(message.thinking && message.thinking.length > 16000),
      tools: Array.isArray(message.tools)
        ? message.tools.map((tool) => ({
            id: tool.id,
            name: tool.name,
            label: tool.label,
            path: tool.path || '',
            status: tool.status,
            summary: tool.summary || '',
            error: tool.error || null,
          }))
        : [],
      warnings: Array.isArray(message.warnings) ? message.warnings.slice(0, 20) : [],
      error: message.error || null,
      stopped: Boolean(message.stopped),
      runId: message.runId || null,
      changed: Array.isArray(message.changed) ? message.changed : [],
      proposals: Array.isArray(message.proposals) ? message.proposals : [],
      pdfs: Array.isArray(message.pdfs)
        ? message.pdfs.map((pdf) => ({
            id: pdf.id,
            path: pdf.path,
            name: pdf.name || '',
            title: pdf.title || '',
            size: Number(pdf.size) || 0,
            saved: Boolean(pdf.saved),
            discarded: Boolean(pdf.discarded),
          }))
        : [],
      applied: Boolean(message.applied),
      undone: Boolean(message.undone),
      model: message.model || null,
      effort: message.effort || null,
      usage: message.usage || null,
      durationMs: typeof message.durationMs === 'number' ? message.durationMs : null,
      streaming: false,
    };
  });
  try {
    storageSet(chatStorageKey(wsPath), JSON.stringify(serializable));
  } catch {
    // If storage is full, keep a shorter tail so the current chat still survives.
    try {
      storageSet(chatStorageKey(wsPath), JSON.stringify(serializable.slice(-8)));
    } catch {
      // give up quietly
    }
  }
}

function loadStoredChat(wsPath) {
  if (!wsPath) return [];
  let parsed;
  try {
    parsed = JSON.parse(storageGet(chatStorageKey(wsPath)) || '[]');
  } catch {
    return [];
  }
  if (!Array.isArray(parsed)) return [];
  const out = [];
  for (const raw of parsed) {
    if (!raw || (raw.role !== 'user' && raw.role !== 'assistant') || typeof raw.content !== 'string') continue;
    if (raw.role === 'user') {
      out.push({ id: raw.id || newId(), role: 'user', content: raw.content });
      continue;
    }
    out.push({
      id: raw.id || newId(),
      role: 'assistant',
      content: raw.content,
      thinking: typeof raw.thinking === 'string' ? raw.thinking : '',
      thinkingTruncated: Boolean(raw.thinkingTruncated),
      tools: Array.isArray(raw.tools) ? raw.tools : [],
      warnings: Array.isArray(raw.warnings) ? raw.warnings.filter((w) => typeof w === 'string') : [],
      error: typeof raw.error === 'string' ? raw.error : null,
      stopped: Boolean(raw.stopped),
      streaming: false,
      runId: typeof raw.runId === 'string' ? raw.runId : null,
      changed: Array.isArray(raw.changed) ? raw.changed.filter((p) => typeof p === 'string') : [],
      proposals: Array.isArray(raw.proposals) ? raw.proposals.filter((p) => p && typeof p.path === 'string') : [],
      pdfs: Array.isArray(raw.pdfs)
        ? raw.pdfs
            .filter((pdf) => pdf && typeof pdf.id === 'string' && typeof pdf.path === 'string')
            .map((pdf) => ({
              id: pdf.id,
              path: pdf.path,
              name: typeof pdf.name === 'string' && pdf.name ? pdf.name : pdf.path.split('/').pop() || pdf.path,
              title: typeof pdf.title === 'string' ? pdf.title : '',
              size: Number(pdf.size) || 0,
              saved: Boolean(pdf.saved),
              discarded: Boolean(pdf.discarded),
            }))
        : [],
      applied: Boolean(raw.applied),
      undone: Boolean(raw.undone),
      model: typeof raw.model === 'string' ? raw.model : null,
      effort: typeof raw.effort === 'string' ? raw.effort : null,
      usage: raw.usage && typeof raw.usage === 'object' ? raw.usage : null,
      durationMs: typeof raw.durationMs === 'number' ? raw.durationMs : null,
    });
  }
  return out;
}

function updateWorkspaceLabel() {
  const label = els.workspaceLabel;
  label.replaceChildren();
  if (!state.workspace) {
    label.textContent = 'Choose a folder';
    els.workspaceBtn.title = 'Choose a folder to work in';
    return;
  }
  label.append(el('strong', '', state.workspace.name || state.workspace.path));
  const pathSpan = el('span', 'ws-path', state.workspace.path);
  label.append(pathSpan);
  els.workspaceBtn.title = `${state.workspace.path} — click to change folder`;
}

function applyWorkspaceData(data, { force = false } = {}) {
  const next = data.workspace || null;
  const oldPath = currentWorkspacePath();
  const newPath = next?.path || null;
  const changed = force || oldPath !== newPath;

  if (changed && oldPath) saveChat();

  state.workspace = next;
  state.workspaceError = null;
  state.tree = Array.isArray(data.tree) ? data.tree : [];
  state.totalFiles = Number(data.totalFiles) || 0;
  state.treeTruncated = Boolean(data.truncated);
  state.recent = Array.isArray(data.recent) ? data.recent : [];
  const index = buildIndex(state.tree);
  state.allFiles = index.allFiles;
  state.dirFiles = index.dirFiles;

  if (changed) {
    if (els.pdfModal && !els.pdfModal.hidden) closePdfPreview();
    state.expandedDirs.clear();
    state.searchQuery = '';
    if (els.fileSearch) els.fileSearch.value = '';
    state.messages = loadStoredChat(newPath);
    restoreSelectedFiles();
  } else {
    const existing = new Set(state.allFiles.map((file) => file.path));
    state.selectedFiles = new Set(
      [...state.selectedFiles].filter((filePath) => existing.has(filePath)).slice(0, MAX_SELECTED_FILES),
    );
  }
  saveSelectedFiles();

  updateWorkspaceLabel();
  renderTree();
  renderChips();
  renderMessages();
  updateComposerState();
  updateStatusLine();
}

async function loadWorkspace() {
  try {
    const response = await fetch('/api/workspace', { cache: 'no-store' });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `Could not load folder (HTTP ${response.status}).`);
    applyWorkspaceData(data, { force: true });
  } catch (error) {
    state.workspaceError = error.message || 'Could not load the folder.';
    state.workspace = null;
    state.tree = [];
    state.allFiles = [];
    state.dirFiles = new Map();
    state.selectedFiles = new Set();
    updateWorkspaceLabel();
    renderTree();
    renderChips();
    renderMessages();
    updateComposerState();
    updateStatusLine();
  }
}

function collectFilePaths(nodes) {
  const out = [];
  const visit = (list) => {
    for (const node of list || []) {
      if (node.type === 'file') out.push(node.path);
      else visit(node.children);
    }
  };
  visit(nodes);
  return out;
}

function makeCheckbox(checked, disabled = false) {
  const box = document.createElement('input');
  box.type = 'checkbox';
  box.className = 'tree-check';
  box.checked = checked;
  box.disabled = disabled;
  return box;
}

function fileRow(file, flat = false) {
  const selected = state.selectedFiles.has(file.path);
  const row = el('div', `tree-row file${selected ? ' selected' : ''}${flat ? ' flat' : ''}`);
  row.title = `${file.path}${file.size ? ` · ${formatBytes(file.size)}` : ''}`;
  row.append(el('span', 'tree-spacer'));
  const box = makeCheckbox(selected);
  box.dataset.action = 'toggle-file';
  box.dataset.path = file.path;
  box.setAttribute('aria-label', `Select ${file.path}`);
  row.append(box);
  const icon = el('span', 'tree-icon');
  icon.innerHTML = ICONS.file;
  row.append(icon, el('span', 'tree-name', file.name));
  if (flat) {
    const slash = file.path.lastIndexOf('/');
    row.append(el('span', 'search-result-path', slash > 0 ? file.path.slice(0, slash) : ''));
  }
  return row;
}

function dirNode(node) {
  const isOpen = state.expandedDirs.has(node.path);
  const wrap = el('div', `tree-dir${isOpen ? ' open' : ''}`);
  const row = el('div', 'tree-row dir');
  row.title = `${node.path}/`;

  const toggle = el('button', 'tree-toggle');
  toggle.type = 'button';
  toggle.dataset.action = 'toggle-dir';
  toggle.dataset.path = node.path;
  toggle.setAttribute('aria-label', `${isOpen ? 'Collapse' : 'Expand'} ${node.path}`);
  toggle.innerHTML = ICONS.chevron;

  const descendants = state.dirFiles.get(node.path) || [];
  const selectedCount = descendants.reduce((count, file) => count + (state.selectedFiles.has(file.path) ? 1 : 0), 0);
  const box = makeCheckbox(descendants.length > 0 && selectedCount === descendants.length, descendants.length === 0);
  box.indeterminate = selectedCount > 0 && selectedCount < descendants.length;
  box.dataset.action = 'toggle-dir-check';
  box.dataset.path = node.path;
  box.setAttribute('aria-label', `Select all files in ${node.path}`);

  const icon = el('span', 'tree-icon');
  icon.innerHTML = ICONS.folder;
  row.append(toggle, box, icon, el('span', 'tree-name', node.name));
  wrap.append(row);

  const children = el('div', 'tree-children');
  if (isOpen) {
    for (const child of node.children || []) {
      children.append(child.type === 'dir' ? dirNode(child) : fileRow(child));
    }
  } else {
    children.hidden = true;
  }
  wrap.append(children);
  return wrap;
}

function renderTree() {
  if (!els.fileTree) return;
  const container = els.fileTree;
  const previousScroll = container.scrollTop;
  container.replaceChildren();

  if (state.workspaceError) {
    const empty = el('div', 'tree-empty', state.workspaceError);
    container.append(empty);
    return;
  }
  if (!state.workspace) {
    const empty = el('div', 'tree-empty');
    empty.append('No folder open. ');
    const button = el('button', '', 'Choose a folder');
    button.type = 'button';
    button.dataset.action = 'open-workspace';
    empty.append(button);
    container.append(empty);
    return;
  }

  const query = state.searchQuery.trim().toLowerCase();
  if (query) {
    const matches = state.allFiles.filter((file) => file.path.toLowerCase().includes(query));
    if (!matches.length) {
      container.append(el('div', 'tree-empty', `No files match “${state.searchQuery.trim()}”.`));
      return;
    }
    const limit = 300;
    for (const file of matches.slice(0, limit)) container.append(fileRow(file, true));
    if (matches.length > limit) {
      container.append(el('div', 'tree-note', `Showing the first ${limit} of ${matches.length} matching files. Keep typing to narrow it down.`));
    }
    return;
  }

  if (!state.tree.length) {
    container.append(el('div', 'tree-empty', 'This folder has no files to show (dependency and hidden folders are skipped).'));
    return;
  }

  for (const node of state.tree) {
    container.append(node.type === 'dir' ? dirNode(node) : fileRow(node));
  }
  if (state.treeTruncated) {
    container.append(el('div', 'tree-note', 'This folder is large; only the first 4,000 files are listed.'));
  }
  container.scrollTop = previousScroll;
}

function renderChips() {
  if (!els.selectedChips) return;
  els.selectedChips.replaceChildren();
  const files = [...state.selectedFiles];
  for (const filePath of files) {
    const name = filePath.split('/').pop() || filePath;
    const chip = el('span', 'chip');
    chip.title = filePath;
    chip.append(el('span', '', name));
    const remove = el('button', '', '×');
    remove.type = 'button';
    remove.dataset.action = 'unselect-file';
    remove.dataset.path = filePath;
    remove.setAttribute('aria-label', `Unselect ${filePath}`);
    remove.disabled = state.running;
    chip.append(remove);
    els.selectedChips.append(chip);
  }
  els.fileSelectionCount.textContent = `${files.length} selected`;
  els.clearFilesBtn.disabled = state.running || files.length === 0;
}

function setFileSelected(filePath, checked) {
  if (state.running) return;
  if (checked) {
    if (state.selectedFiles.has(filePath)) return;
    if (state.selectedFiles.size >= MAX_SELECTED_FILES) {
      toast(`You can work on up to ${MAX_SELECTED_FILES} files at a time.`);
      renderTree();
      return;
    }
    state.selectedFiles.add(filePath);
  } else {
    state.selectedFiles.delete(filePath);
  }
  saveSelectedFiles();
  renderTree();
  renderChips();
  updateStatusLine();
}

function setDirSelected(dirPath, checked) {
  if (state.running) return;
  const files = state.dirFiles.get(dirPath) || [];
  if (checked) {
    let hitLimit = false;
    for (const file of files) {
      if (state.selectedFiles.has(file.path)) continue;
      if (state.selectedFiles.size >= MAX_SELECTED_FILES) {
        hitLimit = true;
        break;
      }
      state.selectedFiles.add(file.path);
    }
    if (hitLimit) toast(`Only the first ${MAX_SELECTED_FILES} files were selected. Pick a smaller folder or unselect some files.`);
  } else {
    for (const file of files) state.selectedFiles.delete(file.path);
  }
  saveSelectedFiles();
  renderTree();
  renderChips();
  updateStatusLine();
}

function clearSelectedFiles() {
  if (state.running || !state.selectedFiles.size) return;
  state.selectedFiles.clear();
  saveSelectedFiles();
  renderTree();
  renderChips();
  updateStatusLine();
}

/* ---------- Workspace modal ---------- */

function showWsError(message) {
  els.wsError.textContent = message;
  els.wsError.hidden = !message;
}

function renderRecent() {
  els.wsRecent.replaceChildren();
  const items = state.recent.filter((item) => typeof item === 'string');
  els.wsRecentWrap.hidden = items.length === 0;
  for (const item of items) {
    const button = el('button', 'recent-item');
    button.type = 'button';
    const name = item.split('/').filter(Boolean).pop() || item;
    button.append(el('span', 'recent-name', name), el('span', 'recent-path', item));
    button.addEventListener('click', () => {
      if (state.modalBusy) return;
      els.wsPathInput.value = item;
      submitWorkspacePath(item);
    });
    els.wsRecent.append(button);
  }
}

function openWorkspaceModal() {
  if (state.running) return;
  showWsError('');
  els.wsPathInput.value = currentWorkspacePath() || '';
  renderRecent();
  els.workspaceModal.hidden = false;
  setTimeout(() => {
    els.wsPathInput.focus();
    els.wsPathInput.select();
  }, 0);
}

function closeWorkspaceModal(force = false) {
  if (state.pickerWaiting && !force) return;
  if (state.modalBusy && !force) return;
  els.workspaceModal.hidden = true;
  showWsError('');
}

function setModalBusy(busy) {
  state.modalBusy = busy;
  els.wsOpenBtn.disabled = busy;
  els.wsOpenBtn.textContent = busy ? 'Opening…' : 'Open folder';
  els.wsBrowseBtn.disabled = busy;
  els.wsPathInput.disabled = busy;
}

async function submitWorkspacePath(pathValue) {
  const value = String(pathValue ?? els.wsPathInput.value).trim();
  if (!value) {
    showWsError('Enter a folder path.');
    els.wsPathInput.focus();
    return;
  }
  if (state.modalBusy) return;
  showWsError('');
  setModalBusy(true);
  try {
    const response = await fetch('/api/workspace', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: value }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || 'Could not open that folder.');
    state.pickerWaiting = false;
    applyWorkspaceData(data);
    closeWorkspaceModal(true);
    toast(`Opened ${data.workspace?.name || 'folder'}`);
  } catch (error) {
    showWsError(error.message || 'Could not open that folder.');
  } finally {
    setModalBusy(false);
  }
}

async function browseWorkspace() {
  if (state.pickerWaiting || state.modalBusy) return;
  showWsError('');
  const startPath = els.wsPathInput.value.trim() || currentWorkspacePath() || '';
  const desktop = window.yantraDesktop;

  if (desktop?.isDesktop && typeof desktop.pickFolder === 'function') {
    state.pickerWaiting = true;
    els.wsBrowseBtn.disabled = true;
    els.wsBrowseBtn.textContent = 'Waiting…';
    try {
      const picked = await desktop.pickFolder(startPath);
      if (picked) {
        els.wsPathInput.value = picked;
        await submitWorkspacePath(picked);
      }
    } catch (error) {
      showWsError(error?.message || 'Could not open the folder picker.');
    } finally {
      state.pickerWaiting = false;
      els.wsBrowseBtn.disabled = false;
      els.wsBrowseBtn.textContent = 'Browse…';
    }
    return;
  }

  state.pickerWaiting = true;
  els.wsBrowseBtn.disabled = true;
  els.wsBrowseBtn.textContent = 'Waiting…';
  try {
    const response = await fetch('/api/workspace/pick', { method: 'POST' });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || 'Folder picker is not available here. Type the folder path instead.');
    if (data.cancelled) return;
    state.pickerWaiting = false;
    applyWorkspaceData(data);
    closeWorkspaceModal(true);
    toast(`Opened ${data.workspace?.name || 'folder'}`);
  } catch (error) {
    showWsError(error.message || 'Folder picker is not available here. Type the folder path instead.');
  } finally {
    state.pickerWaiting = false;
    els.wsBrowseBtn.disabled = false;
    els.wsBrowseBtn.textContent = 'Browse…';
  }
}

/* ---------- Messages & streaming ---------- */

function toolLabel(name) {
  if (name === 'read_file') return 'Read';
  if (name === 'replace_in_file') return 'Edit';
  if (name === 'write_file') return 'Write';
  if (name === 'list_directory') return 'List';
  if (name === 'create_directory') return 'Folder';
  if (name === 'delete_file') return 'Delete';
  if (name === 'move_file') return 'Move';
  if (name === 'create_pdf') return 'PDF';
  if (name === 'web_search') return 'Search';
  if (name === 'web_fetch') return 'Fetch';
  if (name === 'run_command') return 'Terminal';
  return 'Tool';
}

function compactCommand(command) {
  const flat = String(command || '').replace(/\s+/g, ' ').trim();
  return flat.length > 120 ? `${flat.slice(0, 117)}…` : flat;
}

function createToolRow(tool) {
  const row = el('div', `tool ${tool.status || 'running'}`);
  row.append(el('span', 'tool-icon'));
  const text = el('span', 'tool-text');
  text.append(el('span', 'tool-label', tool.label || toolLabel(tool.name)));
  if (tool.path) text.append(' ', el('span', 'tool-path', tool.path));
  let summary = '';
  if (tool.status === 'error') summary = tool.error || tool.summary || 'Tool failed';
  else if (tool.status === 'done') summary = tool.summary || '';
  if (summary) text.append(' ', el('span', 'tool-summary', `— ${summary}`));
  row.append(text);
  row.title = [tool.name, tool.path, tool.summary, tool.error].filter(Boolean).join('\n');
  return row;
}

function normalizePdfEntry(raw) {
  if (!raw || typeof raw.id !== 'string' || typeof raw.path !== 'string') return null;
  return {
    id: raw.id,
    path: raw.path,
    name: typeof raw.name === 'string' && raw.name ? raw.name : raw.path.split('/').pop() || raw.path,
    title: typeof raw.title === 'string' ? raw.title : '',
    size: Number(raw.size) || 0,
    saved: Boolean(raw.saved),
    discarded: Boolean(raw.discarded),
  };
}

function mergePdfs(existing, incoming) {
  const current = Array.isArray(existing) ? existing : [];
  const previous = new Map(current.map((pdf) => [pdf.id, pdf]));
  const merged = [];
  for (const raw of Array.isArray(incoming) ? incoming : []) {
    const next = normalizePdfEntry(raw);
    if (!next) continue;
    const old = previous.get(next.id);
    if (old) {
      next.saved = Boolean(old.saved);
      next.discarded = Boolean(old.discarded);
      previous.delete(next.id);
    }
    merged.push(next);
  }
  if (!merged.length) return current;
  for (const leftover of previous.values()) merged.push(leftover);
  return merged;
}

function findPdf(msg, pdfId) {
  return (Array.isArray(msg.pdfs) ? msg.pdfs : []).find((pdf) => pdf.id === pdfId) || null;
}

function messageRoot(msg) {
  if (!els.messages) return null;
  for (const root of els.messages.children) {
    if (root.dataset.id === msg.id) return root;
  }
  return null;
}

function pdfStatusLabel(pdf) {
  if (pdf.discarded) return 'Discarded';
  if (pdf.saved) return 'Saved to folder';
  return 'Preview only — not saved';
}

function paintPdfs(ui, msg) {
  const container = ui.pdfs;
  if (!container) return;
  const pdfs = Array.isArray(msg.pdfs) ? msg.pdfs : [];
  container.hidden = pdfs.length === 0;
  const sig = JSON.stringify(
    pdfs.map((pdf) => [pdf.id, pdf.path, pdf.name, pdf.size, Boolean(pdf.saved), Boolean(pdf.discarded)]),
  );
  if (ui.pdfsSig === sig) return;
  ui.pdfsSig = sig;
  container.replaceChildren();

  for (const pdf of pdfs) {
    const card = el('div', `pdf-card${pdf.saved ? ' saved' : ''}${pdf.discarded ? ' discarded' : ''}`);
    const badge = el('span', 'pdf-badge', 'PDF');
    badge.setAttribute('aria-hidden', 'true');

    const info = el('div', 'pdf-info');
    const nameRow = el('div', 'pdf-name-row');
    nameRow.append(el('span', 'pdf-name', pdf.name || pdf.path));
    const statusClass = pdf.discarded ? ' discarded' : pdf.saved ? ' saved' : '';
    nameRow.append(el('span', `pdf-status${statusClass}`, pdfStatusLabel(pdf)));
    info.append(nameRow);
    const metaBits = [pdf.path, pdf.size ? formatBytes(pdf.size) : ''].filter(Boolean);
    info.append(el('div', 'pdf-meta', metaBits.join(' · ')));

    card.append(badge, info);

    const actions = el('div', 'pdf-actions');
    if (!pdf.discarded) {
      const view = el('button', 'mini-btn', 'View');
      view.type = 'button';
      view.dataset.action = 'view-pdf';
      view.dataset.pdfId = pdf.id;
      view.title = 'View this PDF inside Yantra';
      actions.append(view);
      const review = el('button', 'mini-btn', 'Review · 5 agents');
      review.type = 'button';
      review.dataset.action = 'review-pdf';
      review.dataset.pdfId = pdf.id;
      review.title = 'Run five independent text reviews with the selected model';
      actions.append(review);
      if (!pdf.saved) {
        const download = el('button', 'mini-btn primary', 'Download');
        download.type = 'button';
        download.dataset.action = 'download-pdf';
        download.dataset.pdfId = pdf.id;
        download.title = `Save ${pdf.path} into the open folder (you can undo this afterwards)`;
        actions.append(download);
        const discard = el('button', 'mini-btn', 'Discard');
        discard.type = 'button';
        discard.dataset.action = 'discard-pdf';
        discard.dataset.pdfId = pdf.id;
        discard.title = 'Discard this preview without saving anything';
        actions.append(discard);
      }
    }
    card.append(actions);
    container.append(card);
  }
}

function paintActions(container, msg) {
  container.replaceChildren();
  if (msg.undone) {
    const count = Array.isArray(msg.changed) ? msg.changed.length : 0;
    const box = el('div', 'action-box done');
    box.append(el('span', '', `↺ Undone${count ? ` — restored ${count} file${count === 1 ? '' : 's'}` : ''}`));
    container.append(box);
  } else if (Array.isArray(msg.proposals) && msg.proposals.length && !msg.applied) {
    const box = el('div', 'action-box');
    box.append(el('span', 'action-label', `Proposed new content for ${msg.proposals.length} file${msg.proposals.length === 1 ? '' : 's'}`));
    const files = el('span', 'action-files');
    for (const item of msg.proposals) files.append(el('span', 'file-pill', item.path));
    box.append(files, el('span', 'action-spacer'));
    const button = el('button', 'mini-btn primary', 'Apply changes');
    button.type = 'button';
    button.dataset.action = 'apply';
    button.title = 'Write the proposed content to these files. You can undo this afterwards.';
    box.append(button);
    container.append(box);
  } else if (Array.isArray(msg.changed) && msg.changed.length) {
    const box = el('div', 'action-box');
    box.append(el('span', 'action-label', msg.applied ? 'Applied changes' : 'Changed files'));
    const files = el('span', 'action-files');
    for (const filePath of msg.changed) files.append(el('span', 'file-pill', filePath));
    box.append(files, el('span', 'action-spacer'));
    const button = el('button', 'mini-btn', 'Undo');
    button.type = 'button';
    button.dataset.action = 'undo';
    button.title = 'Restore these files to their content before this run';
    box.append(button);
    container.append(box);
  }
  container.hidden = container.childElementCount === 0;
}

function paintAssistant(root, msg) {
  const ui = root._ui;
  if (!ui) return;
  root.classList.toggle('streaming', Boolean(msg.streaming));

  const thinking = typeof msg.thinking === 'string' ? msg.thinking : '';
  ui.thinking.hidden = !thinking;
  if (thinking) {
    const label = msg.streaming ? 'Thinking…' : 'Thinking';
    if (ui.thinkingSummary.textContent !== label) ui.thinkingSummary.textContent = label;
    const thinkText = thinking + (msg.thinkingTruncated ? '\n…' : '');
    if (ui.thinkingPre.textContent !== thinkText) ui.thinkingPre.textContent = thinkText;
  }

  const tools = Array.isArray(msg.tools) ? msg.tools : [];
  ui.tools.hidden = tools.length === 0;
  const toolsSig = JSON.stringify(tools.map((tool) => [tool.id, tool.status, tool.summary, tool.error, tool.label, tool.path]));
  if (ui.toolsSig !== toolsSig) {
    ui.toolsSig = toolsSig;
    const fragment = document.createDocumentFragment();
    for (const tool of tools) fragment.append(createToolRow(tool));
    ui.tools.replaceChildren(fragment);
  }

  let content = typeof msg.content === 'string' ? msg.content : '';
  if (Array.isArray(msg.proposals) && msg.proposals.length) content = stripProposalBlocks(content);
  let bodyHtml = '';
  if (content.trim()) {
    bodyHtml = renderMarkdown(content);
    if (msg.streaming) bodyHtml += '<span class="stream-dot" aria-hidden="true"></span>';
  }
  if (ui.bodySig !== bodyHtml) {
    ui.bodySig = bodyHtml;
    ui.body.innerHTML = bodyHtml;
  }

  const warnings = Array.isArray(msg.warnings) ? msg.warnings : [];
  const warnSig = JSON.stringify(warnings);
  if (ui.warnSig !== warnSig) {
    ui.warnSig = warnSig;
    ui.warnings.replaceChildren(...warnings.map((warning) => el('div', 'warning', warning)));
    ui.warnings.hidden = warnings.length === 0;
  }

  const error = msg.error || '';
  ui.error.hidden = !error;
  if (error && ui.error.textContent !== error) ui.error.textContent = error;

  ui.stopped.hidden = !msg.stopped || Boolean(error);
  paintPdfs(ui, msg);
  paintActions(ui.actions, msg);

  const usageText = formatUsage(msg.usage);
  const usageSig = `${usageText}|${msg.durationMs || ''}`;
  if (ui.usageSig !== usageSig) {
    ui.usageSig = usageSig;
    ui.usage.textContent = usageText;
  }
  ui.usage.hidden = !usageText;
}

function createMessageEl(msg) {
  const root = el('div', `msg ${msg.role}`);
  root.dataset.id = msg.id;
  if (msg.role === 'user') {
    root.append(el('div', 'bubble', msg.content));
    return root;
  }

  const head = el('div', 'msg-head');
  const img = document.createElement('img');
  img.src = '/icon.svg';
  img.alt = '';
  img.width = 18;
  img.height = 18;
  head.append(img, el('span', 'msg-author', 'Yantra'));
  if (msg.model) {
    const tag = el('span', 'msg-tag', msg.model);
    tag.title = `${msg.model}${msg.effort ? ` · ${capitalize(msg.effort)} effort` : ''}`;
    head.append(tag);
  }
  const copy = el('button', 'copy-btn', 'Copy');
  copy.type = 'button';
  copy.dataset.action = 'copy';
  copy.title = 'Copy reply';
  copy.setAttribute('aria-label', 'Copy reply');
  head.append(copy);

  const thinking = document.createElement('details');
  thinking.className = 'thinking';
  thinking.hidden = true;
  const summary = document.createElement('summary');
  const pre = document.createElement('pre');
  thinking.append(summary, pre);

  const tools = el('div', 'tools');
  tools.hidden = true;
  const body = el('div', 'msg-body markdown');
  const warnings = el('div', 'warnings');
  warnings.hidden = true;
  const error = el('div', 'msg-error');
  error.hidden = true;
  const stopped = el('div', 'msg-stopped', 'Stopped.');
  stopped.hidden = true;
  const pdfs = el('div', 'pdf-list');
  pdfs.hidden = true;
  const actions = el('div', 'msg-actions');
  actions.hidden = true;
  const usage = el('div', 'msg-usage');
  usage.hidden = true;

  root.append(head, thinking, tools, body, warnings, error, stopped, pdfs, actions, usage);
  root._ui = {
    thinking,
    thinkingSummary: summary,
    thinkingPre: pre,
    tools,
    toolsSig: null,
    body,
    bodySig: null,
    warnings,
    warnSig: null,
    error,
    stopped,
    pdfs,
    pdfsSig: null,
    actions,
    usage,
    usageSig: null,
  };
  paintAssistant(root, msg);
  return root;
}

function renderMessages() {
  if (!els.messages) return;
  els.messages.replaceChildren();
  for (const msg of state.messages) els.messages.append(createMessageEl(msg));
  els.welcome.hidden = state.messages.length > 0;
  updateExportButton();
  scrollToBottom(true);
}

function isNearBottom() {
  const box = els.chatScroll;
  return box.scrollHeight - box.scrollTop - box.clientHeight < 90;
}

function scrollToBottom(force = false) {
  if (force || state.stick) {
    els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
  }
}

function schedulePaint(force = false) {
  if (!state.active) return;
  if (force) state.lastPaintMs = 0;
  if (state.paintFrame) return;
  state.paintFrame = requestAnimationFrame(() => {
    state.paintFrame = null;
    if (!state.active) return;
    paintAssistant(state.active.el, state.active.msg);
    scrollToBottom();
  });
}

function schedulePaintThrottled() {
  if (!state.active) return;
  const now = performance.now();
  if (now - state.lastPaintMs < 45) {
    schedulePaint();
    return;
  }
  state.lastPaintMs = now;
  if (state.paintFrame) return;
  state.paintFrame = requestAnimationFrame(() => {
    state.paintFrame = null;
    if (!state.active) return;
    paintAssistant(state.active.el, state.active.msg);
    scrollToBottom();
  });
}

function processStreamEvent(event, msg) {
  if (!event || typeof event !== 'object') return;
  switch (event.type) {
    case 'start':
      if (event.runId) msg.runId = event.runId;
      if (event.model) msg.model = event.model;
      if (event.effort) msg.effort = event.effort;
      break;
    case 'thinking':
      if (typeof event.delta === 'string') msg.thinking += event.delta;
      schedulePaintThrottled();
      break;
    case 'content':
      if (typeof event.delta === 'string') msg.content += event.delta;
      schedulePaintThrottled();
      break;
    case 'warning':
      if (typeof event.message === 'string' && !msg.warnings.includes(event.message)) msg.warnings.push(event.message);
      schedulePaint(true);
      break;
    case 'tool_start': {
      const args = event.args && typeof event.args === 'object' ? event.args : {};
      const toolPath =
        typeof args.path === 'string'
          ? args.path
          : typeof args.source === 'string'
            ? args.source
            : typeof args.url === 'string'
              ? args.url
              : typeof args.query === 'string'
                ? `“${args.query}”`
                : typeof args.command === 'string'
                  ? compactCommand(args.command)
                  : '';
      msg.tools.push({
        id: event.id || newId(),
        name: event.name || 'tool',
        label: toolLabel(event.name),
        path: toolPath,
        status: 'running',
        summary: '',
        error: null,
      });
      schedulePaint(true);
      break;
    }
    case 'tool_end': {
      const tool = msg.tools.find((item) => item.id === event.id) || [...msg.tools].reverse().find((item) => item.name === event.name);
      if (tool) {
        tool.status = event.ok ? 'done' : 'error';
        tool.summary = event.summary || '';
        tool.error = event.ok ? null : event.error || event.summary || 'Tool failed.';
      }
      schedulePaint(true);
      break;
    }
    case 'proposal':
      if (event.runId) msg.runId = event.runId;
      msg.proposals = Array.isArray(event.files) ? event.files : [];
      schedulePaint(true);
      break;
    case 'pdf': {
      const pdf = normalizePdfEntry(event.pdf);
      if (pdf) {
        if (!Array.isArray(msg.pdfs)) msg.pdfs = [];
        if (!msg.pdfs.some((item) => item.id === pdf.id)) msg.pdfs.push(pdf);
      }
      schedulePaint(true);
      break;
    }
    case 'done':
      msg.streaming = false;
      if (event.runId) msg.runId = event.runId;
      if (Array.isArray(event.changed)) msg.changed = event.changed;
      if (Array.isArray(event.proposals)) msg.proposals = event.proposals;
      if (Array.isArray(event.pdfs)) msg.pdfs = mergePdfs(msg.pdfs, event.pdfs);
      msg.usage = event.usage || null;
      msg.durationMs = typeof event.durationMs === 'number' ? event.durationMs : null;
      schedulePaint(true);
      break;
    case 'error':
      msg.streaming = false;
      msg.error = event.message || 'Something went wrong.';
      if (event.runId) msg.runId = event.runId;
      if (Array.isArray(event.changed)) msg.changed = event.changed;
      schedulePaint(true);
      break;
    default:
      break;
  }
}

function buildHistory(messages) {
  const out = [];
  for (let index = 0; index < messages.length; index += 1) {
    const message = messages[index];
    if (message.role !== 'user') continue;
    const next = messages[index + 1];
    if (
      next &&
      next.role === 'assistant' &&
      !next.streaming &&
      !next.error &&
      typeof next.content === 'string' &&
      next.content.trim()
    ) {
      out.push({ role: 'user', content: message.content });
      out.push({ role: 'assistant', content: next.content });
      index += 1;
    }
  }
  return out.slice(-16);
}

function setRunning(running) {
  state.running = running;
  els.app.classList.toggle('is-running', running);
  els.workspaceBtn.disabled = running;
  els.refreshModelsBtn.disabled = running;
  els.newChatBtn.disabled = running;
  if (els.exportChatBtn) els.exportChatBtn.disabled = running || state.messages.length === 0;
  if (els.pullModelBtn) els.pullModelBtn.disabled = running;
  clearInterval(state.runTimer);
  state.runTimer = null;
  if (running) {
    state.runTimer = setInterval(updateStatusLine, 500);
  }
  renderModels();
  renderEffort();
  renderContext();
  renderChips();
  renderVoiceButton();
  updateComposerState();
  updateStatusLine();
}

async function sendMessage(reviewId) {
  if (state.running) return;
  if (state.voice.status !== 'idle') cancelVoice();
  const prompt = reviewId ? 'Use 5 agents to review this PDF and tell me whether it is OK.' : els.prompt.value.trim();
  if (!prompt) return;
  if (prompt.length > PROMPT_LIMIT) {
    toast(`That prompt is too long. Keep it under ${PROMPT_LIMIT.toLocaleString('en-US')} characters.`);
    return;
  }
  const model = getSelectedModel();
  if (!model) {
    toast(state.modelsError ? 'Ollama is not available. Check the connection and retry.' : 'Select a model first.');
    return;
  }

  const history = buildHistory(state.messages);
  const pdfId = reviewId || state.messages.flatMap((message) => message.pdfs || [])
    .findLast((pdf) => !pdf.discarded)?.id;
  const files = [...state.selectedFiles];
  const effort = state.effort;

  if (!reviewId) els.prompt.value = '';
  autoGrowPrompt();
  updateComposerState();

  const userMessage = { id: newId(), role: 'user', content: prompt };
  const assistantMessage = {
    id: newId(),
    role: 'assistant',
    content: '',
    thinking: '',
    thinkingTruncated: false,
    tools: [],
    warnings: [],
    error: null,
    stopped: false,
    streaming: true,
    runId: null,
    changed: [],
    proposals: [],
    pdfs: [],
    applied: false,
    undone: false,
    model: model.name,
    effort,
  };
  state.messages.push(userMessage, assistantMessage);
  updateExportButton();
  els.welcome.hidden = true;
  els.messages.append(createMessageEl(userMessage));
  const assistantEl = createMessageEl(assistantMessage);
  els.messages.append(assistantEl);

  state.active = { msg: assistantMessage, el: assistantEl };
  state.abortController = new AbortController();
  state.runStartedAt = Date.now();
  state.stick = true;
  scrollToBottom(true);
  setRunning(true);

  try {
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: model.name,
        effort,
        files,
        prompt,
        history,
        pdfId,
        web: state.webEnabled,
        terminal: state.terminalEnabled,
        numCtx: state.context === 'auto' ? null : Number(state.context),
      }),
      signal: state.abortController.signal,
    });
    if (!response.ok) {
      let message = `Request failed (HTTP ${response.status}).`;
      try {
        const data = await response.json();
        if (data?.error) message = data.error;
      } catch {
        // keep default message
      }
      throw new Error(message);
    }
    if (!response.body) throw new Error('The browser did not receive a response stream.');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline;
      while ((newline = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, newline).trim();
        buffer = buffer.slice(newline + 1);
        if (!line) continue;
        let event;
        try {
          event = JSON.parse(line);
        } catch {
          continue;
        }
        processStreamEvent(event, assistantMessage);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      try {
        processStreamEvent(JSON.parse(buffer.trim()), assistantMessage);
      } catch {
        // ignore trailing partial line
      }
    }
    if (assistantMessage.streaming) {
      assistantMessage.streaming = false;
      if (!assistantMessage.error && !state.abortController.signal.aborted) {
        assistantMessage.error = 'The response ended unexpectedly. Check that Ollama is still running and try again.';
      }
    }
  } catch (error) {
    assistantMessage.streaming = false;
    if (state.abortController.signal.aborted || error?.name === 'AbortError') {
      assistantMessage.stopped = true;
    } else {
      assistantMessage.error = error?.message || 'Could not run the model.';
    }
  } finally {
    if (state.paintFrame) {
      cancelAnimationFrame(state.paintFrame);
      state.paintFrame = null;
    }
    assistantMessage.streaming = false;
    state.active = null;
    state.abortController = null;
    paintAssistant(assistantEl, assistantMessage);
    scrollToBottom();
    setRunning(false);
    updateModalAvailability();
    const touchedWorkspace =
      (Array.isArray(assistantMessage.changed) && assistantMessage.changed.length > 0) ||
      (Array.isArray(assistantMessage.tools) &&
        assistantMessage.tools.some(
          (tool) =>
            tool.status === 'done' &&
            ['write_file', 'replace_in_file', 'list_directory', 'create_directory', 'delete_file', 'move_file', 'run_command'].includes(
              tool.name,
            ),
        ));
    if (touchedWorkspace) await refreshWorkspaceTree();
    saveChat();
    updateComposerState();
    if (!state.running) els.prompt.focus();
  }
}

function stopRun() {
  if (!state.running || !state.abortController) return;
  els.sendLabel.textContent = 'Stopping…';
  els.sendBtn.disabled = true;
  state.abortController.abort();
}

/* ---------- Message actions ---------- */

function findMessage(id) {
  return state.messages.find((message) => message.id === id) || null;
}

function updateModalAvailability() {
  // Keeps modal buttons usable again after a run; nothing persistent to toggle today.
  setModalBusy(false);
}

async function refreshWorkspaceTree() {
  const wsPath = currentWorkspacePath();
  if (!wsPath) return;
  try {
    const response = await fetch('/api/workspace', { cache: 'no-store' });
    const data = await response.json().catch(() => ({}));
    if (!response.ok || (data.workspace?.path || null) !== wsPath) return;
    state.workspace = data.workspace;
    state.tree = Array.isArray(data.tree) ? data.tree : [];
    state.totalFiles = Number(data.totalFiles) || 0;
    state.treeTruncated = Boolean(data.truncated);
    state.recent = Array.isArray(data.recent) ? data.recent : state.recent;
    const index = buildIndex(state.tree);
    state.allFiles = index.allFiles;
    state.dirFiles = index.dirFiles;
    const existing = new Set(state.allFiles.map((file) => file.path));
    state.selectedFiles = new Set(
      [...state.selectedFiles].filter((filePath) => existing.has(filePath)).slice(0, MAX_SELECTED_FILES),
    );
    saveSelectedFiles();
    renderTree();
    renderChips();
    updateStatusLine();
  } catch {
    // Refreshing the file tree is best-effort.
  }
}

function currentPreviewPdf() {
  const info = state.previewPdf;
  if (!info) return null;
  const msg = findMessage(info.msgId);
  if (!msg) return null;
  const pdf = findPdf(msg, info.pdfId);
  return pdf ? { msg, pdf } : null;
}

function updatePdfModal() {
  const current = currentPreviewPdf();
  if (!current || current.pdf.discarded) {
    closePdfPreview();
    return;
  }
  const { pdf } = current;
  const status = pdf.saved
    ? 'Saved to the folder'
    : pdf.discarded
      ? 'Discarded'
      : 'Preview only — not saved yet';
  els.pdfModalNote.textContent = [pdf.path, pdf.size ? formatBytes(pdf.size) : '', status].filter(Boolean).join(' · ');
  els.pdfDownloadBtn.hidden = pdf.saved || pdf.discarded;
  els.pdfDownloadBtn.disabled = false;
  els.pdfDownloadBtn.textContent = 'Download';
  els.pdfDiscardBtn.hidden = pdf.saved || pdf.discarded;
  els.pdfDiscardBtn.disabled = false;
  els.pdfDiscardBtn.textContent = 'Discard';
}

function openPdfPreview(msg, pdf) {
  if (!pdf || pdf.discarded) return;
  state.previewPdf = { msgId: msg.id, pdfId: pdf.id };
  els.pdfModalTitle.textContent = pdf.name || pdf.path;
  const url = `/api/pdf/${encodeURIComponent(pdf.id)}`;
  els.pdfFrame.src = url;
  els.pdfOpenLink.href = url;
  els.pdfModal.hidden = false;
  updatePdfModal();
}

function closePdfPreview() {
  state.previewPdf = null;
  if (!els.pdfModal) return;
  els.pdfModal.hidden = true;
  els.pdfFrame.removeAttribute('src');
}

async function downloadPdf(msg, pdf, button) {
  if (!pdf || pdf.saved || pdf.discarded) return;
  if (button) {
    button.disabled = true;
    button.textContent = 'Saving…';
  }
  try {
    const response = await fetch(`/api/pdf/${encodeURIComponent(pdf.id)}/save`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ runId: msg.runId || undefined }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `Could not save the PDF (HTTP ${response.status}).`);
    pdf.saved = true;
    if (data.runId && !msg.runId) msg.runId = data.runId;
    if (typeof data.path === 'string' && data.path) {
      if (!Array.isArray(msg.changed)) msg.changed = [];
      if (!msg.changed.includes(data.path)) msg.changed.push(data.path);
    }
    if (!data.workspace || data.workspace === currentWorkspacePath()) await refreshWorkspaceTree();
    const root = messageRoot(msg);
    if (root) paintAssistant(root, msg);
    saveChat();
    toast(`Saved ${data.path || pdf.path} to the folder. You can undo this anytime.`);
    if (state.previewPdf?.pdfId === pdf.id) updatePdfModal();
  } catch (error) {
    const root = messageRoot(msg);
    if (root) paintAssistant(root, msg);
    if (state.previewPdf?.pdfId === pdf.id) updatePdfModal();
    toast(error.message || 'Could not save the PDF.');
  }
}

async function discardPdf(msg, pdf, button) {
  if (!pdf || pdf.saved || pdf.discarded) return;
  if (button) {
    button.disabled = true;
    button.textContent = 'Discarding…';
  }
  try {
    const response = await fetch(`/api/pdf/${encodeURIComponent(pdf.id)}/discard`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok && response.status !== 404) {
      throw new Error(data.error || `Could not discard the PDF (HTTP ${response.status}).`);
    }
    pdf.discarded = true;
    const root = messageRoot(msg);
    if (root) paintAssistant(root, msg);
    saveChat();
    toast(`Discarded ${pdf.name || pdf.path}. Nothing was saved.`);
    if (state.previewPdf?.pdfId === pdf.id) closePdfPreview();
  } catch (error) {
    const root = messageRoot(msg);
    if (root) paintAssistant(root, msg);
    if (state.previewPdf?.pdfId === pdf.id) updatePdfModal();
    toast(error.message || 'Could not discard the PDF.');
  }
}

async function undoMessage(msg, button) {
  if (state.running || !msg.runId) return;
  button.disabled = true;
  button.textContent = 'Undoing…';
  try {
    const response = await fetch('/api/undo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ runId: msg.runId }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || 'Could not undo the changes.');
    msg.undone = true;
    const restored = new Set(Array.isArray(data.files) ? data.files : []);
    if (Array.isArray(msg.pdfs)) {
      for (const pdf of msg.pdfs) {
        if (pdf.saved && restored.has(pdf.path)) pdf.saved = false;
      }
    }
    const root = messageRoot(msg) || button.closest('.msg');
    if (root) paintAssistant(root, msg);
    await refreshWorkspaceTree();
    saveChat();
    const count = restored.size;
    toast(`Restored ${count} file${count === 1 ? '' : 's'}.`);
  } catch (error) {
    button.disabled = false;
    button.textContent = 'Undo';
    toast(error.message || 'Could not undo the changes.');
  }
}

async function applyMessage(msg, button) {
  if (state.running || !msg.runId) return;
  button.disabled = true;
  button.textContent = 'Applying…';
  try {
    const response = await fetch('/api/apply', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ runId: msg.runId }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || 'Could not apply the proposed changes.');
    msg.applied = true;
    msg.changed = Array.isArray(data.files) ? data.files : (msg.proposals || []).map((item) => item.path);
    const root = button.closest('.msg');
    if (root) paintAssistant(root, msg);
    saveChat();
    const count = msg.changed.length;
    toast(`Applied changes to ${count} file${count === 1 ? '' : 's'}. You can undo this anytime.`);
  } catch (error) {
    button.disabled = false;
    button.textContent = 'Apply changes';
    toast(error.message || 'Could not apply the proposed changes.');
  }
}

/* ---------- Voice dictation ---------- */

function voiceStatusText() {
  const voice = state.voice;
  if (voice.status === 'requesting') return 'Waiting for microphone permission…';
  if (voice.status === 'recording') {
    const elapsed = (Date.now() - voice.startedAt) / 1000;
    return `Listening… ${formatDuration(elapsed)} · click the mic to stop`;
  }
  if (voice.status === 'transcribing') {
    if (!voice.ready) return 'Transcribing voice… preparing the speech model (first use only)';
    const parser = state.voiceParseEnabled && getSelectedModel();
    return parser ? 'Transcribing and cleaning up voice…' : 'Transcribing voice…';
  }
  return '';
}

function renderVoiceButton() {
  const button = els.voiceBtn;
  const icon = els.voiceIcon;
  if (!button || !icon) return;
  const voice = state.voice;
  const recording = voice.status === 'recording';
  const busy = voice.status === 'requesting' || voice.status === 'transcribing';
  button.classList.toggle('recording', recording);
  button.classList.toggle('busy', busy);
  button.setAttribute('aria-pressed', recording ? 'true' : 'false');
  icon.innerHTML = recording ? ICONS.stop : busy ? ICONS.spinner : ICONS.mic;

  let title = 'Dictate prompt (voice to text)';
  if (recording) title = 'Stop recording and transcribe';
  else if (voice.status === 'requesting') title = 'Cancel microphone request';
  else if (voice.status === 'transcribing') title = 'Cancel transcription';
  else if (!voice.checked) title = 'Checking voice input…';
  else if (!voice.supported) title = 'Microphone recording is not supported in this window';
  else if (!voice.available) title = `Voice input unavailable${voice.error ? `: ${voice.error}` : ''}`;
  else if (state.running) title = 'Wait for the current response to finish';
  button.title = title;
  button.setAttribute('aria-label', recording ? 'Stop recording' : busy ? 'Cancel voice input' : 'Dictate prompt');
  const idleBlocked = state.running || !voice.checked || !voice.supported || !voice.available;
  button.disabled = !recording && !busy && idleBlocked;
}

function resetVoice() {
  const voice = state.voice;
  clearInterval(voice.timer);
  voice.timer = null;
  clearTimeout(voice.maxTimer);
  voice.maxTimer = null;
  if (voice.stream) {
    voice.stream.getTracks().forEach((track) => track.stop());
    voice.stream = null;
  }
  voice.mediaRecorder = null;
  voice.chunks = [];
  voice.abortController = null;
  voice.status = 'idle';
  renderVoiceButton();
  updateStatusLine();
}

function cancelVoice() {
  const voice = state.voice;
  if (voice.status === 'idle') return;
  const controller = voice.abortController;
  voice.abortController = null;
  controller?.abort();
  const recorder = voice.mediaRecorder;
  voice.status = 'idle';
  voice.mediaRecorder = null;
  if (recorder && recorder.state !== 'inactive') {
    try {
      recorder.stop();
    } catch {
      // recorder already stopped
    }
  }
  resetVoice();
}

function pickAudioMimeType() {
  if (typeof MediaRecorder === 'undefined' || !MediaRecorder.isTypeSupported) return '';
  for (const type of ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4']) {
    if (MediaRecorder.isTypeSupported(type)) return type;
  }
  return '';
}

function writeAscii(view, offset, text) {
  for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
}

function encodePcm16Wav(samples, sampleRate) {
  const dataSize = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);
  writeAscii(view, 0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(view, 8, 'WAVE');
  writeAscii(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, 'data');
  view.setUint32(40, dataSize, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

async function blobToWav16k(blob) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  if (!AudioCtx || !OfflineCtx) throw new Error('This window cannot process audio recordings.');
  const arrayBuffer = await blob.arrayBuffer();
  const playback = new AudioCtx();
  let decoded;
  try {
    decoded = await playback.decodeAudioData(arrayBuffer);
  } finally {
    try {
      await playback.close?.();
    } catch {
      // already closed
    }
  }
  const targetRate = 16000;
  const frameCount = Math.max(1, Math.ceil(decoded.duration * targetRate));
  const offline = new OfflineCtx(1, frameCount, targetRate);
  const mono = offline.createBuffer(1, decoded.length, decoded.sampleRate);
  const monoData = mono.getChannelData(0);
  const channelCount = Math.max(1, decoded.numberOfChannels);
  const gain = 1 / channelCount;
  for (let channel = 0; channel < channelCount; channel += 1) {
    const channelData = decoded.getChannelData(channel);
    for (let i = 0; i < channelData.length; i += 1) monoData[i] += channelData[i] * gain;
  }
  const source = offline.createBufferSource();
  source.buffer = mono;
  source.connect(offline.destination);
  source.start(0);
  const rendered = await offline.startRendering();
  return encodePcm16Wav(rendered.getChannelData(0), targetRate);
}

function insertTranscript(text) {
  const prompt = els.prompt;
  const value = prompt.value;
  const start = prompt.selectionStart ?? value.length;
  const end = prompt.selectionEnd ?? start;
  const before = value.slice(0, start);
  const after = value.slice(end);
  let insert = text;
  if (before && !/\s$/.test(before) && !/^[.,!?;:)]/.test(insert)) insert = ` ${insert}`;
  if (after && !/^\s/.test(after) && !/[.,;:!?)]$/.test(insert)) insert = `${insert} `;

  const available = PROMPT_LIMIT - before.length - after.length;
  if (available <= 0) {
    toast(`The prompt is already at its ${PROMPT_LIMIT.toLocaleString('en-US')} character limit.`);
    return;
  }
  let truncated = false;
  if (insert.length > available) {
    insert = `${insert.slice(0, Math.max(0, available - 1)).trimEnd()}…`;
    truncated = true;
  }
  prompt.value = before + insert + after;
  const cursor = before.length + insert.length;
  try {
    prompt.setSelectionRange(cursor, cursor);
  } catch {
    // selection not supported
  }
  autoGrowPrompt();
  updateComposerState();
  prompt.focus();
  if (truncated) toast('Prompt limit reached — only part of the dictation was inserted.');
}

async function finishVoiceRecording() {
  const voice = state.voice;
  if (voice.status !== 'transcribing') return;
  const chunks = voice.chunks.slice();
  const recorder = voice.mediaRecorder;
  voice.chunks = [];
  voice.mediaRecorder = null;
  if (voice.stream) {
    voice.stream.getTracks().forEach((track) => track.stop());
    voice.stream = null;
  }
  const blob = new Blob(chunks, { type: recorder?.mimeType || chunks[0]?.type || 'audio/webm' });
  if (!blob.size) {
    resetVoice();
    toast("Didn't catch any speech — try speaking again.");
    return;
  }

  const controller = new AbortController();
  voice.abortController = controller;
  try {
    const wav = await blobToWav16k(blob);
    if (controller.signal.aborted || voice.status !== 'transcribing') return;
    const parserModel = state.voiceParseEnabled ? getSelectedModel() : null;
    const params = new URLSearchParams();
    if (parserModel) {
      params.set('parse', '1');
      params.set('model', parserModel.name);
    }
    const query = params.toString();
    const response = await fetch(`/api/voice/transcribe${query ? `?${query}` : ''}`, {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav' },
      body: wav,
      signal: controller.signal,
    });
    let data = {};
    try {
      data = await response.json();
    } catch {
      // keep empty payload
    }
    if (!response.ok) throw new Error(data?.error || `Transcription failed (HTTP ${response.status}).`);
    if (controller.signal.aborted || voice.status !== 'transcribing') return;
    const text = String(data.text || '').trim();
    voice.ready = true;
    resetVoice();
    if (!text) {
      toast("Didn't catch any speech — try speaking a little closer to the mic.");
      return;
    }
    if (parserModel && data.parseError) {
      toast(`Voice parser failed (${data.parseError}) — inserted the raw transcript.`);
    }
    insertTranscript(text);
  } catch (error) {
    if (controller.signal.aborted || error?.name === 'AbortError') return;
    resetVoice();
    let message = error?.message || 'Could not transcribe the recording.';
    if (/decode|unable to decode/i.test(message)) message = 'Could not read that recording. Please try again.';
    else if (/fetch|network/i.test(message)) message = 'Could not reach the voice service. Make sure Yantra is still running.';
    toast(message);
  }
}

function stopVoiceRecording() {
  const voice = state.voice;
  if (voice.status !== 'recording') return;
  clearInterval(voice.timer);
  voice.timer = null;
  clearTimeout(voice.maxTimer);
  voice.maxTimer = null;
  voice.status = 'transcribing';
  renderVoiceButton();
  updateStatusLine();
  const recorder = voice.mediaRecorder;
  if (!recorder || recorder.state === 'inactive') {
    finishVoiceRecording().catch(() => {});
    return;
  }
  try {
    recorder.stop();
  } catch {
    finishVoiceRecording().catch(() => {});
  }
}

async function startVoiceRecording() {
  const voice = state.voice;
  voice.error = null;
  voice.status = 'requesting';
  renderVoiceButton();
  updateStatusLine();

  // Warm the speech model while the user speaks so the first-use download overlaps.
  if (!voice.ready && !voice.warmupRequested) {
    voice.warmupRequested = true;
    fetch('/api/voice/warmup', { method: 'POST' })
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => {
        if (data?.ready) voice.ready = true;
      })
      .catch(() => {});
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: false,
    });
  } catch (error) {
    if (voice.status !== 'requesting') return;
    resetVoice();
    const name = error?.name || '';
    let message = 'Could not access the microphone. Check your system audio settings and try again.';
    if (name === 'NotAllowedError' || name === 'SecurityError') {
      message = 'Microphone access was blocked. Allow microphone access for Yantra and try again.';
    } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      message = 'No microphone was found. Connect one and try again.';
    } else if (name === 'NotReadableError' || name === 'TrackStartError') {
      message = 'The microphone is busy or unavailable. Close other apps using it and try again.';
    } else if (name === 'OverconstrainedError') {
      message = 'The microphone could not satisfy the requested audio settings.';
    }
    toast(message);
    return;
  }

  if (voice.status !== 'requesting') {
    stream.getTracks().forEach((track) => track.stop());
    return;
  }

  let recorder;
  try {
    const mimeType = pickAudioMimeType();
    recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
  } catch {
    stream.getTracks().forEach((track) => track.stop());
    resetVoice();
    toast('Could not start recording from this microphone.');
    return;
  }

  voice.stream = stream;
  voice.mediaRecorder = recorder;
  voice.chunks = [];
  voice.startedAt = Date.now();
  recorder.addEventListener('dataavailable', (event) => {
    if (event.data && event.data.size > 0) state.voice.chunks.push(event.data);
  });
  recorder.addEventListener('stop', () => {
    finishVoiceRecording().catch(() => {});
  });
  recorder.addEventListener('error', () => {
    if (state.voice.status === 'recording' || state.voice.status === 'transcribing') {
      resetVoice();
      toast('The microphone stopped unexpectedly. Try recording again.');
    }
  });
  try {
    recorder.start(250);
  } catch {
    stream.getTracks().forEach((track) => track.stop());
    resetVoice();
    toast('Could not start recording from this microphone.');
    return;
  }

  voice.status = 'recording';
  clearInterval(voice.timer);
  voice.timer = setInterval(updateStatusLine, 1000);
  clearTimeout(voice.maxTimer);
  voice.maxTimer = setTimeout(() => {
    if (state.voice.status === 'recording') {
      toast('Recording stopped at the 2 minute limit.');
      stopVoiceRecording();
    }
  }, VOICE_MAX_SECONDS * 1000);
  renderVoiceButton();
  updateStatusLine();
}

function toggleVoice() {
  const voice = state.voice;
  if (voice.status === 'recording') {
    stopVoiceRecording();
    return;
  }
  if (voice.status === 'requesting' || voice.status === 'transcribing') {
    cancelVoice();
    return;
  }
  if (state.running) return;
  if (!voice.checked) return;
  if (!voice.supported) {
    toast('Microphone recording is not supported in this window.');
    return;
  }
  if (!voice.available) {
    toast(`Voice input is unavailable${voice.error ? `: ${voice.error}` : '.'}`);
    return;
  }
  startVoiceRecording();
}

async function loadVoiceStatus() {
  const voice = state.voice;
  voice.supported = Boolean(navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== 'undefined');
  try {
    const response = await fetch('/api/voice/status', { cache: 'no-store' });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data?.error || `Voice status failed (HTTP ${response.status}).`);
    voice.available = Boolean(data.available);
    voice.ready = Boolean(data.ready);
    voice.model = data.model || '';
    voice.error = data.error || null;
  } catch (error) {
    voice.available = false;
    voice.error = error?.message || 'Could not reach the voice service.';
  }
  voice.checked = true;
  renderVoiceButton();
  if (!voice.available) console.warn('[yantra] voice input unavailable:', voice.error || 'unknown error');
}

/* ---------- Composer & status ---------- */

function autoGrowPrompt() {
  const input = els.prompt;
  input.style.height = 'auto';
  const next = Math.min(180, Math.max(28, input.scrollHeight));
  input.style.height = `${next}px`;
  input.style.overflowY = input.scrollHeight > 180 ? 'auto' : 'hidden';
}

function updateComposerState() {
  if (!els.sendBtn) return;
  if (state.running) {
    els.sendBtn.disabled = false;
    els.sendBtn.classList.add('stop');
    els.sendBtn.title = 'Stop';
    els.sendBtn.setAttribute('aria-label', 'Stop run');
    els.sendLabel.textContent = 'Stop';
    els.sendIcon.innerHTML = ICONS.stop;
    return;
  }
  els.sendBtn.classList.remove('stop');
  els.sendLabel.textContent = 'Run';
  els.sendIcon.innerHTML = ICONS.arrowUp;
  const hasModel = Boolean(getSelectedModel());
  const hasPrompt = Boolean(els.prompt.value.trim());
  els.sendBtn.disabled = !hasModel || !hasPrompt;
  els.sendBtn.title = hasModel ? 'Run (Enter)' : 'Select a model first';
  els.sendBtn.setAttribute('aria-label', 'Run');
  els.clearFilesBtn.disabled = !state.selectedFiles.size;
}

function updateStatusLine() {
  if (!els.statusLine) return;
  if (state.voice.status !== 'idle') {
    const text = voiceStatusText();
    els.statusLine.textContent = text;
    els.statusLine.title = text;
    return;
  }
  const model = getSelectedModel();
  if (state.running) {
    const elapsed = (Date.now() - state.runStartedAt) / 1000;
    const bits = [model?.name || state.selectedModel || 'Model', `${capitalize(state.effort)} effort`];
    if (state.selectedFiles.size) bits.push(`${state.selectedFiles.size} file${state.selectedFiles.size === 1 ? '' : 's'}`);
    bits.push(`running ${formatDuration(elapsed)}`);
    els.statusLine.textContent = bits.join(' · ');
    els.statusLine.title = bits.join(' · ');
    return;
  }
  const bits = [];
  if (model) {
    bits.push(model.name);
    bits.push(`${capitalize(state.effort)} effort`);
    bits.push(model.capabilities?.includes('tools') ? 'can edit files' : 'chat only');
    if (state.webEnabled && model.capabilities?.includes('tools')) bits.push('web search');
    if (state.terminalEnabled && model.capabilities?.includes('tools')) bits.push('terminal');
    if (state.selectedFiles.size) bits.push(`${state.selectedFiles.size} file${state.selectedFiles.size === 1 ? '' : 's'}`);
  } else if (state.modelsError) {
    bits.push('Ollama is offline');
  } else if (!state.models.length) {
    bits.push('No models installed');
  } else {
    bits.push('Select a model');
  }
  els.statusLine.textContent = bits.join(' · ');
  els.statusLine.title = bits.join(' · ');
}

function newChat() {
  if (state.running) return;
  if (state.voice.status !== 'idle') cancelVoice();
  if (!state.messages.length) {
    els.prompt.focus();
    return;
  }
  if (!els.pdfModal.hidden) closePdfPreview();
  state.messages = [];
  saveChat();
  renderMessages();
  updateComposerState();
  els.prompt.focus();
}

function exportChat() {
  if (!state.messages.length) return;
  const workspacePath = currentWorkspacePath();
  const lines = ['# Yantra chat', ''];
  if (workspacePath) lines.push(`Workspace: \`${workspacePath}\``, '');
  lines.push(`Exported: ${new Date().toISOString()}`, '');
  for (const message of state.messages) {
    if (message.role === 'user') {
      lines.push('## You', '', message.content || '', '');
      continue;
    }
    const meta = [message.model, message.effort ? `${capitalize(message.effort)} effort` : ''].filter(Boolean).join(', ');
    lines.push(`## Yantra${meta ? ` (${meta})` : ''}`, '');
    if (Array.isArray(message.tools) && message.tools.length) {
      const toolLines = message.tools
        .map((tool) => `- ${tool.name}${tool.path ? ` \`${tool.path}\`` : ''}${tool.status === 'error' ? ' (failed)' : ''}`)
        .join('\n');
      lines.push('<details><summary>Tools</summary>', '', toolLines, '', '</details>', '');
    }
    const content = typeof message.content === 'string' ? message.content.trim() : '';
    lines.push(content || (message.error ? `Error: ${message.error}` : message.stopped ? 'Stopped.' : '(no reply)'), '');
    if (Array.isArray(message.changed) && message.changed.length) {
      lines.push('Changed files:', ...message.changed.map((item) => `- \`${item}\``), '');
    }
  }
  const markdown = lines.join('\n');
  const blob = new Blob([markdown], { type: 'text/markdown;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  const stamp = new Date().toISOString().replace(/[-:]/g, '').slice(0, 13);
  link.href = url;
  link.download = `yantra-chat-${stamp}.md`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function copyMessageText(msg, button) {
  const text = typeof msg.content === 'string' ? msg.content.trim() : '';
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = 'Copied';
  } catch {
    const area = document.createElement('textarea');
    area.value = text;
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.append(area);
    area.select();
    let ok = false;
    try {
      ok = document.execCommand('copy');
    } catch {
      ok = false;
    }
    area.remove();
    button.textContent = ok ? 'Copied' : 'Copy failed';
  }
  setTimeout(() => {
    if (button.isConnected) button.textContent = 'Copy';
  }, 1400);
}

function openPullModal() {
  if (state.running) return;
  els.pullModal.hidden = false;
  els.pullError.hidden = true;
  els.pullError.textContent = '';
  els.pullProgress.hidden = true;
  els.pullModelInput.value = '';
  els.pullModelInput.disabled = false;
  els.pullSubmitBtn.disabled = false;
  els.pullSubmitBtn.textContent = 'Pull';
  setTimeout(() => els.pullModelInput.focus(), 0);
}

function closePullModal() {
  if (state.pulling) {
    state.pullAbort?.abort();
    state.pulling = false;
    state.pullAbort = null;
  }
  if (!els.pullModal) return;
  els.pullModal.hidden = true;
}

function setPullError(message) {
  if (!els.pullError) return;
  els.pullError.textContent = message || '';
  els.pullError.hidden = !message;
}

async function submitPull() {
  if (state.pulling || state.running) return;
  const model = els.pullModelInput.value.trim();
  if (!model) {
    setPullError('Enter a model name to pull.');
    els.pullModelInput.focus();
    return;
  }
  if (/\s/.test(model)) {
    setPullError('Model names cannot contain spaces.');
    els.pullModelInput.focus();
    return;
  }
  setPullError('');
  state.pulling = true;
  state.pullAbort = new AbortController();
  els.pullModelInput.disabled = true;
  els.pullSubmitBtn.disabled = true;
  els.pullSubmitBtn.textContent = 'Pulling…';
  els.pullProgress.hidden = false;
  els.pullProgressBar.classList.add('indeterminate');
  els.pullProgressBar.style.width = '';
  els.pullStatus.textContent = `Starting pull for ${model}…`;

  let finished = false;
  try {
    const response = await fetch('/api/models/pull', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model }),
      signal: state.pullAbort.signal,
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error || `Pull failed (HTTP ${response.status}).`);
    }
    if (!response.body) throw new Error('The browser did not receive a pull stream.');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    const handle = (line) => {
      if (!line) return;
      let event;
      try {
        event = JSON.parse(line);
      } catch {
        return;
      }
      if (event.type === 'error') throw new Error(event.message || 'Ollama could not pull that model.');
      if (event.type === 'done') {
        finished = true;
        return;
      }
      if (event.type !== 'progress') return;
      const status = event.status || 'Pulling';
      const completed = Number(event.completed) || 0;
      const total = Number(event.total) || 0;
      if (total > 0) {
        const percent = Math.max(0, Math.min(100, Math.round((completed / total) * 100)));
        els.pullProgressBar.classList.remove('indeterminate');
        els.pullProgressBar.style.width = `${percent}%`;
        els.pullStatus.textContent = `${status} · ${formatBytes(completed)} / ${formatBytes(total)} (${percent}%)`;
      } else {
        els.pullProgressBar.classList.add('indeterminate');
        els.pullProgressBar.style.width = '';
        els.pullStatus.textContent = status;
      }
    };
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline;
      while ((newline = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, newline).trim();
        buffer = buffer.slice(newline + 1);
        handle(line);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) handle(buffer.trim());
    if (!finished) throw new Error('The pull ended unexpectedly.');
    await loadModels({ refresh: true });
    if (state.models.some((item) => item.name === model)) {
      state.selectedModel = model;
      storageSet(MODEL_KEY, model);
      renderModels();
      updateComposerState();
      updateStatusLine();
    }
    state.pulling = false;
    state.pullAbort = null;
    closePullModal();
    toast(`Pulled ${model}.`);
  } catch (error) {
    if (error?.name === 'AbortError') {
      toast('Model pull cancelled.');
    } else {
      setPullError(error?.message || 'Could not pull that model.');
      els.pullProgress.hidden = true;
    }
  } finally {
    state.pulling = false;
    state.pullAbort = null;
    if (els.pullModal && !els.pullModal.hidden) {
      els.pullModelInput.disabled = false;
      els.pullSubmitBtn.disabled = false;
      els.pullSubmitBtn.textContent = 'Pull';
    } else {
      els.pullModelInput.disabled = false;
      els.pullSubmitBtn.disabled = false;
      els.pullSubmitBtn.textContent = 'Pull';
    }
  }
}

/* ---------- Wire up ---------- */

function initDesktopChrome() {
  const desktop = window.yantraDesktop;
  if (!desktop?.isDesktop) {
    els.windowControls.hidden = true;
    return;
  }
  els.windowControls.hidden = false;

  const applyMaximized = (maximized) => {
    els.winMaxBtn.innerHTML = maximized ? ICONS.restore : ICONS.maximize;
    els.winMaxBtn.title = maximized ? 'Restore' : 'Maximize';
    els.winMaxBtn.setAttribute('aria-label', maximized ? 'Restore window' : 'Maximize window');
  };

  els.winMinBtn.addEventListener('click', () => desktop.minimize());
  els.winMaxBtn.addEventListener('click', () => desktop.toggleMaximize());
  els.winCloseBtn.addEventListener('click', () => desktop.close());
  applyMaximized(Boolean(desktop.isMaximized?.()));
  desktop.onMaximizedChange?.(applyMaximized);

  document.querySelector('.topbar')?.addEventListener('dblclick', (event) => {
    if (event.target.closest('button, input')) return;
    desktop.toggleMaximize();
  });
}

function bindEvents() {
  initDesktopChrome();

  els.modelList.addEventListener('click', (event) => {
    const retry = event.target.closest('[data-action="retry-models"]');
    if (retry) {
      loadModels({ refresh: true });
      return;
    }
    const button = event.target.closest('.model-item');
    if (!button || button.disabled || state.running) return;
    state.selectedModel = button.dataset.model;
    storageSet(MODEL_KEY, state.selectedModel);
    renderModels();
    updateComposerState();
    updateStatusLine();
  });

  els.refreshModelsBtn.addEventListener('click', () => {
    if (state.running) return;
    loadModels({ refresh: true });
  });

  els.effortControl.addEventListener('click', (event) => {
    const button = event.target.closest('button[data-effort]');
    if (!button || button.disabled || state.running) return;
    const effort = button.dataset.effort;
    if (!EFFORT_INFO[effort]) return;
    state.effort = effort;
    storageSet(EFFORT_KEY, effort);
    renderEffort();
    updateStatusLine();
  });

  els.contextSelect.addEventListener('change', () => {
    if (state.running) return;
    state.context = CONTEXT_VALUES.has(els.contextSelect.value) ? els.contextSelect.value : 'auto';
    storageSet(CONTEXT_KEY, state.context);
    renderContext();
  });

  els.workspaceBtn.addEventListener('click', openWorkspaceModal);
  els.wsOpenBtn.addEventListener('click', () => submitWorkspacePath());
  els.wsBrowseBtn.addEventListener('click', browseWorkspace);
  els.wsPathInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      submitWorkspacePath();
    }
  });
  els.workspaceModal.addEventListener('click', (event) => {
    if (event.target.closest('[data-close-modal]')) closeWorkspaceModal();
  });
  els.pdfModal.addEventListener('click', (event) => {
    if (event.target.closest('[data-close-pdf]')) closePdfPreview();
  });
  els.pdfDownloadBtn.addEventListener('click', () => {
    const current = currentPreviewPdf();
    if (current && !current.pdf.saved && !current.pdf.discarded) {
      downloadPdf(current.msg, current.pdf, els.pdfDownloadBtn);
    }
  });
  els.pdfDiscardBtn.addEventListener('click', () => {
    const current = currentPreviewPdf();
    if (current && !current.pdf.saved && !current.pdf.discarded) {
      discardPdf(current.msg, current.pdf, els.pdfDiscardBtn);
    }
  });
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    if (state.voice.status !== 'idle') {
      cancelVoice();
      return;
    }
    if (!els.pdfModal.hidden) closePdfPreview();
    else if (!els.pullModal.hidden) closePullModal();
    else if (!els.workspaceModal.hidden) closeWorkspaceModal();
  });

  els.fileSearch.addEventListener('input', () => {
    state.searchQuery = els.fileSearch.value;
    renderTree();
  });
  els.fileSearch.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && els.fileSearch.value) {
      els.fileSearch.value = '';
      state.searchQuery = '';
      renderTree();
    }
  });
  els.clearFilesBtn.addEventListener('click', clearSelectedFiles);

  els.fileTree.addEventListener('click', (event) => {
    if (state.running) return;
    if (event.target.closest('input[type="checkbox"]')) return;
    const openWorkspace = event.target.closest('[data-action="open-workspace"]');
    if (openWorkspace) {
      openWorkspaceModal();
      return;
    }
    const toggle = event.target.closest('[data-action="toggle-dir"]');
    const dirRow = event.target.closest('.tree-row.dir');
    let dirPath = toggle?.dataset.path || null;
    if (!dirPath && dirRow) {
      dirPath = dirRow.closest('.tree-dir')?.querySelector('[data-action="toggle-dir"]')?.dataset.path || null;
    }
    if (!dirPath) return;
    if (state.expandedDirs.has(dirPath)) state.expandedDirs.delete(dirPath);
    else state.expandedDirs.add(dirPath);
    renderTree();
  });

  els.fileTree.addEventListener('change', (event) => {
    const input = event.target.closest('input[type="checkbox"]');
    if (!input) return;
    if (input.dataset.action === 'toggle-file') setFileSelected(input.dataset.path, input.checked);
    else if (input.dataset.action === 'toggle-dir-check') setDirSelected(input.dataset.path, input.checked);
  });

  els.selectedChips.addEventListener('click', (event) => {
    const button = event.target.closest('[data-action="unselect-file"]');
    if (!button || button.disabled) return;
    setFileSelected(button.dataset.path, false);
  });

  els.messages.addEventListener('click', (event) => {
    const button = event.target.closest('button[data-action]');
    if (!button) return;
    const root = button.closest('.msg');
    const msg = root ? findMessage(root.dataset.id) : null;
    if (!msg) return;
    if (button.dataset.action === 'undo') undoMessage(msg, button);
    else if (button.dataset.action === 'apply') applyMessage(msg, button);
    else if (button.dataset.action === 'copy') copyMessageText(msg, button);
    else if (button.dataset.action === 'view-pdf') openPdfPreview(msg, findPdf(msg, button.dataset.pdfId));
    else if (button.dataset.action === 'review-pdf') sendMessage(button.dataset.pdfId);
    else if (button.dataset.action === 'download-pdf') downloadPdf(msg, findPdf(msg, button.dataset.pdfId), button);
    else if (button.dataset.action === 'discard-pdf') discardPdf(msg, findPdf(msg, button.dataset.pdfId), button);
  });

  els.chatScroll.addEventListener('scroll', () => {
    state.stick = isNearBottom();
  });

  els.newChatBtn.addEventListener('click', newChat);
  els.exportChatBtn.addEventListener('click', exportChat);
  els.welcome.addEventListener('click', (event) => {
    const button = event.target.closest('button[data-prompt]');
    if (!button || state.running) return;
    els.prompt.value = button.dataset.prompt || '';
    autoGrowPrompt();
    updateComposerState();
    els.prompt.focus();
  });

  els.pullModelBtn.addEventListener('click', openPullModal);
  els.pullModal.addEventListener('click', (event) => {
    if (event.target.closest('[data-close-pull]')) closePullModal();
    const example = event.target.closest('button[data-model]');
    if (example) {
      els.pullModelInput.value = example.dataset.model || '';
      els.pullModelInput.focus();
    }
  });
  els.pullSubmitBtn.addEventListener('click', submitPull);
  els.pullModelInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      submitPull();
    }
  });

  els.prompt.addEventListener('input', () => {
    autoGrowPrompt();
    updateComposerState();
  });
  els.prompt.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault();
      if (!state.running) sendMessage();
    }
  });

  els.sendBtn.addEventListener('click', () => {
    if (state.running) stopRun();
    else sendMessage();
  });

  els.voiceBtn.addEventListener('click', toggleVoice);

  els.terminalToggle.addEventListener('change', () => {
    state.terminalEnabled = els.terminalToggle.checked;
    storageSet(TERMINAL_KEY, state.terminalEnabled ? '1' : '0');
    updateStatusLine();
  });
  els.webToggle.addEventListener('change', () => {
    state.webEnabled = els.webToggle.checked;
    storageSet(WEB_KEY, state.webEnabled ? '1' : '0');
    updateStatusLine();
  });
  els.voiceParseToggle.addEventListener('change', () => {
    state.voiceParseEnabled = els.voiceParseToggle.checked;
    storageSet(VOICE_PARSE_KEY, state.voiceParseEnabled ? '1' : '0');
    updateStatusLine();
  });
}

function cacheEls() {
  const ids = [
    'app', 'workspaceBtn', 'workspaceLabel', 'connStatus', 'connText', 'refreshModelsBtn', 'pullModelBtn', 'exportChatBtn', 'newChatBtn',
    'modelList', 'effortControl', 'effortHint', 'contextSelect', 'contextHint', 'terminalToggle', 'webToggle', 'voiceParseToggle', 'fileSearch', 'clearFilesBtn', 'fileTree', 'fileSelectionCount',
    'chatScroll', 'welcome', 'messages', 'selectedChips', 'prompt', 'voiceBtn', 'voiceIcon', 'sendBtn', 'sendLabel',
    'sendIcon', 'statusLine',
    'workspaceModal', 'wsPathInput', 'wsBrowseBtn', 'wsOpenBtn', 'wsError', 'wsRecent', 'wsRecentWrap',
    'pdfModal', 'pdfModalTitle', 'pdfFrame', 'pdfModalNote', 'pdfOpenLink', 'pdfDownloadBtn', 'pdfDiscardBtn',
    'pullModal', 'pullModelInput', 'pullSubmitBtn', 'pullProgress', 'pullProgressBar', 'pullStatus', 'pullError', 'pullCancelBtn',
    'toast', 'windowControls', 'winMinBtn', 'winMaxBtn', 'winCloseBtn',
  ];
  for (const id of ids) els[id] = document.getElementById(id);
}

function init() {
  cacheEls();
  bindEvents();
  els.terminalToggle.checked = state.terminalEnabled;
  els.webToggle.checked = state.webEnabled;
  els.voiceParseToggle.checked = state.voiceParseEnabled;
  renderEffort();
  renderContext();
  renderChips();
  updateComposerState();
  updateExportButton();
  renderVoiceButton();
  updateWorkspaceLabel();
  updateConnStatus();
  updateStatusLine();
  autoGrowPrompt();
  loadModels();
  loadWorkspace();
  loadVoiceStatus();
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
else init();
