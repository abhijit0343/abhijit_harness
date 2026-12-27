import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { createYantraServer } from '../src/app.js';
import { findBrowser } from '../src/pdf.js';
import { VoiceError } from '../src/voice.js';
import { createDraft, deleteDraft } from '../src/pdfs.js';
import { fakeModel, replyChunks, sendJson, sendNdjson, startFakeOllama } from './helpers/fake-ollama.js';

const pdfBrowser = await findBrowser().catch(() => null);

const MODELS = [
  fakeModel({ name: 'fake-tools:latest', capabilities: ['completion', 'tools'] }),
  fakeModel({ name: 'fake-chat:latest', capabilities: ['completion', 'thinking'], parameterSize: '7B' }),
];

async function startApp({ chat, models = MODELS, voice } = {}) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'yantra-app-'));
  const ws = path.join(root, 'workspace');
  const appHome = path.join(root, 'home');
  await fs.mkdir(path.join(ws, 'sub'), { recursive: true });
  await fs.mkdir(appHome, { recursive: true });
  await fs.writeFile(path.join(ws, 'a.txt'), 'alpha\n');
  await fs.writeFile(path.join(ws, 'b.txt'), 'beta\n');
  await fs.writeFile(path.join(ws, 'sub', 'c.txt'), 'gamma\n');
  const realWs = await fs.realpath(ws);
  await fs.writeFile(path.join(appHome, 'config.json'), JSON.stringify({ workspace: realWs, recent: [realWs] }));

  const ollama = await startFakeOllama({ models, chat });
  const app = await createYantraServer({ env: {}, appHome, ollamaUrl: ollama.url, ...(voice ? { voice } : {}) });
  await new Promise((resolve, reject) => {
    app.server.once('error', reject);
    app.server.listen(0, '127.0.0.1', resolve);
  });
  const base = `http://127.0.0.1:${app.server.address().port}`;

  return {
    root,
    ws: realWs,
    appHome,
    fake: ollama,
    app,
    base,
    async cleanup() {
      app.server.closeAllConnections?.();
      await new Promise((resolve) => app.server.close(() => resolve()));
      await ollama.close();
      await fs.rm(root, { recursive: true, force: true });
    },
  };
}

async function request(base, pathname, { method = 'GET', body, rawBody, headers = {} } = {}) {
  const init = { method, headers: { ...headers } };
  if (rawBody !== undefined) {
    init.body = rawBody;
    init.headers['Content-Type'] ??= 'application/json';
  } else if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers['Content-Type'] ??= 'application/json';
  }
  const response = await fetch(base + pathname, init);
  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  return { status: response.status, headers: response.headers, text, data };
}

function parseNdjson(text) {
  return text
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line));
}

test('HTTP API: static files, status, models and the initial workspace', async () => {
  const ctx = await startApp();
  try {
    const home = await request(ctx.base, '/');
    assert.equal(home.status, 200);
    assert.match(home.headers.get('content-type'), /text\/html/);
    assert.match(home.text, /<title>Yantra<\/title>/);
    assert.match(home.text, /id="modelList"/);

    const js = await request(ctx.base, '/app.js');
    assert.equal(js.status, 200);
    assert.match(js.headers.get('content-type'), /javascript/);
    const css = await request(ctx.base, '/style.css');
    assert.equal(css.status, 200);
    assert.match(css.headers.get('content-type'), /text\/css/);
    const icon = await request(ctx.base, '/icon.svg');
    assert.equal(icon.status, 200);
    assert.match(icon.headers.get('content-type'), /image\/svg\+xml/);
    assert.equal((await request(ctx.base, '/favicon.ico')).status, 200);

    const missing = await request(ctx.base, '/does-not-exist');
    assert.equal(missing.status, 404);
    assert.equal(missing.headers.get('content-type'), 'text/plain; charset=utf-8');

    const apiMissing = await request(ctx.base, '/api/nope');
    assert.equal(apiMissing.status, 404);
    assert.deepEqual(apiMissing.data, { error: 'Not found.' });

    const status = await request(ctx.base, '/api/status');
    assert.equal(status.status, 200);
    assert.deepEqual(status.data, {
      ok: true,
      name: 'Yantra',
      version: '1.0.0',
      ollamaUrl: ctx.fake.url,
      workspace: { path: ctx.ws, name: 'workspace' },
    });

    const models = await request(ctx.base, '/api/models');
    assert.equal(models.status, 200);
    assert.equal(models.data.count, 2);
    assert.equal(models.data.ollamaUrl, ctx.fake.url);
    assert.equal(models.data.explicit, true);
    assert.deepEqual(
      models.data.models.map((model) => [model.name, model.capabilities, model.contextLength, model.cloud]),
      [
        ['fake-tools:latest', ['completion', 'tools'], 8192, false],
        ['fake-chat:latest', ['completion', 'thinking'], 8192, false],
      ],
    );

    const ws = await request(ctx.base, '/api/workspace');
    assert.equal(ws.status, 200);
    assert.equal(ws.data.workspace.path, ctx.ws);
    assert.equal(ws.data.totalFiles, 3);
    assert.equal(ws.data.truncated, false);
    const flat = JSON.stringify(ws.data.tree);
    assert.match(flat, /"path":"a\.txt"/);
    assert.match(flat, /"path":"sub\/c\.txt"/);
    assert.ok(ws.data.recent.includes(ctx.ws));
  } finally {
    await ctx.cleanup();
  }
});

test('HTTP API: workspace validation, switching and picker fallback', async () => {
  const ctx = await startApp();
  try {
    const empty = await request(ctx.base, '/api/workspace', { method: 'POST', body: { path: '  ' } });
    assert.equal(empty.status, 400);
    assert.deepEqual(empty.data, { error: 'Enter a folder path.' });

    const missing = await request(ctx.base, '/api/workspace', {
      method: 'POST',
      body: { path: path.join(ctx.root, 'nope') },
    });
    assert.equal(missing.status, 400);
    assert.match(missing.data.error, /Folder not found/);

    const file = await request(ctx.base, '/api/workspace', {
      method: 'POST',
      body: { path: path.join(ctx.ws, 'a.txt') },
    });
    assert.equal(file.status, 400);
    assert.match(file.data.error, /Not a folder/);

    const other = path.join(ctx.root, 'other');
    await fs.mkdir(path.join(other, 'nested'), { recursive: true });
    await fs.writeFile(path.join(other, 'nested', 'one.txt'), '1\n');
    const otherReal = await fs.realpath(other);
    const switched = await request(ctx.base, '/api/workspace', { method: 'POST', body: { path: other } });
    assert.equal(switched.status, 200);
    assert.deepEqual(switched.data.workspace, { path: otherReal, name: 'other' });
    assert.equal(switched.data.totalFiles, 1);
    assert.deepEqual(switched.data.recent.slice(0, 2), [otherReal, ctx.ws]);

    const status = await request(ctx.base, '/api/status');
    assert.equal(status.data.workspace.path, otherReal);

    const picked = await request(ctx.base, '/api/workspace/pick', { method: 'POST' });
    assert.equal(picked.status, 501);
    assert.equal(picked.data.code, 'PICKER_UNAVAILABLE');
    assert.match(picked.data.error, /Folder picker is not available/);

    const malformed = await request(ctx.base, '/api/workspace', { method: 'POST', rawBody: '{bad json' });
    assert.equal(malformed.status, 400);
    assert.equal(malformed.data.error, 'Request body is not valid JSON.');
  } finally {
    await ctx.cleanup();
  }
});

test('HTTP API: /api/chat streams tool events, edits a file, and /api/undo restores it', async () => {
  const ctx = await startApp({
    chat: (body, res, index) => {
      if (index === 0) {
        sendNdjson(res, [
          {
            message: {
              role: 'assistant',
              content: '',
              tool_calls: [
                {
                  function: {
                    name: 'replace_in_file',
                    arguments: { path: 'a.txt', old_text: 'alpha', new_text: 'ALPHA' },
                  },
                },
              ],
            },
            done: false,
          },
          { done: true, prompt_eval_count: 30, eval_count: 7, total_duration: 2_000_000 },
        ]);
      } else {
        sendNdjson(res, replyChunks('Changed **alpha** to ALPHA in `a.txt`.', { usage: { prompt: 45, eval: 11, durationMs: 9 } }));
      }
    },
  });

  try {
    const chat = await request(ctx.base, '/api/chat', {
      method: 'POST',
      body: {
        model: 'fake-tools:latest',
        effort: 'low',
        files: ['a.txt'],
        prompt: 'Make alpha uppercase in a.txt',
        history: [],
      },
    });
    assert.equal(chat.status, 200);
    assert.match(chat.headers.get('content-type'), /application\/x-ndjson/);

    const events = parseNdjson(chat.text);
    assert.deepEqual(
      events.map((event) => event.type),
      ['start', 'tool_start', 'tool_end', 'content', 'done'],
    );
    const runId = events[0].runId;
    assert.match(runId, /^[0-9a-f-]{36}$/);
    assert.deepEqual(events[0], {
      type: 'start',
      runId,
      model: 'fake-tools:latest',
      effort: 'low',
      startedAt: events[0].startedAt,
    });
    assert.equal(Number.isNaN(Date.parse(events[0].startedAt)), false);
    assert.deepEqual(events[1], {
      type: 'tool_start',
      id: 'call_0_0',
      name: 'replace_in_file',
      args: { path: 'a.txt', old_text: 'alpha', new_text: 'ALPHA' },
    });
    assert.deepEqual(events[2], {
      type: 'tool_end',
      id: 'call_0_0',
      name: 'replace_in_file',
      ok: true,
      summary: 'Replaced 1 occurrence in a.txt',
    });
    assert.deepEqual(events[3], { type: 'content', delta: 'Changed **alpha** to ALPHA in `a.txt`.' });
    assert.equal(events[4].type, 'done');
    assert.equal(events[4].runId, runId);
    assert.deepEqual(events[4].changed, ['a.txt']);
    assert.deepEqual(events[4].proposals, []);
    assert.deepEqual(events[4].usage, { promptTokens: 45, outputTokens: 11, totalDurationMs: 9 });
    assert.equal(events[4].steps, 2);
    assert.equal(typeof events[4].durationMs, 'number');

    assert.equal(await fs.readFile(path.join(ctx.ws, 'a.txt'), 'utf8'), 'ALPHA\n');

    const missing = await request(ctx.base, '/api/undo', { method: 'POST', body: {} });
    assert.equal(missing.status, 400);
    assert.deepEqual(missing.data, { error: 'Missing runId.' });

    const bad = await request(ctx.base, '/api/undo', { method: 'POST', body: { runId: 'bogus' } });
    assert.equal(bad.status, 404);
    assert.match(bad.data.error, /No saved changes were found/);

    const undo = await request(ctx.base, '/api/undo', { method: 'POST', body: { runId } });
    assert.equal(undo.status, 200);
    assert.deepEqual(undo.data, { ok: true, files: ['a.txt'] });
    assert.equal(await fs.readFile(path.join(ctx.ws, 'a.txt'), 'utf8'), 'alpha\n');

    const again = await request(ctx.base, '/api/undo', { method: 'POST', body: { runId } });
    assert.equal(again.status, 409);
    assert.match(again.data.error, /already .*undone/);

    const apply = await request(ctx.base, '/api/apply', { method: 'POST', body: { runId } });
    assert.equal(apply.status, 400);
    assert.match(apply.data.error, /no proposed changes/);
  } finally {
    await ctx.cleanup();
  }
});

test('HTTP API: chat-only proposals can be applied and undone, and history is forwarded', async () => {
  const ctx = await startApp({
    chat: (body, res) => {
      sendNdjson(
        res,
        replyChunks('Here is the change.\n<file path="b.txt">\nbeta proposed\n</file>\nDone.', {
          thinking: 'Planning the rewrite.',
        }),
      );
    },
  });

  try {
    const chat = await request(ctx.base, '/api/chat', {
      method: 'POST',
      body: {
        model: 'fake-chat:latest',
        effort: 'urgent', // unknown values fall back to medium
        files: ['b.txt'],
        prompt: 'Rewrite b.txt',
        history: [
          { role: 'user', content: 'Hello' },
          { role: 'assistant', content: 'Hi there' },
          { role: 'system', content: 'should be dropped' },
          { role: 'assistant', content: 123 },
        ],
      },
    });
    assert.equal(chat.status, 200);
    const events = parseNdjson(chat.text);
    const runId = events[0].runId;
    assert.equal(events[0].effort, 'medium');
    assert.deepEqual(
      events.map((event) => event.type),
      ['start', 'thinking', 'content', 'proposal', 'done'],
    );
    assert.deepEqual(events[1], { type: 'thinking', delta: 'Planning the rewrite.' });
    assert.match(events[2].delta, /<file path="b\.txt">/);
    assert.deepEqual(events[3], {
      type: 'proposal',
      runId,
      files: [{ path: 'b.txt', lines: 1, chars: 13 }],
    });
    assert.deepEqual(events[4].proposals, [{ path: 'b.txt', lines: 1, chars: 13 }]);
    assert.deepEqual(events[4].changed, []);

    assert.equal(ctx.fake.requests.length, 1);
    const payload = ctx.fake.requests[0];
    assert.equal(payload.think, true);
    assert.equal(payload.tools, undefined);
    assert.deepEqual(payload.messages.map((message) => message.role), ['system', 'user', 'assistant', 'user']);
    assert.deepEqual(payload.messages.slice(1), [
      { role: 'user', content: 'Hello' },
      { role: 'assistant', content: 'Hi there' },
      { role: 'user', content: 'Rewrite b.txt' },
    ]);
    assert.match(payload.messages[0].content, /<attached_files>/);

    assert.equal(await fs.readFile(path.join(ctx.ws, 'b.txt'), 'utf8'), 'beta\n');

    const applied = await request(ctx.base, '/api/apply', { method: 'POST', body: { runId } });
    assert.equal(applied.status, 200);
    assert.deepEqual(applied.data, { ok: true, files: ['b.txt'] });
    assert.equal(await fs.readFile(path.join(ctx.ws, 'b.txt'), 'utf8'), 'beta proposed');

    const twice = await request(ctx.base, '/api/apply', { method: 'POST', body: { runId } });
    assert.equal(twice.status, 400);
    assert.match(twice.data.error, /already .*applied/);

    const undone = await request(ctx.base, '/api/undo', { method: 'POST', body: { runId } });
    assert.equal(undone.status, 200);
    assert.deepEqual(undone.data, { ok: true, files: ['b.txt'] });
    assert.equal(await fs.readFile(path.join(ctx.ws, 'b.txt'), 'utf8'), 'beta\n');
  } finally {
    await ctx.cleanup();
  }
});

test('HTTP API: chat validation and Ollama errors are reported cleanly', async () => {
  const ctx = await startApp({
    chat: (body, res) => {
      if (body.messages.at(-1).content.includes('TRIGGER_402')) {
        sendJson(res, 402, { error: 'Add usage credits to your Ollama account to use this cloud model.' });
        return;
      }
      sendNdjson(res, replyChunks('noop'));
    },
  });

  try {
    const noModel = await request(ctx.base, '/api/chat', { method: 'POST', body: { prompt: 'hi' } });
    assert.equal(noModel.status, 400);
    assert.equal(noModel.data.error, 'Select a model first.');

    const noPrompt = await request(ctx.base, '/api/chat', {
      method: 'POST',
      body: { model: 'fake-chat:latest', prompt: '   ' },
    });
    assert.equal(noPrompt.status, 400);
    assert.equal(noPrompt.data.error, 'Type a prompt first.');

    const tooLong = await request(ctx.base, '/api/chat', {
      method: 'POST',
      body: { model: 'fake-chat:latest', prompt: 'x'.repeat(20001) },
    });
    assert.equal(tooLong.status, 413);
    assert.match(tooLong.data.error, /prompt is too long/);

    const unknown = await request(ctx.base, '/api/chat', {
      method: 'POST',
      body: { model: 'not-installed:latest', prompt: 'hi' },
    });
    assert.equal(unknown.status, 400);
    assert.match(unknown.data.error, /not available in Ollama/);

    const notObject = await request(ctx.base, '/api/chat', { method: 'POST', rawBody: '[]' });
    assert.equal(notObject.status, 400);
    assert.equal(notObject.data.error, 'Request body must be a JSON object.');

    const failed = await request(ctx.base, '/api/chat', {
      method: 'POST',
      body: { model: 'fake-chat:latest', effort: 'low', files: [], prompt: 'TRIGGER_402', history: [] },
    });
    assert.equal(failed.status, 200);
    assert.match(failed.headers.get('content-type'), /application\/x-ndjson/);
    const events = parseNdjson(failed.text);
    assert.deepEqual(
      events.map((event) => event.type),
      ['start', 'error'],
    );
    assert.equal(events[1].runId, events[0].runId);
    assert.equal(events[1].message, 'Add usage credits to your Ollama account to use this cloud model.');
    assert.deepEqual(events[1].changed, []);
  } finally {
    await ctx.cleanup();
  }
});

test(
  'HTTP API: PDF previews stay drafts until downloaded, then can be undone; discarding deletes them',
  { skip: !pdfBrowser && 'Chrome/Chromium is not available' },
  async () => {
    const ctx = await startApp({
      chat: (body, res) => {
        sendNdjson(res, replyChunks('# Notes\n\nBody text for the PDF.\n'));
      },
    });
    try {
      const chat = await request(ctx.base, '/api/chat', {
        method: 'POST',
        body: {
          model: 'fake-chat:latest',
          effort: 'low',
          files: [],
          prompt: 'Make a PDF called notes.pdf',
          history: [],
        },
      });
      assert.equal(chat.status, 200);
      const events = parseNdjson(chat.text);
      const pdfEvent = events.find((event) => event.type === 'pdf');
      assert.ok(pdfEvent, 'expected a pdf event');
      assert.equal(pdfEvent.pdf.path, 'notes.pdf');
      assert.equal(pdfEvent.pdf.name, 'notes.pdf');
      const done = events.find((event) => event.type === 'done');
      assert.equal(done.pdfs.length, 1);
      assert.equal(done.pdfs[0].id, pdfEvent.pdf.id);
      assert.deepEqual(done.changed, []);

      // Nothing was written to the workspace by generating the PDF.
      const pdfPath = path.join(ctx.ws, 'notes.pdf');
      await assert.rejects(fs.access(pdfPath));

      // Preview endpoint serves the draft inline for the in-app viewer.
      const preview = await fetch(`${ctx.base}/api/pdf/${pdfEvent.pdf.id}`);
      assert.equal(preview.status, 200);
      assert.equal(preview.headers.get('content-type'), 'application/pdf');
      assert.match(preview.headers.get('content-disposition'), /^inline; filename="notes\.pdf"$/);
      const previewBytes = Buffer.from(await preview.arrayBuffer());
      assert.equal(previewBytes.subarray(0, 5).toString('latin1'), '%PDF-');

      // Download writes the PDF into the folder at the suggested path.
      const saved = await request(ctx.base, `/api/pdf/${pdfEvent.pdf.id}/save`, { method: 'POST', body: {} });
      assert.equal(saved.status, 200);
      assert.equal(saved.data.ok, true);
      assert.equal(saved.data.path, 'notes.pdf');
      assert.equal(saved.data.workspace, ctx.ws);
      assert.equal(saved.data.runId, done.runId);
      const savedBytes = await fs.readFile(pdfPath);
      assert.equal(savedBytes.subarray(0, 5).toString('latin1'), '%PDF-');
      assert.equal(savedBytes.length, saved.data.size);

      // The download is recorded in the run manifest so Undo removes the new PDF.
      const undo = await request(ctx.base, '/api/undo', { method: 'POST', body: { runId: done.runId } });
      assert.equal(undo.status, 200);
      assert.deepEqual(undo.data, { ok: true, files: ['notes.pdf'] });
      await assert.rejects(fs.access(pdfPath));

      // Discard removes the draft; the preview endpoint and further actions return 404.
      const discarded = await request(ctx.base, `/api/pdf/${pdfEvent.pdf.id}/discard`, {
        method: 'POST',
        body: {},
      });
      assert.equal(discarded.status, 200);
      assert.deepEqual(discarded.data, { ok: true });
      assert.equal((await fetch(`${ctx.base}/api/pdf/${pdfEvent.pdf.id}`)).status, 404);
      const again = await request(ctx.base, `/api/pdf/${pdfEvent.pdf.id}/discard`, { method: 'POST', body: {} });
      assert.equal(again.status, 404);
      assert.match(again.data.error, /no longer available/);
      const bogus = await fetch(`${ctx.base}/api/pdf/not-a-draft`);
      assert.equal(bogus.status, 404);
      await assert.rejects(fs.access(pdfPath));
    } finally {
      await ctx.cleanup();
    }
  },
);

test('PDF review reads an unsaved draft in independent read-only calls without exporting feedback', async () => {
  const ctx = await startApp({ chat: (_body, res) => sendNdjson(res, replyChunks('OK: immutable strings.')) });
  try {
    const draft = await createDraft({
      appHome: ctx.appHome, workspace: ctx.ws, rel: 'java-strings-guide.pdf',
      markdown: '# Java\nStrings are immutable.', buffer: Buffer.from('draft'),
    });
    const review = async (prompt, pdfId) => parseNdjson((await request(ctx.base, '/api/chat', {
      method: 'POST', body: { model: 'fake-tools:latest', prompt, pdfId },
    })).text);
    const events = await review('Okay, now use 5 agents to review the PDF and make the 5 agents give a reply that whether the PDF is okay or not.', draft.id);
    assert.equal(ctx.fake.requests.length, 5);
    assert.equal(new Set(ctx.fake.requests.map((r) => r.messages[0].content)).size, 5);
    for (const req of ctx.fake.requests) {
      assert.equal(req.tools, undefined);
      assert.match(req.messages.at(-1).content, /Strings are immutable/);
      assert.equal(req.messages.length, 2);
    }
    assert.equal(events.filter((event) => event.type === 'pdf').length, 0);
    assert.deepEqual(events.at(-1).changed, []);
    assert.equal((await review('Review java-strings-guide.pdf')).at(-1).type, 'done');
    await deleteDraft(ctx.appHome, draft.id);
    assert.equal((await review('Review the PDF', draft.id)).at(-1).type, 'error');
    assert.equal(ctx.fake.requests.length, 6);
  } finally {
    await ctx.cleanup();
  }
});

test('agent requests share selected text but never other agents’ answers or unrelated previews', async () => {
  const ctx = await startApp({ chat: (_body, res, i) => sendNdjson(res, replyChunks(`Answer ${i}`)) });
  try {
    const chat = await request(ctx.base, '/api/chat', {
      method: 'POST',
      body: {
        model: 'fake-tools:latest', files: ['a.txt'], pdfId: 'unrelated',
        prompt: 'Use three independent agents to review this file.',
      },
    });
    const events = parseNdjson(chat.text);
    assert.equal(events.at(-1).type, 'done');
    assert.equal(ctx.fake.requests.length, 3);
    const output = events.filter((e) => e.type === 'content').map((e) => e.delta).join('');
    for (const [i, req] of ctx.fake.requests.entries()) {
      assert.equal(req.tools, undefined);
      assert.match(req.messages.at(-1).content, /alpha/);
      assert.doesNotMatch(JSON.stringify(req.messages), /Answer \d|beta/);
      assert.ok(output.includes(`Answer ${i}`));
    }
  } finally {
    await ctx.cleanup();
  }
});

test('HTTP API: voice status, warmup and local transcription endpoints', async () => {
  const fakeVoice = {
    status: async () => ({
      engine: 'whisper',
      model: 'fake-whisper',
      available: true,
      ready: true,
      loading: false,
      error: null,
      maxSeconds: 180,
    }),
    warmup: async () => ({
      engine: 'whisper',
      model: 'fake-whisper',
      available: true,
      ready: true,
      loading: false,
      error: null,
      maxSeconds: 180,
    }),
    transcribe: async (buffer) => {
      if (buffer.toString() === 'fail') {
        throw new VoiceError('The speech model could not load.', { status: 503, code: 'VOICE_MODEL_FAILED' });
      }
      return { text: `heard: ${buffer.toString()}`, durationMs: 250 };
    },
  };
  const ctx = await startApp({ voice: fakeVoice });

  try {
    const status = await request(ctx.base, '/api/voice/status');
    assert.equal(status.status, 200);
    assert.equal(status.data.available, true);
    assert.equal(status.data.model, 'fake-whisper');

    const warmup = await request(ctx.base, '/api/voice/warmup', { method: 'POST', body: {} });
    assert.equal(warmup.status, 200);
    assert.equal(warmup.data.ready, true);

    const transcribed = await request(ctx.base, '/api/voice/transcribe', {
      method: 'POST',
      rawBody: Buffer.from('RIFF-audio'),
      headers: { 'Content-Type': 'audio/wav' },
    });
    assert.equal(transcribed.status, 200);
    assert.deepEqual(transcribed.data, { text: 'heard: RIFF-audio', durationMs: 250 });

    const wrongType = await request(ctx.base, '/api/voice/transcribe', {
      method: 'POST',
      rawBody: Buffer.from('RIFF-audio'),
      headers: { 'Content-Type': 'text/plain' },
    });
    assert.equal(wrongType.status, 415);
    assert.match(wrongType.data.error, /audio\/wav/);

    const empty = await request(ctx.base, '/api/voice/transcribe', {
      method: 'POST',
      rawBody: Buffer.alloc(0),
      headers: { 'Content-Type': 'audio/wav' },
    });
    assert.equal(empty.status, 400);
    assert.match(empty.data.error, /No audio was received/);

    const failed = await request(ctx.base, '/api/voice/transcribe', {
      method: 'POST',
      rawBody: Buffer.from('fail'),
      headers: { 'Content-Type': 'audio/wav' },
    });
    assert.equal(failed.status, 503);
    assert.equal(failed.data.error, 'The speech model could not load.');
    assert.equal(failed.data.code, 'VOICE_MODEL_FAILED');
  } finally {
    await ctx.cleanup();
  }
});
