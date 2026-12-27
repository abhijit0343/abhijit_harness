import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { createAbhiServer } from '../src/app.js';
import { fakeModel, replyChunks, sendJson, sendNdjson, startFakeOllama } from './helpers/fake-ollama.js';

const MODELS = [
  fakeModel({ name: 'fake-tools:latest', capabilities: ['completion', 'tools'] }),
  fakeModel({ name: 'fake-chat:latest', capabilities: ['completion', 'thinking'], parameterSize: '7B' }),
];

async function startApp({ chat, models = MODELS } = {}) {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'abhi-app-'));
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
  const app = await createAbhiServer({ env: {}, appHome, ollamaUrl: ollama.url });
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
    assert.match(home.text, /<title>Abhi<\/title>/);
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
      name: 'Abhi',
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
