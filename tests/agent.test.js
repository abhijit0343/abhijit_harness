import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import {
  EFFORTS,
  allocateAttachments,
  computeNumCtx,
  estimateTokens,
  extractProposals,
  parseEffort,
  runAgent,
  stripProposals,
  trimHistory,
} from '../src/agent.js';
import { applyProposals, readRunManifest, restoreRun } from '../src/workspace.js';
import { fakeModel, replyChunks, sendJson, sendNdjson, startFakeOllama } from './helpers/fake-ollama.js';

async function tempDir(prefix = 'abhi-agent-') {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), prefix));
  return fs.realpath(dir);
}

async function makeWorkspace(files = {}) {
  const root = await tempDir('abhi-agent-ws-');
  for (const [rel, content] of Object.entries(files)) {
    const abs = path.join(root, rel);
    await fs.mkdir(path.dirname(abs), { recursive: true });
    await fs.writeFile(abs, content);
  }
  const appHome = await tempDir('abhi-agent-home-');
  return {
    root,
    appHome,
    async cleanup() {
      await fs.rm(root, { recursive: true, force: true });
      await fs.rm(appHome, { recursive: true, force: true });
    },
  };
}

function agentModel(name, capabilities, extra = {}) {
  return { name, capabilities, cloud: false, contextLength: 8192, parameterSize: '2B', ...extra };
}

test('effort parsing, context sizing and token estimates', () => {
  assert.equal(parseEffort('low'), EFFORTS.low);
  assert.equal(parseEffort('HIGH').key, 'high');
  assert.equal(parseEffort('bogus').key, 'medium');
  assert.equal(parseEffort(undefined).key, 'medium');
  assert.equal(EFFORTS.low.think, false);
  assert.equal(EFFORTS.low.maxSteps, 5);
  assert.equal(EFFORTS.medium.think, true);
  assert.equal(EFFORTS.medium.maxSteps, 10);
  assert.equal(EFFORTS.high.think, 'high');
  assert.equal(EFFORTS.high.maxSteps, 20);

  assert.equal(computeNumCtx({ parameterSize: '7.6B', contextLength: 131072 }), 8192);
  assert.equal(computeNumCtx({ parameterSize: '9.0B', contextLength: 262144 }), 8192);
  assert.equal(computeNumCtx({ parameterSize: '3B', contextLength: 131072 }), 16384);
  assert.equal(computeNumCtx({ parameterSize: '2.0B', contextLength: 8192 }), 8192);
  assert.equal(computeNumCtx({ parameterSize: '1.5B', contextLength: 4096 }), 4096);
  assert.equal(computeNumCtx({}), 8192);

  assert.equal(estimateTokens('1234567'), 2);
  assert.equal(estimateTokens(''), 0);
});

test('trimHistory keeps recent pairs, shortens an oversized newest reply, and ignores stray turns', () => {
  const long = 'a'.repeat(350);
  const history = [1, 2, 3].flatMap((n) => [
    { role: 'user', content: `u${n} ${long}` },
    { role: 'assistant', content: `a${n} ${long}` },
  ]);

  const kept = trimHistory(history, 240);
  assert.equal(kept.messages.length, 2);
  assert.match(kept.messages[0].content, /^u3 /);
  assert.deepEqual(kept.messages[1], history[5]);
  assert.ok(kept.tokens <= 240);

  const shortened = trimHistory(
    [
      { role: 'user', content: 'summarize' },
      { role: 'assistant', content: 'x'.repeat(4000) },
    ],
    200,
  );
  assert.equal(shortened.messages.length, 2);
  assert.equal(shortened.messages[0].content, 'summarize');
  assert.ok(shortened.messages[1].content.startsWith('xxx'));
  assert.ok(shortened.messages[1].content.endsWith('…'));
  assert.ok(shortened.messages[1].content.length < 700);
  assert.ok(shortened.tokens <= 200);

  assert.equal(trimHistory([{ role: 'user', content: 'one' }, { role: 'user', content: 'two' }], 500).messages.length, 0);
  assert.equal(trimHistory(null, 100).messages.length, 0);
  assert.equal(
    trimHistory(
      [
        { role: 'system', content: 'ignore me' },
        { role: 'user', content: 'x'.repeat(400) },
        { role: 'assistant', content: 'y'.repeat(400) },
      ],
      100,
    ).messages.length,
    0,
  );
});

test('allocateAttachments splits the budget fairly and reports truncation', () => {
  const files = [
    { path: 'a.txt', text: 'hello', size: 5, truncated: false },
    { path: 'b.txt', text: 'world', size: 5, truncated: false },
  ];
  const full = allocateAttachments(files, 1000);
  assert.equal(full.blocks.length, 2);
  assert.equal(full.warnings.length, 0);
  assert.equal(full.blocks[0], '<file path="a.txt">\nhello\n</file>\n');
  assert.match(full.blocks[1], /world/);
  assert.equal(full.usedChars, full.blocks.join('').length);

  const tiny = allocateAttachments(files, 150);
  assert.equal(tiny.blocks.length, 0);
  assert.equal(tiny.warnings.length, 2);
  assert.match(tiny.warnings[0], /a\.txt was skipped: not enough context space/);
  assert.equal(tiny.usedChars, 0);

  const bigFiles = [
    { path: 'big.txt', text: 'x'.repeat(2000), size: 2000, truncated: false },
    { path: 'small.txt', text: 'tiny', size: 4, truncated: false },
  ];
  const partial = allocateAttachments(bigFiles, 600, { supportsTools: true });
  assert.equal(partial.blocks.length, 2);
  assert.equal(partial.warnings.length, 1);
  assert.match(partial.warnings[0], /big\.txt was truncated to fit the context window/);
  assert.match(partial.blocks[0], /\[Truncated to fit the context window\. Use read_file/);
  assert.match(partial.blocks[1], /tiny/);
  assert.ok(partial.usedChars <= 600);

  const preTruncated = allocateAttachments(
    [{ path: 'c.txt', text: 'abc', size: 500000, truncated: true }],
    1000,
  );
  assert.match(preTruncated.blocks[0], /\[Truncated to fit the context window\.\]/);
  assert.match(
    preTruncated.warnings[0],
    /c\.txt was truncated to fit the context window \(showing the beginning of 500,000 bytes\)/,
  );
});

test('extractProposals only accepts selected <file> blocks and strips them from chat text', () => {
  const workspace = '/tmp/abhi-example';
  const selected = new Set(['a.txt', 'src/b.js', 'notes/c.md']);
  const text = [
    'Intro paragraph.',
    '<file path="a.txt">',
    'new a',
    '</file>',
    'Middle.',
    "<file path='src/b.js'>",
    'line one',
    'line two',
    '</file>',
    '<file path="unselected.txt">',
    'nope',
    '</file>',
    '<file path="../escape.txt">',
    'nope',
    '</file>',
    '<file path="notes/c.md">',
    '',
    '</file>',
    '<file path="a.txt">',
    'newer a',
    'with two lines',
    '</file>',
    'Outro.',
    '',
  ].join('\n');

  const proposals = extractProposals(text, selected, workspace);
  assert.deepEqual(proposals, [
    { path: 'a.txt', content: 'newer a\nwith two lines', lines: 2 },
    { path: 'src/b.js', content: 'line one\nline two', lines: 2 },
  ]);

  const stripped = stripProposals(text);
  assert.equal(stripped.includes('<file'), false);
  assert.match(stripped, /^Intro paragraph\./);
  assert.match(stripped, /Middle\./);
  assert.match(stripped, /Outro\.$/);

  assert.deepEqual(
    extractProposals(`<file path="${workspace}/src/b.js">\nvia absolute path\n</file>\n`, selected, workspace),
    [{ path: 'src/b.js', content: 'via absolute path', lines: 1 }],
  );
  assert.deepEqual(extractProposals('<file path="a.txt">\nunclosed\n', selected, workspace), []);
  assert.deepEqual(extractProposals('', selected, workspace), []);
});

test('runAgent runs a tool loop, edits only selected files, then undo restores them', async () => {
  const ws = await makeWorkspace({ 'a.txt': 'hello world\n', 'b.txt': 'keep me\n' });
  const fake = await startFakeOllama({
    models: [fakeModel({ name: 'fake-tools', capabilities: ['completion', 'tools'] })],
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
                    arguments: { path: 'a.txt', old_text: 'world', new_text: 'there' },
                  },
                },
              ],
            },
            done: false,
          },
          { done: true, prompt_eval_count: 50, eval_count: 9, total_duration: 4_000_000 },
        ]);
      } else {
        sendNdjson(res, replyChunks('Updated `a.txt` — world became there.', { usage: { prompt: 80, eval: 12, durationMs: 25 } }));
      }
    },
  });

  try {
    const model = agentModel('fake-tools', ['completion', 'tools']);
    const runId = randomUUID();
    const state = { changed: new Set() };
    const events = [];
    const prompt = 'Change "world" to "there" in a.txt.';
    const result = await runAgent({
      baseUrl: fake.url,
      model,
      effort: 'low',
      workspace: ws.root,
      files: ['a.txt'],
      prompt,
      history: [],
      onEvent: (event) => events.push(event),
      appHome: ws.appHome,
      runId,
      state,
    });

    assert.equal(fake.requests.length, 2);
    const [first, second] = fake.requests;
    assert.equal(first.model, 'fake-tools');
    assert.equal(first.stream, true);
    assert.equal(first.think, undefined);
    assert.deepEqual(first.options, { temperature: 0.2, num_ctx: 8192 });
    assert.deepEqual(first.tools.map((tool) => tool.function.name), ['read_file', 'replace_in_file', 'write_file']);
    assert.equal(first.messages[0].role, 'system');
    assert.match(first.messages[0].content, new RegExp(`Working folder: ${ws.root.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`));
    assert.match(first.messages[0].content, /- a\.txt/);
    assert.match(first.messages[0].content, /<file path="a\.txt">\nhello world\n<\/file>/);
    assert.equal(first.messages[0].content.includes('<file path="b.txt">'), false);
    assert.deepEqual(first.messages.at(-1), { role: 'user', content: prompt });

    const toolCall = second.messages.find((message) => message.role === 'assistant' && message.tool_calls);
    assert.deepEqual(toolCall.tool_calls[0].function, {
      name: 'replace_in_file',
      arguments: { path: 'a.txt', old_text: 'world', new_text: 'there' },
    });
    const toolResult = second.messages.find((message) => message.role === 'tool');
    assert.match(toolResult.content, /Replaced 1 occurrence in a\.txt/);
    assert.equal(second.messages.at(-1).role, 'tool');

    const start = events.find((event) => event.type === 'tool_start');
    assert.deepEqual(start, {
      type: 'tool_start',
      id: 'call_0_0',
      name: 'replace_in_file',
      args: { path: 'a.txt', old_text: 'world', new_text: 'there' },
    });
    const end = events.find((event) => event.type === 'tool_end');
    assert.deepEqual(end, {
      type: 'tool_end',
      id: 'call_0_0',
      name: 'replace_in_file',
      ok: true,
      summary: 'Replaced 1 occurrence in a.txt',
    });
    assert.deepEqual(
      events.filter((event) => event.type === 'content').map((event) => event.delta),
      ['Updated `a.txt` — world became there.'],
    );

    assert.equal(result.runId, runId);
    assert.deepEqual(result.changed, ['a.txt']);
    assert.deepEqual(result.proposals, []);
    assert.deepEqual(state.changed, new Set(['a.txt']));
    assert.equal(result.content, 'Updated `a.txt` — world became there.');
    assert.equal(result.steps, 2);
    assert.deepEqual(result.usage, { promptTokens: 80, outputTokens: 12, totalDurationMs: 25 });
    assert.deepEqual(result.warnings, []);

    assert.equal(await fs.readFile(path.join(ws.root, 'a.txt'), 'utf8'), 'hello there\n');
    assert.equal(await fs.readFile(path.join(ws.root, 'b.txt'), 'utf8'), 'keep me\n');

    const manifest = await readRunManifest(ws.appHome, runId);
    assert.deepEqual(Object.keys(manifest.files), ['a.txt']);
    assert.equal(Buffer.from(manifest.files['a.txt'].originalB64, 'base64').toString(), 'hello world\n');

    await restoreRun({ appHome: ws.appHome, runId });
    assert.equal(await fs.readFile(path.join(ws.root, 'a.txt'), 'utf8'), 'hello world\n');
  } finally {
    await fake.close();
    await ws.cleanup();
  }
});

test('runAgent executes read_file and write_file calls in one step', async () => {
  const ws = await makeWorkspace({ 'a.txt': 'line1\nline2\nline3\n', 'b.txt': 'old b\n' });
  const fake = await startFakeOllama({
    chat: (body, res, index) => {
      if (index === 0) {
        sendNdjson(res, [
          {
            message: {
              role: 'assistant',
              content: '',
              tool_calls: [
                { function: { name: 'read_file', arguments: { path: 'a.txt', offset: 2, limit: 2 } } },
                { function: { name: 'write_file', arguments: { path: 'b.txt', content: 'rewritten\n' } } },
              ],
            },
            done: true,
          },
        ]);
      } else {
        sendNdjson(res, replyChunks('All done.'));
      }
    },
  });

  try {
    const events = [];
    const result = await runAgent({
      baseUrl: fake.url,
      model: agentModel('fake-tools', ['completion', 'tools']),
      effort: 'medium',
      workspace: ws.root,
      files: ['a.txt', 'b.txt'],
      prompt: 'Read part of a.txt and rewrite b.txt.',
      history: [],
      onEvent: (event) => events.push(event),
      appHome: ws.appHome,
      runId: randomUUID(),
    });

    assert.equal(fake.requests.length, 2);
    assert.equal(fake.requests[0].think, undefined);
    assert.deepEqual(
      events.filter((event) => event.type === 'tool_end').map((event) => [event.id, event.ok, event.summary]),
      [
        ['call_0_0', true, 'Read a.txt (2 lines)'],
        ['call_0_1', true, 'Wrote b.txt (1 lines, 10 chars)'],
      ],
    );

    const toolMessages = fake.requests[1].messages.filter((message) => message.role === 'tool');
    assert.equal(toolMessages.length, 2);
    assert.match(toolMessages[0].content, /a\.txt \(lines 2-3 of 3\):\nline2\nline3/);
    assert.match(toolMessages[1].content, /Wrote b\.txt/);

    assert.deepEqual(result.changed, ['b.txt']);
    assert.equal(await fs.readFile(path.join(ws.root, 'a.txt'), 'utf8'), 'line1\nline2\nline3\n');
    assert.equal(await fs.readFile(path.join(ws.root, 'b.txt'), 'utf8'), 'rewritten\n');
  } finally {
    await fake.close();
    await ws.cleanup();
  }
});

test('chat-only thinking models propose edits, pass think settings, and can be applied + undone', async () => {
  const ws = await makeWorkspace({ 'a.txt': 'hello world\n', 'b.txt': 'keep me\n' });
  const fake = await startFakeOllama({
    chat: (body, res) => {
      sendNdjson(
        res,
        replyChunks('Here is the updated file.\n<file path="a.txt">\nhello brave new world\n</file>\nHope that helps.', {
          thinking: 'The user wants a shorter greeting.',
          usage: { prompt: 40, eval: 20, durationMs: 30 },
        }),
      );
    },
  });

  try {
    const model = agentModel('fake-chat', ['completion', 'thinking'], { parameterSize: '7B' });
    const runId = randomUUID();
    const events = [];
    const result = await runAgent({
      baseUrl: fake.url,
      model,
      effort: 'high',
      workspace: ws.root,
      files: ['a.txt'],
      prompt: 'Rewrite a.txt to say hello brave new world.',
      history: [],
      onEvent: (event) => events.push(event),
      appHome: ws.appHome,
      runId,
    });

    assert.equal(fake.requests.length, 1);
    assert.equal(fake.requests[0].think, 'high');
    assert.equal(fake.requests[0].tools, undefined);
    assert.deepEqual(fake.requests[0].options, { temperature: 0.15, num_ctx: 8192 });
    const system = fake.requests[0].messages[0].content;
    assert.match(system, /output the COMPLETE new contents/);
    assert.match(system, /<file path="a\.txt">\nhello world\n<\/file>/);
    assert.equal(system.includes('<file path="b.txt">'), false);

    assert.deepEqual(
      events.filter((event) => event.type === 'thinking').map((event) => event.delta),
      ['The user wants a shorter greeting.'],
    );
    assert.equal(events.some((event) => event.type === 'tool_start'), false);
    assert.deepEqual(events.find((event) => event.type === 'proposal'), {
      type: 'proposal',
      runId,
      files: [{ path: 'a.txt', lines: 1, chars: 21 }],
    });

    assert.deepEqual(result.proposals, [{ path: 'a.txt', content: 'hello brave new world', lines: 1 }]);
    assert.deepEqual(result.changed, []);
    assert.equal(result.steps, 1);
    assert.deepEqual(result.usage, { promptTokens: 40, outputTokens: 20, totalDurationMs: 30 });
    assert.deepEqual(result.warnings, []);
    assert.equal(await fs.readFile(path.join(ws.root, 'a.txt'), 'utf8'), 'hello world\n');

    const manifest = await readRunManifest(ws.appHome, runId);
    assert.equal(manifest.applied, false);
    assert.deepEqual(manifest.proposals, [{ path: 'a.txt', content: 'hello brave new world' }]);

    await applyProposals({ appHome: ws.appHome, runId });
    assert.equal(await fs.readFile(path.join(ws.root, 'a.txt'), 'utf8'), 'hello brave new world');
    await restoreRun({ appHome: ws.appHome, runId });
    assert.equal(await fs.readFile(path.join(ws.root, 'a.txt'), 'utf8'), 'hello world\n');
  } finally {
    await fake.close();
    await ws.cleanup();
  }
});

test('low and medium efforts send think=false and think=true to thinking models', async () => {
  const ws = await makeWorkspace();
  const fake = await startFakeOllama({ chat: (body, res) => sendNdjson(res, replyChunks('ok')) });
  try {
    const model = agentModel('fake-chat', ['completion', 'thinking'], { parameterSize: '7B' });
    for (const effort of ['low', 'medium']) {
      const events = [];
      const result = await runAgent({
        baseUrl: fake.url,
        model,
        effort,
        workspace: ws.root,
        files: [],
        prompt: 'hello',
        history: [],
        onEvent: (event) => events.push(event),
        appHome: ws.appHome,
        runId: randomUUID(),
      });
      assert.equal(result.content, 'ok');
    }
    assert.equal(fake.requests.length, 2);
    assert.equal(fake.requests[0].think, false);
    assert.equal(fake.requests[1].think, true);
    assert.equal(fake.requests[0].messages[0].content.includes('(none selected)'), true);
    assert.equal(fake.requests[0].messages[0].content.includes('<attached_files>'), false);
  } finally {
    await fake.close();
    await ws.cleanup();
  }
});

test('runAgent retries with think=true when a thinking model rejects a string think level', async () => {
  const ws = await makeWorkspace();
  const fake = await startFakeOllama({
    chat: (body, res) => {
      if (body.think === 'high') {
        sendJson(res, 400, { error: 'invalid think value: high' });
        return;
      }
      sendNdjson(res, replyChunks('fallback worked'));
    },
  });
  try {
    const result = await runAgent({
      baseUrl: fake.url,
      model: agentModel('fake-think', ['completion', 'thinking']),
      effort: 'high',
      workspace: ws.root,
      files: [],
      prompt: 'hello',
      history: [],
      appHome: ws.appHome,
      runId: randomUUID(),
    });
    assert.equal(fake.requests.length, 2);
    assert.equal(fake.requests[0].think, 'high');
    assert.equal(fake.requests[1].think, true);
    assert.equal(result.content, 'fallback worked');
    assert.deepEqual(result.warnings, []);
  } finally {
    await fake.close();
    await ws.cleanup();
  }
});

test('failed tools are reported back to the model without touching unselected files', async () => {
  const ws = await makeWorkspace({ 'a.txt': 'safe\n', 'secret.txt': 'top secret\n' });
  const fake = await startFakeOllama({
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
                    arguments: { path: 'secret.txt', old_text: 'top secret', new_text: 'hacked' },
                  },
                },
              ],
            },
            done: true,
          },
        ]);
      } else {
        sendNdjson(res, replyChunks('Sorry, I could not edit secret.txt.'));
      }
    },
  });
  try {
    const runId = randomUUID();
    const events = [];
    const result = await runAgent({
      baseUrl: fake.url,
      model: agentModel('fake-tools', ['completion', 'tools']),
      effort: 'low',
      workspace: ws.root,
      files: ['a.txt'],
      prompt: 'Edit secret.txt',
      history: [],
      onEvent: (event) => events.push(event),
      appHome: ws.appHome,
      runId,
    });

    const end = events.find((event) => event.type === 'tool_end');
    assert.equal(end.ok, false);
    assert.match(end.summary, /not one of the selected files/);
    assert.equal(end.error, end.summary);

    const toolMessage = fake.requests[1].messages.find((message) => message.role === 'tool');
    assert.match(toolMessage.content, /^Error: "secret\.txt" is not one of the selected files/);
    assert.match(toolMessage.content, /Only these files can be used: a\.txt/);

    assert.deepEqual(result.changed, []);
    assert.equal(await fs.readFile(path.join(ws.root, 'secret.txt'), 'utf8'), 'top secret\n');
    assert.equal(await fs.readFile(path.join(ws.root, 'a.txt'), 'utf8'), 'safe\n');
    await assert.rejects(readRunManifest(ws.appHome, runId), (error) => error.code === 'NOT_FOUND');
  } finally {
    await fake.close();
    await ws.cleanup();
  }
});

test('runAgent rejects empty or oversized prompts and warns when a model returns nothing', async () => {
  const ws = await makeWorkspace();
  const fake = await startFakeOllama({
    chat: (body, res) =>
      sendNdjson(res, [{ message: { role: 'assistant', thinking: 'thinking only' }, done: false }, { done: true }]),
  });
  try {
    const small = agentModel('fake-small', ['completion'], { parameterSize: '9B', contextLength: 2048 });
    const base = {
      baseUrl: fake.url,
      model: small,
      effort: 'low',
      workspace: ws.root,
      files: [],
      history: [],
      appHome: ws.appHome,
    };

    await assert.rejects(runAgent({ ...base, prompt: '   ' }), /Type a prompt first/);
    await assert.rejects(
      runAgent({ ...base, prompt: 'x'.repeat(5000), runId: randomUUID() }),
      /too large for fake-small's context window/,
    );
    assert.equal(fake.requests.length, 0);

    const events = [];
    const result = await runAgent({ ...base, prompt: 'Say hi', runId: randomUUID(), onEvent: (event) => events.push(event) });
    assert.equal(result.content, '');
    assert.match(result.warnings.join('\n'), /returned no answer/);
    assert.ok(events.some((event) => event.type === 'warning' && /returned no answer/.test(event.message)));
    assert.ok(events.some((event) => event.type === 'thinking' && event.delta === 'thinking only'));
  } finally {
    await fake.close();
    await ws.cleanup();
  }
});

test('runAgent stops mid-stream when aborted', async () => {
  const ws = await makeWorkspace();
  const fake = await startFakeOllama({
    chat: (body, res) => {
      res.writeHead(200, { 'Content-Type': 'application/x-ndjson' });
      res.write(`${JSON.stringify({ message: { role: 'assistant', content: 'partial' }, done: false })}\n`);
      res.on('close', () => {
        if (!res.writableEnded) res.end();
      });
    },
  });
  try {
    const controller = new AbortController();
    const events = [];
    await assert.rejects(
      runAgent({
        baseUrl: fake.url,
        model: agentModel('fake-chat', ['completion']),
        effort: 'low',
        workspace: ws.root,
        files: [],
        prompt: 'hello',
        history: [],
        signal: controller.signal,
        onEvent: (event) => {
          events.push(event);
          if (event.type === 'content') controller.abort();
        },
        appHome: ws.appHome,
        runId: randomUUID(),
      }),
      (error) => error.name === 'AbortError',
    );
    assert.ok(events.some((event) => event.type === 'content' && event.delta === 'partial'));
  } finally {
    await fake.close();
    await ws.cleanup();
  }
});
