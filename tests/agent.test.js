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
  detectPdfRequest,
  estimateTokens,
  extractProposals,
  parseEffort,
  runAgent,
  stripProposals,
  trimHistory,
} from '../src/agent.js';
import { findBrowser } from '../src/pdf.js';
import { applyProposals, readRunManifest, restoreRun } from '../src/workspace.js';
import { fakeModel, replyChunks, sendJson, sendNdjson, startFakeOllama } from './helpers/fake-ollama.js';

const pdfBrowser = await findBrowser().catch(() => null);

async function tempDir(prefix = 'yantra-agent-') {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), prefix));
  return fs.realpath(dir);
}

async function makeWorkspace(files = {}) {
  const root = await tempDir('yantra-agent-ws-');
  for (const [rel, content] of Object.entries(files)) {
    const abs = path.join(root, rel);
    await fs.mkdir(path.dirname(abs), { recursive: true });
    await fs.writeFile(abs, content);
  }
  const appHome = await tempDir('yantra-agent-home-');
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
  const workspace = '/tmp/yantra-example';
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
    assert.deepEqual(first.tools.map((tool) => tool.function.name), [
      'read_file',
      'replace_in_file',
      'write_file',
      'create_pdf',
    ]);
    assert.equal(first.messages[0].role, 'system');
    assert.match(first.messages[0].content, new RegExp(`Working folder: ${ws.root.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`));
    assert.match(first.messages[0].content, /- a\.txt/);
    assert.match(first.messages[0].content, /PDF requests are mandatory deliverables/);
    assert.match(first.messages[0].content, /MUST call create_pdf with the complete document/);
    assert.match(first.messages[0].content, /Premium PDF document standard/);
    assert.match(first.messages[0].content, /Executive Summary/);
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

test(
  'runAgent renders create_pdf results as drafts without touching the workspace',
  { skip: !pdfBrowser && 'Chrome/Chromium is not available' },
  async () => {
    const ws = await makeWorkspace({ 'notes.md': '# Notes\n' });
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
                      name: 'create_pdf',
                      arguments: {
                        path: 'docs/report',
                        title: 'Weekly Report',
                        content: '# Weekly Report\n\n- Finished **one** thing\n- Unicode check: ✓ ₹\n',
                      },
                    },
                  },
                ],
              },
              done: true,
            },
          ]);
        } else {
          sendNdjson(res, replyChunks('Created the PDF.'));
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
        files: [],
        prompt: 'Make a PDF report.',
        history: [],
        onEvent: (event) => events.push(event),
        appHome: ws.appHome,
        runId,
      });

      assert.equal(fake.requests.length, 2);
      assert.deepEqual(result.changed, []);
      assert.equal(result.pdfs.length, 1);
      const pdf = result.pdfs[0];
      assert.deepEqual(
        { path: pdf.path, name: pdf.name, title: pdf.title },
        { path: 'docs/report.pdf', name: 'report.pdf', title: 'Weekly Report' },
      );
      assert.ok(pdf.size > 1000);
      assert.match(pdf.id, /^[0-9a-f-]{36}$/);

      // Nothing is written into the workspace until the user downloads the preview.
      const pdfPath = path.join(ws.root, 'docs', 'report.pdf');
      await assert.rejects(fs.access(pdfPath));
      const draftPath = path.join(ws.appHome, 'drafts', `${pdf.id}.pdf`);
      const bytes = await fs.readFile(draftPath);
      assert.equal(bytes.subarray(0, 5).toString('latin1'), '%PDF-');
      assert.equal(bytes.length, pdf.size);

      const start = events.find((event) => event.type === 'tool_start');
      assert.equal(start.name, 'create_pdf');
      const end = events.find((event) => event.type === 'tool_end');
      assert.equal(end.ok, true);
      assert.equal(end.pdf.id, pdf.id);
      assert.match(end.summary, /^PDF preview ready: docs\/report\.pdf .* not saved yet$/);
      const pdfEvent = events.find((event) => event.type === 'pdf');
      assert.equal(pdfEvent.pdf.id, pdf.id);
      assert.equal(pdfEvent.pdf.path, 'docs/report.pdf');

      const toolResult = fake.requests[1].messages.find((message) => message.role === 'tool');
      assert.match(toolResult.content, /PDF preview ready: docs\/report\.pdf/);
      assert.match(toolResult.content, /nothing has been written to the working folder/i);

      await assert.rejects(readRunManifest(ws.appHome, runId), (error) => error.code === 'NOT_FOUND');
    } finally {
      await fake.close();
      await ws.cleanup();
    }
  },
);

test('runAgent rejects unsafe or non-PDF create_pdf paths as a tool error', async () => {
  const ws = await makeWorkspace({ 'a.txt': 'hello\n' });
  const fake = await startFakeOllama({
    chat: (body, res, index) => {
      if (index === 0) {
        sendNdjson(res, [
          {
            message: {
              role: 'assistant',
              content: '',
              tool_calls: [
                { function: { name: 'create_pdf', arguments: { path: '../escape.pdf', content: '# nope' } } },
                { function: { name: 'create_pdf', arguments: { path: 'report.txt', content: '# nope' } } },
              ],
            },
            done: true,
          },
        ]);
      } else {
        sendNdjson(res, replyChunks('Could not create those PDFs.'));
      }
    },
  });

  try {
    const events = [];
    const result = await runAgent({
      baseUrl: fake.url,
      model: agentModel('fake-tools', ['completion', 'tools']),
      effort: 'low',
      workspace: ws.root,
      files: [],
      prompt: 'Make PDFs.',
      history: [],
      onEvent: (event) => events.push(event),
      appHome: ws.appHome,
      runId: randomUUID(),
    });

    const ends = events.filter((event) => event.type === 'tool_end');
    assert.equal(ends.length, 2);
    assert.deepEqual(ends.map((event) => event.ok), [false, false]);
    assert.match(ends[0].error, /inside the workspace/);
    assert.match(ends[1].error, /must end in \.pdf/);
    assert.deepEqual(result.changed, []);
    assert.deepEqual(result.pdfs, []);
  } finally {
    await fake.close();
    await ws.cleanup();
  }
});

test('detectPdfRequest recognises PDF creation requests and explicit paths', () => {
  assert.equal(detectPdfRequest('Summarize the selected files.'), null);
  assert.equal(detectPdfRequest('Summarize this pdf for me.'), null);
  assert.deepEqual(detectPdfRequest('Make a PDF of the notes.'), { requestedPath: null });
  assert.deepEqual(detectPdfRequest('Export it as a PDF please'), { requestedPath: null });
  assert.deepEqual(detectPdfRequest('Create report.pdf from a.txt'), { requestedPath: 'report.pdf' });
  assert.deepEqual(detectPdfRequest('Save the summary as weekly-summary.pdf'), {
    requestedPath: 'weekly-summary.pdf',
  });
  assert.deepEqual(detectPdfRequest('Save it as "docs/final report.pdf"'), {
    requestedPath: 'docs/final report.pdf',
  });
});

test(
  'chat-only models automatically export their Markdown reply as a PDF from a prompt alone',
  { skip: !pdfBrowser && 'Chrome/Chromium is not available' },
  async () => {
    const ws = await makeWorkspace({ 'notes.txt': 'hello\n' });
    const fake = await startFakeOllama({
      chat: (body, res) => {
        sendNdjson(
          res,
          replyChunks('# Weekly Update\n\nAll **good** — shipped the PDF exporter.\n\n- item one\n- item two\n'),
        );
      },
    });

    try {
      const runId = randomUUID();
      const events = [];
      const result = await runAgent({
        baseUrl: fake.url,
        model: agentModel('fake-chat', ['completion']),
        effort: 'low',
        workspace: ws.root,
        files: [],
        prompt: 'Make a PDF summary about our weekly progress.',
        history: [],
        onEvent: (event) => events.push(event),
        appHome: ws.appHome,
        runId,
      });

      const systemPrompt = fake.requests[0].messages[0].content;
      assert.match(systemPrompt, /No files are selected and none are attached/);
      assert.match(systemPrompt, /PDF requests are mandatory deliverables/);
      assert.match(systemPrompt, /Yantra will render your reply as a PDF preview/);
      assert.match(systemPrompt, /Output ONLY the complete document in Markdown/);
      assert.match(systemPrompt, /Premium PDF document standard/);
      assert.match(systemPrompt, /900-1,500 words/);
      assert.deepEqual(result.changed, []);
      assert.deepEqual(result.proposals, []);
      assert.equal(result.pdfs.length, 1);
      const pdf = result.pdfs[0];
      assert.equal(pdf.path, 'weekly-update.pdf');
      assert.equal(pdf.name, 'weekly-update.pdf');

      const pdfPath = path.join(ws.root, 'weekly-update.pdf');
      await assert.rejects(fs.access(pdfPath));
      const bytes = await fs.readFile(path.join(ws.appHome, 'drafts', `${pdf.id}.pdf`));
      assert.equal(bytes.subarray(0, 5).toString('latin1'), '%PDF-');
      assert.ok(bytes.length > 1000);

      const start = events.find((event) => event.type === 'tool_start' && event.name === 'create_pdf');
      assert.equal(start.args.path, 'weekly-update.pdf');
      const end = events.find((event) => event.type === 'tool_end' && event.name === 'create_pdf');
      assert.equal(end.ok, true);
      assert.match(end.summary, /^PDF preview ready: weekly-update\.pdf/);
      const pdfEvent = events.find((event) => event.type === 'pdf');
      assert.equal(pdfEvent.pdf.id, pdf.id);
    } finally {
      await fake.close();
      await ws.cleanup();
    }
  },
);

test(
  'automatic PDF export honors explicit names, avoids overwriting auto names, and ignores non-PDF prompts',
  { skip: !pdfBrowser && 'Chrome/Chromium is not available' },
  async () => {
    const ws = await makeWorkspace({ 'note.txt': 'hello\n', 'summary.pdf': 'old bytes' });
    const fake = await startFakeOllama({
      chat: (body, res) => {
        const prompt = body.messages.at(-1).content;
        if (/report\.pdf/.test(prompt)) {
          sendNdjson(res, replyChunks('# Summary\n\nNew report body.\n'));
        } else if (/make a pdf/i.test(prompt)) {
          sendNdjson(res, replyChunks('# Summary\n\nSecond summary body.\n'));
        } else {
          sendNdjson(res, replyChunks('# Summary\n\nJust chatting.\n'));
        }
      },
    });

    try {
      const runOnce = async (prompt) => {
        const runId = randomUUID();
        const events = [];
        const result = await runAgent({
          baseUrl: fake.url,
          model: agentModel('fake-chat', ['completion']),
          effort: 'low',
          workspace: ws.root,
          files: ['note.txt'],
          prompt,
          history: [],
          onEvent: (event) => events.push(event),
          appHome: ws.appHome,
          runId,
        });
        return { runId, events, result };
      };

      // No PDF request: nothing is created.
      const plain = await runOnce('Summarize the selected files.');
      assert.deepEqual(plain.result.changed, []);
      assert.deepEqual(plain.result.pdfs, []);
      assert.equal(plain.events.some((event) => event.type === 'tool_start'), false);

      // An explicit name becomes the suggested download path; the existing file is untouched.
      const explicit = await runOnce('Save the summary as summary.pdf');
      assert.deepEqual(explicit.result.changed, []);
      assert.equal(explicit.result.pdfs.length, 1);
      assert.equal(explicit.result.pdfs[0].path, 'summary.pdf');
      const explicitDraft = await fs.readFile(
        path.join(ws.appHome, 'drafts', `${explicit.result.pdfs[0].id}.pdf`),
      );
      assert.equal(explicitDraft.subarray(0, 5).toString('latin1'), '%PDF-');
      assert.equal(await fs.readFile(path.join(ws.root, 'summary.pdf'), 'utf8'), 'old bytes');

      // Auto name collides with existing summary.pdf, so summary-2.pdf is suggested; unsafe paths fall back.
      const auto = await runOnce('Make a PDF from "../escape.pdf" please.');
      assert.deepEqual(auto.result.changed, []);
      assert.equal(auto.result.pdfs.length, 1);
      assert.equal(auto.result.pdfs[0].path, 'summary-2.pdf');
      await assert.rejects(fs.access(path.join(ws.root, 'summary-2.pdf')));
      assert.equal(await fs.readFile(path.join(ws.root, 'summary.pdf'), 'utf8'), 'old bytes');
      await assert.rejects(fs.access(path.join(path.dirname(ws.root), 'escape.pdf')));
    } finally {
      await fake.close();
      await ws.cleanup();
    }
  },
);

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
