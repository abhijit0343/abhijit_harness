import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { createDraft, deleteDraft, markDraftSaved, pruneDrafts, readDraft } from '../src/pdfs.js';

async function tempHome() {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'yantra-pdfs-'));
  return fs.realpath(dir);
}

test('PDF drafts store bytes under appHome and never touch the workspace', async () => {
  const appHome = await tempHome();
  try {
    const runId = randomUUID();
    const bytes = Buffer.from('%PDF-1.7 test\n', 'latin1');
    const meta = await createDraft({
      appHome,
      runId,
      workspace: '/tmp/some-workspace',
      rel: 'docs/report.pdf',
      title: 'Report',
      buffer: bytes,
    });
    assert.match(meta.id, /^[0-9a-f-]{36}$/);
    assert.equal(meta.name, 'report.pdf');
    assert.equal(meta.size, bytes.length);
    assert.equal(meta.path, 'docs/report.pdf');
    await assert.rejects(fs.access('/tmp/some-workspace'));

    const draft = await readDraft(appHome, meta.id);
    assert.equal(draft.meta.runId, runId);
    assert.deepEqual(draft.buffer, bytes);

    const saved = await markDraftSaved(appHome, meta.id, 'docs/report.pdf');
    assert.equal(saved.savedPath, 'docs/report.pdf');
    assert.ok(saved.savedAt);
    assert.deepEqual((await readDraft(appHome, meta.id)).buffer, bytes);

    assert.equal(await deleteDraft(appHome, meta.id), true);
    assert.equal(await readDraft(appHome, meta.id), null);
    assert.equal(await deleteDraft(appHome, meta.id), false);
    assert.equal(await readDraft(appHome, 'not-a-draft'), null);
    assert.equal(await readDraft(appHome, '../escape'), null);
  } finally {
    await fs.rm(appHome, { recursive: true, force: true });
  }
});

test('pruneDrafts removes stale draft files and keeps recent ones', async () => {
  const appHome = await tempHome();
  try {
    const oldMeta = await createDraft({
      appHome,
      runId: randomUUID(),
      workspace: '/tmp/ws',
      rel: 'old.pdf',
      title: 'Old',
      buffer: Buffer.from('%PDF- old'),
    });
    const freshMeta = await createDraft({
      appHome,
      runId: randomUUID(),
      workspace: '/tmp/ws',
      rel: 'fresh.pdf',
      title: 'Fresh',
      buffer: Buffer.from('%PDF- fresh'),
    });
    const dir = path.join(appHome, 'drafts');
    const oldTime = new Date(Date.now() - 30 * 24 * 60 * 60 * 1000);
    for (const name of [`${oldMeta.id}.pdf`, `${oldMeta.id}.json`]) {
      await fs.utimes(path.join(dir, name), oldTime, oldTime);
    }

    const removed = await pruneDrafts(appHome, { maxAgeMs: 14 * 24 * 60 * 60 * 1000 });
    assert.equal(removed, 2);
    assert.equal(await readDraft(appHome, oldMeta.id), null);
    assert.ok(await readDraft(appHome, freshMeta.id));
  } finally {
    await fs.rm(appHome, { recursive: true, force: true });
  }
});
