import fs from 'node:fs/promises';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { atomicWriteFile } from './workspace.js';

const DRAFT_ID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const DRAFT_MAX_AGE_MS = 14 * 24 * 60 * 60 * 1000;

function draftsDir(appHome) {
  return path.join(appHome, 'drafts');
}

function draftPaths(appHome, id) {
  if (typeof id !== 'string' || !DRAFT_ID_RE.test(id)) return null;
  const dir = draftsDir(appHome);
  return {
    meta: path.join(dir, `${id}.json`),
    pdf: path.join(dir, `${id}.pdf`),
  };
}

export function isDraftId(id) {
  return typeof id === 'string' && DRAFT_ID_RE.test(id);
}

/**
 * Render a generated PDF into a private draft file under appHome. Nothing is written
 * to the workspace: the user previews the draft and chooses to download or discard it.
 */
export async function createDraft({ appHome, runId, workspace, rel, title, buffer, markdown }) {
  if (!buffer?.length) throw new Error('Cannot store an empty PDF.');
  const id = randomUUID();
  const dir = draftsDir(appHome);
  await fs.mkdir(dir, { recursive: true });
  const meta = {
    id,
    runId,
    workspace,
    path: rel,
    name: path.posix.basename(rel) || 'document.pdf',
    title: title || '',
    markdown,
    size: buffer.length,
    createdAt: new Date().toISOString(),
  };
  await fs.writeFile(path.join(dir, `${id}.pdf`), buffer, { mode: 0o600 });
  await fs.writeFile(path.join(dir, `${id}.json`), JSON.stringify(meta), { mode: 0o600 });
  return meta;
}

/** Read a draft's metadata and bytes. Returns null when the draft does not exist. */
export async function readDraft(appHome, id) {
  const paths = draftPaths(appHome, id);
  if (!paths) return null;
  let raw;
  try {
    raw = await fs.readFile(paths.meta, 'utf8');
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
  let meta;
  try {
    meta = JSON.parse(raw);
  } catch {
    return null;
  }
  if (!meta || meta.id !== id) return null;
  let buffer;
  try {
    buffer = await fs.readFile(paths.pdf);
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
  return { meta, buffer };
}

/** Read only the draft metadata (used before saving or discarding). */
export async function readDraftMeta(appHome, id) {
  const paths = draftPaths(appHome, id);
  if (!paths) return null;
  try {
    const meta = JSON.parse(await fs.readFile(paths.meta, 'utf8'));
    return meta?.id === id ? meta : null;
  } catch {
    return null;
  }
}

export async function reviewSource({ appHome, workspace, id, prompt, signal }) {
  // A named preview can also be recovered after a desktop restart.
  let meta = await readDraftMeta(appHome, id);
  if (/\S\.pdf\b/i.test(prompt)) {
    const names = await fs.readdir(draftsDir(appHome)).catch(() => []);
    const matches = [];
    for (const name of names) {
      if (!name.endsWith('.json')) continue;
      const item = await readDraftMeta(appHome, name.slice(0, -5));
      if (item?.workspace !== workspace || !item.name) continue;
      const escaped = item.name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      if (new RegExp(`(?:^|[\\s/"'(\`])${escaped}(?![\\w-])`, 'i').test(prompt)) matches.push(item);
    }
    meta = matches.sort((a, b) => b.createdAt.localeCompare(a.createdAt))[0];
  }
  if (!meta || meta.workspace !== workspace) {
    throw new Error('No matching PDF preview in this folder. Specify the preview filename or use Review on its card.');
  }
  let text = meta.markdown;
  if (!text) {
    try {
      const result = await promisify(execFile)('pdftotext', [draftPaths(appHome, meta.id).pdf, '-'], {
        timeout: 10000, maxBuffer: 1024 * 1024, signal,
      });
      text = result.stdout.trim();
    } catch (error) {
      if (signal?.aborted) throw error;
      throw new Error('Cannot extract this older preview. Check that it still exists and pdftotext is installed.');
    }
  }
  if (!text.trim()) throw new Error('This preview has no readable text.');
  return { name: meta.name, text };
}

/** Record that the draft was downloaded into the workspace. */
export async function markDraftSaved(appHome, id, savedPath) {
  const paths = draftPaths(appHome, id);
  if (!paths) return null;
  let meta;
  try {
    meta = JSON.parse(await fs.readFile(paths.meta, 'utf8'));
  } catch {
    return null;
  }
  meta.savedAt = new Date().toISOString();
  if (savedPath) meta.savedPath = savedPath;
  await atomicWriteFile(paths.meta, Buffer.from(JSON.stringify(meta, null, 2), 'utf8'));
  return meta;
}

/** Delete a draft's PDF and metadata. Returns false when it was already gone. */
export async function deleteDraft(appHome, id) {
  const paths = draftPaths(appHome, id);
  if (!paths) return false;
  let removed = false;
  for (const target of [paths.pdf, paths.meta]) {
    try {
      await fs.unlink(target);
      removed = true;
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
  }
  return removed;
}

/** Best-effort cleanup of stale drafts left behind by earlier sessions. */
export async function pruneDrafts(appHome, { maxAgeMs = DRAFT_MAX_AGE_MS } = {}) {
  const dir = draftsDir(appHome);
  let entries;
  try {
    entries = await fs.readdir(dir);
  } catch {
    return 0;
  }
  const cutoff = Date.now() - maxAgeMs;
  let removed = 0;
  for (const name of entries) {
    if (!/\.(pdf|json)$/.test(name)) continue;
    const target = path.join(dir, name);
    try {
      const stat = await fs.stat(target);
      if (stat.mtimeMs < cutoff) {
        await fs.unlink(target);
        removed += 1;
      }
    } catch {
      // ignore files that vanished or cannot be inspected
    }
  }
  return removed;
}
