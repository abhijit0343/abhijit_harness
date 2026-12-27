import fs from 'node:fs/promises';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { expandHome } from './config.js';

export const MAX_TREE_FILES = 4000;
export const MAX_TREE_DEPTH = 12;
export const MAX_READ_BYTES = 200 * 1024;
export const MAX_SELECTED_FILES = 40;
export const MAX_CHAT_FILES = 60;

const IGNORED_DIRS = new Set([
  '.git', 'node_modules', '.venv', 'venv', 'env', '__pycache__', '.cache', '.next', '.nuxt',
  '.svelte-kit', '.turbo', '.parcel-cache', '.pytest_cache', '.mypy_cache', '.ruff_cache', '.tox',
  '.eggs', 'dist', 'build', 'target', 'coverage', '.nyc_output', 'site-packages', '.gradle', '.idea',
  '.dart_tool', '.angular', '.expo', 'Pods', '.terraform', '.pnpm-store', '.yarn', '.vite',
  '.rollup.cache', '.output', '.vercel', '.netlify', '.firebase', '__MACOSX',
]);

const RUN_ID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function codedError(message, code = 'WORKSPACE_ERROR', status = 400) {
  const error = new Error(message);
  error.code = code;
  error.status = status;
  return error;
}

export function toPosix(filePath) {
  return filePath.split(path.sep).join('/');
}

function isIgnoredDir(name) {
  if (IGNORED_DIRS.has(name)) return true;
  if (name.endsWith('.egg-info')) return true;
  if (name.startsWith('.') && name !== '.github') return true;
  return false;
}

export function isInside(root, target) {
  const rel = path.relative(root, target);
  return Boolean(rel) && rel !== '..' && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel);
}

export async function isDirectory(candidate) {
  try {
    const stat = await fs.stat(candidate);
    return stat.isDirectory();
  } catch {
    return false;
  }
}

/** Resolve a user-supplied folder path to a real directory. */
export async function resolveWorkspaceInput(input) {
  if (typeof input !== 'string' || !input.trim()) throw codedError('Enter a folder path.');
  const expanded = expandHome(input);
  const absolute = path.resolve(expanded);
  let real;
  try {
    real = await fs.realpath(absolute);
  } catch (error) {
    if (error.code === 'ENOENT') throw codedError(`Folder not found: ${absolute}`);
    throw codedError(`Can't open ${absolute}: ${error.message}`);
  }
  const stat = await fs.stat(real);
  if (!stat.isDirectory()) throw codedError(`Not a folder: ${absolute}`);
  return real;
}

export async function getWorkspaceInfo(workspace) {
  return { path: workspace, name: path.basename(workspace) || workspace };
}

/** Build a nested directory tree, skipping dependency/VCS folders. */
export async function buildWorkspaceTree(root, { maxFiles = MAX_TREE_FILES, maxDepth = MAX_TREE_DEPTH } = {}) {
  let fileCount = 0;
  let truncated = false;

  async function walk(dir, relDir, depth) {
    let entries;
    try {
      entries = await fs.readdir(dir, { withFileTypes: true });
    } catch {
      return [];
    }
    entries.sort((a, b) => {
      const aDir = a.isDirectory();
      const bDir = b.isDirectory();
      if (aDir !== bDir) return aDir ? -1 : 1;
      return a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' });
    });

    const dirs = [];
    const files = [];
    for (const entry of entries) {
      if (fileCount >= maxFiles) {
        truncated = true;
        break;
      }
      if (entry.isSymbolicLink()) continue;
      const rel = relDir ? `${relDir}/${entry.name}` : entry.name;
      const abs = path.join(dir, entry.name);

      if (entry.isDirectory()) {
        if (isIgnoredDir(entry.name)) continue;
        if (depth >= maxDepth) {
          truncated = true;
          continue;
        }
        const children = await walk(abs, rel, depth + 1);
        if (children.length > 0) dirs.push({ type: 'dir', name: entry.name, path: rel, children });
      } else if (entry.isFile()) {
        let size = 0;
        try {
          size = (await fs.stat(abs)).size;
        } catch {
          // size is non-critical
        }
        files.push({ type: 'file', name: entry.name, path: rel, size });
        fileCount += 1;
      }
    }
    return [...dirs, ...files];
  }

  const tree = await walk(root, '', 0);
  return { tree, totalFiles: fileCount, truncated };
}

export function flattenFiles(tree) {
  const files = [];
  const visit = (nodes) => {
    for (const node of nodes || []) {
      if (node.type === 'file') files.push(node);
      else visit(node.children);
    }
  };
  visit(tree);
  return files;
}

/**
 * Validate a workspace-relative path that may not exist yet.
 * Rejects traversal and symlinks (of existing ancestors or the target) that escape the workspace.
 */
export async function resolveWorkspaceTarget(root, rel) {
  if (typeof rel !== 'string' || !rel.trim()) throw codedError('Missing file path.');
  let clean = rel.trim().replace(/\\/g, '/');
  if (path.isAbsolute(clean) || /^[A-Za-z]:\//.test(clean)) {
    clean = toPosix(path.relative(root, path.resolve(clean)));
  }
  clean = path.posix.normalize(clean).replace(/^\.\//, '');
  if (!clean || clean === '.' || clean === '..' || clean.startsWith('../') || path.posix.isAbsolute(clean)) {
    throw codedError('Path must be inside the workspace.');
  }

  let realRoot = root;
  try {
    realRoot = await fs.realpath(root);
  } catch {
    // keep root if it cannot be resolved
  }
  const absolute = path.resolve(realRoot, clean);
  if (!isInside(realRoot, absolute)) throw codedError('Path must be inside the workspace.');

  let probe = absolute;
  for (;;) {
    try {
      const realProbe = await fs.realpath(probe);
      if (realProbe !== realRoot && !isInside(realRoot, realProbe)) {
        throw codedError('Path must be inside the workspace.');
      }
      break;
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
      const parent = path.dirname(probe);
      if (parent === probe) throw codedError('Path must be inside the workspace.');
      probe = parent;
    }
  }

  const relOut = toPosix(path.relative(realRoot, absolute));
  if (!relOut || relOut.startsWith('../')) throw codedError('Path must be inside the workspace.');
  return { rel: relOut, abs: absolute };
}

/** Validate a workspace path for a tool that creates or overwrites a file, optionally limited to extensions. */
export async function resolveWorkspaceOutput(root, rel, { extensions = [] } = {}) {
  const target = await resolveWorkspaceTarget(root, rel);
  if (extensions.length) {
    const lower = target.rel.toLowerCase();
    if (!extensions.some((ext) => lower.endsWith(ext.toLowerCase()))) {
      throw codedError(`Path must end in ${extensions.join(' or ')}.`);
    }
  }
  try {
    const stat = await fs.stat(target.abs);
    if (stat.isDirectory()) throw codedError(`Not a file: ${target.rel}`);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  return target;
}

/**
 * Validate a workspace-relative file path and return its real absolute path.
 * Rejects traversal and symlinks that escape the workspace.
 */
export async function resolveWorkspaceFile(root, rel) {
  if (typeof rel !== 'string' || !rel.trim()) throw codedError('Missing file path.');
  let clean = rel.trim().replace(/\\/g, '/');
  if (path.isAbsolute(clean) || /^[A-Za-z]:\//.test(clean)) {
    clean = toPosix(path.relative(root, path.resolve(clean)));
  }
  clean = path.posix.normalize(clean).replace(/^\.\//, '');
  if (!clean || clean === '.' || clean === '..' || clean.startsWith('../') || path.posix.isAbsolute(clean)) {
    throw codedError('Path must be inside the workspace.');
  }
  const absolute = path.resolve(root, clean);
  if (!isInside(root, absolute)) throw codedError('Path must be inside the workspace.');

  let realRoot = root;
  try {
    realRoot = await fs.realpath(root);
  } catch {
    // keep root if it cannot be resolved
  }
  let realAbs;
  try {
    realAbs = await fs.realpath(absolute);
  } catch (error) {
    if (error.code === 'ENOENT') throw codedError(`File not found: ${clean}`);
    throw error;
  }
  if (!isInside(realRoot, realAbs)) throw codedError('Path must be inside the workspace.');
  const stat = await fs.stat(realAbs);
  if (!stat.isFile()) throw codedError(`Not a file: ${clean}`);
  return { rel: toPosix(path.relative(realRoot, realAbs)), abs: realAbs, size: stat.size };
}

/**
 * Match a path supplied by a model or the client against the selected files.
 * Accepts exact relative paths, workspace-absolute paths, or a unique trailing suffix.
 */
export function matchSelectedPath(requested, selectedFiles, workspace) {
  if (typeof requested !== 'string' || !requested.trim()) throw codedError('Missing file path.');
  let clean = requested.trim().replace(/\\/g, '/');
  if (path.isAbsolute(clean) || /^[A-Za-z]:\//.test(clean)) {
    clean = toPosix(path.relative(workspace, path.resolve(clean)));
  }
  clean = path.posix.normalize(clean).replace(/^\.\//, '');
  if (!clean || clean === '.' || clean === '..' || clean.startsWith('../') || path.posix.isAbsolute(clean)) {
    throw codedError('Path must be inside the workspace and selected.');
  }
  if (selectedFiles.has(clean)) return clean;

  const matches = [...selectedFiles].filter((candidate) => candidate === clean || candidate.endsWith(`/${clean}`));
  if (matches.length === 1) return matches[0];
  if (matches.length > 1) {
    throw codedError(`"${requested}" matches more than one selected file (${matches.join(', ')}). Use the full relative path.`);
  }
  const available = selectedFiles.size ? [...selectedFiles].join(', ') : '(none)';
  throw codedError(`"${requested}" is not one of the selected files. Only these files can be used: ${available}`);
}

export async function readTextFile(abs, { maxBytes = MAX_READ_BYTES } = {}) {
  const stat = await fs.stat(abs);
  const limit = Math.min(stat.size, maxBytes);
  let data = Buffer.alloc(0);
  if (limit > 0) {
    const handle = await fs.open(abs, 'r');
    try {
      const buffer = Buffer.alloc(limit);
      const { bytesRead } = await handle.read(buffer, 0, limit, 0);
      data = buffer.subarray(0, bytesRead);
    } finally {
      await handle.close();
    }
  }
  const truncated = stat.size > data.length;
  if (data.subarray(0, 8192).includes(0)) {
    return { binary: true, text: '', size: stat.size, truncated, bytesRead: data.length };
  }
  return { binary: false, text: data.toString('utf8'), size: stat.size, truncated, bytesRead: data.length };
}

/** Read the selected files that are usable as text, in the order given. */
export async function readSelectedFiles(root, relPaths) {
  const files = [];
  const skipped = [];
  const seen = new Set();
  const list = Array.isArray(relPaths) ? relPaths.filter((item) => typeof item === 'string' && item.trim()) : [];

  if (list.length > MAX_CHAT_FILES) {
    skipped.push({ path: `${list.length - MAX_CHAT_FILES} extra file(s)`, reason: `Only the first ${MAX_CHAT_FILES} selected files are used.` });
  }

  for (const requested of list.slice(0, MAX_CHAT_FILES)) {
    let file;
    try {
      file = await resolveWorkspaceFile(root, requested);
    } catch (error) {
      skipped.push({ path: String(requested).slice(0, 120), reason: error.message });
      continue;
    }
    if (seen.has(file.rel)) continue;
    seen.add(file.rel);

    let read;
    try {
      read = await readTextFile(file.abs, { maxBytes: MAX_READ_BYTES });
    } catch (error) {
      skipped.push({ path: file.rel, reason: `Could not read: ${error.message}` });
      continue;
    }
    if (read.binary) {
      skipped.push({ path: file.rel, reason: 'binary file (not text)' });
      continue;
    }
    files.push({ path: file.rel, text: read.text, size: read.size, truncated: read.truncated });
  }
  return { files, skipped };
}

export async function atomicWriteFile(abs, data) {
  const dir = path.dirname(abs);
  const base = path.basename(abs);
  const tmp = path.join(dir, `.${base}.yantra-${process.pid}-${randomUUID().slice(0, 8)}.tmp`);
  let mode;
  try {
    mode = (await fs.stat(abs)).mode & 0o777;
  } catch {
    // new file
  }
  try {
    await fs.writeFile(tmp, data, mode !== undefined ? { mode } : undefined);
    if (mode !== undefined) {
      try {
        await fs.chmod(tmp, mode);
      } catch {
        // best effort
      }
    }
    await fs.rename(tmp, abs);
  } catch (error) {
    try {
      await fs.unlink(tmp);
    } catch {
      // ignore cleanup failure
    }
    throw error;
  }
}

function manifestPath(appHome, runId) {
  if (typeof runId !== 'string' || !RUN_ID_RE.test(runId)) {
    throw codedError('No saved changes were found for that run.', 'NOT_FOUND', 404);
  }
  return path.join(appHome, 'runs', runId, 'manifest.json');
}

export async function readRunManifest(appHome, runId) {
  let raw;
  try {
    raw = await fs.readFile(manifestPath(appHome, runId), 'utf8');
  } catch (error) {
    if (error.code === 'ENOENT' || error.code === 'NOT_FOUND') {
      throw codedError('No saved changes were found for that run.', 'NOT_FOUND', 404);
    }
    throw error;
  }
  try {
    return JSON.parse(raw);
  } catch {
    throw codedError('Saved run data is unreadable.', 'BAD_MANIFEST', 500);
  }
}

async function writeRunManifest(appHome, runId, manifest) {
  const file = manifestPath(appHome, runId);
  await fs.mkdir(path.dirname(file), { recursive: true });
  const tmp = `${file}.${process.pid}.tmp`;
  await fs.writeFile(tmp, JSON.stringify(manifest, null, 2));
  await fs.rename(tmp, file);
}

/** Store the original bytes of a file before its first change in a run. */
export async function backupBeforeWrite({ appHome, runId, workspace, rel }) {
  let manifest;
  try {
    manifest = await readRunManifest(appHome, runId);
  } catch (error) {
    if (error.code !== 'NOT_FOUND') throw error;
    manifest = {
      runId,
      workspace,
      createdAt: new Date().toISOString(),
      files: {},
      proposals: [],
      applied: true,
    };
  }
  if (!(rel in manifest.files)) {
    const file = await resolveWorkspaceTarget(workspace, rel);
    let originalB64 = null;
    let existed = false;
    try {
      const bytes = await fs.readFile(file.abs);
      originalB64 = bytes.toString('base64');
      existed = true;
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
    manifest.files[file.rel] = { originalB64, existed };
    await writeRunManifest(appHome, runId, manifest);
  }
  return manifest;
}

export async function saveProposals({ appHome, runId, workspace, proposals }) {
  let manifest;
  try {
    manifest = await readRunManifest(appHome, runId);
  } catch (error) {
    if (error.code !== 'NOT_FOUND') throw error;
    manifest = {
      runId,
      workspace,
      createdAt: new Date().toISOString(),
      files: {},
      proposals: [],
      applied: false,
    };
  }
  manifest.proposals = proposals.map((item) => ({ path: item.path, content: item.content }));
  manifest.applied = false;
  manifest.proposedAt = new Date().toISOString();
  await writeRunManifest(appHome, runId, manifest);
}

export async function applyProposals({ appHome, runId }) {
  const manifest = await readRunManifest(appHome, runId);
  if (!Array.isArray(manifest.proposals) || manifest.proposals.length === 0) {
    throw codedError('This run has no proposed changes to apply.');
  }
  if (manifest.undoneAt) throw codedError('These proposed changes were already undone.');
  if (manifest.applied) throw codedError('These proposed changes were already applied.');

  const applied = [];
  for (const proposal of manifest.proposals) {
    const file = await resolveWorkspaceFile(manifest.workspace, proposal.path);
    if (!(proposal.path in manifest.files)) {
      const bytes = await fs.readFile(file.abs);
      manifest.files[proposal.path] = { originalB64: bytes.toString('base64'), existed: true };
      await writeRunManifest(appHome, runId, manifest);
    }
    await atomicWriteFile(file.abs, Buffer.from(String(proposal.content ?? ''), 'utf8'));
    applied.push(proposal.path);
  }
  manifest.applied = true;
  manifest.appliedAt = new Date().toISOString();
  await writeRunManifest(appHome, runId, manifest);
  return { files: applied };
}

export async function restoreRun({ appHome, runId }) {
  const manifest = await readRunManifest(appHome, runId);
  if (manifest.undoneAt) throw codedError('These changes were already undone.', 'ALREADY_UNDONE', 409);
  const entries = Object.entries(manifest.files || {});
  if (entries.length === 0) throw codedError('This run has no changes to undo.');

  for (const [rel, backup] of entries) {
    if (backup.existed === false) {
      const target = await resolveWorkspaceTarget(manifest.workspace, rel);
      try {
        await fs.unlink(target.abs);
      } catch (error) {
        if (error.code !== 'ENOENT') throw error;
      }
      continue;
    }
    const file = await resolveWorkspaceFile(manifest.workspace, rel);
    const original = Buffer.from(backup.originalB64 || '', 'base64');
    await atomicWriteFile(file.abs, original);
  }
  manifest.undoneAt = new Date().toISOString();
  await writeRunManifest(appHome, runId, manifest);
  return { files: entries.map(([rel]) => rel) };
}

/** Open the native folder chooser (zenity) for the browser UI. */
export function pickFolder(startPath, env = process.env) {
  return new Promise((resolve, reject) => {
    if (!env.DISPLAY && !env.WAYLAND_DISPLAY) {
      reject(codedError('No graphical display is available for the folder picker.', 'PICKER_UNAVAILABLE', 501));
      return;
    }
    const args = ['--file-selection', '--directory', '--title=Choose a folder for Yantra'];
    if (startPath) args.push(`--filename=${startPath.replace(/\/+$/, '')}/`);

    let child;
    try {
      child = spawn('zenity', args, { env, stdio: ['ignore', 'pipe', 'pipe'] });
    } catch (error) {
      reject(codedError('Folder picker is not available. Type the folder path instead.', 'PICKER_UNAVAILABLE', 501));
      return;
    }

    let stdout = '';
    let stderr = '';
    let settled = false;
    const finish = (fn, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      fn(value);
    };
    const timer = setTimeout(() => {
      try {
        child.kill('SIGTERM');
      } catch {
        // ignore
      }
      finish(reject, codedError('The folder picker timed out.', 'PICKER_TIMEOUT', 504));
    }, 10 * 60 * 1000);

    child.stdout.on('data', (chunk) => {
      stdout += chunk;
    });
    child.stderr.on('data', (chunk) => {
      stderr += chunk;
    });
    child.on('error', (error) => {
      if (error.code === 'ENOENT') {
        finish(reject, codedError('Folder picker is not available. Type the folder path instead.', 'PICKER_UNAVAILABLE', 501));
      } else {
        finish(reject, codedError(`Could not open the folder picker: ${error.message}`, 'PICKER_UNAVAILABLE', 501));
      }
    });
    child.on('close', (code) => {
      if (code === 0) {
        const picked = stdout.trim();
        if (picked) finish(resolve, picked);
        else finish(reject, codedError('The folder picker returned no path.', 'PICKER_UNAVAILABLE', 501));
      } else if (code === 1) {
        finish(resolve, null);
      } else {
        finish(reject, codedError(stderr.trim() || `Folder picker failed (exit ${code}).`, 'PICKER_UNAVAILABLE', 501));
      }
    });
  });
}
