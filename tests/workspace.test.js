import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import {
  MAX_CHAT_FILES,
  MAX_READ_BYTES,
  applyProposals,
  atomicWriteFile,
  backupBeforeWrite,
  buildWorkspaceTree,
  flattenFiles,
  matchSelectedPath,
  readRunManifest,
  readSelectedFiles,
  resolveWorkspaceFile,
  resolveWorkspaceInput,
  resolveWorkspaceOutput,
  restoreRun,
  saveProposals,
} from '../src/workspace.js';

async function tempDir(prefix = 'yantra-ws-') {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), prefix));
  return fs.realpath(dir);
}

async function writeFile(root, rel, content) {
  const abs = path.join(root, rel);
  await fs.mkdir(path.dirname(abs), { recursive: true });
  await fs.writeFile(abs, content);
  return abs;
}

test('buildWorkspaceTree walks files, skips ignored dirs and symlinks, and sorts dirs first', async () => {
  const root = await tempDir();
  const outside = await tempDir('yantra-outside-');
  try {
    await writeFile(root, 'README.md', '# readme\n');
    await writeFile(root, '.gitignore', 'node_modules\n');
    await writeFile(root, 'src/app.js', 'app\n');
    await writeFile(root, 'src/utils/helper.js', 'helper\n');
    await writeFile(root, 'node_modules/pkg/index.js', 'nope\n');
    await writeFile(root, '.git/HEAD', 'ref: refs/heads/main\n');
    await writeFile(root, '.hidden/secret.txt', 'nope\n');
    await writeFile(root, 'dist/out.js', 'nope\n');
    await writeFile(root, '.github/workflows/ci.yml', 'name: ci\n');
    await fs.mkdir(path.join(root, 'empty'));
    const outsideFile = await writeFile(outside, 'secret.txt', 'outside\n');
    await fs.symlink(outsideFile, path.join(root, 'link.txt'));
    await fs.symlink(outside, path.join(root, 'linked-dir'));
    await fs.symlink(path.join(root, 'README.md'), path.join(root, 'src', 'readme-link.md'));

    const { tree, totalFiles, truncated } = await buildWorkspaceTree(root);
    assert.equal(truncated, false);
    assert.equal(totalFiles, 5);

    // Directories come before files at every level.
    assert.deepEqual(
      tree.map((node) => `${node.type}:${node.path}`),
      ['dir:.github', 'dir:src', 'file:.gitignore', 'file:README.md'],
    );

    const src = tree.find((node) => node.path === 'src');
    assert.deepEqual(
      src.children.map((node) => `${node.type}:${node.path}`),
      ['dir:src/utils', 'file:src/app.js'],
    );

    const paths = flattenFiles(tree).map((file) => file.path).sort();
    assert.deepEqual(paths, [
      '.github/workflows/ci.yml',
      '.gitignore',
      'README.md',
      'src/app.js',
      'src/utils/helper.js',
    ]);
    assert.equal(paths.includes('empty'), false);
    assert.equal(paths.includes('node_modules/pkg/index.js'), false);
    assert.equal(paths.includes('link.txt'), false);

    const capped = await buildWorkspaceTree(root, { maxFiles: 2 });
    assert.equal(capped.totalFiles, 2);
    assert.equal(capped.truncated, true);

    const shallow = await buildWorkspaceTree(root, { maxDepth: 1 });
    assert.equal(shallow.truncated, true);
    assert.equal(flattenFiles(shallow.tree).some((file) => file.path.startsWith('src/utils/')), false);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
    await fs.rm(outside, { recursive: true, force: true });
  }
});

test('resolveWorkspaceInput validates folders and expands ~', async () => {
  const root = await tempDir();
  try {
    assert.equal(await resolveWorkspaceInput(root), root);
    assert.equal(await resolveWorkspaceInput(`  ${root}  `), root);
    assert.equal(await resolveWorkspaceInput('~'), await fs.realpath(os.homedir()));

    const file = await writeFile(root, 'file.txt', 'x');
    await assert.rejects(resolveWorkspaceInput(file), /Not a folder/);
    await assert.rejects(resolveWorkspaceInput(path.join(root, 'missing')), /Folder not found/);
    await assert.rejects(resolveWorkspaceInput(''), /Enter a folder path/);
    await assert.rejects(resolveWorkspaceInput('   '), /Enter a folder path/);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('resolveWorkspaceFile keeps reads inside the workspace', async () => {
  const root = await tempDir();
  const outside = await tempDir('yantra-outside-');
  try {
    await writeFile(root, 'src/app.js', 'console.log("hi");\n');
    await writeFile(root, 'dir/keep.txt', 'keep\n');
    const outsideFile = await writeFile(outside, 'secret.txt', 'secret\n');
    await fs.symlink(outsideFile, path.join(root, 'escape.txt'));

    const file = await resolveWorkspaceFile(root, 'src/app.js');
    assert.equal(file.rel, 'src/app.js');
    assert.equal(file.abs, path.join(root, 'src/app.js'));
    assert.equal(file.size, Buffer.byteLength('console.log("hi");\n'));

    const absolute = await resolveWorkspaceFile(root, path.join(root, 'src/app.js'));
    assert.equal(absolute.rel, 'src/app.js');

    await assert.rejects(resolveWorkspaceFile(root, '../outside/secret.txt'), /inside the workspace/);
    await assert.rejects(resolveWorkspaceFile(root, outsideFile), /inside the workspace/);
    await assert.rejects(resolveWorkspaceFile(root, 'escape.txt'), /inside the workspace/);
    await assert.rejects(resolveWorkspaceFile(root, 'missing.txt'), /File not found/);
    await assert.rejects(resolveWorkspaceFile(root, 'src'), /Not a file/);
    await assert.rejects(resolveWorkspaceFile(root, ''), /Missing file path/);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
    await fs.rm(outside, { recursive: true, force: true });
  }
});

test('matchSelectedPath accepts selected paths, suffixes and workspace-absolute paths', () => {
  const workspace = '/tmp/yantra-example';
  const selected = new Set(['src/app.js', 'x/a.js', 'y/a.js', 'src/utils/a.js']);

  assert.equal(matchSelectedPath('src/app.js', selected, workspace), 'src/app.js');
  assert.equal(matchSelectedPath('./src/app.js', selected, workspace), 'src/app.js');
  assert.equal(matchSelectedPath('app.js', selected, workspace), 'src/app.js');
  assert.equal(matchSelectedPath('utils/a.js', selected, workspace), 'src/utils/a.js');
  assert.equal(matchSelectedPath(`${workspace}/src/app.js`, selected, workspace), 'src/app.js');

  assert.throws(() => matchSelectedPath('a.js', selected, workspace), /more than one selected file/);
  assert.throws(() => matchSelectedPath('other.txt', selected, workspace), /not one of the selected files/);
  assert.throws(() => matchSelectedPath('../src/app.js', selected, workspace), /inside the workspace and selected/);
  assert.throws(() => matchSelectedPath('..\\src\\app.js', selected, workspace), /inside the workspace and selected/);
  assert.throws(() => matchSelectedPath(`${workspace}/../../etc/passwd`, selected, workspace), /inside the workspace and selected/);
  assert.throws(() => matchSelectedPath('', selected, workspace), /Missing file path/);
});

test('readSelectedFiles reads text, skips binaries/missing files, and caps the list', async () => {
  const root = await tempDir();
  try {
    await writeFile(root, 'ok.txt', 'hello\n');
    await writeFile(root, 'dir/note.md', '# note\n');
    await writeFile(root, 'bin.dat', Buffer.from([0x61, 0x00, 0x62, 0x63]));
    await writeFile(root, 'big.txt', 'a'.repeat(MAX_READ_BYTES + 5000));

    const result = await readSelectedFiles(root, [
      'ok.txt',
      'ok.txt',
      './ok.txt',
      'dir/note.md',
      'bin.dat',
      'missing.txt',
      'big.txt',
    ]);
    assert.deepEqual(result.files.map((file) => file.path), ['ok.txt', 'dir/note.md', 'big.txt']);
    assert.equal(result.files[0].text, 'hello\n');
    assert.equal(result.files[2].truncated, true);
    assert.equal(result.files[2].size, MAX_READ_BYTES + 5000);
    assert.equal(result.files[2].text.length, MAX_READ_BYTES);

    assert.equal(result.skipped.length, 2);
    assert.match(result.skipped[0].reason, /binary/);
    assert.match(result.skipped[1].reason, /File not found/);

    const names = [];
    for (let i = 0; i < MAX_CHAT_FILES + 2; i += 1) {
      const name = `many/f${String(i).padStart(2, '0')}.txt`;
      names.push(name);
      await writeFile(root, name, `file ${i}\n`);
    }
    const capped = await readSelectedFiles(root, names);
    assert.equal(capped.files.length, MAX_CHAT_FILES);
    assert.equal(capped.files.at(-1).path, names[MAX_CHAT_FILES - 1]);
    assert.equal(capped.skipped.length, 1);
    assert.match(capped.skipped[0].reason, new RegExp(`Only the first ${MAX_CHAT_FILES} selected files`));
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('atomicWriteFile replaces content, preserves mode, and leaves no temp files', async () => {
  const root = await tempDir();
  try {
    const existing = await writeFile(root, 'script.sh', 'old\n');
    await fs.chmod(existing, 0o640);
    await atomicWriteFile(existing, 'new content\n');
    assert.equal(await fs.readFile(existing, 'utf8'), 'new content\n');
    assert.equal((await fs.stat(existing)).mode & 0o777, 0o640);

    const fresh = path.join(root, 'fresh.txt');
    await atomicWriteFile(fresh, Buffer.from('fresh\n'));
    assert.equal(await fs.readFile(fresh, 'utf8'), 'fresh\n');

    const leftovers = (await fs.readdir(root)).filter((name) => name.includes('.yantra-'));
    assert.deepEqual(leftovers, []);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
  }
});

test('backups keep the original file and undo restores every changed file once', async () => {
  const root = await tempDir('yantra-undo-ws-');
  const appHome = await tempDir('yantra-undo-home-');
  try {
    const a = await writeFile(root, 'a.txt', 'hello\n');
    const b = await writeFile(root, 'b.txt', 'world\n');
    const runId = randomUUID();

    await backupBeforeWrite({ appHome, runId, workspace: root, rel: 'a.txt' });
    await fs.writeFile(a, 'changed once\n');
    await backupBeforeWrite({ appHome, runId, workspace: root, rel: 'a.txt' });
    await fs.writeFile(a, 'changed twice\n');
    await backupBeforeWrite({ appHome, runId, workspace: root, rel: 'b.txt' });
    await fs.writeFile(b, 'changed b\n');

    const manifest = await readRunManifest(appHome, runId);
    assert.equal(manifest.workspace, root);
    assert.deepEqual(Object.keys(manifest.files).sort(), ['a.txt', 'b.txt']);
    assert.equal(Buffer.from(manifest.files['a.txt'].originalB64, 'base64').toString(), 'hello\n');
    assert.equal(manifest.files['a.txt'].existed, true);

    const restored = await restoreRun({ appHome, runId });
    assert.deepEqual([...restored.files].sort(), ['a.txt', 'b.txt']);
    assert.equal(await fs.readFile(a, 'utf8'), 'hello\n');
    assert.equal(await fs.readFile(b, 'utf8'), 'world\n');

    const after = await readRunManifest(appHome, runId);
    assert.ok(after.undoneAt);

    await assert.rejects(
      restoreRun({ appHome, runId }),
      (error) => error.code === 'ALREADY_UNDONE' && error.status === 409,
    );
    await assert.rejects(
      restoreRun({ appHome, runId: 'not-a-run-id' }),
      (error) => error.code === 'NOT_FOUND' && error.status === 404,
    );
    await assert.rejects(
      readRunManifest(appHome, randomUUID()),
      (error) => error.code === 'NOT_FOUND' && error.status === 404,
    );
  } finally {
    await fs.rm(root, { recursive: true, force: true });
    await fs.rm(appHome, { recursive: true, force: true });
  }
});

test('proposals are saved, applied once, and can be undone', async () => {
  const root = await tempDir('yantra-apply-ws-');
  const appHome = await tempDir('yantra-apply-home-');
  try {
    const a = await writeFile(root, 'a.txt', 'hello\n');
    const runId = randomUUID();

    await saveProposals({
      appHome,
      runId,
      workspace: root,
      proposals: [{ path: 'a.txt', content: 'proposed a\n' }],
    });
    assert.equal(await fs.readFile(a, 'utf8'), 'hello\n');

    const beforeApply = await readRunManifest(appHome, runId);
    assert.equal(beforeApply.applied, false);
    assert.equal(beforeApply.proposals.length, 1);

    const applied = await applyProposals({ appHome, runId });
    assert.deepEqual(applied.files, ['a.txt']);
    assert.equal(await fs.readFile(a, 'utf8'), 'proposed a\n');

    const afterApply = await readRunManifest(appHome, runId);
    assert.equal(afterApply.applied, true);
    assert.ok(afterApply.appliedAt);
    assert.equal(Buffer.from(afterApply.files['a.txt'].originalB64, 'base64').toString(), 'hello\n');

    await assert.rejects(applyProposals({ appHome, runId }), /already .*applied/);

    await restoreRun({ appHome, runId });
    assert.equal(await fs.readFile(a, 'utf8'), 'hello\n');
    await assert.rejects(applyProposals({ appHome, runId }), /already undone/);

    // A run with edits but no proposals cannot be applied.
    const toolRun = randomUUID();
    await backupBeforeWrite({ appHome, runId: toolRun, workspace: root, rel: 'a.txt' });
    await assert.rejects(applyProposals({ appHome, runId: toolRun }), /no proposed changes/);
  } finally {
    await fs.rm(root, { recursive: true, force: true });
    await fs.rm(appHome, { recursive: true, force: true });
  }
});

test('resolveWorkspaceOutput allows new nested files and rejects escapes or wrong extensions', async () => {
  const root = await tempDir('yantra-out-ws-');
  const outside = await tempDir('yantra-out-outside-');
  try {
    const ok = await resolveWorkspaceOutput(root, 'docs/report.pdf', { extensions: ['.pdf'] });
    assert.equal(ok.rel, 'docs/report.pdf');
    assert.equal(ok.abs, path.join(root, 'docs', 'report.pdf'));

    await assert.rejects(resolveWorkspaceOutput(root, '../escape.pdf'), /inside the workspace/);
    await assert.rejects(resolveWorkspaceOutput(root, '/tmp/escape.pdf'), /inside the workspace/);
    await assert.rejects(
      resolveWorkspaceOutput(root, 'report.txt', { extensions: ['.pdf'] }),
      /must end in \.pdf/,
    );

    await fs.mkdir(path.join(root, 'real'));
    await fs.symlink(outside, path.join(root, 'link'));
    await assert.rejects(resolveWorkspaceOutput(root, 'link/report.pdf'), /inside the workspace/);

    await writeFile(root, 'plain.txt', 'x');
    assert.equal((await resolveWorkspaceOutput(root, 'plain.txt')).rel, 'plain.txt');
    await assert.rejects(
      resolveWorkspaceOutput(root, 'plain.txt', { extensions: ['.pdf'] }),
      /must end in \.pdf/,
    );
  } finally {
    await fs.rm(root, { recursive: true, force: true });
    await fs.rm(outside, { recursive: true, force: true });
  }
});

test('new files are backed up as not existing and undo removes them', async () => {
  const root = await tempDir('yantra-new-ws-');
  const appHome = await tempDir('yantra-new-home-');
  try {
    const runId = randomUUID();
    const target = path.join(root, 'docs', 'new.pdf');
    await fs.mkdir(path.dirname(target), { recursive: true });
    await backupBeforeWrite({ appHome, runId, workspace: root, rel: 'docs/new.pdf' });
    await fs.writeFile(target, '%PDF-new');

    const manifest = await readRunManifest(appHome, runId);
    assert.deepEqual(manifest.files['docs/new.pdf'], { originalB64: null, existed: false });

    const restored = await restoreRun({ appHome, runId });
    assert.deepEqual(restored.files, ['docs/new.pdf']);
    await assert.rejects(fs.access(target));
  } finally {
    await fs.rm(root, { recursive: true, force: true });
    await fs.rm(appHome, { recursive: true, force: true });
  }
});
