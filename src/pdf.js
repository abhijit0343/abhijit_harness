import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const BROWSER_COMMANDS = [
  'google-chrome-stable',
  'google-chrome',
  'chromium',
  'chromium-browser',
  'microsoft-edge',
  'brave-browser',
  'chrome.exe',
  'msedge.exe',
  'chromium.exe',
];

const BROWSER_PATHS = [
  '/usr/bin/google-chrome-stable',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
  '/snap/bin/chromium',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
];

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function safeHref(url) {
  return /^(https?:\/\/|mailto:|#)/i.test(url) ? url : null;
}

/** Convert the inline Markdown subset (code, links, emphasis) to HTML. */
function renderInline(raw) {
  const codeSpans = [];
  let text = String(raw ?? '').replace(/`([^`]+)`/g, (_, code) => {
    codeSpans.push(`<code>${escapeHtml(code)}</code>`);
    return `\u0000${codeSpans.length - 1}\u0000`;
  });
  text = escapeHtml(text);
  text = text.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, '$1');
  text = text.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (match, label, url) => {
    const href = safeHref(url);
    return href ? `<a href="${href}">${label}</a>` : label;
  });
  text = text.replace(/\*\*\*([^*]+)\*\*\*/g, '<strong><em>$1</em></strong>');
  text = text.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  text = text.replace(/__([^_]+)__/g, '<strong>$1</strong>');
  text = text.replace(/(^|[\s(])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  text = text.replace(/(^|[\s(])_([^_\n]+)_/g, '$1<em>$2</em>');
  text = text.replace(/~~([^~]+)~~/g, '<del>$1</del>');
  text = text.replace(/\u0000(\d+)\u0000/g, (_, index) => codeSpans[Number(index)]);
  return text;
}

const TABLE_SEPARATOR = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/;

function tableHeaderAt(lines, index) {
  return (
    lines[index].includes('|') &&
    index + 1 < lines.length &&
    TABLE_SEPARATOR.test(lines[index + 1])
  );
}

function startsBlock(lines, index) {
  const line = lines[index];
  if (/^\s*$/.test(line)) return true;
  if (/^\s*(```|~~~)/.test(line)) return true;
  if (/^\s{0,3}#{1,6}\s+/.test(line)) return true;
  if (/^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(line)) return true;
  if (/^\s{0,3}>\s?/.test(line)) return true;
  if (/^\s*([-*+]|\d+[.)])\s+/.test(line)) return true;
  if (tableHeaderAt(lines, index)) return true;
  return false;
}

function splitTableRow(row) {
  return row
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((cell) => cell.trim());
}

/** Convert the supported Markdown subset to HTML (raw HTML is escaped, not passed through). */
export function markdownToHtml(markdown) {
  const lines = String(markdown ?? '').replace(/\r\n?/g, '\n').split('\n');
  const html = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (/^\s*$/.test(line)) {
      i += 1;
      continue;
    }

    const fence = line.match(/^\s*(```|~~~)/);
    if (fence) {
      const marker = fence[1];
      const code = [];
      i += 1;
      const closing = new RegExp(`^\\s*${marker}\\s*$`);
      while (i < lines.length && !closing.test(lines[i])) {
        code.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      html.push(`<pre><code>${escapeHtml(code.join('\n'))}</code></pre>`);
      continue;
    }

    const heading = line.match(/^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/);
    if (heading) {
      const level = heading[1].length;
      html.push(`<h${level}>${renderInline(heading[2])}</h${level}>`);
      i += 1;
      continue;
    }

    if (/^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(line)) {
      html.push('<hr>');
      i += 1;
      continue;
    }

    if (tableHeaderAt(lines, i)) {
      const headers = splitTableRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      const head = headers.map((cell) => `<th>${renderInline(cell)}</th>`).join('');
      const body = rows
        .map((row) => `<tr>${headers.map((_, col) => `<td>${renderInline(row[col] ?? '')}</td>`).join('')}</tr>`)
        .join('');
      html.push(`<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`);
      continue;
    }

    if (/^\s{0,3}>\s?/.test(line)) {
      const quoted = [];
      while (i < lines.length && /^\s{0,3}>\s?/.test(lines[i])) {
        quoted.push(lines[i].replace(/^\s{0,3}>\s?/, ''));
        i += 1;
      }
      html.push(`<blockquote>${markdownToHtml(quoted.join('\n'))}</blockquote>`);
      continue;
    }

    const listStart = line.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
    if (listStart) {
      const baseIndent = listStart[1].length;
      const ordered = /\d/.test(listStart[2]);
      const items = [];
      let current = null;
      while (i < lines.length) {
        const itemMatch = lines[i].match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
        if (
          itemMatch &&
          itemMatch[1].length === baseIndent &&
          /\d/.test(itemMatch[2]) === ordered
        ) {
          if (current !== null) items.push(current);
          current = itemMatch[3];
          i += 1;
          continue;
        }
        if (current !== null && lines[i].trim() && !itemMatch && /^\s+/.test(lines[i])) {
          current += ` ${lines[i].trim()}`;
          i += 1;
          continue;
        }
        if (current !== null && !lines[i].trim() && i + 1 < lines.length) {
          const next = lines[i + 1].match(/^(\s*)([-*+]|\d+[.)])\s+/);
          if (next && next[1].length === baseIndent && /\d/.test(next[2]) === ordered) {
            i += 1;
            continue;
          }
        }
        break;
      }
      if (current !== null) items.push(current);
      const tag = ordered ? 'ol' : 'ul';
      html.push(`<${tag}>${items.map((item) => `<li>${renderInline(item)}</li>`).join('')}</${tag}>`);
      continue;
    }

    const paragraph = [];
    while (i < lines.length && lines[i].trim()) {
      if (paragraph.length > 0 && startsBlock(lines, i)) break;
      paragraph.push(lines[i].trim());
      i += 1;
    }
    html.push(`<p>${renderInline(paragraph.join('\n'))}</p>`);
  }

  return html.join('\n');
}

const DOCUMENT_CSS = `
@page { size: A4; margin: 20mm 18mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  margin: 0;
  font-family: "Inter", "Noto Sans", "DejaVu Sans", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 10.5pt;
  line-height: 1.62;
  color: #1f2937;
  background: #ffffff;
}
h1, h2, h3, h4, h5, h6 {
  margin: 1.5em 0 0.6em;
  font-weight: 700;
  line-height: 1.22;
  color: #0f172a;
  break-after: avoid;
}
h1 {
  font-size: 27pt;
  letter-spacing: -0.02em;
  margin-top: 0;
  margin-bottom: 0.35em;
  padding-bottom: 0.35em;
  border-bottom: 3px solid #1d4ed8;
}
h1 + p:has(> em:only-child) {
  margin: -0.1em 0 1.5em;
  padding-bottom: 1em;
  border-bottom: 1px solid #e2e8f0;
}
h1 + p > em:only-child {
  font-size: 12.5pt;
  color: #475569;
  font-style: italic;
  line-height: 1.45;
}
h2 {
  font-size: 16pt;
  color: #0b3b8c;
  letter-spacing: -0.01em;
  padding-bottom: 0.28em;
  border-bottom: 1px solid #dbe4f0;
  margin-top: 1.7em;
}
h3 { font-size: 12.5pt; color: #16325c; margin-top: 1.35em; }
h4 { font-size: 11pt; color: #1e293b; }
h5, h6 { font-size: 10.5pt; color: #334155; }
p { margin: 0 0 0.85em; orphans: 3; widows: 3; overflow-wrap: break-word; }
strong { color: #0f172a; font-weight: 700; }
ul, ol { margin: 0 0 1em; padding-left: 1.4em; }
li { margin: 0.3em 0; padding-left: 0.15em; overflow-wrap: break-word; }
li::marker { color: #1d4ed8; font-weight: 600; }
li > p { margin: 0.2em 0; }
code {
  font-family: "JetBrains Mono", "DejaVu Sans Mono", "Liberation Mono", Consolas, monospace;
  font-size: 0.88em;
  background: #f1f5f9;
  border: 1px solid #e2e8f0;
  padding: 0.1em 0.34em;
  border-radius: 4px;
  color: #0f172a;
}
pre {
  margin: 0 0 1.1em;
  padding: 12px 14px;
  background: #0f172a;
  color: #e2e8f0;
  border-radius: 7px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  break-inside: avoid;
}
pre code { background: none; border: none; color: inherit; padding: 0; font-size: 9pt; line-height: 1.5; }
blockquote {
  margin: 1.1em 0;
  padding: 10px 14px;
  background: #f1f6ff;
  border-left: 4px solid #1d4ed8;
  border-radius: 0 6px 6px 0;
  color: #1e3a5f;
  break-inside: avoid;
}
blockquote p { margin: 0 0 0.4em; }
blockquote > :last-child { margin-bottom: 0; }
table {
  width: 100%;
  margin: 0.4em 0 1.2em;
  border-collapse: collapse;
  font-size: 9.5pt;
  line-height: 1.45;
  break-inside: avoid;
}
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { padding: 8px 10px; text-align: left; vertical-align: top; border-bottom: 1px solid #e2e8f0; }
th { background: #16325c; color: #ffffff; font-weight: 600; letter-spacing: 0.01em; border-bottom: 2px solid #16325c; }
tbody tr:nth-child(even) { background: #f8fafc; }
hr { margin: 1.8em 0; border: none; border-top: 1px solid #e2e8f0; }
a { color: #1d4ed8; text-decoration: underline; text-decoration-color: #93c5fd; overflow-wrap: anywhere; }
del { color: #6b7280; }
img { max-width: 100%; }
`.trim();

export function buildDocumentHtml({ title, markdown, bodyHtml } = {}) {
  const safeTitle = escapeHtml(title || 'Document');
  const content = bodyHtml ?? markdownToHtml(markdown);
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>${safeTitle}</title>
<style>${DOCUMENT_CSS}</style>
</head>
<body>
<main class="document">
${content}
</main>
</body>
</html>
`;
}

async function isExecutable(candidate) {
  try {
    const stat = await fs.stat(candidate);
    if (!stat.isFile()) return false;
    await fs.access(candidate, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

/** Locate a Chrome/Chromium executable (YANTRA_CHROME wins, then PATH and common install paths). */
export async function findBrowser(env = process.env) {
  const browser = env.YANTRA_CHROME || env.ABHI_CHROME;
  const explicit = typeof browser === 'string' ? browser.trim() : '';
  if (explicit) {
    if (await isExecutable(explicit)) return explicit;
    throw new Error(`Configured Chrome path is not an executable file: ${explicit}`);
  }
  const dirs = String(env.PATH || '')
    .split(path.delimiter)
    .filter(Boolean);
  for (const name of BROWSER_COMMANDS) {
    for (const dir of dirs) {
      const candidate = path.join(dir, name);
      if (await isExecutable(candidate)) return candidate;
    }
  }
  for (const candidate of BROWSER_PATHS) {
    if (await isExecutable(candidate)) return candidate;
  }
  return null;
}

/** Render a self-contained HTML document to PDF bytes using headless Chrome/Chromium. */
export async function renderPdfFromHtml(html, { env = process.env, timeoutMs = 30000 } = {}) {
  const browser = await findBrowser(env);
  if (!browser) {
    throw new Error(
      'No Chrome or Chromium browser was found. Install Google Chrome/Chromium or set YANTRA_CHROME to the browser executable.',
    );
  }
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'yantra-pdf-'));
  try {
    const htmlPath = path.join(tmpDir, 'document.html');
    const pdfPath = path.join(tmpDir, 'document.pdf');
    await fs.writeFile(htmlPath, html, 'utf8');

    const args = [
      '--headless=new',
      '--disable-gpu',
      '--no-sandbox',
      '--disable-dev-shm-usage',
      '--disable-extensions',
      '--disable-background-networking',
      '--disable-sync',
      '--mute-audio',
      '--no-first-run',
      '--disable-default-apps',
      '--no-pdf-header-footer',
      `--user-data-dir=${path.join(tmpDir, 'profile')}`,
      `--print-to-pdf=${pdfPath}`,
      pathToFileURL(htmlPath).href,
    ];

    await new Promise((resolve, reject) => {
      let stderr = '';
      let settled = false;
      const child = spawn(browser, args, { env, stdio: ['ignore', 'ignore', 'pipe'] });
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        try {
          child.kill('SIGKILL');
        } catch {
          // ignore
        }
        reject(new Error('PDF rendering timed out.'));
      }, timeoutMs);
      child.stderr.on('data', (chunk) => {
        if (stderr.length < 8000) stderr += chunk.toString();
      });
      child.on('error', (error) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(new Error(`Could not start the browser: ${error.message}`));
      });
      child.on('close', (code) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (code === 0) {
          resolve();
        } else {
          const detail = stderr.trim() ? `: ${stderr.trim().slice(-500)}` : '';
          reject(new Error(`Browser exited with code ${code}${detail}`));
        }
      });
    });

    const pdf = await fs.readFile(pdfPath);
    if (pdf.subarray(0, 5).toString('latin1') !== '%PDF-') {
      throw new Error('The browser did not produce a valid PDF file.');
    }
    return pdf;
  } finally {
    await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
  }
}

export async function generatePdf({ markdown, title, env } = {}) {
  if (typeof markdown !== 'string') throw new Error('PDF content must be a string.');
  const html = buildDocumentHtml({ title, markdown });
  return renderPdfFromHtml(html, { env });
}
