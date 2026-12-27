import test from 'node:test';
import assert from 'node:assert/strict';
import { buildDocumentHtml, findBrowser, generatePdf, markdownToHtml } from '../src/pdf.js';

test('markdownToHtml renders supported Markdown and escapes raw HTML', () => {
  const html = markdownToHtml(
    [
      '# Head',
      '',
      'Hello **bold** and *em* and `code` [link](https://example.com) [bad](javascript:alert(1)).',
      '',
      '- one',
      '- two',
      '',
      '1. first',
      '2. second',
      '',
      '> quoted',
      '',
      '```js',
      'const x = <1>;',
      '```',
      '',
      '| A | B |',
      '|---|---|',
      '| 1 | 2 |',
      '',
      '<script>alert(1)</script>',
    ].join('\n'),
  );

  assert.match(html, /<h1>Head<\/h1>/);
  assert.match(html, /<strong>bold<\/strong>/);
  assert.match(html, /<em>em<\/em>/);
  assert.match(html, /<code>code<\/code>/);
  assert.match(html, /<a href="https:\/\/example\.com">link<\/a>/);
  assert.equal(html.includes('href="javascript:'), false);
  assert.match(html, /<ul><li>one<\/li><li>two<\/li><\/ul>/);
  assert.match(html, /<ol><li>first<\/li><li>second<\/li><\/ol>/);
  assert.match(html, /<blockquote><p>quoted<\/p><\/blockquote>/);
  assert.match(html, /<pre><code>const x = &lt;1&gt;;<\/code><\/pre>/);
  assert.match(html, /<table><thead><tr><th>A<\/th><th>B<\/th><\/tr><\/thead><tbody><tr><td>1<\/td><td>2<\/td><\/tr><\/tbody><\/table>/);
  assert.equal(html.includes('<script>'), false);
  assert.match(html, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);
});

test('buildDocumentHtml escapes the title and includes the document body', () => {
  const html = buildDocumentHtml({ title: 'A <Report> & "Notes"', markdown: '# Hello\n\nWorld' });
  assert.match(html, /<title>A &lt;Report&gt; &amp; &quot;Notes&quot;<\/title>/);
  assert.match(html, /<h1>Hello<\/h1>/);
  assert.match(html, /<p>World<\/p>/);
  assert.match(html, /@page \{ size: A4;/);
  assert.match(html, /font-size: 27pt;/);
  assert.match(html, /blockquote \{/);
});

const browser = await findBrowser().catch(() => null);

test('generatePdf produces a valid PDF with headless Chrome', { skip: !browser && 'Chrome/Chromium is not available' }, async () => {
  const buffer = await generatePdf({
    title: 'Test Document',
    markdown: '# Test Document\n\nHello **PDF** — Unicode ✓ ₹\n\n- item one\n- item two\n',
  });
  assert.equal(buffer.subarray(0, 5).toString('latin1'), '%PDF-');
  assert.ok(buffer.length > 1000);
  assert.ok(buffer.includes(Buffer.from('%%EOF')));
});
