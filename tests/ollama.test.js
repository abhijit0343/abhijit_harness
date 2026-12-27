import test from 'node:test';
import assert from 'node:assert/strict';
import { discoverOllamaUrl, normalizeOllamaUrl } from '../src/ollama.js';

test('normalizeOllamaUrl accepts host:port, ollama:// and strips paths', () => {
  assert.equal(normalizeOllamaUrl('127.0.0.1:11435'), 'http://127.0.0.1:11435');
  assert.equal(normalizeOllamaUrl('0.0.0.0:11434/'), 'http://127.0.0.1:11434');
  assert.equal(normalizeOllamaUrl('ollama://localhost:11434/'), 'http://localhost:11434');
  assert.equal(normalizeOllamaUrl('https://ollama.example.com/'), 'https://ollama.example.com');
  assert.equal(normalizeOllamaUrl(''), '');
});

test('discoverOllamaUrl prefers ABHI_OLLAMA_URL, then OLLAMA_HOST', async () => {
  assert.equal(
    await discoverOllamaUrl({ ABHI_OLLAMA_URL: 'ollama://localhost:9999/', OLLAMA_HOST: '127.0.0.1:1234' }),
    'http://localhost:9999',
  );
  assert.equal(
    await discoverOllamaUrl({ OLLAMA_HOST: '127.0.0.1:1234' }),
    'http://127.0.0.1:1234',
  );
});
