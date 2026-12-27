import fs from 'node:fs/promises';
import { randomUUID } from 'node:crypto';
import { OllamaError, streamChat } from './ollama.js';
import {
  MAX_CHAT_FILES,
  atomicWriteFile,
  backupBeforeWrite,
  matchSelectedPath,
  readSelectedFiles,
  readTextFile,
  resolveWorkspaceFile,
  saveProposals,
} from './workspace.js';

export const CLOUD_CONTEXT_TOKENS = 131072;
export const MAX_PROMPT_CHARS = 20000;

export const EFFORTS = Object.freeze({
  low: {
    key: 'low',
    label: 'Low',
    think: false,
    maxSteps: 5,
    reserveTokens: 1024,
    temperature: 0.2,
    guidance:
      'Work quickly and directly. Keep reasoning and answers short, use the fewest tool calls needed, and answer immediately if the attached files already contain the answer.',
  },
  medium: {
    key: 'medium',
    label: 'Medium',
    think: true,
    maxSteps: 10,
    reserveTokens: 2048,
    temperature: 0.2,
    guidance: 'Think briefly before acting. Make targeted changes, verify them, and give a clear, concise summary.',
  },
  high: {
    key: 'high',
    label: 'High',
    think: 'high',
    maxSteps: 20,
    reserveTokens: 3072,
    temperature: 0.15,
    guidance: 'Be thorough. Plan before editing, check edge cases, verify each change, and give a complete but concise summary.',
  },
});

const PROPOSAL_PATTERN =
  '(?:^|\\n)[ \\t]*<file\\s+path=(?:"([^"\\n]+)"|\'([^\'\\n]+)\')[ \\t]*>[ \\t]*\\r?\\n([\\s\\S]*?)\\r?\\n[ \\t]*<\\/file>[ \\t]*(?=\\r?\\n|$)';

const TOOL_DEFINITIONS = [
  {
    type: 'function',
    function: {
      name: 'read_file',
      description:
        'Read lines from one of the selected files. The full files are already attached above; use this only to re-check a file after editing or to read a part that was truncated.',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string', description: 'Path of a selected file, relative to the working folder.' },
          offset: { type: 'integer', description: 'First line to return (1-based). Defaults to 1.' },
          limit: { type: 'integer', description: 'Maximum number of lines to return (1-600). Defaults to 400.' },
        },
        required: ['path'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'replace_in_file',
      description:
        'Replace an exact piece of text in one of the selected files. old_text must match the current file exactly, including whitespace, and should be unique unless replace_all is true.',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string', description: 'Path of a selected file, relative to the working folder.' },
          old_text: { type: 'string', description: 'Exact existing text to replace, copied from the file.' },
          new_text: { type: 'string', description: 'Replacement text. Use an empty string to delete old_text.' },
          replace_all: { type: 'boolean', description: 'Replace every occurrence instead of requiring a single match.' },
        },
        required: ['path', 'old_text', 'new_text'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'write_file',
      description:
        'Overwrite one of the selected files with complete new contents. Use only when rewriting most of the file; prefer replace_in_file for focused edits.',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string', description: 'Path of a selected file, relative to the working folder.' },
          content: { type: 'string', description: 'Complete new contents of the file.' },
        },
        required: ['path', 'content'],
      },
    },
  },
];

const TOOL_NAMES = new Set(TOOL_DEFINITIONS.map((tool) => tool.function.name));

export function parseEffort(value) {
  const key = String(value || 'medium').toLowerCase();
  return EFFORTS[key] || EFFORTS.medium;
}

export function estimateTokens(text) {
  return Math.ceil(String(text || '').length / 3.5);
}

export function computeNumCtx(model) {
  const max = Number(model?.contextLength) > 0 ? Number(model.contextLength) : 8192;
  const params = Number.parseFloat(String(model?.parameterSize || '').replace(/[^0-9.]/g, '')) || 0;
  const target = params > 0 && params <= 4 ? 16384 : 8192;
  return Math.min(max, Math.max(1024, target));
}

function abortError() {
  const error = new Error('Aborted');
  error.name = 'AbortError';
  return error;
}

function sliceSafe(text, maxChars) {
  if (maxChars <= 0) return '';
  if (text.length <= maxChars) return text;
  let end = maxChars;
  const code = text.charCodeAt(end - 1);
  if (code >= 0xd800 && code <= 0xdbff) end -= 1;
  return text.slice(0, end);
}

function lineCount(text) {
  if (!text) return 0;
  return text.split(/\r?\n/).length - (text.endsWith('\n') ? 1 : 0);
}

function fileBlock(filePath, text) {
  const separator = text.endsWith('\n') ? '' : '\n';
  return `<file path="${filePath}">\n${text}${separator}</file>\n`;
}

/** Keep the newest complete history turns that fit the history token budget. */
export function trimHistory(history, budgetTokens) {
  const clean = (Array.isArray(history) ? history : [])
    .filter(
      (item) =>
        item &&
        (item.role === 'user' || item.role === 'assistant') &&
        typeof item.content === 'string' &&
        item.content.trim(),
    )
    .map((item) => ({ role: item.role, content: item.content }));

  const pairs = [];
  for (let i = 0; i < clean.length; ) {
    if (clean[i].role === 'user' && clean[i + 1]?.role === 'assistant') {
      pairs.push([clean[i], clean[i + 1]]);
      i += 2;
    } else {
      i += 1;
    }
  }

  const kept = [];
  let used = 0;
  for (let i = pairs.length - 1; i >= 0; i -= 1) {
    const [user, assistant] = pairs[i];
    const userTokens = estimateTokens(user.content) + 8;
    const assistantTokens = estimateTokens(assistant.content) + 8;
    if (used + userTokens + assistantTokens <= budgetTokens) {
      kept.unshift(user, assistant);
      used += userTokens + assistantTokens;
      continue;
    }
    if (kept.length === 0) {
      const remaining = budgetTokens - used - userTokens;
      if (remaining > 140) {
        const maxChars = Math.floor((remaining - 8) * 3.2);
        const shortened = sliceSafe(assistant.content, Math.max(0, maxChars - 1)) + '…';
        kept.unshift(user, { role: 'assistant', content: shortened });
        used += userTokens + estimateTokens(shortened) + 8;
      }
    }
    break;
  }
  return { messages: kept, tokens: Math.ceil(used) };
}

/**
 * Split a character budget fairly across selected files.
 * Larger files get truncated with a marker; tiny remainders are skipped.
 */
export function allocateAttachments(files, budgetChars, { supportsTools = false } = {}) {
  let remaining = Math.max(0, Math.floor(budgetChars));
  const blocks = [];
  const warnings = [];
  const truncationMarker = supportsTools
    ? '\n\n[Truncated to fit the context window. Use read_file with offset and limit to read more.]'
    : '\n\n[Truncated to fit the context window.]';

  for (let i = 0; i < files.length; i += 1) {
    const file = files[i];
    const filesLeft = files.length - i;
    const share = Math.floor(remaining / filesLeft);
    const frameLength = fileBlock(file.path, '').length;

    if (share <= frameLength + 140) {
      warnings.push(`${file.path} was skipped: not enough context space.`);
      continue;
    }
    const available = share - frameLength;
    let text;
    let truncated = Boolean(file.truncated);

    if (file.truncated) {
      const maxText = Math.max(0, available - truncationMarker.length);
      if (file.text.length > maxText) {
        text = sliceSafe(file.text, maxText) + truncationMarker;
      } else {
        text = file.text + truncationMarker;
      }
      truncated = true;
    } else if (file.text.length > available) {
      text = sliceSafe(file.text, Math.max(0, available - truncationMarker.length)) + truncationMarker;
      truncated = true;
    } else {
      text = file.text;
    }

    const block = fileBlock(file.path, text);
    if (block.length > share) {
      const maxText = Math.max(0, share - frameLength - truncationMarker.length);
      text = sliceSafe(text, maxText) + truncationMarker;
      truncated = true;
    }
    const finalBlock = fileBlock(file.path, text);
    remaining -= finalBlock.length;
    blocks.push(finalBlock);

    if (truncated) {
      warnings.push(
        `${file.path} was truncated to fit the context window (showing the beginning of ${file.size.toLocaleString('en-US')} bytes).`,
      );
    }
  }
  return { blocks, warnings, usedChars: Math.max(0, Math.floor(budgetChars) - remaining) };
}

function buildSystemBase({ workspace, selectedPaths, supportsTools, effort }) {
  const selectedList = selectedPaths.length ? selectedPaths.map((item) => `- ${item}`).join('\n') : '- (none selected)';
  const lines = [
    "You are Abhi, a focused AI assistant running on the user's computer. You help the user understand, review, and edit the files they selected.",
    `Working folder: ${workspace}`,
    `Selected files:\n${selectedList}`,
    supportsTools
      ? 'The selected files are attached below. Tools can read and edit ONLY those files. All paths are relative to the working folder.'
      : 'The selected files are attached below for you to read. This model cannot call tools.',
    'How to work:',
    '- Treat the attached file contents as the source of truth. Do not invent files, APIs, or behavior; if something is not in the selected files, say so.',
    '- Keep answers concise and use Markdown. Do not repeat whole files unless the user asks.',
  ];

  if (supportsTools) {
    lines.push(
      '- To change a file, call replace_in_file with old_text copied exactly from that file (including whitespace). Include enough surrounding text so old_text is unique; use replace_all only when every occurrence should change.',
      '- Use write_file only when rewriting most of a file. Keep unrelated content and style unchanged.',
      '- After editing, briefly summarize what changed. Do not print whole files back.',
    );
  } else {
    lines.push(
      '- To propose changing a selected file, output the COMPLETE new contents of that file between tags in exactly this format, with each tag on its own line:',
      '<file path="relative/path">',
      '...complete new file contents...',
      '</file>',
      '- Use only paths from the selected list, output one block per changed file, and put any short explanation outside the blocks. Only include files you actually changed.',
      '- For questions, explanations, or reviews, answer normally and do not use <file> tags.',
    );
  }
  lines.push(`Effort level: ${effort.label}. ${effort.guidance}`);
  return lines.join('\n');
}

/** Find complete <file path="...">...</file> blocks in a chat-only model response. */
export function extractProposals(text, selectedFiles, workspace) {
  if (typeof text !== 'string' || !text) return [];
  const pattern = new RegExp(PROPOSAL_PATTERN, 'g');
  const found = new Map();
  let match;
  while ((match = pattern.exec(text))) {
    const rawPath = String(match[1] ?? match[2] ?? '').trim();
    if (!rawPath) continue;
    let rel;
    try {
      rel = matchSelectedPath(rawPath, selectedFiles, workspace);
    } catch {
      continue;
    }
    let content = match[3] ?? '';
    if (!content.trim()) continue;
    if (content.length > 300000) content = content.slice(0, 300000);
    found.set(rel, content);
  }
  return [...found.entries()].map(([filePath, content]) => ({
    path: filePath,
    content,
    lines: lineCount(content),
  }));
}

export function stripProposals(text) {
  return String(text || '')
    .replace(new RegExp(PROPOSAL_PATTERN, 'g'), '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function previewValue(value, depth = 0) {
  if (typeof value === 'string') {
    return value.length > 160 ? `<${value.length} chars>` : value;
  }
  if (Array.isArray(value)) {
    if (depth > 2) return `[${value.length} items]`;
    return value.slice(0, 6).map((item) => previewValue(item, depth + 1));
  }
  if (value && typeof value === 'object') {
    if (depth > 2) return '{…}';
    const out = {};
    for (const [key, item] of Object.entries(value)) out[key] = previewValue(item, depth + 1);
    return out;
  }
  return value;
}

export function previewArgs(args) {
  return previewValue(args && typeof args === 'object' ? args : {});
}

function estimateMessagesTokens(messages) {
  let total = 0;
  for (const message of messages) {
    total += estimateTokens(message.content) + 8;
    if (Array.isArray(message.tool_calls) && message.tool_calls.length) {
      total += estimateTokens(JSON.stringify(message.tool_calls)) + 8;
    }
  }
  return total;
}

function findToolGroups(messages) {
  const groups = [];
  let index = 0;
  while (index < messages.length) {
    const message = messages[index];
    if (message.role === 'assistant' && Array.isArray(message.tool_calls) && message.tool_calls.length) {
      let end = index + 1;
      while (end < messages.length && messages[end].role === 'tool') end += 1;
      groups.push({ start: index, end });
      index = end;
    } else {
      index += 1;
    }
  }
  return groups;
}

function summarizeToolOutput(output) {
  const flat = String(output || '').replace(/\s+/g, ' ').trim();
  return flat.length > 320 ? `${flat.slice(0, 317)}...` : flat;
}

function compressToolGroup(messages) {
  const assistant = messages[0];
  const toolResults = messages.slice(1);
  const lines = ['[Earlier tool activity — compressed to save context]'];
  assistant.tool_calls.forEach((call, index) => {
    const name = call.function?.name || 'tool';
    const args = previewArgs(call.function?.arguments);
    lines.push(`- ${name}(${JSON.stringify(args)})`);
    const result = toolResults[index];
    if (result) lines.push(`  -> ${summarizeToolOutput(result.content)}`);
  });
  return { role: 'assistant', content: lines.join('\n') };
}

/**
 * Compress old tool exchanges (oldest first) when the context is nearly full.
 * The latest exchange is compressed last, only if it alone does not fit.
 */
export function compactToolExchanges(messages, ctxTokens, toolTokens, minResponseTokens = 384) {
  const limit = ctxTokens - minResponseTokens;
  let tokens = estimateMessagesTokens(messages) + toolTokens;
  while (tokens > limit) {
    const groups = findToolGroups(messages);
    if (!groups.length) break;
    const group = groups[0];
    const replacement = compressToolGroup(messages.slice(group.start, group.end));
    messages.splice(group.start, group.end - group.start, replacement);
    tokens = estimateMessagesTokens(messages) + toolTokens;
  }
  return tokens;
}

function normalizeToolCalls(rawCalls, step) {
  return rawCalls.map((raw, index) => {
    const fn = raw?.function || {};
    let args = fn.arguments;
    if (typeof args === 'string') {
      try {
        args = JSON.parse(args);
      } catch {
        args = { __invalid: args };
      }
    }
    if (!args || typeof args !== 'object' || Array.isArray(args)) args = {};
    return {
      id: typeof raw?.id === 'string' && raw.id ? raw.id : `call_${step}_${index}`,
      name: typeof fn.name === 'string' ? fn.name : '',
      args,
    };
  });
}

function toolHistoryCalls(calls) {
  return calls.map((call) => ({
    id: call.id,
    type: 'function',
    function: { name: call.name, arguments: call.args },
  }));
}

function countOccurrences(text, needle) {
  if (!needle) return 0;
  let count = 0;
  let index = 0;
  while ((index = text.indexOf(needle, index)) !== -1) {
    count += 1;
    index += needle.length;
  }
  return count;
}

async function executeTool({ call, workspace, selected, appHome, runId, changed }) {
  const args = call.args || {};
  if (!selected.size) throw new Error('No files are selected. Ask the user to tick files in the Files panel.');
  if (!TOOL_NAMES.has(call.name)) {
    throw new Error(`Unknown tool "${call.name}". Available tools: read_file, replace_in_file, write_file.`);
  }

  if (call.name === 'read_file') {
    const rel = matchSelectedPath(args.path, selected, workspace);
    const file = await resolveWorkspaceFile(workspace, rel);
    const read = await readTextFile(file.abs, { maxBytes: 300 * 1024 });
    if (read.binary) throw new Error(`${file.rel} looks like a binary file and cannot be read as text.`);

    let lines = read.text.length ? read.text.split(/\r?\n/) : [];
    if (lines.length && read.text.endsWith('\n')) lines = lines.slice(0, -1);
    const total = lines.length;
    const start = Math.max(1, Number.parseInt(args.offset, 10) || 1);
    const limit = Math.min(600, Math.max(1, Number.parseInt(args.limit, 10) || 400));
    const end = Math.min(total, start + limit - 1);
    const sizeNote = read.truncated ? '; only the first 300 KB were read' : '';

    let output;
    if (total === 0) {
      output = `${file.rel} is empty.`;
    } else if (start > total) {
      output = `${file.rel} has ${total} lines${sizeNote}. Requested offset ${start} is past the end.`;
    } else {
      const body = start === 1 && end === total && !read.truncated ? read.text : lines.slice(start - 1, end).join('\n');
      output = `${file.rel} (lines ${start}-${end} of ${total}${sizeNote}):\n${body}`;
    }
    if (output.length > 14000) output = `${output.slice(0, 14000)}\n[Output truncated. Request a smaller range with offset and limit.]`;
    return { ok: true, summary: `Read ${file.rel} (${Math.max(0, end - start + 1)} lines)`, output };
  }

  if (call.name === 'replace_in_file') {
    if (typeof args.old_text !== 'string' || args.old_text.length === 0) {
      throw new Error('old_text must be a non-empty string copied from the file.');
    }
    if (typeof args.new_text !== 'string') throw new Error('new_text must be a string.');
    if (args.old_text === args.new_text) throw new Error('No change: new_text is identical to old_text.');

    const rel = matchSelectedPath(args.path, selected, workspace);
    const file = await resolveWorkspaceFile(workspace, rel);
    const current = await fs.readFile(file.abs, 'utf8');
    const occurrences = countOccurrences(current, args.old_text);
    if (occurrences === 0) {
      throw new Error(
        `old_text was not found in ${file.rel}. Read the file again and copy the exact text, including whitespace.`,
      );
    }
    const replaceAll = args.replace_all === true || args.replace_all === 'true';
    if (occurrences > 1 && !replaceAll) {
      throw new Error(
        `old_text appears ${occurrences} times in ${file.rel}. Include more surrounding text so it is unique, or set replace_all to true.`,
      );
    }

    let next;
    if (replaceAll) {
      next = current.split(args.old_text).join(args.new_text);
    } else {
      const index = current.indexOf(args.old_text);
      next = current.slice(0, index) + args.new_text + current.slice(index + args.old_text.length);
    }
    await backupBeforeWrite({ appHome, runId, workspace, rel: file.rel });
    await atomicWriteFile(file.abs, Buffer.from(next, 'utf8'));
    changed.add(file.rel);
    const replaced = replaceAll ? occurrences : 1;
    const summary = `Replaced ${replaced} occurrence${replaced === 1 ? '' : 's'} in ${file.rel}`;
    return {
      ok: true,
      summary,
      output: `${summary}. The file is now ${lineCount(next)} lines. Do not repeat the whole file; summarize the change when done.`,
    };
  }

  if (call.name === 'write_file') {
    if (typeof args.content !== 'string') throw new Error('content must be a string containing the complete file.');
    if (args.content.length > 400000) throw new Error('Content is too large for write_file (400,000 character limit).');

    const rel = matchSelectedPath(args.path, selected, workspace);
    const file = await resolveWorkspaceFile(workspace, rel);
    let current = '';
    try {
      current = await fs.readFile(file.abs, 'utf8');
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
    if (current === args.content) {
      const summary = `No changes to ${file.rel} (content is identical)`;
      return { ok: true, summary, output: `${summary}.` };
    }
    await backupBeforeWrite({ appHome, runId, workspace, rel: file.rel });
    await atomicWriteFile(file.abs, Buffer.from(args.content, 'utf8'));
    changed.add(file.rel);
    const summary = `Wrote ${file.rel} (${lineCount(args.content)} lines, ${args.content.length.toLocaleString('en-US')} chars)`;
    return { ok: true, summary, output: `${summary}.` };
  }

  throw new Error(`Unknown tool "${call.name}".`);
}

/**
 * Run one user turn against a model: build context, stream output, execute tool calls,
 * and (for chat-only models) collect proposed file changes.
 */
export async function runAgent({
  baseUrl,
  model,
  effort: effortInput,
  workspace,
  files,
  prompt,
  history,
  onEvent = () => {},
  signal,
  appHome,
  runId = randomUUID(),
  state = {},
}) {
  const effort = parseEffort(effortInput);
  const capabilities = new Set(Array.isArray(model.capabilities) ? model.capabilities : []);
  const supportsTools = capabilities.has('tools');
  const supportsThinking = capabilities.has('thinking');
  const cloud = Boolean(model.cloud);
  const numCtx = cloud ? null : computeNumCtx(model);
  const ctxTokens = cloud ? Math.min(Number(model.contextLength) || CLOUD_CONTEXT_TOKENS, CLOUD_CONTEXT_TOKENS) : numCtx;
  const promptText = String(prompt || '').trim();
  if (!promptText) throw new Error('Type a prompt first.');
  if (promptText.length > MAX_PROMPT_CHARS) {
    throw new Error(`That prompt is too long (${promptText.length.toLocaleString('en-US')} characters). Keep it under ${MAX_PROMPT_CHARS.toLocaleString('en-US')} characters.`);
  }

  state.runId = runId;
  if (!(state.changed instanceof Set)) state.changed = new Set();
  const changed = state.changed;

  const requestedFiles = Array.isArray(files)
    ? [...new Set(files.filter((item) => typeof item === 'string' && item.trim()))].slice(0, MAX_CHAT_FILES + 10)
    : [];
  const { files: loadedFiles, skipped } = await readSelectedFiles(workspace, requestedFiles);
  const selectedPaths = loadedFiles.map((file) => file.path);
  const selectedSet = new Set(selectedPaths);

  const warnings = [];
  for (const item of skipped) warnings.push(`${item.path} was skipped: ${item.reason}`);

  const systemBase = buildSystemBase({ workspace, selectedPaths, supportsTools, effort });
  const toolTokens = supportsTools ? estimateTokens(JSON.stringify(TOOL_DEFINITIONS)) + 24 : 0;
  const historyBudget = Math.min(3000, Math.floor(ctxTokens * 0.22));
  const trimmedHistory = trimHistory(history, historyBudget);
  const reserve = Math.min(effort.reserveTokens, Math.floor(ctxTokens * 0.4));
  const safety = 256;

  const fixedTokens =
    estimateTokens(systemBase) +
    toolTokens +
    estimateTokens(promptText) +
    trimmedHistory.tokens +
    trimmedHistory.messages.length * 8 +
    safety +
    8;
  if (fixedTokens + reserve > ctxTokens) {
    throw new Error(
      `This conversation is too large for ${model.name}'s context window. Start a new chat, shorten your message, or use a lower effort.`,
    );
  }

  const attachmentCharCap = cloud ? 120000 : Math.floor(ctxTokens * 0.9);
  const attachBudgetChars = Math.min(
    attachmentCharCap,
    Math.max(0, Math.floor((ctxTokens - fixedTokens - reserve) * 3.2)),
  );
  const allocation = allocateAttachments(loadedFiles, attachBudgetChars, { supportsTools });
  if (loadedFiles.length > 0 && allocation.blocks.length === 0) {
    throw new Error(
      'Not enough context space to attach the selected files. Start a new chat, shorten your message, pick fewer or smaller files, or use a lower effort.',
    );
  }
  warnings.push(...allocation.warnings);

  const attached = allocation.blocks.length
    ? `\n\n<attached_files>\n${allocation.blocks.join('')}</attached_files>`
    : '';
  const messages = [
    { role: 'system', content: `${systemBase}${attached}` },
    ...trimmedHistory.messages,
    { role: 'user', content: promptText },
  ];

  const initialTokens = estimateMessagesTokens(messages) + toolTokens;
  if (initialTokens > ctxTokens - Math.min(reserve, 1024)) {
    throw new Error(
      `The selected files and conversation do not fit in ${model.name}'s context window. Pick fewer or smaller files, start a new chat, or use a lower effort.`,
    );
  }

  for (const message of warnings) onEvent({ type: 'warning', message });

  let accumulatedContent = '';
  let usage = null;
  let finished = false;
  let stepsUsed = 0;

  async function streamStep(payload) {
    let stepContent = '';
    const toolCalls = [];
    let stepUsage = null;
    let received = false;

    const onChunk = (chunk) => {
      received = true;
      const message = chunk.message || {};
      if (typeof message.thinking === 'string' && message.thinking) {
        onEvent({ type: 'thinking', delta: message.thinking });
      }
      if (typeof message.content === 'string' && message.content) {
        stepContent += message.content;
        accumulatedContent += message.content;
        onEvent({ type: 'content', delta: message.content });
      }
      if (Array.isArray(message.tool_calls) && message.tool_calls.length) {
        toolCalls.push(...message.tool_calls);
      }
      if (chunk.done) {
        stepUsage = {
          promptTokens: chunk.prompt_eval_count ?? null,
          outputTokens: chunk.eval_count ?? null,
          totalDurationMs: chunk.total_duration ? Math.round(chunk.total_duration / 1e6) : null,
        };
      }
    };

    try {
      await streamChat({ baseUrl, payload, signal, onChunk });
    } catch (error) {
      const canRetryThink =
        !received &&
        error instanceof OllamaError &&
        error.status === 400 &&
        typeof payload.think === 'string' &&
        /think/i.test(error.message);
      if (canRetryThink) {
        await streamChat({ baseUrl, payload: { ...payload, think: true }, signal, onChunk });
      } else {
        throw error;
      }
    }
    return { content: stepContent, toolCalls, usage: stepUsage };
  }

  for (let step = 0; step < effort.maxSteps; step += 1) {
    if (signal?.aborted) throw abortError();
    stepsUsed = step + 1;

    const tokensNow = compactToolExchanges(messages, ctxTokens, toolTokens, 384);
    if (tokensNow + 256 > ctxTokens) {
      throw new Error(
        `The conversation no longer fits in ${model.name}'s context window. Start a new chat, pick fewer or smaller files, or use a lower effort.`,
      );
    }

    const options = { temperature: effort.temperature };
    if (numCtx) options.num_ctx = numCtx;
    const payload = { model: model.name, messages, stream: true, options };
    if (supportsTools) payload.tools = TOOL_DEFINITIONS;
    if (supportsThinking) payload.think = effort.think;

    const result = await streamStep(payload);
    if (result.usage) usage = result.usage;

    if (supportsTools && result.toolCalls.length > 0) {
      const calls = normalizeToolCalls(result.toolCalls, step);
      messages.push({ role: 'assistant', content: result.content || '', tool_calls: toolHistoryCalls(calls) });

      for (const call of calls) {
        if (signal?.aborted) throw abortError();
        onEvent({ type: 'tool_start', id: call.id, name: call.name, args: previewArgs(call.args) });
        let outcome;
        try {
          outcome = await executeTool({ call, workspace, selected: selectedSet, appHome, runId, changed });
        } catch (error) {
          const message = error?.message || 'Tool failed.';
          outcome = { ok: false, summary: message, output: `Error: ${message}` };
        }
        onEvent({
          type: 'tool_end',
          id: call.id,
          name: call.name,
          ok: outcome.ok,
          summary: outcome.summary,
          ...(outcome.ok ? {} : { error: outcome.summary }),
        });
        messages.push({ role: 'tool', tool_name: call.name, content: outcome.output });
      }
      continue;
    }

    finished = true;
    break;
  }

  if (!finished) {
    const message = `Stopped after ${effort.maxSteps} steps (the ${effort.label} effort limit). Ask Abhi to continue if you want it to keep going.`;
    warnings.push(message);
    onEvent({ type: 'warning', message });
  }

  let proposals = [];
  if (!supportsTools && accumulatedContent) {
    proposals = extractProposals(accumulatedContent, selectedSet, workspace);
    if (proposals.length) {
      try {
        await saveProposals({
          appHome,
          runId,
          workspace,
          proposals: proposals.map(({ path, content }) => ({ path, content })),
        });
        onEvent({
          type: 'proposal',
          runId,
          files: proposals.map((item) => ({ path: item.path, lines: item.lines, chars: item.content.length })),
        });
      } catch (error) {
        const message = `Could not save the proposed changes for applying: ${error.message}`;
        warnings.push(message);
        proposals = [];
        onEvent({ type: 'warning', message });
      }
    }
  }

  if (!accumulatedContent.trim() && changed.size === 0 && proposals.length === 0) {
    const message = `The model returned no answer${supportsThinking ? ' (its thinking may have used the whole context). Try Low effort, fewer files, or a new chat' : ''}.`;
    warnings.push(message);
    onEvent({ type: 'warning', message });
  }

  return {
    runId,
    changed: [...changed],
    proposals,
    warnings,
    content: accumulatedContent,
    usage,
    steps: stepsUsed,
  };
}
