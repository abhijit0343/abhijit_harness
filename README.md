# <img src="assets/icon.png" width="42" alt=""> Yantra

**Work with your files using local Ollama models.**  
Designed and developed by Abhijit Karmakar.

Choose a model, select files, and ask Yantra to explain, review, or edit them. Models with tool support can edit selected files directly. Chat-only models suggest changes you can apply with one click. You can undo either kind of edit.

![Yantra screenshot](docs/screenshot.png)

## Features

- **Native desktop window** — its own window with custom controls and a native folder picker, no browser tab.
- **Your local models** — discovers Ollama on ports `11434`, `11435` or `11436` (or via `YANTRA_OLLAMA_URL` / `OLLAMA_HOST`) and lists every installed model with size, quantization, context length and capabilities.
- **Effort levels** — Low / Medium / High control thinking and the tool-step budget.
- **Folder and file picker** — open a folder, expand directories, search, and tick up to 40 files.
- **Safe edits** — tool-using models get only four tools (`read_file`, `replace_in_file`, `write_file`, `create_pdf`). File reads/edits are restricted to the files you selected inside the open folder.
- **Voice dictation** — click the microphone button in the composer and speak; click it again (or press `Esc`) and your speech is transcribed into the prompt at the cursor, ready to edit or run. Transcription runs locally with Whisper via Transformers.js — no cloud speech service. The first dictation loads the default model (about 75 MB, downloaded once from Hugging Face and cached under `~/.local/share/yantra/whisper`); after that it works offline. Recordings are capped at 2 minutes. The desktop app asks for microphone access the first time.
- **PDF preview before saving** — just ask for a PDF in the prompt (for example "Make a PDF about the water cycle" or "Save the summary as report.pdf") — no files need to be selected. Tool-using models call `create_pdf` themselves; for chat-only models, or if the tool call fails, Yantra renders the model's Markdown reply into a PDF. The result is kept as a private draft and shown as a card in the chat: **View** opens the PDF inside Yantra, **Download** writes it into the open folder at the suggested path, and **Discard** deletes the draft without saving anything. Nothing is written to the folder until you click Download; downloaded PDFs are backed up and **Undo** removes or restores them. If no file name is given, the suggested name is derived from the document's first heading (with `-2`, `-3`, … to avoid clashing with existing files). PDFs are generated with headless Chrome/Chromium, and parent folders are created automatically on download.
- **Apply and Undo** — chat-only models propose files in `<file path="...">` blocks with an Apply button; every edit or apply is backed up and can be undone.
- **Streaming UI** — token streaming, collapsible thinking, tool activity cards, markdown rendering and a Stop button.
- **Stays on your machine** — the backend listens on `127.0.0.1` only, with no telemetry or accounts. (Requests to `-cloud` models are forwarded by your Ollama to Ollama Cloud.)

## Requirements

- Linux desktop (X11 or Wayland) for the launcher scripts. The Electron app itself should run on macOS/Windows with `npm start`, but it is only tested on Linux.
- [Node.js](https://nodejs.org/) 22.12.0 or newer with npm.
- [Ollama](https://ollama.com) running locally with at least one model (`ollama list`).
- For PDF generation: Google Chrome or Chromium installed (`google-chrome-stable`, `google-chrome`, `chromium` or `chromium-browser` on `PATH`, or set `YANTRA_CHROME` to the executable). Everything else works without it.
- For voice dictation: a working microphone, and about 75 MB free disk for the default speech model (downloaded on first use). No extra system packages are needed.
- About 800 MB free disk for `node_modules` (Electron bundles Chromium, plus the ONNX runtime used for local speech recognition).

## Getting started

Clone this repository or use **Code → Download ZIP** on GitHub and extract it. Open a terminal in the folder containing `package.json`, then run:

```bash
npm ci
npm start
```

The first launch may take a few minutes while Electron downloads its runtime.

### Install the desktop launcher (Linux)

```bash
./bin/install-desktop   # or: npm run desktop:install
```

This installs:

- **Yantra** in your application menu (`~/.local/share/applications/yantra.desktop`)
- a **Yantra** icon on your desktop (`~/Desktop/Yantra.desktop`)
- a `yantra` command in `~/.local/bin/yantra`

After that you can launch it like any other desktop app, with no terminal.

### Browser fallback

Not needed for normal use, but convenient while working on the UI:

```bash
npm run start:web   # serves the same UI at http://127.0.0.1:4173
```

## Using Yantra

1. **Pick a model and effort** in the left sidebar. Models marked `tools` can edit files directly; `chat only` models return proposed file blocks.
2. **Click the folder name** in the top bar to change the working folder. Use **Browse…** for the native folder chooser, type a path, or pick a recent folder.
3. **Tick files** in the Files column. Search or use a folder checkbox to select in bulk (up to 40 files in the UI, 60 sent to the backend at most).
4. **Type a request** and press `Enter` (`Shift+Enter` for a new line). **Stop** cancels a running request. Or click the **mic** button and speak: the button pulses red while recording, shows a spinner while transcribing, and inserts the text at your cursor in the prompt. Click it again to stop, or click it while transcribing / press `Esc` to cancel.
5. **Review changes**:
   - Tool-using models edit files in place. A reply with edits gets an **Undo** button.
   - Chat-only models show an **Apply changes** button for proposed files. Apply writes them; **Undo** restores the originals.
   - Generated PDFs appear as a preview card (not saved yet): **View** opens the PDF in a viewer inside Yantra, **Download** saves it into the open folder and adds it to the changed-files list (with **Undo**), and **Discard** throws the preview away.

### Using agents

Ask “Use 3 agents to review the selected files” or “Ask two agents to compare these approaches.” Yantra runs up to five separate, read-only calls to the selected Ollama model, one at a time. Each agent sees the same input and a different focus, without seeing the other replies. Click **Review · 5 agents** on a specific PDF card to get five individual verdicts.

### Reviewing a PDF preview

Click **Review** on a preview, or ask “Use 5 agents to review the PDF” for up to five independent calls to the selected model. Reviews cover the text, not visual layout, and appear in chat. By default Yantra uses the latest non-discarded preview in the chat. Name a preview explicitly (e.g. `Review java-strings-guide.pdf`) to recover the newest matching draft in the current folder after a restart. Older drafts without stored Markdown require `pdftotext` (Poppler).

## How effort works

| Effort | Thinking | Max tool steps | Output tokens reserved |
| --- | --- | --- | --- |
| Low | off (`think: false`) | 5 | 1024 |
| Medium | on (`think: true`) | 10 | 2048 |
| High | `think: "high"` (falls back to `true` if Ollama rejects it) | 20 | 3072 |

Context sizing: `num_ctx` is set to 16,384 for models of 4B parameters or fewer and 8,192 otherwise, capped by the model's context length. Cloud models are sent without `num_ctx`.

Only models that declare the `tools` capability receive tool definitions. Other models are instructed to return changed files in this format, which Yantra extracts into proposals:

```
<file path="relative/path.txt">
complete new contents
</file>
```

## Privacy and safety

- Everything runs locally. The backend binds to `127.0.0.1` on a random free port (desktop) or port 4173 (browser fallback).
- File tools accept only paths that are inside the open folder **and** in your selected file list.
- Symlinks and paths that escape the workspace are rejected.
- Writes are atomic (temp file + rename) and keep the original file permissions.
- Before its first change in a run, each file's original bytes are stored in `~/.local/share/yantra/runs/<runId>/manifest.json` (base64). Undo restores from there.
- PDF previews are drafts under `~/.local/share/yantra/drafts/` until you download or discard them; drafts older than 14 days are pruned automatically. The preview endpoint only accepts draft IDs from that folder.
- Voice dictation is processed locally by Whisper on your machine; recordings are held in memory for the request and are not written to disk or sent to any speech service. The speech model is downloaded once from Hugging Face on first use and cached under `~/.local/share/yantra/whisper/`. You can pre-copy the cache for offline first use.
- Yantra has no telemetry, analytics or external requests. Requests go only to your Ollama endpoint (and to whatever that endpoint forwards them to, such as Ollama Cloud for `-cloud` models), plus the one-time speech-model download from Hugging Face if you use voice input.

## Configuration

Upgrading from Abhi? Yantra reuses `~/.local/share/abhi` if it contains your configuration and no Yantra configuration exists yet. Existing `ABHI_` environment variables still work as fallbacks.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `YANTRA_OLLAMA_URL` | — | Force an Ollama endpoint (for example `http://127.0.0.1:11435`). Highest priority. |
| `OLLAMA_HOST` | — | Ollama's own variable, used when `YANTRA_OLLAMA_URL` is not set. |
| `YANTRA_HOME` | `~/.local/share/yantra` | Config, recent folders and run backups. |
| `YANTRA_PORT` | `4173` | Port for the browser fallback (`node server.js`). |
| `YANTRA_DEVTOOLS` | — | Set to `1` to enable extra devtools and a right-click Inspect item in the desktop app. |
| `YANTRA_REMOTE_DEBUG_PORT` | — | Desktop only: expose Chromium remote debugging on `127.0.0.1:<port>` for automated UI testing. |
| `YANTRA_CHROME` | — | Absolute path to a Chrome/Chromium/Edge executable to use for `create_pdf`. Overrides auto-detection. |
| `YANTRA_WHISPER_MODEL` | `Xenova/whisper-base.en` | Hugging Face model ID for voice dictation. Use `Xenova/whisper-tiny.en` for a smaller/faster model, or a multilingual model such as `Xenova/whisper-base` for non-English speech. |
| `YANTRA_WHISPER_LANGUAGE` | `en` | Language code passed to multilingual Whisper models (ignored by English-only `.en` models). |
| `YANTRA_WHISPER_CACHE` | `~/.local/share/yantra/whisper` | Where speech-model files are cached. |
| `YANTRA_WHISPER_DTYPE` | `q8` | Transformers.js dtype used to load the speech model. |

Without `YANTRA_OLLAMA_URL` or `OLLAMA_HOST`, Yantra probes `127.0.0.1:11434`, `:11435` and `:11436` and prefers the first instance that actually has models.

On first launch Yantra opens the first of `~/Projects/projects`, `~/Projects`, `~/Documents`, `~/Desktop` that exists. The last folder you open is remembered in `config.json`.

## Project structure

```
electron/
  main.js          Electron main process: backend lifecycle, window, IPC, native folder dialog
  preload.cjs      contextBridge API exposed to the UI as window.yantraDesktop
src/
  app.js           Local HTTP server: static UI + JSON/NDJSON API
  agent.js         Prompt assembly, context budgeting, streaming chat loop, tools, proposals, PDF drafts
  pdf.js           Markdown → HTML → PDF rendering with headless Chrome/Chromium
  pdfs.js          PDF draft store (preview, download marker, discard, pruning)
  voice.js         Local Whisper dictation: WAV decoding, model loading, transcription
  ollama.js        Ollama discovery, model metadata, streaming /api/chat client
  workspace.js     Folder tree, path safety, atomic writes, backups, undo, apply, zenity picker
  config.js        App paths and saved config
server.js          Standalone HTTP entry point (browser fallback / npm run start:web)
public/            Vanilla HTML/CSS/JS frontend (no build step)
bin/
  yantra           Desktop launcher (starts Electron without a terminal)
  install-desktop  Installs .desktop entries, the icon and the `yantra` symlink on Linux
assets/icon.png    App icon (rendered from public/icon.svg)
docs/screenshot.png
tests/             node:test suite with a fake Ollama server
```

### API reference

| Method | Route | Body | Description |
| --- | --- | --- | --- |
| `GET` | `/api/status` | — | App name/version, Ollama URL and current folder |
| `GET` | `/api/models` | — | Installed models and capabilities (`?refresh=1` bypasses the cache) |
| `GET` | `/api/workspace` | — | Current folder, file tree and recent folders |
| `POST` | `/api/workspace` | `{ path }` | Switch the working folder |
| `POST` | `/api/workspace/pick` | — | Open the native (zenity) folder picker in browser mode |
| `POST` | `/api/chat` | `{ model, prompt, effort?, files?, history? }` | Stream a run as NDJSON events |
| `POST` | `/api/apply` | `{ runId }` | Write the proposed files of a chat-only run |
| `POST` | `/api/undo` | `{ runId }` | Restore files changed or applied by a run |
| `GET` | `/api/pdf/:id` | — | Serve a PDF draft inline for the in-app preview |
| `POST` | `/api/pdf/:id/save` | — | Download a draft into the open folder at its suggested path (with backup/undo) |
| `POST` | `/api/pdf/:id/discard` | — | Delete a PDF draft |
| `GET` | `/api/voice/status` | — | Voice engine availability, model name, readiness and load error |
| `POST` | `/api/voice/warmup` | `{}` | Start loading the speech model in the background (coalesced) |
| `POST` | `/api/voice/transcribe` | `audio/wav` bytes | Transcribe a 16 kHz mono WAV recording and return `{ text, durationMs }` |

`/api/chat` event types: `start`, `thinking`, `content`, `tool_start`, `tool_end`, `pdf`, `warning`, `proposal`, `done`, `error`. A `pdf` event (and `done.pdfs`) carries `{ id, path, name, title, size }` for each generated preview; the `done` event's `changed` list only contains files actually written.

## Development

```bash
npm test           # node:test suite; no Ollama, GPU or display needed
npm start          # desktop app
npm run start:web  # browser fallback at http://127.0.0.1:4173
```

The test suite spins up a fake Ollama HTTP server, a fake speech transcriber and temporary workspaces, so it runs offline and fast. Voice tests decode synthetic WAV audio and never download the Whisper model.

## Limitations

- The launcher scripts target Linux. On macOS/Windows, run `npm start`; the Electron shell and UI are written to be cross-platform but are only tested on Linux.
- There is no packaged installer yet (no AppImage, `.deb` or `.exe`). You run it from source with `npm start`, or through `bin/yantra` after installing dependencies.
- Text files only. Binary files (including generated PDFs) are skipped when selected, files are read up to 200 KB, and selection is capped at 40 files in the UI (60 sent to the backend). Folder trees list up to 4,000 files and skip dependency/build folders such as `node_modules`, `.git`, `dist`, `build` and `.venv`.
- Automatic PDF export triggers when the prompt asks to make/create/generate/save/export/convert something to PDF (or says "as a PDF"); merely mentioning a PDF without asking to create one does not trigger it. Generated PDFs are shown as previews and are only written to the folder if you click **Download**. PDFs use Markdown (headings, emphasis, lists, code blocks, blockquotes, links, tables, horizontal rules); layout is A4 with a clean print stylesheet, and local images are not embedded.
- Voice dictation defaults to an English-optimized Whisper model; the first use needs internet access to download it (about 75 MB), and the model is cached for offline use afterwards. A 2-minute recording cap keeps transcriptions responsive; long prompts are still easiest to type. Dictated text is inserted into the prompt rather than sent automatically, so you can review or edit it first.
- Cloud models (for example `deepseek-v4.1-flash:1214-cloud`) need credits in your Ollama account. Without them Ollama returns HTTP 402, which Yantra shows in the chat.
- The window uses a custom title bar; moving and resizing rely on the desktop's Wayland/X11 window management.

## License

Copyright © 2026 Abhijit Karmakar. Anyone may use and share unmodified copies
of Yantra for free, including for commercial use. Include the [license](LICENSE)
with every copy you share. Changes to the code require prior written
permission from Abhijit Karmakar, even for private use.
