# Abhi

**A minimal desktop harness for your local Ollama models and the files you choose.**

Abhi is a small native desktop app (Electron) that lists the models installed in your local Ollama, lets you pick an effort level, choose a folder and tick the files you want to work on, then runs the model against those files. Models with tool support can read and edit the selected files directly; chat-only models propose complete replacements that you can apply with one click. Every change is backed up so you can undo it.

![Abhi screenshot](docs/screenshot.png)

## Features

- **Native desktop window** — its own window with custom controls and a native folder picker, no browser tab.
- **Your local models** — discovers Ollama on ports `11434`, `11435` or `11436` (or via `ABHI_OLLAMA_URL` / `OLLAMA_HOST`) and lists every installed model with size, quantization, context length and capabilities.
- **Effort levels** — Low / Medium / High control thinking and the tool-step budget.
- **Folder and file picker** — open a folder, expand directories, search, and tick up to 40 files.
- **Safe edits** — tool-using models get only three tools (`read_file`, `replace_in_file`, `write_file`), restricted to the files you selected inside the open folder.
- **Apply and Undo** — chat-only models propose files in `<file path="...">` blocks with an Apply button; every edit or apply is backed up and can be undone.
- **Streaming UI** — token streaming, collapsible thinking, tool activity cards, markdown rendering and a Stop button.
- **Stays on your machine** — the backend listens on `127.0.0.1` only, with no telemetry or accounts. (Requests to `-cloud` models are forwarded by your Ollama to Ollama Cloud.)

## Requirements

- Linux desktop (X11 or Wayland) for the launcher scripts. The Electron app itself should run on macOS/Windows with `npm start`, but it is only tested on Linux.
- Node.js 20 or newer (developed on Node 26).
- [Ollama](https://ollama.com) running locally with at least one model (`ollama list`).
- About 400 MB free disk for `node_modules` (Electron bundles Chromium).

## Getting started

```bash
git clone <your-repo-url> abhi
cd abhi
npm install        # the first install downloads the Electron runtime (~124 MB)
npm start
```

> The first `npm install` can take a few minutes on a slow connection while Electron downloads its binary.

### Install the desktop launcher (Linux)

```bash
./bin/install-desktop   # or: npm run desktop:install
```

This installs:

- **Abhi** in your application menu (`~/.local/share/applications/abhi.desktop`)
- an **Abhi** icon on your desktop (`~/Desktop/Abhi.desktop`)
- an `abhi` command in `~/.local/bin/abhi`

After that you can launch it like any other desktop app, with no terminal.

### Browser fallback

Not needed for normal use, but convenient while working on the UI:

```bash
npm run start:web   # serves the same UI at http://127.0.0.1:4173
```

## Using Abhi

1. **Pick a model and effort** in the left sidebar. Models marked `tools` can edit files directly; `chat only` models return proposed file blocks.
2. **Click the folder name** in the top bar to change the working folder. Use **Browse…** for the native folder chooser, type a path, or pick a recent folder.
3. **Tick files** in the Files column. Search or use a folder checkbox to select in bulk (up to 40 files in the UI, 60 sent to the backend at most).
4. **Type a request** and press `Enter` (`Shift+Enter` for a new line). **Stop** cancels a running request.
5. **Review changes**:
   - Tool-using models edit files in place. A reply with edits gets an **Undo** button.
   - Chat-only models show an **Apply changes** button for proposed files. Apply writes them; **Undo** restores the originals.

## How effort works

| Effort | Thinking | Max tool steps | Output tokens reserved |
| --- | --- | --- | --- |
| Low | off (`think: false`) | 5 | 1024 |
| Medium | on (`think: true`) | 10 | 2048 |
| High | `think: "high"` (falls back to `true` if Ollama rejects it) | 20 | 3072 |

Context sizing: `num_ctx` is set to 16,384 for models of 4B parameters or fewer and 8,192 otherwise, capped by the model's context length. Cloud models are sent without `num_ctx`.

Only models that declare the `tools` capability receive tool definitions. Other models are instructed to return changed files in this format, which Abhi extracts into proposals:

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
- Before its first change in a run, each file's original bytes are stored in `~/.local/share/abhi/runs/<runId>/manifest.json` (base64). Undo restores from there.
- Abhi has no telemetry, analytics or external requests. Requests go only to your Ollama endpoint (and to whatever that endpoint forwards them to, such as Ollama Cloud for `-cloud` models).

## Configuration

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `ABHI_OLLAMA_URL` | — | Force an Ollama endpoint (for example `http://127.0.0.1:11435`). Highest priority. |
| `OLLAMA_HOST` | — | Ollama's own variable, used when `ABHI_OLLAMA_URL` is not set. |
| `ABHI_HOME` | `~/.local/share/abhi` | Config, recent folders and run backups. |
| `ABHI_PORT` | `4173` | Port for the browser fallback (`node server.js`). |
| `ABHI_DEVTOOLS` | — | Set to `1` to enable extra devtools and a right-click Inspect item in the desktop app. |
| `ABHI_REMOTE_DEBUG_PORT` | — | Desktop only: expose Chromium remote debugging on `127.0.0.1:<port>` for automated UI testing. |

Without `ABHI_OLLAMA_URL` or `OLLAMA_HOST`, Abhi probes `127.0.0.1:11434`, `:11435` and `:11436` and prefers the first instance that actually has models.

On first launch Abhi opens the first of `~/Projects/projects`, `~/Projects`, `~/Documents`, `~/Desktop` that exists. The last folder you open is remembered in `config.json`.

## Project structure

```
electron/
  main.js          Electron main process: backend lifecycle, window, IPC, native folder dialog
  preload.cjs      contextBridge API exposed to the UI as window.abhiDesktop
src/
  app.js           Local HTTP server: static UI + JSON/NDJSON API
  agent.js         Prompt assembly, context budgeting, streaming chat loop, tools, proposals
  ollama.js        Ollama discovery, model metadata, streaming /api/chat client
  workspace.js     Folder tree, path safety, atomic writes, backups, undo, apply, zenity picker
  config.js        App paths and saved config
server.js          Standalone HTTP entry point (browser fallback / npm run start:web)
public/            Vanilla HTML/CSS/JS frontend (no build step)
bin/
  abhi             Desktop launcher (starts Electron without a terminal)
  install-desktop  Installs .desktop entries, the icon and the `abhi` symlink on Linux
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

`/api/chat` event types: `start`, `thinking`, `content`, `tool_start`, `tool_end`, `warning`, `proposal`, `done`, `error`.

## Development

```bash
npm test           # node:test suite; no Ollama, GPU or display needed
npm start          # desktop app
npm run start:web  # browser fallback at http://127.0.0.1:4173
```

The test suite spins up a fake Ollama HTTP server and temporary workspaces, so it runs offline and fast.

## Limitations

- The launcher scripts target Linux. On macOS/Windows, run `npm start`; the Electron shell and UI are written to be cross-platform but are only tested on Linux.
- There is no packaged installer yet (no AppImage, `.deb` or `.exe`). You run it from source with `npm start`, or through `bin/abhi` after installing dependencies.
- Text files only. Binary files are skipped, files are read up to 200 KB, and selection is capped at 40 files in the UI (60 sent to the backend). Folder trees list up to 4,000 files and skip dependency/build folders such as `node_modules`, `.git`, `dist`, `build` and `.venv`.
- Cloud models (for example `deepseek-v4.1-flash:1214-cloud`) need credits in your Ollama account. Without them Ollama returns HTTP 402, which Abhi shows in the chat.
- The window uses a custom title bar; moving and resizing rely on the desktop's Wayland/X11 window management.

## License

[MIT](LICENSE)
