# <img src="assets/icon.png" width="42" alt=""> Yantra

**Work with your files using local Ollama models.**  
Designed and developed by Abhijit Karmakar.

Choose a model and a folder, then ask Yantra to explain, review, edit, or create files. Models with tool support can read, create, edit, move and delete files and folders anywhere inside the open folder directly. Chat-only models suggest changes you can apply with one click. You can undo either kind of edit.

![Yantra screenshot](docs/screenshot.png)

## Features

- **Native desktop window** — a Rust GTK4 + WebKitGTK 6 window with custom controls and a native folder picker, no browser tab or Electron runtime.
- **Your local models** — discovers Ollama on ports `11434`, `11435` or `11436` (or via `YANTRA_OLLAMA_URL` / `OLLAMA_HOST`) and lists every installed model with size, quantization, context length and capabilities. Pull new models without leaving Yantra: click **+** next to Models, enter a name such as `qwen2.5:7b` (or pick an example), and watch download progress in a modal.
- **Effort levels** — Low / Medium / High control thinking and the tool-step budget.
- **Context window control** — choose Auto, 8K, 16K, 32K, 64K or 128K tokens for local models in the sidebar. Yantra forwards the chosen `num_ctx` to Ollama (capped by the model's maximum context length) and scales history/file budgeting to match. Cloud models keep their hosted window. `YANTRA_NUM_CTX` sets the default for Auto.
- **Folder and file picker** — open a folder, expand directories, search, and tick up to 40 files.
- **Full folder editing** — tool-using models can work on anything inside the open folder without ticking files first: `read_file`, `replace_in_file`, `write_file` (creates new files and parent folders automatically), `list_directory`, `create_directory`, `delete_file`, `move_file` and `create_pdf`. Paths outside the open folder and symlinks that escape it are rejected.
- **Safe edits** — writes are atomic, every created/edited/moved/deleted file is backed up, and **Undo** restores or removes it.
- **Web search and page reading** — turn on **Web search** in the sidebar to give tool-capable models two extra tools: `web_search` (DuckDuckGo HTML results, with a Wikipedia fallback) and `web_fetch` (reads public HTML, text and PDF pages, with private/local network addresses blocked). The model can research current topics and research papers, then cite the URLs it read; no files need to be selected. Both tools are off for chat-only models.
- **Terminal access** — turn on **Terminal** in the sidebar to give tool-capable models `run_command`: it runs shell commands (`bash -lc`) in the open folder with stdin closed, captures stdout/stderr and the exit code, and enforces a timeout (default 60s, max 10 minutes). The model can install packages, run scripts/tests/builds, verify changes and inspect command output; no selected files are required. For servers and watchers, `background: true` leaves the process running and returns its PID, log file (under `~/.local/share/yantra/terminal/`) and initial output, so the model can check startup and give you the local URL. Off for chat-only models.
- **Voice dictation** — click the microphone button in the composer and speak; click it again (or press `Esc`) and your speech is transcribed into the prompt at the cursor, ready to edit or run. Transcription runs locally with Whisper via `whisper.cpp` (Rust `whisper-rs`) — no cloud speech service and no Node runtime. The first dictation loads the default ggml model (about 150 MB, downloaded once from Hugging Face and cached under `~/.local/share/yantra/whisper`); after that it works offline. With **Voice parser** enabled, the selected Ollama model then cleans up the raw transcript (punctuation, casing, filler words) before it is inserted; if the parser fails, the raw transcript is inserted instead. Recordings are capped at 3 minutes (the UI records up to 2 minutes). The desktop app asks for microphone access the first time.
- **PDF preview before saving** — just ask for a PDF in the prompt (for example "Make a PDF about the water cycle" or "Save the summary as report.pdf") — no files need to be selected. Tool-using models call `create_pdf` themselves; for chat-only models, or if the tool call fails, Yantra renders the model's Markdown reply into a PDF. The result is kept as a private draft and shown as a card in the chat: **View** opens the PDF inside Yantra, **Download** writes it into the open folder at the suggested path, and **Discard** deletes the draft without saving anything. Nothing is written to the folder until you click Download; downloaded PDFs are backed up and **Undo** removes or restores them. If no file name is given, the suggested name is derived from the document's first heading (with `-2`, `-3`, … to avoid clashing with existing files). PDFs are generated with headless Chrome/Chromium, and parent folders are created automatically on download.
- **Apply and Undo** — chat-only models propose new or changed files (including new files in new folders) in `<file path="...">` blocks with an Apply button; every edit or apply is backed up and can be undone.
- **Streaming UI** — token streaming, collapsible thinking, tool activity cards, markdown rendering and a Stop button. Replies show prompt/output token usage and duration, and each reply has a one-click **Copy** button.
- **Starter prompts and chat export** — the welcome screen offers quick prompts (explain the project, review files, find bugs, write tests), and **Export** downloads the current conversation as a Markdown file from the top bar.
- **Stays on your machine by default** — the backend listens on `127.0.0.1` only, with no telemetry or accounts. Web tools only make external requests when **Web search** is enabled. (Requests to `-cloud` models are forwarded by your Ollama to Ollama Cloud.)

## Requirements

- Linux desktop (X11 or Wayland) for the native window and launcher scripts.
- A stable Rust toolchain with Cargo, plus `pkg-config`, a C compiler, CMake and Clang/libclang (needed to build the bundled `whisper.cpp` bindings).
- GTK 4.18+ and WebKitGTK 6.0 development packages for the desktop shell. On Debian/Ubuntu for example: `sudo apt install build-essential cmake clang libclang-dev pkg-config libgtk-4-dev libwebkitgtk-6.0-dev`. On Fedora: `sudo dnf install gcc gcc-c++ cmake clang clang-devel pkgconf-pkg-config gtk4-devel webkitgtk6.0-devel`.
- [Ollama](https://ollama.com) running locally with at least one model (`ollama list`).
- For PDF generation: Google Chrome or Chromium installed (`google-chrome-stable`, `google-chrome`, `chromium` or `chromium-browser` on `PATH`, or set `YANTRA_CHROME` to the executable). Everything else works without it.
- For voice dictation: a working microphone, and about 150 MB free disk for the default `ggml-base.en.bin` speech model (downloaded on first use; `Xenova/whisper-tiny.en` is about 75 MB).
- Server-only builds do not need GTK/WebKitGTK: `cargo build --release --no-default-features` builds the HTTP server and UI embeds only; add `--features voice` for offline speech recognition in that mode.

## Getting started

Clone this repository or use **Code → Download ZIP** on GitHub and extract it. Open a terminal in the folder containing `Cargo.toml`, then run:

```bash
cargo build --release
./target/release/yantra --desktop
```

Or `cargo run --release -- --desktop`. The first build compiles the Rust backend, GTK4/WebKitGTK shell and bundled `whisper.cpp`; after that the binary starts instantly and needs no Node or Electron runtime. Run without `--desktop` (or with `--server`) to serve only the browser UI at `http://127.0.0.1:4173`.

### Install the desktop launcher (Linux)

```bash
./bin/install-desktop
```

This installs:

- **Yantra** in your application menu (`~/.local/share/applications/yantra.desktop`)
- a **Yantra** icon on your desktop (`~/Desktop/Yantra.desktop`)
- a `yantra` command in `~/.local/bin/yantra`

After that you can launch it like any other desktop app, with no terminal.

### Browser fallback

Not needed for normal use, but convenient while working on the UI:

```bash
./target/release/yantra --server --port 4173   # or: cargo run --release -- --server
```

## Using Yantra

1. **Pick a model, effort and context** in the left sidebar. Models marked `tools` can edit files directly; `chat only` models return proposed file blocks. Use **Context** to request a larger window for local models (Auto, 8K, 16K, 32K, 64K or 128K tokens). Click **+** beside Models to pull a new Ollama model. **Options** under Context lets you toggle **Terminal** (let tool models run shell commands in the folder), **Web search** (search and fetch web pages) and **Voice parser** (clean up dictated text with the selected model).
2. **Click the folder name** in the top bar to change the working folder. Use **Browse…** for the native folder chooser, type a path, or pick a recent folder.
3. **Tick files** in the Files column if you want their contents attached to the prompt (search or use a folder checkbox to select in bulk; up to 40 files in the UI, 60 sent to the backend). Ticking is optional — tool models can list, read, create, edit, move and delete anything inside the open folder without selecting files first.
4. **Type a request** (or click a starter prompt on the welcome screen) and press `Enter` (`Shift+Enter` for a new line). **Stop** cancels a running request. Each finished reply shows token usage and has a **Copy** button; **Export** in the top bar saves the chat as Markdown. Or click the **mic** button and speak: the button pulses red while recording, shows a spinner while transcribing, and inserts the text at your cursor in the prompt. Click it again to stop, or click it while transcribing / press `Esc` to cancel.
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

Context sizing: use the **Context** selector in the sidebar to request 8K, 16K, 32K, 64K or 128K tokens (capped by the model's context length); **Auto** keeps the default sizing (16,384 for models of 4B parameters or fewer and 8,192 otherwise). Larger contexts consume more RAM/VRAM. You can also set `YANTRA_NUM_CTX` as the default when the UI is on Auto. Cloud models are sent without `num_ctx`.

Only models that declare the `tools` capability receive tool definitions. Other models are instructed to return changed files in this format, which Yantra extracts into proposals:

```
<file path="relative/path.txt">
complete new contents
</file>
```

## Privacy and safety

- Everything runs locally. The backend binds to `127.0.0.1` on a random free port (desktop) or port 4173 (browser fallback).
- File tools accept only paths that are inside the open folder. Files do not need to be ticked in the Files panel, and `write_file` can create new files and folders inside the open folder.
- Symlinks and paths that escape the workspace are rejected.
- Writes are atomic (temp file + rename) and keep the original file permissions.
- Before its first change in a run, each file's original bytes are stored in `~/.local/share/yantra/runs/<runId>/manifest.json` (base64). Undo restores from there; files created during the run are removed on Undo.
- PDF previews are drafts under `~/.local/share/yantra/drafts/` until you download or discard them; drafts older than 14 days are pruned automatically. The preview endpoint only accepts draft IDs from that folder.
- Voice dictation is processed locally by `whisper.cpp` on your machine; recordings are held in memory for the request and are not written to disk or sent to any speech service. The ggml speech model is downloaded once from Hugging Face on first use and cached under `~/.local/share/yantra/whisper/`. You can pre-copy the ggml file (for example `~/.local/share/yantra/whisper/ggml-base.en.bin`) for offline first use. When the voice parser is enabled, the transcript text is sent only to your local Ollama endpoint to be cleaned up.
- Web tools are opt-in via the **Web search** switch (the browser UI enables it by default; API calls must pass `web: true`). When enabled, search queries go to DuckDuckGo (falling back to Wikipedia) and `web_fetch` downloads the requested public pages/PDFs. Fetched content is treated as untrusted data in the prompt, and `web_fetch` refuses loopback, private, link-local and metadata addresses.
- Terminal access is opt-in via the **Terminal** switch (enabled by default in the browser UI; API calls must pass `terminal: true`). When enabled, `run_command` executes arbitrary shell commands with your user account's permissions; it can create or modify files outside Yantra's file-selection and backup/Undo system. Commands are non-interactive with a timeout, and the prompt tells the model not to run destructive commands unless you ask, but there is no command sandbox or allow-list. Background processes stay detached after Yantra exits until you stop them (`kill -- -<pid>`) or restart. Turn **Terminal** off if you do not want the model to run commands.
- Yantra has no telemetry or analytics. Requests go to your Ollama endpoint (and whatever that endpoint forwards them to, such as Ollama Cloud for `-cloud` models), to Hugging Face for the one-time speech-model download, and — only when web tools are enabled — to the search provider and pages the model fetches. Terminal commands run locally with your user permissions when terminal access is enabled.

## Configuration

Upgrading from Abhi? Yantra reuses `~/.local/share/abhi` if it contains your configuration and no Yantra configuration exists yet. Existing `ABHI_` environment variables still work as fallbacks.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `YANTRA_OLLAMA_URL` | — | Force an Ollama endpoint (for example `http://127.0.0.1:11435`). Highest priority. |
| `OLLAMA_HOST` | — | Ollama's own variable, used when `YANTRA_OLLAMA_URL` is not set. |
| `YANTRA_NUM_CTX` | auto | Default context window size (in tokens) when the sidebar Context selector is set to Auto, for example `32768`. Capped by the model's maximum context length; ignored for cloud models. |
| `YANTRA_HOME` | `~/.local/share/yantra` | Config, recent folders, PDF drafts, voice cache and run backups. |
| `YANTRA_PORT` | `4173` | Port for server mode (`yantra --server`; legacy `ABHI_PORT` also works). |
| `YANTRA_DESKTOP` | — | Set to `1` to default the `yantra` binary to desktop mode instead of server mode. |
| `YANTRA_DEVTOOLS` | — | Set to `1` to enable WebKit developer extras and the inspector in the desktop app. |
| `YANTRA_CHROME` | — | Absolute path to a Chrome/Chromium/Edge executable to use for `create_pdf`. Overrides auto-detection. |
| `YANTRA_WHISPER_MODEL` | `Xenova/whisper-base.en` | Speech model for voice dictation. Hugging Face IDs such as `Xenova/whisper-tiny.en` or multilingual `Xenova/whisper-base` are mapped to their ggml files; plain sizes (`tiny.en`, `base`, `small`, `large-v3-turbo`) or a local `.bin` path are also accepted. |
| `YANTRA_WHISPER_LANGUAGE` | `en` | Language code passed to multilingual Whisper models (ignored by English-only `.en` models). |
| `YANTRA_WHISPER_CACHE` | `~/.local/share/yantra/whisper` | Where ggml speech-model files are downloaded and cached. |
| `YANTRA_WHISPER_DTYPE` | `q8` | Legacy setting accepted for compatibility; ggml models used by `whisper.cpp` are already quantized. |
| `YANTRA_VOICE_PARSER_MODEL` | — | Ollama model used to clean up voice transcripts. When unset, the selected model is used. |

Without `YANTRA_OLLAMA_URL` or `OLLAMA_HOST`, Yantra probes `127.0.0.1:11434`, `:11435` and `:11436` and prefers the first instance that actually has models.

On first launch Yantra opens the first of `~/Projects/projects`, `~/Projects`, `~/Documents`, `~/Desktop` that exists. The last folder you open is remembered in `config.json`.

## Project structure

```
Cargo.toml         Rust package, features (`desktop`, `voice`) and dependencies
src/
  main.rs          CLI entry point: desktop mode (embedded server) or server-only mode
  desktop.rs       GTK4 + WebKitGTK 6 window, `window.yantraDesktop` bridge, folder picker
  lib.rs           Library modules used by the binary and integration tests
  app.rs           Local Axum server: embedded static UI + JSON/NDJSON API
  agent.rs         Prompt assembly, context budgeting, streaming chat loop, tools, proposals, PDF drafts
  ollama.rs        Ollama discovery, model metadata, streaming /api/chat and pull client
  workspace.rs     Folder tree, path safety, atomic writes, backups, undo, apply, zenity picker
  config.rs        App paths and saved config
  error.rs         Shared HTTP/application error type
  pdf.rs           Markdown → HTML → PDF rendering with headless Chrome/Chromium
  pdfs.rs          PDF draft store (preview, download marker, discard, pruning)
  voice.rs         Local `whisper.cpp` via whisper-rs: WAV decoding, ggml model download, transcription
  voice_parse.rs   Optional Ollama cleanup of raw voice transcripts
  terminal.rs      Shell command execution, background processes, logs, timeouts
  web.rs           Web search (DuckDuckGo/Wikipedia), safe page fetching and HTML/PDF text extraction
  tool_definitions.json  Tool schemas sent to Ollama models
public/            Vanilla HTML/CSS/JS frontend embedded in the binary (no build step)
bin/
  yantra           Desktop launcher (builds if needed, starts `yantra --desktop` detached)
  install-desktop  Installs .desktop entries, the icon and the `yantra` symlink on Linux
assets/icon.png    App icon (rendered from public/icon.svg)
docs/screenshot.png
tests/             Rust integration tests with a fake Ollama server and mock speech engine
```

### API reference

| Method | Route | Body | Description |
| --- | --- | --- | --- |
| `GET` | `/api/status` | — | App name/version, Ollama URL and current folder |
| `GET` | `/api/models` | — | Installed models and capabilities (`?refresh=1` bypasses the cache) |
| `GET` | `/api/workspace` | — | Current folder, file tree and recent folders |
| `POST` | `/api/workspace` | `{ path }` | Switch the working folder |
| `POST` | `/api/workspace/pick` | — | Open the native (zenity) folder picker in browser mode |
| `POST` | `/api/chat` | `{ model, prompt, effort?, files?, history?, web?, terminal? }` | Stream a run as NDJSON events |
| `POST` | `/api/apply` | `{ runId }` | Write the proposed files of a chat-only run |
| `POST` | `/api/undo` | `{ runId }` | Restore files changed or applied by a run |
| `GET` | `/api/pdf/:id` | — | Serve a PDF draft inline for the in-app preview |
| `POST` | `/api/pdf/:id/save` | — | Download a draft into the open folder at its suggested path (with backup/undo) |
| `POST` | `/api/pdf/:id/discard` | — | Delete a PDF draft |
| `GET` | `/api/voice/status` | — | Voice engine availability, model name, readiness and load error |
| `POST` | `/api/voice/warmup` | `{}` | Start loading the speech model in the background (coalesced) |
| `POST` | `/api/voice/transcribe` | `audio/wav` bytes | Transcribe a 16 kHz mono WAV recording and return `{ text, durationMs }`. Add `?parse=1&model=<name>` to clean up the text with an Ollama model (`YANTRA_VOICE_PARSER_MODEL` overrides `model`); the reply then also includes `parsed`, `rawText` and optionally `parseError` |

`/api/chat` event types: `start`, `thinking`, `content`, `tool_start`, `tool_end`, `pdf`, `warning`, `proposal`, `done`, `error`. A `pdf` event (and `done.pdfs`) carries `{ id, path, name, title, size }` for each generated preview; the `done` event's `changed` list only contains files actually written.

## Development

```bash
cargo test                           # offline test suite; no Ollama, GPU or display needed
cargo run --release -- --desktop     # native desktop app
cargo run --release -- --server      # browser fallback at http://127.0.0.1:4173
```

The Rust test suite spins up a fake Ollama HTTP server, a mock speech loader/transcriber and temporary workspaces, so it runs offline and fast. Voice tests decode synthetic WAV audio and never download the Whisper model. PDF integration tests use real headless Chrome/Chromium when available and skip automatically when it is not installed.

## Limitations

- The native desktop shell targets Linux (GTK4 + WebKitGTK 6). On other platforms, build with `--no-default-features` (optionally `--features voice`) and use the browser UI served by `--server` on `127.0.0.1`; the desktop shell is only implemented and tested on Linux.
- There is no packaged installer yet (no AppImage or `.deb`). You run it from source with `cargo run --release -- --desktop`, or through `bin/yantra` after installing the Rust and GTK/WebKitGTK build dependencies.
- Text files only. Binary files (including generated PDFs) are skipped when selected, files are read up to 200 KB, and selection is capped at 40 files in the UI (60 sent to the backend). Folder trees list up to 4,000 files and skip dependency/build folders such as `node_modules`, `.git`, `dist`, `build` and `.venv`.
- Automatic PDF export triggers when the prompt asks to make/create/generate/save/export/convert something to PDF (or says "as a PDF"); merely mentioning a PDF without asking to create one does not trigger it. Generated PDFs are shown as previews and are only written to the folder if you click **Download**. PDFs use Markdown (headings, emphasis, lists, code blocks, blockquotes, links, tables, horizontal rules); layout is A4 with a clean print stylesheet, and local images are not embedded.
- Voice dictation defaults to an English-optimized Whisper model; the first use needs internet access to download it (about 150 MB for `ggml-base.en.bin`), and the model is cached for offline use afterwards. A 3-minute recording cap keeps transcriptions responsive (the UI stops at 2 minutes); long prompts are still easiest to type. Dictated text is inserted into the prompt rather than sent automatically, so you can review or edit it first. The voice parser is a text-only Ollama pass (Whisper still does speech-to-text); it can be toggled off in the sidebar.
- Web search needs a model with the `tools` capability. `web_fetch` currently reads HTML, plain text and PDF links (PDF extraction needs `pdftotext` from Poppler); some sites (for example ResearchGate) block automated requests with HTTP 403/503, so the model may need to try another result. `web_search` uses DuckDuckGo's HTML endpoint, which can rate-limit occasional queries, and then falls back to Wikipedia.
- Terminal access needs a model with the `tools` capability. Commands run non-interactively (stdin closed, no TTY), so interactive programs and prompts are not supported; foreground commands are limited to 10 minutes. Background processes are detached and are not stopped when Yantra closes, and files changed by shell commands are not backed up or restored by Undo. Background process logs are kept under `~/.local/share/yantra/terminal/`.
- Cloud models (for example `deepseek-v4.1-flash:1214-cloud`) need credits in your Ollama account. Without them Ollama returns HTTP 402, which Yantra shows in the chat.
- The desktop window uses a custom title bar. Dragging it moves the native GTK window, and resizing follows the desktop's Wayland/X11 window management.

## License

Copyright © 2026 Abhijit Karmakar. Anyone may use and share unmodified copies
of Yantra for free, including for commercial use. Include the [license](LICENSE)
with every copy you share. Changes to the code require prior written
permission from Abhijit Karmakar, even for private use.
