# Usage

gety-reimpl runs as one host process with three front ends: the desktop
app (Windows), the `gy` command line (`gy --help`) and the REST/MCP
server. The desktop app embeds the host, so `gy …` commands and MCP
clients work while it runs; `gy serve` runs the same host without a UI.

## Desktop app

`gety-reimpl.exe` starts in the notification area; `gety-reimpl.exe --show`
also opens the search window. Starting it again while it runs only brings
the running instance's search window up (one instance per profile).

**Tray menu** (right click; left click opens the search window): Open
search · the indexing status (documents indexed, pending, semantic
progress, errors) · Pause / Resume indexing · Add folder… · Settings… ·
Open data folder · Quit.

**Hotkey**: `general.hotkey` (default `Alt+Space`) shows the search window
or hides it when it is in front. Accepted forms: `Alt+Space`,
`Ctrl+Shift+F`, `Win+F1`, `CommandOrControl+Space`, a lone `F1`–`F24`.

### Search window

Type to search: results follow as you type (titles, full text and meaning,
fused into one ranking). The filter row narrows by source, type (documents,
PDF, Word, Excel, PowerPoint, Markdown, text, images) and update time (7
days, 30 days, this year). A notice says when semantic search is still
loading and results come from titles and full text only.

| Key | Action |
| --- | --- |
| `↑` `↓` `PgUp` `PgDn` | Move the selection (more results load at the end of the list) |
| `Enter` | Open the selected document |
| `Ctrl+Enter` | Show it in Explorer |
| `Ctrl+C` | Copy its path (with text selected in the query box: copy that text) |
| `Ctrl+Shift+C` | Copy the file itself (paste into a folder or a mail) |
| `Ctrl+P`, or `Space` in the list | Open / close the preview |
| `Tab` | Move between the query box and the list (typing in the list continues the query) |
| `Alt+1` `Alt+2` `Alt+3` | Open the source / type / time filter |
| `Shift+F10`, menu key | Context menu of the selected document |
| `F5` | Search again |
| `Esc` | Clear the query; on an empty query, hide the window |

Mouse: a click selects, a double click opens, a right click shows our
actions above the Explorer context menu; clicking a title opens the
preview (or the file, see *Clicking a result title* below). The window
hides when it loses the focus.

The **preview** (right side) shows the document's extracted text with the
query terms highlighted, scrolled to the first match, under a header with
title, path, type, size and update time and the buttons *Open* and *Show
in folder*. Until a document's text is extracted, plain-text files
(`.txt`, `.md`, `.html`, `.csv`, source code, …) are previewed from the
file itself. Long documents show a 60,000-character window around the
first match.

### Settings

*Settings…* (tray menu or the gear in the search window):

- **Sources**: the indexed folders with their document counts; *Add
  folder…*, *Remove* (the files stay on disk), *Rebuild*.
- **Indexing**: OCR, semantic search, pause indexing.
- **Search window**: the hotkey (applied at once) and what clicking a
  result title does (`general.search_result_title_click_action`: show the
  preview, or open the file).
- **API and MCP keys**: create a key (shown once, with *Copy*), list and
  remove keys; the REST and MCP addresses.
- **Connect AI apps**: writes the gety-reimpl MCP server into
  - Claude Desktop — `%APPDATA%\Claude\claude_desktop_config.json`,
    `mcpServers.gety` running `gy.exe mcp-proxy --key …` (stdio bridge;
    `gy.exe` must sit next to `gety-reimpl.exe`);
  - Cursor — `%USERPROFILE%\.cursor\mcp.json`, `mcpServers.gety` with the
    HTTP MCP `url` and an `Authorization` header;
  - VS Code — `%APPDATA%\Code\User\mcp.json`, `servers.gety` with
    `type: http`, `url` and `headers`.

  Each connection gets its own MCP key (named after the app). The files are
  edited in place: other entries and settings keep their values and order,
  the write is atomic, and our entry carries `"_managedBy": "gety-reimpl"`.
  A `gety` entry without that mark is the user's and is never overwritten
  or removed; nothing is created for an app that is not installed. VS
  Code's comments are dropped when the file is rewritten. Restart the app
  after connecting.

### Files and environment

The profile is `%APPDATA%\gety-reimpl` (`GY_HOME` moves it,
`GY_DATA_DIR` moves only the data folder); the app logs to
`<profile>\logs\app.log`.

| Variable | Effect |
| --- | --- |
| `GY_HOME` | Profile folder (also isolates the single-instance lock) |
| `GY_APP_RENDER=hardware` | Draw with the GPU (default: software Direct2D, which keeps ~30 MB less resident) |
| `GY_APP_TRACE=1` | Timing lines for show / paint / warm-up in the log |

### Checks for developers

Nothing below shows a window on the desktop:

```bash
gety-reimpl.exe --screenshot out.png --query "budget" [--dark] [--scale 1.5] \
    [--width 1000 --height 620] [--no-preview] [--select N] [--type Markdown] [--results response.json]
./scripts/app-check.sh            # screenshots into build/app/ + the self-test below
cargo test --release --target x86_64-pc-windows-gnu -p gy-app --test hidden_selftest -- --nocapture
```

`--screenshot` renders the search window offscreen (WIC bitmap, no window)
over the profile in `GY_HOME`. The self-test starts the app on a private,
invisible desktop with temporary `GY_HOME`, `APPDATA` and `USERPROFILE`,
drives the real windows with messages (no hotkey, no tray icon; file
opens, Explorer and clipboard are recorded, not performed) and reports
each check, the show latency and the memory use.

## Host and command line

`gy serve` runs the host without a window (any platform); every other
`gy` command talks to the running host over its local socket (a named
pipe on Windows, a Unix socket elsewhere), like the reference's `gety`
CLI, and accepts the same global `--json` and `--host` options.

```bash
gy serve [--api-port N]                 # host: CLI socket, REST + MCP on 127.0.0.1:31226, web UI at /
gy connector add ~/Documents --name Docs
gy connector configure folder_1 --schedule daily --at 03:00   # re-scan on a schedule instead of watching
gy connector configure folder_1 --schedule default            # back to watching for changes
gy search "quarterly budget" [-n 20] [--ext pdf,md] [--no-semantic-search] [--match-scope title]
gy doc get <connector_id> <doc_id>
gy status                               # documents, pending, awaiting OCR, semantic progress, errors
gy index pause [--for 1h|today]         # holds OCR and embeddings; scanning and text extraction go on
gy index resume
gy index boost [--stop]                 # full speed until done (AC power only)
gy config list | get KEY | set KEY VALUE
gy api add NAME | gy mcp add NAME       # keys for REST / MCP clients (shown once)
gy mcp clients                          # AI apps found on this machine and whether they are connected
gy mcp connect codex                    # create a key for the app and write its MCP entry (or print a link)
gy mcp disconnect codex                 # remove our entry and the app's key
gy mcp-proxy                            # stdio MCP bridge for clients that cannot speak HTTP
gy stop
```

The profile lives in `%APPDATA%\gety-reimpl` on Windows,
`~/Library/Application Support/gety-reimpl` on macOS and
`~/.local/share/gety-reimpl` (or `$XDG_DATA_HOME`) elsewhere; `GY_HOME`
overrides it. Search
results, keys and the REST/MCP interfaces follow the reference's, so a
client written for the reference only needs our URL and key.

### Models and downloads

Nothing large ships with the program; each piece is a pinned download,
checked against its size and SHA-256, fetched the first time it is needed
and resumed if interrupted:

| What | When | Where |
| --- | --- | --- |
| multilingual-e5-small (int8 ONNX, ~118 MB) | semantic search is on (default) and no model folder is set | `<data>/models/multilingual-e5-small` |
| PP-OCRv5 mobile detection + recognition (~21 MB) | OCR is on and an image needs it | `<data>/models/pp-ocrv5-mobile-*` |
| PDFium (~4 MB) | the first PDF | `<data>/runtime/pdfium` (`GY_PDFIUM` names an existing library instead) |
| Deno runtime | the first custom connector | `<data>/runtime/deno` |

To search with the reference application's own embedding model, point the
host at its installed folder (read in place, never copied):

```bash
gy config set general.semantic.model_dir "C:\Users\<you>\AppData\Roaming\ai.gety\data\models\gety-ai\gety-embed-v0\<revision>"
```

A vector store built with one model is rebuilt when the model changes.

### Offline machines and moving the data folder

```bash
gy assets export assets.tar.gz      # on a machine with the models and runtimes downloaded
gy assets import assets.tar.gz      # on the offline machine: every file is checked, then installed
gy data where                       # the data folder in use
gy stop && gy data move D:\gety-data # copy, check, switch, then remove the old folder
```

A package carries `models/` and `runtime/` only (no settings, keys or
indexes) with a SHA-256 manifest; known models are also checked against
their pinned hashes. A moved data folder is found again through
`data-location.txt` in the profile.

### OCR

Images and the pages of PDFs that have no text layer (scans) are
recognised in a second, deep pass after their files are indexed: one
background-priority thread, paused with `gy index pause` or on battery
when battery saver is preferred; `gy status` counts the documents still
awaiting it. Turn it off with `gy config set general.ocr.enabled false`
or per type through `file_type_policies.<type>.ocr`. Recognition uses
the open PP-OCRv5 mobile models (Latin and Chinese scripts, ~21 MB,
fetched on first use) and needs no platform OCR.

### Data sharing

`gy config set general.data_sharing_control ask_every_time` makes every
API or MCP request for document data (searches, document content) wait
for a Yes/No prompt from the desktop app naming the client's key and the
data asked for; unanswered prompts cancel the request after two minutes
(`DATA_SHARING_CANCELLED`), a No answers `DATA_SHARING_DECLINED`, and
`gy serve` without the app answers `DATA_SHARING_UNAVAILABLE`. Status,
source and workspace listings are not gated; the `gy` command line is
local and never asks.
Turning semantic search off (`gy config set general.semantic.enabled
false`) stops embedding and any model download.
