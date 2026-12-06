# Usage

gety-reimpl runs as one host process with three front ends: the desktop
app (Windows), the `gy` command line (`gy --help`) and the REST/MCP
server. The desktop app embeds the host, so `gy …` commands and MCP
clients work while it runs; `gy serve` runs the same host without a UI.

## Desktop app

`gety-reimpl.exe` starts in the notification area; `gety-reimpl.exe --show`
also opens the search window. Starting it again while it runs only brings
the running instance's search window up (one instance per profile).

**First launch**: on a profile without sources the app asks what to index
(*Choose what to index*): your Documents, Desktop and Downloads (ticked)
and Pictures, every fixed drive as a whole-drive source (unticked), and
*Add folder…* for anything else. *Index* adds the ticked places (a folder
on a ticked drive is left to the drive); *Index*, *Skip* or closing the
window answers it for good (`<profile>\app-state.json`). The tray entry
*Choose what to index…* opens it again at any time; places already
indexed are marked.

**Tray menu** (right click; left click opens the search window): Open
search · the indexing status (documents indexed, pending, semantic
progress, errors) · Pause / Resume indexing · Add folder… · Choose what to
index… · Settings… · Open data folder · Quit.

**Language**: English or Simplified Chinese (`general.language`: `auto`
follows the Windows display language, `en`, `zh-CN`); *Settings →
General → Language* switches at once (the search window repaints, the
settings window reopens, the data-sharing prompt and every window opened
later follow).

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
| `Ctrl+Shift+C` | Copy the file itself, or the marked files (paste into a folder or a mail) |
| `Ctrl+click`, `Shift+click` | Mark several results; dragging a marked row drags them all out |
| `Ctrl+P`, or `Space` in the list | Open / close the preview |
| `F3` | System preview of the selected file (again: back to the text) |
| `Tab` | Move between the query box and the list (typing in the list continues the query) |
| `Alt+1` `Alt+2` `Alt+3` | Open the source / type / time filter |
| `Shift+F10`, menu key | Context menu of the selected document |
| `F5` | Search again |
| `Esc` | Clear the query; on an empty query, hide the window |

Mouse: a click selects, a double click opens, a right click shows our
actions above the Explorer context menu; clicking a title opens the
preview (or the file, see *Clicking a result title* below). Dragging a
result drops the file into Explorer, a mail or a chat window (copy or
link, never move; the shell's data object with `CF_HDROP`). The window
hides when it loses the focus.

The **preview** (right side) shows the document's extracted text with the
query terms highlighted, scrolled to the first match, under a header with
title, path, type, size and update time and the buttons *Open* and *Show
in folder*. Until a document's text is extracted, plain-text files
(`.txt`, `.md`, `.html`, `.csv`, source code, …) are previewed from the
file itself. Long documents show a 60,000-character window around the
first match.

Images (`jpg`, `jpeg`, `png`, `tif(f)`, `bmp`, `webp`, `gif`, `avif`) are
decoded with WIC (upright per their EXIF orientation), scaled to the pane
(aspect kept, never enlarged beyond 2×) and shown above their recognised
text; the header adds their pixel size. Formats without a WIC codec on
the machine (AVIF, WebP need the Store extensions) say so. Only the
selected image is kept in memory.

PDFs are shown as their pages, rendered with PDFium (the build the host
fetched for indexing; until it is present the extracted text is shown):
pages stack in a scrolling column at the pane's width, the view opens on
the first page that holds a query term (of the first 300), and the terms
are highlighted on the page where they are printed. Only the pages in
view and one on either side are rendered and kept; the header adds the
page count and a counter in the corner shows the page in view.
`Ctrl+PgUp`/`Ctrl+PgDn` turn pages; `Ctrl+wheel`, `Ctrl+plus`,
`Ctrl+minus` zoom from 50 % to 200 % and `Ctrl+0` goes back to the
pane's width; `Shift+wheel` scrolls a zoomed page sideways.

*System preview* (button in the pane, `F3`) shows the file with the
preview handler Windows has registered for its type — the one Explorer's
preview pane uses (Office documents, PDFs, fonts, …). The handler runs out
of process (`prevhost.exe`) in a child window of the pane and is unloaded
when the selection changes or the window hides; without a registered
handler the pane says so and keeps the text.

### Settings

*Settings…* (tray menu or the gear in the search window):

- **Sources**: the indexed folders with their document counts; *Add
  folder…*, *Remove* (the files stay on disk), *Rebuild*.
- **Indexing**: OCR, semantic search, pause indexing.
- **General**: the hotkey (applied at once), what clicking a result title
  does (`general.search_result_title_click_action`: show the preview, or
  open the file), the language (automatic, English, 简体中文) and data
  sharing (`general.data_sharing_control`: *Always allow*, or *Ask every
  time* an API or MCP client wants documents; see *Data sharing* below).
- **API and MCP keys**: create a key (shown once, with *Copy*), list and
  remove keys; the REST and MCP addresses.
- To use the MCP server from an AI app, create an MCP key here (or with
  `gy mcp add <name>`, which also prints a ready `mcpServers` entry) and
  add the MCP address and the key to the app's own configuration.
  gety-reimpl does not edit other applications' configuration files: the
  reference's *Connect AI apps* page is out of scope.

### Files and environment

The profile is `%APPDATA%\gety-reimpl` (`GY_HOME` moves it,
`GY_DATA_DIR` moves only the data folder); the app logs to
`<profile>\logs\app.log` and keeps its own small state (the wizard was
answered) in `<profile>\app-state.json`.

| Variable | Effect |
| --- | --- |
| `GY_HOME` | Profile folder (also isolates the single-instance lock) |
| `GY_APP_RENDER=hardware` | Draw with the GPU (default: software Direct2D, which keeps ~30 MB less resident) |
| `GY_APP_TRACE=1` | Timing lines for show / paint / warm-up in the log |

### Checks for developers

Nothing below shows a window on the desktop:

```bash
gety-reimpl.exe --screenshot out.png --query "budget" [--dark] [--scale 1.5] \
    [--width 1000 --height 620] [--no-preview] [--select N] [--type Markdown] [--results response.json] \
    [--lang auto|en|zh-CN]
gety-reimpl.exe --screenshot wizard.png --wizard [--lang zh-CN]
./scripts/app-check.sh            # screenshots into build/app/ + the self-test below
cargo test --release --target x86_64-pc-windows-gnu -p gy-app --test hidden_selftest -- --nocapture
```

`--screenshot` renders the search window offscreen (WIC bitmap, no window)
over the profile in `GY_HOME`, in the profile's language or `--lang`;
selecting an image result (`--select N`) shows the decoded image.
`--wizard` captures the scope wizard with sample places: its native
controls need a real window, which is created on a desktop made for the
capture (never the visible one). The self-test starts the app on a
private, invisible desktop with temporary `GY_HOME`, `APPDATA` and
`USERPROFILE`, drives the real windows with messages (no hotkey, no tray
icon; file opens, Explorer, clipboard and drags are recorded, not
performed — a drag's data object is built and read back) and reports
each check, the show latency and the memory use. It covers the wizard
(temporary folders as candidates), the language switch, image previews,
drag out, the system preview (the "no handler" path on `.hwpx`; the
`.txt` handler when the machine has one) and, when `GY_PDFIUM` names a
PDFium build, the PDF preview (`GY_PDFIUM=$PWD/re-cache/pdfium-win/bin/pdfium.dll
WSLENV=GY_PDFIUM/p` from WSL). `GY_SELFTEST_CAPTURE=<png>` also captures
the wizard, the image and PDF previews and the zh-CN window next to it.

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
gy doc <connector_id> <doc_id> [--page-start N] [--page-end N]   # whole text, or pages of a PDF
gy status                               # documents, pending, awaiting OCR, semantic progress, errors
gy index pause [--for 1h|today]         # holds OCR and embeddings; scanning and text extraction go on
gy index resume
gy index boost [--stop]                 # full speed until done (AC power only)
gy config list | get KEY | set KEY VALUE
gy api add NAME | gy mcp add NAME       # keys for REST / MCP clients (shown once)
gy mcp-proxy                            # stdio MCP bridge for clients that cannot speak HTTP
gy stop
```

The profile lives in `%APPDATA%\gety-reimpl` on Windows,
`~/Library/Application Support/gety-reimpl` on macOS and
`~/.local/share/gety-reimpl` (or `$XDG_DATA_HOME`) elsewhere; `GY_HOME`
overrides it. Search
results, keys and the REST/MCP interfaces follow the reference's, so a
client written for the reference only needs our URL and key.

### REST API

`gy api add NAME` prints a key (once) and the addresses. Every answer is
`{"ok": …, "data": …, "error": null | "CODE", "message": …, "ts": …}`:

```bash
KEY=gy_api_…
curl -s -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"query": "quarterly budget", "limit": 10, "semantic_search": false, "file_extensions": ["pdf"]}' \
  http://127.0.0.1:31226/api/v1/search                     # data: {length, results, semantic_status, total}
curl -s -H "Authorization: Bearer $KEY" http://127.0.0.1:31226/api/v1/connectors
curl -s -H "Authorization: Bearer $KEY" \
  "http://127.0.0.1:31226/api/v1/connectors/folder_1/docs/1a811a?page_start=3&page_end=4"   # data.doc.page_context
```

Results of PDFs carry `total_pages` and their snippets `page_num`. The
search body takes the reference's `SearchQuery` fields (`query`, `limit`,
`semantic_search`, `connector_names_filter`, `folders`,
`file_extensions`, `match_scopes`, `update_time_filter`, `sort_by`,
`sort_order`, `max_snippets`, `workspace`); `GET /api/v1/search?query=…`
and `GET /api/v1/status` are ours. Field-by-field:
[03-interfaces.md](reverse-engineering/03-interfaces.md).

### Checking an NTFS volume

`gy dev ntfs-check X: [--compare DIR] [--journal-test] [--show]` (Windows,
from an elevated prompt or with `gy-service` installed) runs the volume
source's own code on a live drive without a host: it reads the whole
Master File Table into a catalog (`VolumeBuilder`), compares it with a
directory walk of one folder (default `X:\Program Files`: names, kinds,
sizes), and with `--journal-test` follows the USN journal through a
scripted create / rename / move / modify / delete in a scratch folder in
the temp directory (which must be on that volume), applying the records
as the host does and checking the index after each step. It only reads
the volume and writes that scratch folder; the JSON report holds counts
and timings (size differences by kind, missing entries that are extra
hard links), and paths only with `--show`.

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

`gy config set general.data_sharing_control ask_every_time` (or *Ask every
time* in *Settings → General*) makes every
API or MCP request for document data (searches, document content) wait
for a Yes/No prompt from the desktop app naming the client's key and the
data asked for; unanswered prompts cancel the request after two minutes
(`DATA_SHARING_CANCELLED`), a No answers `DATA_SHARING_DECLINED`, and
`gy serve` without the app answers `DATA_SHARING_UNAVAILABLE`. Status,
source and workspace listings are not gated; the `gy` command line is
local and never asks.
Turning semantic search off (`gy config set general.semantic.enabled
false`) stops embedding and any model download.
