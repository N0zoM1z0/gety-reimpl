# 07 — Custom (Deno) Connectors

How the reference runs third-party connectors written in TypeScript: the
manifest, the permission sandbox, the process and wire protocol, the SDK
an author programs against, and how connectors are installed, updated and
scheduled. Sources: the connector documentation and JSON Schemas shipped
in `resources/deno/` of the install, the help of `gety connector …`, the
host's error strings, and experiments with the matching Deno release
(2.8.1). The reference's own runner and SDK code is not reproduced here;
gety-reimpl ships its own implementation of the same contract
(`crates/connect`).

## Moving parts

```text
 host ──spawn──▶ deno run <flags> <runner> <connector root> <entry>
   │  stdin:  one StartFrame line, then nothing; closing stdin = cancel
   │  stdout: NDJSON frames (batch | log | poll_done | error)
   │  stderr: drained into the host log
   └─ applies batches to the connector's document table; after a complete,
      successful poll it stores the last state checkpoint
```

One Deno process runs per poll (sync); it exits when the poll ends. The
runner is a host-owned TypeScript module that reads the StartFrame,
imports the connector's entry module, instantiates its default export and
streams what `poll()` yields. The import specifier
`@gety-ai/connector-sdk` is resolved through an import map to the SDK the
host ships, so connector packages do not need to bundle it.

## Manifest

`manifest.json` at the connector root (for npm packages: the `gety`
object of `package.json`, see below). Unknown keys are rejected; every
optional key may be `null` except `permissions`, which may be omitted but
not set to `null`.

| Field | Type | Rule |
| --- | --- | --- |
| `id` | string | `^[a-z0-9][a-z0-9_-]*$`; also the connector id in the host. Prefix it with the author's name |
| `name` | string | Display name |
| `version` | string | SemVer 2.0 (`1.2.0`, `1.3.0-beta.1+build.5`) |
| `min_gety_app_version` | string | SemVer; the host refuses the connector when it is newer than the app ("manifest requires Gety X or newer") |
| `entry` | string | Non-empty relative path inside the connector root (no absolute path, no `..` escaping) |
| `capabilities` | array | Non-empty; the only value is `"data-source"` |
| `description`, `icon` | string | `icon` is a relative path inside the root |
| `author` | object | `name`, `email`, `url` (strings) |
| `schedule` | object | Default update schedule, below |
| `config` | object | `{ "fields": [ConfigField] }` |
| `doc_link` | object | `{ "kind": "url" \| "file", "field": "<doc field or metadata key>" }`; `kind` also accepts `URL`/`Url` |
| `schema` | object | `{ "extra_gety_indexed_fields": [{ "field", "strategy": "fast_text" \| "full_text" \| "semantic" }] }` |
| `permissions` | `"unrestricted"` or object | Sandbox grants, below |
| `sync_version` | integer ≥ 1 | Format version of what the connector synced; absent counts as 1 |

Further rules:

- Declaring `permissions` or `sync_version` requires
  `min_gety_app_version` ≥ `0.7.0` (the first release with the sandbox),
  so older apps refuse the connector instead of ignoring the field.
- Config fields: `id`, `title`, `type` (`text`, `password`, `number`,
  `checkbox`, `dropdown`, `directory`), optional `description`,
  `placeholder`, `required` (default false), `options` (`[{value,
  label}]`, required and non-empty for `dropdown`), `default_value`. Ids
  are unique; a default must match the type (string for text-like and
  dropdown fields — one of the options for a dropdown —, number for
  `number`, boolean for `checkbox`).
- User values are checked the same way ("must be a string", "must be a
  number", "must be a boolean", "must match one of the declared
  options"); a required field must be non-empty before the connector can
  run.

### Schedule

| Shape | Meaning |
| --- | --- |
| absent | the host's default interval |
| `{ "interval": N }` | legacy shorthand for an interval of N seconds |
| `{ "strategy": "manual" }` | never polled automatically; only "update now" |
| `{ "strategy": "interval", "interval_seconds": N }` | every N seconds |
| `{ "strategy": "daily", "time": "HH:mm[:ss]" }` | once a day, local time |

`interval` and `interval_seconds` are mutually exclusive; `time` only
goes with `daily` (which requires it); `manual` takes no other key.
Intervals below 60 s are raised to 60 s (the CLI's `--every` enforces the
same minimum). The user can override the schedule per connector
(`gety connector configure --schedule manual|interval|daily --every 5m
--at 09:00`).

## Permissions

`capabilities` are host features; `permissions` decide what the Deno
process may do.

- **Full access** — `permissions` absent or `"unrestricted"`: the process
  runs with `--allow-all`.
- **Sandbox** — `permissions` is an object (`{}` included): base access
  plus exactly the listed grants; Deno denies the rest.

Grant lists (all optional, unknown keys rejected):

| Key | Entries |
| --- | --- |
| `net` | `"*"`; `host`; `host:port` (port 1–65535); `*.domain` (domain and subdomains, never with a port); IPv4 or `[IPv6]` with optional port. Lowercase ASCII only (punycode for IDNs); a URL, a path or user info is rejected ("must be a host, not a URL") |
| `read` | `"~"` or `"~/a/b"` (segments non-empty, not `.`/`..`, `/` as separator; absolute paths are rejected — use `~` or a directory field); `{ "path": "~/…", "os": ["macos","windows","linux"] }` (non-empty OS list) applies on those systems only |
| `env` | variable names `^[A-Za-z_][A-Za-z0-9_]*$` |
| `run` | program names `^[A-Za-z0-9][A-Za-z0-9._+-]*$`, no path separators |
| `{ "config_field": "<id>" }` (in `net`, `read`) | the grant comes from the user's configuration: a declared `text` field for `net`, a `directory` field for `read`; password fields are refused (their value would be shown in the permission review). An empty value grants nothing |

Values taken from config fields are checked when the user installs or
reconfigures: a `net` value is a URL or `host[:port]` without wildcards —
only its host and an explicit port are granted —, a `read` value is an
absolute path.

**High risk** (the user confirms twice): `run` non-empty
(`runs_programs`: a started program is outside the sandbox), `"*"` or a
single-label wildcard such as `*.com` in `net` (`any_host`), `"~"` in
`read` (`home_read`). The review groups a connector into a tier:
`offline`, `network_only`, `read_and_network`, `high_risk`.

**Base access** of every sandboxed connector, not listed in the review:
read and write its data directory (also the working directory, kept
between polls); read and write a per-poll temporary directory (`TMPDIR`,
`TMP`, `TEMP`) deleted afterwards; basic system information (home
directory, CPU count, memory, OS release, uptime, load average, disk
usage); read its own code. Never available: writing elsewhere, FFI, the
host name, network interfaces, user/group ids. Each connector has its own
`DENO_DIR` (module cache, `localStorage`, Cache API).

**Running programs**: each `run` name is looked up on `PATH` when the poll
starts and only that absolute path is allowed; a name not found grants
nothing. On macOS `/opt/homebrew/bin` and `/usr/local/bin` are appended to
`PATH` when missing.

### Translation to Deno flags (observed)

The host builds the command from these pieces (strings in the host
binary, confirmed against Deno 2.8.1):

- always `--no-prompt --no-config --import-map=<runtime>/…`;
- full access: `--allow-all`;
- sandbox: `--no-remote --no-npm` (no `https:`/`npm:` imports at run
  time), `--ignore-env` (an ungranted `Deno.env.get` returns `undefined`
  instead of throwing; granted names still read normally),
  `--allow-read=<data dir>,<poll tmp>,<connector code>,<runtime>,<grants…>`,
  `--allow-write=<data dir>,<poll tmp>`,
  `--allow-sys=homedir,cpus,systemMemoryInfo,osRelease,osUptime,loadavg,statfs`,
  `--allow-env=<names>` when any, `--allow-net` (bare, for `"*"`) or
  `--allow-net=<hosts>`, `--allow-run=<absolute paths>` when any;
- environment: inherited minus `LD_*`/`DYLD_*`, with `DENO_DIR` and
  `TMPDIR`/`TMP`/`TEMP` pointing at the connector's own directories.

Deno itself accepts `*.domain` in `--allow-net` and matches the apex too.
A dynamic `import()` of the entry needs read access to it, which is why
the connector's code is readable.

When Deno denies an access the poll fails with a stable message:
`permission denied: net access to "api.example.com:443" is not granted by
the connector's manifest`; `write`, `sys`, `ffi` and `import` denials say
`… is not available to sandboxed connectors` instead. The runner extracts
kind and target from Deno's `Requires <kind> access to "<target>"`
message (a `NotCapable` error, or the `TypeError` a denied `fetch` or
dynamic import raises), on the error or its `cause` chain, target cut to
512 characters.

## Process lifecycle and wire protocol (version `0.2.0`)

Command line: `deno run <flags> <runner.ts> <connector root> <entry>`,
working directory = the connector's data directory.

**StartFrame** — the first stdin line (UTF-8 JSON, at most 16 MiB
including the newline):

```json
{"protocol_version":"0.2.0","config":{…},"last_state":<json|null>,
 "data_dir":"/abs/data","home_dir":"/home/user"}
```

The runner compares `protocol_version` by exact string equality and
fails before loading user code on a mismatch; `config` must be an object.
The host keeps stdin open after the frame: **stdin EOF is the cancel
signal** (on Unix SIGTERM too). The runner watches stdin, aborts the
connector's `AbortSignal`, stops iterating and exits with code 0 without
`poll_done`, which the host records as cancelled. The runner yields to
the event loop at least every ~100 ms so a synchronous poll still sees
the EOF. The host kills the process when it has not exited 5 s after the
cancel.

**stdout frames** — one JSON object per line, each at most 16 MiB:

| Frame | Content |
| --- | --- |
| `{"type":"batch","updates":[…],"state":<json>}` | `updates` required; `state` optional — present (even `null`) means "checkpoint after this batch" |
| `{"type":"log","level":"debug"\|"info"\|"warn"\|"error","message":"…"}` | console output |
| `{"type":"poll_done"}` | the poll completed; no other keys allowed |
| `{"type":"error","message":"…","stack":"…","permission":{"kind","target"}}` | terminal failure |

The host rejects a frame that is not a JSON object, lacks a string
`type`, has an unknown type, misses a required key, is blank, is not
UTF-8 JSON, or exceeds the line budget. A process that reaches stdout
EOF without `poll_done` (whatever its exit code) failed.

Updates: `{"kind":"upsert","doc":WireDoc}` or `{"kind":"delete","id":"…"}`.

The runner splits each yielded result into frames of about 512 KiB
(soft target) and never more than 16 MiB; a single update larger than
the budget fails the poll. When it splits, only the last frame carries
the state.

**Timeouts** — a poll that emits no frame for 10 minutes is hung and is
cancelled; batch and log frames reset the timer, and the same limit
applies while waiting for the exit after `poll_done`/`error`.

**State** — `last_state` is committed only after the whole poll
succeeded (`poll_done`, clean exit); a failed or cancelled poll replays
from the previous checkpoint, so connectors must make updates
idempotent. The host applies a batch in bounded units, not as one
transaction, so a failure can leave a prefix applied. Before accepting a
candidate state the host checks that the next StartFrame (current
config + that state) would fit its 16 MiB budget; an oversized state
fails the poll.

**Console** — the runner replaces `console.debug/log/info/warn/error`
with log frames (`log` → info) and redacts configuration values whose key
looks secret (`password`, `token`, `secret`, `api_key`/`api-key`,
`authorization`) from messages; a low-frequency log line is the intended
heartbeat for long polls.

### WireDoc

| Field | Meaning |
| --- | --- |
| `id` | Connector-chosen document id (required) |
| `title` | Required |
| `content` | Text; the host keeps the first 10 MB (UTF-8 bytes) |
| `content_format` | `plaintext` (default) or `markdown` |
| `doc_type` | `<namespace>:<type>` recommended (`notion:page`, `file:pdf`); default `other`; only `file:*` feeds the extension facet |
| `doc_updated_at` | RFC 3339 with an offset or `Z`; absent → ingestion time; unparseable → poll error |
| `metadata` | Free JSON; `url` is the usual `doc_link` field, `created_at` (RFC 3339) is validated when present |
| `parent_id`, `hide_from_search`, `original_file_size` | Hierarchy, hidden helper documents, size of the original |

`doc_link` resolves the link of a result from a core field or a metadata
key (no dotted paths). The host refuses to open links into the
connector's own folders or to files that do not exist.

## SDK surface (what a connector author writes)

```ts
import { Connector, upsert, del, type PollResult } from "@gety-ai/connector-sdk";

export default class Notes extends Connector<{ token: string }, { cursor: string }> {
  async onLoad() { /* optional, before poll */ }
  async *poll(): AsyncGenerator<PollResult> {
    // this.config, this.lastState (null on the first poll), this.signal,
    // this.dataDir, this.homeDir, this.expandHome("~/x")
    yield { updates: [upsert({ id: "1", title: "Hello" }), del("0")], state: { cursor: "…" } };
  }
}
```

- `Connector<Config, State>` — abstract, generic; protected fields
  `config` (the user's values), `lastState` (`State | null`), `signal`
  (`AbortSignal`, aborted on cancel), `dataDir`, `homeDir`; optional
  `onLoad()`; abstract `poll()` returning an async generator of
  `PollResult = { updates: DocUpdate[]; state?: unknown }`.
- `expandHome(path)` resolves a leading `~` (alone, or followed by `/` —
  or `\` on Windows) against `homeDir`, dropping empty segments and
  joining with the platform separator; other paths are returned
  unchanged. Use it instead of reading `HOME`.
- Helpers `upsert(doc)` and `del(id)`; types `DocUpdate` (`WireDocUpdate`),
  `PollResult`, `Doc`/`WireDoc`, `WireContentFormat`, `RawManifest`,
  `RawConfig`, `RawDocLink`, `RawSchema`.
- The entry module must default-export the class; the runner constructs
  it without arguments and assigns the fields above afterwards.

## Installing

`gety connector install [dir] | --github <input> | --npm <input>
[--version v] [--config file|-] [--set key=json] [--secret key]
[--secret-file key=path] [--yes] [--dry-run]`. The preview (manifest,
permissions, settings to fill in) goes to stderr; on a terminal the user
confirms, elsewhere `--yes` is required; `--dry-run` has no side effects.

**Local folder** — linked, not copied: the folder must stay; each poll
reads its current manifest and code.

**GitHub Release** — `owner/repo`, a repository link or a Release link
(`…/releases/tag/<tag>`), optionally `--version <tag|version>`. Only
Release assets are used, never sources or the GitHub API. The tag is the
manifest version, optionally prefixed with `v`. Assets:

- `manifest.json` — byte-for-byte identical to the package's
  `manifest.json`; the preview downloads only this file;
- `<id>-<version>.zip` — the connector root without a wrapping folder.

Without a version the Release GitHub marks as Latest is used
(`/releases/latest` redirects to its tag). After confirmation the host
downloads the zip, downloads `manifest.json` again, and installs only if
the package's manifest is byte-identical to that asset and `id` and
`version` match what was reviewed. It records the SHA-256 of the zip and
keeps its own copy of the code. Package limits: ≤ 100 MiB, ≤ 20 000
entries, ≤ 500 MiB unpacked, stored or deflate entries only, no symbolic
links, no special files, no path escaping the root.

**npm** — `name`, `@scope/name`, `name@1.2.0`, an npmjs.com package link
(`…/package/<name>[/v/<version>]`) or `--version`. The package's
`package.json` holds the complete manifest in a `gety` object whose
`version` equals the package version (SemVer equality including
pre-release and build). Without a version the `latest` dist-tag is used;
ranges and other tags are not supported. The preview reads only registry
metadata (`gety` of that version). After confirmation the tarball is
downloaded and checked against the registry's `sha512` integrity
(required); its `package.json` `gety` must equal the reviewed one as
JSON. A `manifest.json` inside the package is ignored. The SHA-256 of
the tarball is recorded. Tarball limits as above, entries only under
`package/`, regular files and directories only. In mainland China the
host reads npmmirror first and falls back to `registry.npmjs.org`.

## Versions and switching

- `gety connector outdated` lists npm-installed connectors with an
  update: a version higher than the installed one, not a pre-release,
  not deprecated, and whose `min_gety_app_version` this app satisfies.
  The `latest` dist-tag plays no part.
- `gety connector update <id> [--version v] [--config/--set/--secret…]
  [--yes] [--dry-run]` switches to the available update or to any
  version, older ones included. The preview shows both versions, whether
  documents are resynced, settings dropped/reset/to fill in, and
  permissions the new version adds (which need review).
- A switch **resyncs** (deletes the connector's documents, clears the
  state, polls from scratch) on every downgrade, when `sync_version`
  differs, or when `extra_gety_indexed_fields` differs as a set.
- Settings carry over by field: same `id` and type keeps the value
  (secrets included); a changed type resets to the new default; a removed
  field is dropped; a new field starts at its default; an empty required
  field or a value outside new dropdown options must be filled in first.
- The data directory and `localStorage` survive switches.
- Release notes come from `CHANGELOG.md` at the package root, split at
  version headings (`## 1.2.0`, `## v1.2.0`, `## [1.2.0] - date`).

## Reference layout

`data/runtime/deno/` holds the runner and SDK copied from the install;
per connector the host keeps its code versions, a `.gety-runtime` area
with `data`, `tmp` (per-poll `session-*` directories) and `deno_dir`.
The connector table row stores `version`, `config`, `runtime_config`
(`update_schedule`), `last_state`, `last_update_time` and a
`pending_switch` marker (see 02).

## gety-reimpl

`crates/connect` (`gy-connect`) implements this contract with its own
runner and SDK (`crates/connect/deno/`), written from this note:

- The Deno binary is not bundled: the pinned release (2.8.1, the version
  the reference's sandbox conformance targets) is downloaded on first
  use from the official GitHub release into `<data>/runtime/deno/2.8.1/`
  and checked against SHA-256 digests pinned in the code. `GY_DENO`
  points at another binary.
- Layout: `<data>/runtime/deno/host-<hash>/` (runner, SDK, import map),
  `<data>/connectors/<id>/{code/<version>,data,tmp/session-*,deno_dir}`,
  logs in `<base>/logs/connectors/<id>.log`.
- The connector record (`connectors.json`, `extra`) keeps the origin,
  version, digest, manifest, user config, schedule override,
  `last_state` and the outcome of the last poll.
- Without a manifest `schedule` the default interval is one hour.
- `hide_from_search` documents are removed from the index rather than
  stored hidden; `parent_id` and `original_file_size` are accepted and
  not used yet. `doc_link` of kind `file` is reported as a link like
  `url`.
- Without a terminal the CLI needs `--yes`; `--set key=value` also takes
  a bare word as a string. `gy connector versions <id>` lists an npm
  connector's published versions; `gy connector poll <id> --wait` runs a
  poll and prints its outcome.
