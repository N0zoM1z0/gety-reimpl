// gety-reimpl connector runner, wire protocol 0.2.0.
//
//   deno run <flags> runner.ts <connector root> <entry>
//
// stdin: the first line is the StartFrame; end of input afterwards means
// "cancel". stdout: one JSON frame per line (batch, log, poll_done,
// error). Everything a connector prints through `console` becomes a log
// frame, so stdout carries frames only.

const PROTOCOL = "0.2.0";
const FRAME_LIMIT = 16 * 1024 * 1024;
const BATCH_TARGET = 512 * 1024;
const TARGET_CHARS = 512;
// A poll that never awaits I/O must still give the event loop a turn now
// and then, or the end of stdin (the cancel signal) is never noticed.
const YIELD_EVERY_MS = 100;
// After a cancel, how long the connector may take to wind down before the
// runner exits on its own (the host kills it a little later still).
const CANCEL_EXIT_MS = 3000;

type Json = null | boolean | number | string | Json[] | { [k: string]: Json };
type Start = {
  protocol_version: unknown;
  config: unknown;
  last_state: unknown;
  data_dir: string;
  home_dir: string;
};

const utf8 = new TextEncoder();
const stdin = Deno.stdin;
const cancel = new AbortController();
const realConsoleError = console.error.bind(console);

// ---- output -------------------------------------------------------------

function writeLine(text: string): void {
  const bytes = utf8.encode(text + "\n");
  if (bytes.length > FRAME_LIMIT) throw new Error("frame larger than the 16 MiB stdout budget");
  let off = 0;
  while (off < bytes.length) {
    const n = Deno.stdout.writeSync(bytes.subarray(off));
    if (n <= 0) throw new Error("stdout is closed");
    off += n;
  }
}

function frame(obj: Record<string, unknown>): void {
  writeLine(JSON.stringify(obj));
}

// ---- secrets ------------------------------------------------------------

const SECRET_KEY = /pass(word)?|token|secret|api[_-]?key|authori[sz]ation|credential|cookie/i;
const secrets: string[] = [];

function collectSecrets(value: unknown, key?: string): void {
  if (typeof value === "string") {
    if (key !== undefined && SECRET_KEY.test(key) && value.length >= 3) secrets.push(value);
  } else if (Array.isArray(value)) {
    for (const v of value) collectSecrets(v, key);
  } else if (value !== null && typeof value === "object") {
    for (const [k, v] of Object.entries(value)) collectSecrets(v, k);
  }
}

function redact(text: string): string {
  let out = text;
  for (const s of secrets) out = out.split(s).join("[redacted]");
  return out;
}

// ---- console → log frames -----------------------------------------------

function show(arg: unknown): string {
  if (typeof arg === "string") return arg;
  if (arg instanceof Error) return arg.stack ?? `${arg.name}: ${arg.message}`;
  try {
    return Deno.inspect(arg, { depth: 4, colors: false });
  } catch {
    try {
      return JSON.stringify(arg);
    } catch {
      return String(arg);
    }
  }
}

function logger(level: "debug" | "info" | "warn" | "error") {
  return (...args: unknown[]) => {
    try {
      frame({ type: "log", level, message: redact(args.map(show).join(" ")) });
    } catch (e) {
      realConsoleError("log frame failed:", e);
    }
  };
}

console.debug = logger("debug");
console.trace = logger("debug");
console.log = logger("info");
console.info = logger("info");
console.warn = logger("warn");
console.error = logger("error");

// ---- errors -------------------------------------------------------------

const DENIABLE = new Set(["read", "write", "net", "env", "run", "sys", "ffi", "import"]);

function denialOf(err: unknown): { kind: string; target: string } | undefined {
  const notCapable = (Deno.errors as unknown as Record<string, unknown>).NotCapable as (new () => Error) | undefined;
  let cur: unknown = err;
  for (let depth = 0; depth < 8 && cur instanceof Error; depth++) {
    const sandboxed = (notCapable !== undefined && cur instanceof notCapable) ||
      (cur instanceof TypeError && /Requires \w+ access/.test(cur.message));
    if (sandboxed) {
      const m = /Requires (\w+) access to "([^"]*)"/.exec(cur.message);
      if (m && DENIABLE.has(m[1])) {
        return { kind: m[1], target: [...redact(m[2])].slice(0, TARGET_CHARS).join("") };
      }
    }
    cur = (cur as { cause?: unknown }).cause;
  }
  return undefined;
}

let finished = false;

function fail(err: unknown): never {
  if (cancel.signal.aborted) Deno.exit(0);
  if (!finished) {
    finished = true;
    const e = err instanceof Error ? err : new Error(String(err));
    const out: Record<string, unknown> = { type: "error", message: redact(e.message || String(err)) };
    if (e.stack) out.stack = redact(e.stack);
    const denial = denialOf(err);
    if (denial) out.permission = denial;
    try {
      frame(out);
    } catch {
      // stdout is gone: nothing left to tell the host.
    }
  }
  Deno.exit(1);
}

globalThis.addEventListener("unhandledrejection", (ev) => {
  ev.preventDefault();
  fail(ev.reason);
});
globalThis.addEventListener("error", (ev) => {
  ev.preventDefault();
  fail(ev.error ?? ev.message);
});

// ---- stdin: start frame, then the cancel watch --------------------------

async function readStartFrame(): Promise<Start> {
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const buf = new Uint8Array(64 * 1024);
    const n = await stdin.read(buf);
    if (n === null) break;
    const piece = buf.subarray(0, n);
    const nl = piece.indexOf(10);
    if (nl >= 0) {
      chunks.push(piece.subarray(0, nl));
      size += nl + 1;
      if (size > FRAME_LIMIT) throw new Error(`start frame exceeded max size of ${FRAME_LIMIT} bytes`);
      return decodeStart(chunks);
    }
    chunks.push(piece);
    size += n;
    if (size > FRAME_LIMIT) throw new Error(`start frame exceeded max size of ${FRAME_LIMIT} bytes`);
  }
  if (size === 0) throw new Error("missing start frame");
  // End of input right after an unterminated frame: the host is already
  // gone, but the frame itself is complete.
  cancel.abort();
  return decodeStart(chunks);
}

function decodeStart(chunks: Uint8Array[]): Start {
  const all = new Uint8Array(chunks.reduce((a, c) => a + c.length, 0));
  let o = 0;
  for (const c of chunks) {
    all.set(c, o);
    o += c.length;
  }
  let text: string;
  try {
    text = new TextDecoder("utf-8", { fatal: true }).decode(all).trim();
  } catch {
    throw new Error("start frame is not valid UTF-8");
  }
  if (text === "") throw new Error("missing start frame");
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    // Not echoing the text: it may contain secrets.
    throw new Error("start frame is not valid JSON");
  }
  if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("start frame must be a JSON object");
  }
  return parsed as Start;
}

function onCancel(): void {
  if (cancel.signal.aborted) return;
  cancel.abort();
  setTimeout(() => Deno.exit(0), CANCEL_EXIT_MS);
}

async function watchForEof(): Promise<void> {
  const buf = new Uint8Array(1024);
  try {
    while ((await stdin.read(buf)) !== null) {
      // The host sends nothing after the start frame; ignore stray bytes.
    }
  } catch {
    // A broken pipe means the host is gone: same as a cancel.
  }
  onCancel();
}

// ---- results → batch frames ---------------------------------------------

const EMPTY_BATCH = '{"type":"batch","updates":[]}';

function batchText(parts: string[], state?: string): string {
  return `{"type":"batch","updates":[${parts.join(",")}]` + (state === undefined ? "}" : `,"state":${state}}`);
}

function emitResult(result: unknown): void {
  if (result === null || typeof result !== "object" || !Array.isArray((result as { updates?: unknown }).updates)) {
    throw new Error("poll() must yield objects of the form { updates: DocUpdate[], state?: unknown }");
  }
  const r = result as { updates: unknown[]; state?: unknown };
  let state: string | undefined;
  if (Object.prototype.hasOwnProperty.call(r, "state") && r.state !== undefined) {
    state = JSON.stringify(r.state);
  }
  const overhead = utf8.encode(EMPTY_BATCH).length + 1;
  let parts: string[] = [];
  let size = overhead;
  for (const u of r.updates) {
    const text = JSON.stringify(u);
    if (text === undefined) throw new Error("an update is not JSON-serializable");
    const n = utf8.encode(text).length;
    if (overhead + n > FRAME_LIMIT) throw new Error("a single document update exceeds the 16 MiB frame budget");
    if (parts.length > 0 && size + 1 + n > BATCH_TARGET) {
      writeLine(batchText(parts));
      parts = [];
      size = overhead;
    }
    size += (parts.length > 0 ? 1 : 0) + n;
    parts.push(text);
  }
  if (state === undefined) {
    writeLine(batchText(parts));
    return;
  }
  const stateBytes = utf8.encode(state).length + ',"state":'.length;
  if (size + stateBytes <= FRAME_LIMIT) {
    writeLine(batchText(parts, state));
    return;
  }
  if (parts.length > 0) writeLine(batchText(parts));
  if (overhead + stateBytes > FRAME_LIMIT) throw new Error("poll result state exceeds the 16 MiB frame budget");
  writeLine(batchText([], state));
}

// ---- main ---------------------------------------------------------------

function fileUrl(root: string, rel: string): string {
  let path = root.replace(/\\/g, "/");
  if (!path.endsWith("/")) path += "/";
  path += rel.replace(/\\/g, "/").replace(/^\.\//, "");
  const segments = path.split("/").map((s, i) => (i === 0 && /^[A-Za-z]:$/.test(s) ? s : encodeURIComponent(s)));
  const joined = segments.join("/");
  if (joined.startsWith("//")) return "file:" + joined; // UNC: //server/share/...
  return joined.startsWith("/") ? "file://" + joined : "file:///" + joined;
}

async function main(): Promise<void> {
  const start = await readStartFrame();
  if (start.protocol_version !== PROTOCOL) {
    throw new Error(`unsupported connector protocol_version: expected ${PROTOCOL}, got ${String(start.protocol_version)}`);
  }
  const config = start.config;
  if (config === null || typeof config !== "object" || Array.isArray(config)) {
    throw new Error("start frame config must be an object");
  }
  collectSecrets(config);
  if (!cancel.signal.aborted) watchForEof();
  try {
    Deno.addSignalListener("SIGTERM", onCancel);
  } catch {
    // Not available on Windows.
  }

  const [root, entry] = Deno.args;
  if (root === undefined || entry === undefined) throw new Error("usage: runner.ts <connector root> <entry>");
  if (cancel.signal.aborted) Deno.exit(0);
  const mod = await import(fileUrl(root, entry));
  if (cancel.signal.aborted) Deno.exit(0);
  const Ctor = (mod as { default?: unknown }).default;
  if (typeof Ctor !== "function") throw new Error("connector entry must default-export a Connector class");
  const connector = new (Ctor as new () => Record<string, unknown>)();
  connector.config = config;
  connector.lastState = start.last_state ?? null;
  connector.signal = cancel.signal;
  connector.dataDir = start.data_dir;
  connector.homeDir = start.home_dir;

  const onLoad = connector.onLoad as (() => unknown) | undefined;
  if (typeof onLoad === "function") await onLoad.call(connector);
  if (cancel.signal.aborted) Deno.exit(0);

  const poll = connector.poll as (() => AsyncIterator<unknown>) | undefined;
  if (typeof poll !== "function") throw new Error("connector has no poll() method");
  const it = poll.call(connector);
  let lastTurn = performance.now();
  for (;;) {
    let step: IteratorResult<unknown>;
    try {
      step = await it.next();
    } catch (e) {
      if (cancel.signal.aborted) Deno.exit(0);
      throw e;
    }
    if (performance.now() - lastTurn >= YIELD_EVERY_MS) {
      await new Promise((r) => setTimeout(r, 0));
      lastTurn = performance.now();
    }
    if (cancel.signal.aborted) Deno.exit(0);
    if (step.done) break;
    emitResult(step.value);
  }
  finished = true;
  frame({ type: "poll_done" });
  Deno.exit(0);
}

main().catch(fail);
