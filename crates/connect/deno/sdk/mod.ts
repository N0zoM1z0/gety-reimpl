// gety-reimpl connector SDK.
//
// Connectors import this module as "@gety-ai/connector-sdk"; the runner's
// import map points that specifier here, so packages written for Gety's
// connector SDK run unchanged. The runner constructs the default-exported
// class and fills in `config`, `lastState`, `signal`, `dataDir` and
// `homeDir` before calling `onLoad()` and iterating `poll()`.

/** Any JSON value. */
export type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

/** How `content` is to be read. */
export type WireContentFormat = "plaintext" | "markdown";

/** A document handed to the host. */
export interface WireDoc {
  /** Stable id chosen by the connector. */
  id: string;
  title: string;
  /** Text to index; the host keeps the first 10 MB. */
  content?: string | null;
  content_format?: WireContentFormat | null;
  /** Free-form; `url` is the usual `doc_link` field, `created_at` must be RFC 3339. */
  metadata?: JsonValue | null;
  /** RFC 3339 with an offset or `Z`; the ingestion time when absent. */
  doc_updated_at?: string | null;
  parent_id?: string | null;
  hide_from_search?: boolean | null;
  /** `<namespace>:<type>`, e.g. `notion:page`; `other` when absent. */
  doc_type?: string | null;
  original_file_size?: number | null;
}

export type Doc = WireDoc;

/** One change: add or replace a document, or remove one. */
export type WireDocUpdate =
  | { kind: "upsert"; doc: WireDoc }
  | { kind: "delete"; id: string };

export type DocUpdate = WireDocUpdate;

/**
 * What `poll()` yields. A present `state` is the checkpoint after these
 * updates; the host stores the last one once the whole poll succeeded.
 */
export type PollResult = {
  updates: DocUpdate[];
  state?: unknown;
};

export type RawDocLink = { kind: "url" | "file"; field: string };

export type RawConfigField = {
  id: string;
  title: string;
  type: "text" | "password" | "number" | "checkbox" | "dropdown" | "directory";
  description?: string | null;
  placeholder?: string | null;
  required?: boolean;
  options?: { value: string; label: string }[] | null;
  default_value?: JsonValue | null;
};

export type RawConfig = { fields?: RawConfigField[] };

export type RawSchema = {
  extra_gety_indexed_fields?:
    | { field: string; strategy: "fast_text" | "full_text" | "semantic" }[]
    | null;
};

export type RawManifest = {
  id: string;
  name: string;
  version: string;
  min_gety_app_version: string;
  entry: string;
  capabilities: "data-source"[];
  description?: string | null;
  author?: { name?: string | null; email?: string | null; url?: string | null } | null;
  icon?: string | null;
  schedule?: {
    strategy?: "manual" | "interval" | "daily" | null;
    interval?: number | null;
    interval_seconds?: number | null;
    time?: string | null;
  } | null;
  config?: RawConfig | null;
  doc_link?: RawDocLink | null;
  schema?: RawSchema | null;
  permissions?:
    | "unrestricted"
    | {
      net?: (string | { config_field: string })[];
      read?: (string | { path: string; os: ("macos" | "windows" | "linux")[] } | { config_field: string })[];
      env?: string[];
      run?: string[];
    };
  sync_version?: number | null;
};

/** An upsert update. */
export function upsert(doc: WireDoc): DocUpdate {
  return { kind: "upsert", doc };
}

/** A delete update. */
export function del(id: string): DocUpdate {
  return { kind: "delete", id };
}

/** Base class of a connector. */
export abstract class Connector<
  Config extends object = Record<string, unknown>,
  State = unknown,
> {
  /** The user's settings for this connector. */
  protected config: Config = {} as Config;
  /** The checkpoint stored after the last successful poll, or null. */
  protected lastState: State | null = null;
  /** Aborted when the host cancels the poll. */
  protected signal: AbortSignal = new AbortController().signal;
  /** This connector's own folder, kept between polls; also the working directory. */
  protected dataDir = "";
  /** The home directory `~` grants resolve against. */
  protected homeDir = "";

  /** Called once before `poll()`. */
  onLoad?(): void | Promise<void>;

  /** Yield batches of updates; returning ends the poll successfully. */
  abstract poll(): AsyncGenerator<PollResult, void, unknown>;

  /** Resolve a leading `~` against `homeDir`, like `~` grants do. */
  protected expandHome(path: string): string {
    const windows = (globalThis as { Deno?: { build?: { os?: string } } }).Deno?.build?.os === "windows";
    return resolveHome(path, this.homeDir, windows);
  }
}

/** `expandHome` with the platform passed in. */
export function resolveHome(path: string, home: string, windows: boolean): string {
  if (path === "~") return home;
  const isSep = (c: string | undefined) => c === "/" || (windows && c === "\\");
  if (path[0] !== "~" || !isSep(path[1])) return path;
  const parts = path.slice(2).split(windows ? /[\\/]/ : "/").filter((p) => p.length > 0);
  let base = home;
  while (base.length > 1 && isSep(base[base.length - 1])) base = base.slice(0, -1);
  return [base, ...parts].join(windows ? "\\" : "/");
}
