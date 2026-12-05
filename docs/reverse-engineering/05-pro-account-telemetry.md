# 05 — Paid Plan, Account and Telemetry

Gety is free to download; a **Pro** subscription bought through a Gety
account lifts usage limits. gety-reimpl is independent software: it
contains no account, licence, subscription, quota or usage-limit logic of
any kind, and every capability the reference limits is an ordinary,
unlimited feature. Nothing here is reimplemented, patched or bypassed; it
is documented so the boundary is clear.

## What the paid plan gates

The free plan counts uses per calendar month and stops serving them once a
server-provided limit is reached; Pro is unlimited:

| Feature type | Counted on | Free plan | Reference behaviour at the limit |
| --- | --- | --- | --- |
| GUI searches (`gui_search`) | each search in the app | monthly limit | "Monthly search limit reached" card replaces results; toasts at half and nearly used |
| MCP requests | each MCP tool call | monthly limit | MCP/REST error `QUOTA_EXCEEDED` |
| CLI searches | each `gety search` | 100 per month (per profile, measured on the oracle profile) | exit code 77, `{"ok": false, "error": {"kind": "quota_exceeded", "message": "Quota exceeded, resets on 2027-01-01…"}}` |

Mechanics: per-day counters in the `daily_usage` table
(`feature_type`, `usage_date`, `usage_count`), aggregated per month
(`get_current_month_usage`, `get_last_30_days_usage`); the limit and
whether a feature type is unlimited come from the account
(`get_quota_status`, `get_available_feature_type`). Checkout opens the
browser (`/api/client/v1/checkout-sessions`).

In gety-reimpl searches through the app, CLI, REST API and MCP are never
counted or limited, and no upgrade surface exists.

For the oracle this means a budget: the reference profile used for
comparisons gets 100 CLI searches a month. The harness never resets or
evades the counter (no throw-away profiles for searching, no edits to
`daily_usage`); recorded results are reused instead — per-path rankings are
recoverable from them exactly — and index-only experiments read the
profile database without searching.

## Account

Device-code login through the browser (`/v1/device/code`,
`/v1/device/token`), session refresh and logout (`/v1/session/refresh`,
`/v1/session/logout`), profile and avatar (`/v1/user`, `/v1/avatar`), base
URL overridable with `GETY_API_BASE_URL`. The session token is stored in
`gety_settings.json` (`auth.token`) and can be exported with
`gety auth token`. The account is only needed for the plan; search,
indexing, connectors and integrations work without it.

gety-reimpl has no account and no `auth` command.

## Telemetry and remote services

| Channel | What | gety-reimpl |
| --- | --- | --- |
| Local activity log | `events` table: source (`gui`, `cli`, `mcp`), action, payload (including the query text), duration, success | Not written. An opt-in local search history for ranking may be added later, never uploaded |
| Product analytics | Front-end PostHog captures (`pricing_viewed`, `checkout_started`, `quota_reached`, search sessions, result interactions) and host-side event upload, controlled by `general.telemetry_enabled` | Not implemented |
| Crash reports | Sentry (`sentry` 0.47) and `gety-reporter.exe` (minidump monitor + upload dialog) | Not implemented; panics are logged locally |
| Auto-update | Tauri updater against `/api/client/v1/releases/{target}-{arch}/{current_version}`, minisign-verified | Not implemented |
| Connector catalog and updates | GitHub Releases / npm registry (npmmirror first in mainland China) | Implemented later as part of custom connectors (no Gety service involved) |
| Model downloads | `gety-ai/*` model repositories via aria2 | Our default models come from their own open sources; the reference's downloaded files are only read in place, on request |
