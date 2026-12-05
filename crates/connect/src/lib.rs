//! Custom connectors compatible with Gety's Deno connector system.
//!
//! A connector is a TypeScript (or JavaScript) package with a manifest. It
//! runs in a Deno process per poll — sandboxed by the permissions its
//! manifest declares — and streams document updates to the host, which
//! applies them with [`gy_host::Engine::custom_apply`] and keeps the
//! connector's state checkpoint once the poll succeeds. The protocol, the
//! manifest and the SDK surface are specified in
//! `docs/reverse-engineering/07-connectors.md`.
//!
//! * [`manifest`] — strict manifest parsing and validation, schedules,
//!   configuration fields;
//! * [`perm`] — the permission model and its translation to Deno flags;
//! * [`wire`] — stdout frames and wire documents;
//! * [`deno`] — the pinned Deno release (downloaded on first use) and the
//!   runner and SDK this crate ships (`deno/`), used through an import map
//!   so connectors importing `@gety-ai/connector-sdk` run unchanged;
//! * [`process`] — one poll's process: StartFrame, frames, idle timeout,
//!   cancellation;
//! * [`install`] / [`archive`] — local folders, GitHub Releases, npm;
//! * [`service`] — records, polls, the scheduler and the `connector.*`
//!   methods served through the host's dispatcher.

pub mod archive;
pub mod deno;
pub mod install;
pub mod manifest;
pub mod perm;
pub mod process;
pub mod semver;
pub mod service;
pub mod wire;

pub use manifest::Manifest;
pub use service::{Connectors, Options, PollReport, Record};

use gy_host::Engine;
use serde_json::Value;
use std::sync::Arc;

impl gy_host::RpcExtension for Connectors {
    fn handle(&self, engine: &Engine, method: &str, params: &Value) -> Option<Value> {
        Connectors::handle(self, engine, method, params)
    }
}

/// Attach the connector service to `engine`: serve its methods and start
/// the scheduler.
pub fn start(engine: &Arc<Engine>, opts: Options) -> Arc<Connectors> {
    let c = attach(engine, opts);
    c.start_scheduler();
    c
}

/// Attach without the scheduler (polls run only when asked).
pub fn attach(engine: &Arc<Engine>, opts: Options) -> Arc<Connectors> {
    let c = Connectors::new(engine, opts);
    engine.register_extension(c.clone());
    c
}
