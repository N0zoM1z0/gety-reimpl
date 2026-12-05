//! `gy-service` — the only elevated piece of gety-reimpl.
//!
//! Reading the MFT and the USN journal needs a volume handle, which needs
//! administrator rights. Instead of elevating the whole app, this small
//! service (LocalSystem) serves a named pipe and answers exactly one kind of
//! request:
//!
//! ```text
//! client → "OPEN C\n"
//! server → "OK <hex handle>\n"   handle valid in the *client* process
//!        | "ERR <message>\n"
//! ```
//!
//! The volume is opened read-only and the handle is duplicated into the
//! process that is connected to the pipe (`GetNamedPipeClientProcessId`),
//! never into another one. Only drive letters of mounted NTFS volumes are
//! accepted; the pipe rejects remote clients and only admits interactive
//! users.
//!
//! ```text
//! gy-service install     register + start (elevated prompt)
//! gy-service uninstall   stop + remove
//! gy-service console     run the broker in the foreground (elevated prompt)
//! gy-service run         entry point used by the service control manager
//! ```

#[cfg(not(windows))]
fn main() {
    eprintln!("gy-service is Windows-only");
    std::process::exit(2);
}

#[cfg(windows)]
mod broker;
#[cfg(windows)]
mod service;

#[cfg(windows)]
fn main() {
    let arg = std::env::args().nth(1).unwrap_or_default();
    let result = match arg.as_str() {
        "install" => service::install(),
        "uninstall" => service::uninstall(),
        "run" => service::run_dispatcher(),
        "console" => {
            eprintln!("serving {} (Ctrl+C to stop)", gy_ntfs::win::BROKER_PIPE);
            broker::serve(&std::sync::atomic::AtomicBool::new(false))
        }
        _ => {
            eprintln!("usage: gy-service install | uninstall | console | run");
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
