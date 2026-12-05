//! Embed the icon and manifest when building for Windows with a GNU
//! toolchain (`windres`); other targets need nothing.

fn main() {
    println!("cargo:rerun-if-changed=res/app.rc");
    println!("cargo:rerun-if-changed=res/app.ico");
    println!("cargo:rerun-if-changed=res/app.manifest");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") || std::env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("gnu") {
        return;
    }
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let candidates = [
        std::env::var("WINDRES").ok(),
        Some(if arch == "x86" { "i686-w64-mingw32-windres".into() } else { "x86_64-w64-mingw32-windres".into() }),
        Some("windres".into()),
    ];
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("app-res.o");
    for tool in candidates.into_iter().flatten() {
        let status = std::process::Command::new(&tool)
            .current_dir("res")
            .args(["-O", "coff", "-i", "app.rc", "-o"])
            .arg(&out)
            .status();
        if status.is_ok_and(|s| s.success()) {
            println!("cargo:rustc-link-arg-bins={}", out.display());
            return;
        }
    }
    println!("cargo:warning=windres not found: building without icon/manifest");
}
