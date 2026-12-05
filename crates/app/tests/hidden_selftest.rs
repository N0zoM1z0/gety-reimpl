//! Runs `gety-reimpl --selftest` on a private, invisible desktop.
//!
//! The app is started on a desktop created for this run (never the user's:
//! nothing it shows can appear on screen or take the focus) inside a job
//! object that kills it when the test ends for any reason. It gets its own
//! temporary profile (`GY_HOME`) and temporary `APPDATA` / `USERPROFILE`
//! folders, so the MCP client files it edits are test files. The self-test
//! registers no hotkey and no tray icon and records file and clipboard
//! effects instead of performing them; its report is printed here.
//!
//! ```text
//! cargo test --release --target x86_64-pc-windows-gnu -p gy-app --test hidden_selftest -- --nocapture
//! ```
//!
//! `GY_APP_EXE` picks another executable, `GY_SELFTEST_CAPTURE=<png>` asks
//! for captures of the live windows (search, settings, wizard, image
//! preview, zh-CN) next to that path, `GY_KEEP_SELFTEST=1` keeps the
//! temporary folder, `GY_SELFTEST_SKIP=wizard,preview,image,drag,system,language`
//! leaves groups of checks out (to see what they cost in memory). From WSL,
//! name them in `WSLENV`.

#![cfg(windows)]

use std::ffi::c_void;
use std::io;
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JobObjectExtendedLimitInformation, SetInformationJobObject,
};
use windows_sys::Win32::System::StationsAndDesktops::{CloseDesktop, CreateDesktopW, HDESK};
use windows_sys::Win32::System::Threading::{
    CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, CreateProcessW, GetExitCodeProcess, PROCESS_INFORMATION, ResumeThread, STARTUPINFOW,
    WaitForSingleObject,
};

const GENERIC_ALL: u32 = 0x1000_0000;

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

/// A process on a desktop of its own, killed with its job on drop.
struct Hidden {
    job: HANDLE,
    process: HANDLE,
    desktop: HDESK,
}

impl Hidden {
    fn launch(exe: &Path, args: &[&str], env: &[(&str, &str)], desktop: &str, cwd: &Path) -> io::Result<Hidden> {
        let desk_name = wide(desktop);
        // SAFETY: NUL-terminated name; device and mode must be null; default security.
        let desk = unsafe { CreateDesktopW(desk_name.as_ptr(), null(), null(), 0, GENERIC_ALL, null()) };
        if desk.is_null() {
            return Err(io::Error::last_os_error());
        }
        let mut h = Hidden { job: null_mut(), process: null_mut(), desktop: desk };
        // SAFETY: anonymous job with default security.
        h.job = unsafe { CreateJobObjectW(null(), null()) };
        if h.job.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: zero is a valid bit pattern for this plain C struct.
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: the buffer is the structure the information class names, with its size.
        let ok = unsafe {
            SetInformationJobObject(
                h.job,
                JobObjectExtendedLimitInformation,
                &limits as *const _ as *const c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut cmdline = format!("\"{}\"", exe.display());
        for a in args {
            cmdline.push_str(&format!(" \"{a}\""));
        }
        let mut cmdline = wide(&cmdline);
        let block = environment_block(env);
        let mut desk_w = wide(desktop);
        // SAFETY: zero is a valid bit pattern; cb and lpDesktop are set below.
        let mut si: STARTUPINFOW = unsafe { std::mem::zeroed() };
        si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
        si.lpDesktop = desk_w.as_mut_ptr();
        // SAFETY: zero is a valid bit pattern for an out-parameter.
        let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
        let cwd_w = wide(&cwd.display().to_string());
        // SAFETY: every pointer refers to a live, NUL-terminated buffer for
        // the duration of the call; the environment block is double-NUL
        // terminated UTF-16 as CREATE_UNICODE_ENVIRONMENT requires.
        let ok = unsafe {
            CreateProcessW(
                null(),
                cmdline.as_mut_ptr(),
                null(),
                null(),
                0,
                CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT,
                block.as_ptr() as *const c_void,
                cwd_w.as_ptr(),
                &si,
                &mut pi,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        h.process = pi.hProcess;
        // SAFETY: valid handles from CreateProcessW; the process has not run
        // yet, so everything it starts belongs to the job too.
        unsafe {
            if AssignProcessToJobObject(h.job, pi.hProcess) == 0 {
                let e = io::Error::last_os_error();
                CloseHandle(pi.hThread);
                return Err(e);
            }
            ResumeThread(pi.hThread);
            CloseHandle(pi.hThread);
        }
        Ok(h)
    }

    fn exit_code(&self) -> Option<u32> {
        // SAFETY: valid process handle owned by self.
        if unsafe { WaitForSingleObject(self.process, 0) } != WAIT_OBJECT_0 {
            return None;
        }
        let mut code = 0u32;
        // SAFETY: valid process handle and out-parameter.
        unsafe { GetExitCodeProcess(self.process, &mut code) };
        Some(code)
    }
}

impl Drop for Hidden {
    fn drop(&mut self) {
        // SAFETY: handles owned by self, closed once; closing the job kills
        // whatever is still running in it.
        unsafe {
            if !self.process.is_null() {
                CloseHandle(self.process);
            }
            if !self.job.is_null() {
                CloseHandle(self.job);
            }
            if !self.desktop.is_null() {
                CloseDesktop(self.desktop);
            }
        }
    }
}

/// Our environment with `extra` set and `GY_DATA_DIR` / `GY_HOST` removed,
/// as a sorted, double-NUL-terminated UTF-16 block.
fn environment_block(extra: &[(&str, &str)]) -> Vec<u16> {
    let drop = |k: &str| extra.iter().any(|(e, _)| e.eq_ignore_ascii_case(k)) || k.eq_ignore_ascii_case("GY_DATA_DIR") || k.eq_ignore_ascii_case("GY_HOST");
    let mut vars: Vec<(String, String)> = std::env::vars().filter(|(k, _)| !drop(k)).collect();
    vars.extend(extra.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    vars.sort_by_key(|(k, _)| k.to_uppercase());
    let mut block = Vec::new();
    for (k, v) in vars {
        block.extend(format!("{k}={v}").encode_utf16());
        block.push(0);
    }
    block.push(0);
    block
}

fn app_exe() -> PathBuf {
    if let Some(p) = std::env::var_os("GY_APP_EXE") {
        return PathBuf::from(p);
    }
    // target/<triple>/<profile>/deps/hidden_selftest-….exe → target/<triple>/<profile>/gety-reimpl.exe
    let me = std::env::current_exe().expect("current exe");
    me.parent().and_then(Path::parent).expect("deps folder").join("gety-reimpl.exe")
}

#[test]
fn selftest_on_a_private_desktop() {
    let exe = app_exe();
    assert!(exe.exists(), "{} not built", exe.display());
    let root = std::env::temp_dir().join(format!("gy-app-selftest-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (home, appdata, profile) = (root.join("home"), root.join("appdata"), root.join("userprofile"));
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(profile.join(".cursor")).unwrap(); // Cursor "installed"
    std::fs::create_dir_all(appdata.join("Code").join("User")).unwrap(); // VS Code "installed", with a user's own entry
    std::fs::write(appdata.join("Code").join("User").join("mcp.json"), "{\n  // mine\n  \"servers\": {\"gety\": {\"type\": \"http\", \"url\": \"http://example.invalid/mcp\"}}\n}\n").unwrap();
    let report = root.join("report.txt");
    let report_s = report.display().to_string();
    let mut args = vec!["--selftest", report_s.as_str()];
    let capture = std::env::var("GY_SELFTEST_CAPTURE").ok();
    if let Some(c) = &capture {
        args.extend(["--capture", c.as_str()]);
    }
    let env = [
        ("GY_HOME", home.display().to_string()),
        ("APPDATA", appdata.display().to_string()),
        ("USERPROFILE", profile.display().to_string()),
    ];
    let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let desktop = format!("gy-app-selftest-{}", std::process::id());
    let t = Instant::now();
    let child = Hidden::launch(&exe, &args, &env, &desktop, &root).expect("launch on a private desktop");
    let code = loop {
        if let Some(c) = child.exit_code() {
            break Some(c);
        }
        if t.elapsed() > Duration::from_secs(420) {
            break None;
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    drop(child); // kills it if it is still running
    let text = std::fs::read_to_string(&report).unwrap_or_else(|e| format!("(no report: {e})"));
    println!("{text}");
    println!("self-test took {:.1} s", t.elapsed().as_secs_f64());
    if std::env::var_os("GY_KEEP_SELFTEST").is_none() {
        let _ = std::fs::remove_dir_all(&root);
    } else {
        println!("kept {}", root.display());
    }
    assert_eq!(code, Some(0), "self-test failed or timed out (exit code {code:?})");
}
