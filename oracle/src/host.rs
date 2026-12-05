//! Launching the reference host without touching the user's session.
//!
//! The reference is a GUI application. It is started on a private desktop
//! created for this run, so none of its windows, its tray icon or its
//! WebView ever reach the user's screen, and inside a job object that kills
//! the whole process tree (host, WebView2, crash reporter) when the oracle
//! exits for any reason.

use std::ffi::c_void;
use std::io;
use std::path::Path;
use std::ptr::{null, null_mut};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation, SetInformationJobObject,
};
use windows_sys::Win32::System::StationsAndDesktops::{CloseDesktop, CreateDesktopW, HDESK};
use windows_sys::Win32::System::Threading::{
    CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT, CreateProcessW, GetExitCodeProcess, PROCESS_INFORMATION,
    ResumeThread, STARTUPINFOW, WaitForSingleObject,
};

const GENERIC_ALL: u32 = 0x1000_0000;

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

/// The reference host running on a hidden desktop. Dropping it kills the
/// process tree and releases the desktop.
pub struct HiddenHost {
    job: HANDLE,
    process: HANDLE,
    desktop: HDESK,
    pub pid: u32,
}

impl HiddenHost {
    /// Starts `exe args…` on a new desktop named `desktop`, with the extra
    /// environment variables `env` on top of ours.
    pub fn launch(exe: &Path, args: &[&str], env: &[(&str, &str)], desktop: &str) -> io::Result<Self> {
        let desk_name = wide(desktop);
        // SAFETY: NUL-terminated name; device and mode must be null; default security.
        let desk = unsafe { CreateDesktopW(desk_name.as_ptr(), null(), null(), 0, GENERIC_ALL, null()) };
        if desk.is_null() {
            return Err(io::Error::last_os_error());
        }
        let mut host = HiddenHost { job: null_mut(), process: null_mut(), desktop: desk, pid: 0 };

        // SAFETY: anonymous job with default security.
        host.job = unsafe { CreateJobObjectW(null(), null()) };
        if host.job.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: zero is a valid bit pattern for this plain C struct.
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: the buffer is the struct the information class names, with its size.
        let ok = unsafe {
            SetInformationJobObject(
                host.job,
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
            cmdline.push(' ');
            cmdline.push_str(a);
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
        let cwd = exe.parent().map(|p| wide(&p.display().to_string()));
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
                cwd.as_ref().map_or(null(), |c| c.as_ptr()),
                &si,
                &mut pi,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        host.process = pi.hProcess;
        host.pid = pi.dwProcessId;
        // SAFETY: valid handles from CreateProcessW; the process has not run yet,
        // so every process it spawns inherits the job.
        unsafe {
            if AssignProcessToJobObject(host.job, pi.hProcess) == 0 {
                let e = io::Error::last_os_error();
                CloseHandle(pi.hThread);
                return Err(e);
            }
            ResumeThread(pi.hThread);
            CloseHandle(pi.hThread);
        }
        Ok(host)
    }

    /// `Some(code)` once the host process has exited.
    pub fn exit_code(&self) -> Option<u32> {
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

impl Drop for HiddenHost {
    fn drop(&mut self) {
        // SAFETY: handles are owned by self and closed once; closing the last
        // job handle terminates every process in the job.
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

/// Our environment plus `extra`, as a sorted, double-NUL-terminated UTF-16
/// block.
fn environment_block(extra: &[(&str, &str)]) -> Vec<u16> {
    let mut vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| !extra.iter().any(|(e, _)| e.eq_ignore_ascii_case(k)))
        .collect();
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
