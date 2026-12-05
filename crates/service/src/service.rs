//! Service control manager glue: install, uninstall, dispatcher.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use windows_sys::Win32::System::Services::{
    CloseServiceHandle, ControlService, CreateServiceW, DeleteService, OpenSCManagerW, OpenServiceW, RegisterServiceCtrlHandlerExW,
    SC_HANDLE, SC_MANAGER_ALL_ACCESS, SERVICE_ACCEPT_STOP, SERVICE_ALL_ACCESS, SERVICE_AUTO_START, SERVICE_CONTROL_INTERROGATE,
    SERVICE_CONTROL_STOP, SERVICE_ERROR_NORMAL, SERVICE_RUNNING, SERVICE_START_PENDING, SERVICE_STATUS, SERVICE_STATUS_HANDLE,
    SERVICE_STOP_PENDING, SERVICE_STOPPED, SERVICE_TABLE_ENTRYW, SERVICE_WIN32_OWN_PROCESS, SetServiceStatus, StartServiceCtrlDispatcherW,
    StartServiceW,
};

pub const SERVICE_NAME: &str = "gy-volume-broker";
const DISPLAY_NAME: &str = "gety-reimpl volume broker";

static STOP: AtomicBool = AtomicBool::new(false);
static mut STATUS_HANDLE: SERVICE_STATUS_HANDLE = std::ptr::null_mut();

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}

struct Sc(SC_HANDLE);

impl Drop for Sc {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: we own the handle.
            unsafe { CloseServiceHandle(self.0) };
        }
    }
}

fn manager() -> io::Result<Sc> {
    // SAFETY: local SCM, default database.
    let h = unsafe { OpenSCManagerW(std::ptr::null(), std::ptr::null(), SC_MANAGER_ALL_ACCESS) };
    if h.is_null() {
        return Err(io::Error::new(io::ErrorKind::PermissionDenied, format!("{} (run from an elevated prompt)", io::Error::last_os_error())));
    }
    Ok(Sc(h))
}

pub fn install() -> io::Result<()> {
    let scm = manager()?;
    let exe = std::env::current_exe()?;
    let cmd = wide(&format!("\"{}\" run", exe.display()));
    let name = wide(SERVICE_NAME);
    let display = wide(DISPLAY_NAME);
    // SAFETY: valid strings; LocalSystem account (null).
    let svc = unsafe {
        CreateServiceW(
            scm.0,
            name.as_ptr(),
            display.as_ptr(),
            SERVICE_ALL_ACCESS,
            SERVICE_WIN32_OWN_PROCESS,
            SERVICE_AUTO_START,
            SERVICE_ERROR_NORMAL,
            cmd.as_ptr(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if svc.is_null() {
        return Err(io::Error::last_os_error());
    }
    let svc = Sc(svc);
    // SAFETY: start without arguments.
    if unsafe { StartServiceW(svc.0, 0, std::ptr::null()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    println!("installed and started {SERVICE_NAME} ({})", exe.display());
    Ok(())
}

pub fn uninstall() -> io::Result<()> {
    let scm = manager()?;
    let name = wide(SERVICE_NAME);
    // SAFETY: plain SCM calls on handles we own.
    unsafe {
        let svc = OpenServiceW(scm.0, name.as_ptr(), SERVICE_ALL_ACCESS);
        if svc.is_null() {
            return Err(io::Error::last_os_error());
        }
        let svc = Sc(svc);
        let mut st: SERVICE_STATUS = std::mem::zeroed();
        ControlService(svc.0, SERVICE_CONTROL_STOP, &mut st);
        if DeleteService(svc.0) == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    println!("removed {SERVICE_NAME}");
    Ok(())
}

pub fn run_dispatcher() -> io::Result<()> {
    let mut name = wide(SERVICE_NAME);
    let table = [
        SERVICE_TABLE_ENTRYW { lpServiceName: name.as_mut_ptr(), lpServiceProc: Some(service_main) },
        SERVICE_TABLE_ENTRYW { lpServiceName: std::ptr::null_mut(), lpServiceProc: None },
    ];
    // SAFETY: the table outlives the dispatcher call, which blocks until stop.
    if unsafe { StartServiceCtrlDispatcherW(table.as_ptr()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn set_state(state: u32, exit: u32) {
    let st = SERVICE_STATUS {
        dwServiceType: SERVICE_WIN32_OWN_PROCESS,
        dwCurrentState: state,
        dwControlsAccepted: if state == SERVICE_RUNNING { SERVICE_ACCEPT_STOP } else { 0 },
        dwWin32ExitCode: exit,
        dwServiceSpecificExitCode: 0,
        dwCheckPoint: 0,
        dwWaitHint: 3000,
    };
    // SAFETY: the status handle is set once in service_main before use.
    unsafe { SetServiceStatus(STATUS_HANDLE, &st) };
}

unsafe extern "system" fn control(code: u32, _ty: u32, _data: *mut core::ffi::c_void, _ctx: *mut core::ffi::c_void) -> u32 {
    match code {
        SERVICE_CONTROL_STOP => {
            set_state(SERVICE_STOP_PENDING, 0);
            STOP.store(true, Ordering::SeqCst);
            // Unblock the pending ConnectNamedPipe.
            let _ = std::fs::OpenOptions::new().read(true).write(true).open(gy_ntfs::win::BROKER_PIPE);
            0
        }
        SERVICE_CONTROL_INTERROGATE => 0,
        _ => 120, // ERROR_CALL_NOT_IMPLEMENTED
    }
}

unsafe extern "system" fn service_main(_argc: u32, _argv: *mut windows_sys::core::PWSTR) {
    let name = wide(SERVICE_NAME);
    // SAFETY: registering our handler; the handle is only written here.
    unsafe {
        STATUS_HANDLE = RegisterServiceCtrlHandlerExW(name.as_ptr(), Some(control), std::ptr::null());
    }
    set_state(SERVICE_START_PENDING, 0);
    set_state(SERVICE_RUNNING, 0);
    let exit = match crate::broker::serve(&STOP) {
        Ok(()) => 0,
        Err(e) => e.raw_os_error().unwrap_or(1) as u32,
    };
    set_state(SERVICE_STOPPED, exit);
}
