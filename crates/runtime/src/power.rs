//! Power source detection for the compute governor.

/// Whether the machine runs on battery power (false when unknown).
pub fn on_battery() -> bool {
    imp()
}

#[cfg(windows)]
fn imp() -> bool {
    use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
    // SAFETY: zeroed out-parameter, valid pointer.
    unsafe {
        let mut st: SYSTEM_POWER_STATUS = std::mem::zeroed();
        GetSystemPowerStatus(&mut st) != 0 && st.ACLineStatus == 0
    }
}

#[cfg(target_os = "linux")]
fn imp() -> bool {
    let Ok(dir) = std::fs::read_dir("/sys/class/power_supply") else { return false };
    let mut mains_online = false;
    let mut discharging = false;
    for e in dir.flatten() {
        let p = e.path();
        let ty = std::fs::read_to_string(p.join("type")).unwrap_or_default();
        match ty.trim() {
            "Mains" => mains_online |= std::fs::read_to_string(p.join("online")).is_ok_and(|v| v.trim() == "1"),
            "Battery" => discharging |= std::fs::read_to_string(p.join("status")).is_ok_and(|v| v.trim() == "Discharging"),
            _ => {}
        }
    }
    discharging && !mains_online
}

#[cfg(not(any(windows, target_os = "linux")))]
fn imp() -> bool {
    false
}
