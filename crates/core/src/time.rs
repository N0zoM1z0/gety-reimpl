//! Timestamp conversions.
//!
//! The catalog keeps modification times as FILETIME (100 ns ticks since
//! 1601-01-01 UTC), the native NTFS unit, so results can report the
//! reference's sub-second precision (`2026-11-13T22:30:26.707190600+01:00`).

/// FILETIME ticks between 1601-01-01 and 1970-01-01.
pub const FILETIME_UNIX_EPOCH: u64 = 116_444_736_000_000_000;
const TICKS_PER_SEC: u64 = 10_000_000;

/// Convert FILETIME ticks to Unix seconds, saturating into `u32`.
#[inline]
pub const fn filetime_to_unix(ft: u64) -> u32 {
    if ft <= FILETIME_UNIX_EPOCH {
        return 0;
    }
    let secs = (ft - FILETIME_UNIX_EPOCH) / TICKS_PER_SEC;
    if secs > u32::MAX as u64 { u32::MAX } else { secs as u32 }
}

#[inline]
pub const fn unix_to_filetime(secs: i64) -> u64 {
    let t = secs as i128 * TICKS_PER_SEC as i128 + FILETIME_UNIX_EPOCH as i128;
    if t < 0 { 0 } else { t as u64 }
}

/// Unix seconds from a `SystemTime`, saturating into `u32`.
pub fn system_time_to_unix(t: std::time::SystemTime) -> u32 {
    match t.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_secs().min(u32::MAX as u64) as u32,
        Err(_) => 0,
    }
}

/// FILETIME from a `SystemTime` (0 before 1601).
pub fn system_time_to_filetime(t: std::time::SystemTime) -> u64 {
    match t.duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => FILETIME_UNIX_EPOCH + d.as_secs() * TICKS_PER_SEC + d.subsec_nanos() as u64 / 100,
        Err(e) => {
            let back = e.duration();
            let ticks = back.as_secs() * TICKS_PER_SEC + back.subsec_nanos() as u64 / 100;
            FILETIME_UNIX_EPOCH.saturating_sub(ticks)
        }
    }
}

/// Current time as FILETIME.
pub fn now_filetime() -> u64 {
    system_time_to_filetime(std::time::SystemTime::now())
}

/// Days since 1970-01-01 of a civil date (proleptic Gregorian).
pub const fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Civil date of a day count since 1970-01-01.
pub const fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// RFC 3339 text of a FILETIME at a UTC offset (seconds east of UTC): the
/// fraction is written with nine digits when non-zero and omitted
/// otherwise, like the reference (`2026-10-31T18:11:41+01:00`,
/// `2026-11-13T22:30:26.707190600+01:00`).
pub fn filetime_to_rfc3339(ft: u64, offset_secs: i32) -> String {
    let ticks = ft as i128 - FILETIME_UNIX_EPOCH as i128;
    let secs = ticks.div_euclid(TICKS_PER_SEC as i128) as i64 + offset_secs as i64;
    let frac = ticks.rem_euclid(TICKS_PER_SEC as i128) as u64;
    let (days, sod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let (y, m, d) = civil_from_days(days);
    let mut s = format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}", sod / 3600, sod / 60 % 60, sod % 60);
    if frac != 0 {
        s.push_str(&format!(".{:09}", frac * 100));
    }
    if offset_secs == 0 {
        s.push_str("+00:00");
    } else {
        let sign = if offset_secs < 0 { '-' } else { '+' };
        let o = offset_secs.unsigned_abs();
        s.push_str(&format!("{sign}{:02}:{:02}", o / 3600, o / 60 % 60));
    }
    s
}

/// Parse an ISO 8601 date (`2026-11-03`) or date-time
/// (`2026-11-03T10:00:00`, optional fraction and `Z`/`±hh:mm` offset) into
/// FILETIME. A date or a date-time without an offset is taken at
/// `default_offset_secs`. `end_of_day` makes a bare date mean its last
/// instant instead of its first.
pub fn parse_iso8601(s: &str, default_offset_secs: i32, end_of_day: bool) -> Option<u64> {
    let s = s.trim();
    let (date, rest) = s.split_at(s.find(['T', 't', ' ']).unwrap_or(s.len()));
    let mut it = date.split('-');
    let y: i64 = it.next()?.parse().ok()?;
    let m: u32 = it.next()?.parse().ok()?;
    let d: u32 = it.next()?.parse().ok()?;
    if it.next().is_some() || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let days = days_from_civil(y, m, d);
    if rest.is_empty() {
        let secs = days * 86_400 - default_offset_secs as i64;
        let ft = unix_to_filetime(secs);
        return Some(if end_of_day { ft + 86_400 * TICKS_PER_SEC - 1 } else { ft });
    }
    let rest = &rest[1..];
    let (time, offset) = match rest.find(['Z', 'z', '+', '-']) {
        Some(i) => (&rest[..i], Some(&rest[i..])),
        None => (rest, None),
    };
    let (hms, frac) = match time.find('.') {
        Some(i) => (&time[..i], &time[i + 1..]),
        None => (time, ""),
    };
    let mut parts = hms.split(':');
    let h: i64 = parts.next()?.parse().ok()?;
    let mi: i64 = parts.next().unwrap_or("0").parse().ok()?;
    let se: i64 = parts.next().unwrap_or("0").parse().ok()?;
    if h > 24 || mi > 59 || se > 60 {
        return None;
    }
    let mut ticks: u64 = 0;
    for (i, c) in frac.chars().take(7).enumerate() {
        ticks += c.to_digit(10)? as u64 * 10u64.pow(6 - i as u32);
    }
    let off = match offset {
        None => default_offset_secs as i64,
        Some(o) if o.eq_ignore_ascii_case("z") => 0,
        Some(o) => {
            let sign = if o.starts_with('-') { -1 } else { 1 };
            let body = &o[1..];
            let (oh, om) = match body.find(':') {
                Some(i) => (&body[..i], &body[i + 1..]),
                None if body.len() == 4 => (&body[..2], &body[2..]),
                None => (body, "0"),
            };
            sign * (oh.parse::<i64>().ok()? * 3600 + om.parse::<i64>().ok()? * 60)
        }
    };
    let secs = days * 86_400 + h * 3600 + mi * 60 + se - off;
    Some(unix_to_filetime(secs) + ticks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let secs = 1_733_300_000u32;
        assert_eq!(filetime_to_unix(unix_to_filetime(secs as i64)), secs);
        assert_eq!(filetime_to_unix(0), 0);
    }

    #[test]
    fn civil() {
        for days in [-1_000_000, -1, 0, 1, 19_000, 20_000, 2_000_000] {
            let (y, m, d) = civil_from_days(days);
            assert_eq!(days_from_civil(y, m, d), days);
        }
        assert_eq!(days_from_civil(2026, 12, 5), 20_792);
    }

    #[test]
    fn rfc3339_like_the_reference() {
        let ft = parse_iso8601("2026-10-31T17:11:41Z", 0, false).unwrap();
        assert_eq!(filetime_to_rfc3339(ft, 3600), "2026-10-31T18:11:41+01:00");
        let ft = parse_iso8601("2026-11-13T21:30:26.7071906Z", 0, false).unwrap();
        assert_eq!(filetime_to_rfc3339(ft, 3600), "2026-11-13T22:30:26.707190600+01:00");
        assert_eq!(filetime_to_rfc3339(ft, -19_800), "2026-11-13T16:00:26.707190600-05:30");
    }

    #[test]
    fn iso_dates() {
        let a = parse_iso8601("2026-11-03", 3600, false).unwrap();
        let b = parse_iso8601("2026-11-03", 3600, true).unwrap();
        assert_eq!(filetime_to_rfc3339(a, 3600), "2026-11-03T00:00:00+01:00");
        assert_eq!(b - a, 86_400 * 10_000_000 - 1);
        assert_eq!(parse_iso8601("2026-11-03T10:00:00+02:00", 0, false), parse_iso8601("2026-11-03T08:00:00Z", 0, false));
        assert_eq!(parse_iso8601("2026-11-03 10:00", 0, false), parse_iso8601("2026-11-03T10:00:00Z", 0, false));
        assert!(parse_iso8601("2026-13-01", 0, false).is_none());
        assert!(parse_iso8601("nonsense", 0, false).is_none());
    }
}
