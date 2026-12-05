//! Spreadsheet text layout shared by XLSX, ODS and XLS, plus number and
//! date rendering.
//!
//! Layout: each sheet starts with a line holding its name, followed by one
//! line per non-empty row with cells separated by tabs. Empty columns
//! between cells keep their tabs (at most 32 in a row) so columns line up;
//! tabs and line breaks inside cell text become spaces. Every written cell
//! gets a [`CellAnchor`].

use crate::output::Output;
use crate::{CellAnchor, ContentFormat, Extracted};

const MAX_GAP: u32 = 32;

pub(crate) struct Grid {
    out: Output,
    anchors: Vec<CellAnchor>,
    sheet: u32,
    row: Option<u32>,
    col: u32,
}

impl Grid {
    pub(crate) fn new(cap: usize) -> Grid {
        Grid {
            out: Output::new(cap),
            anchors: Vec::new(),
            sheet: 0,
            row: None,
            col: 0,
        }
    }

    pub(crate) fn is_full(&self) -> bool {
        self.out.is_full()
    }

    pub(crate) fn begin_sheet(&mut self, index: u32, name: &str) {
        if !self.out.is_empty() {
            self.out.push_str("\n\n");
        }
        self.push_clean(name.trim());
        self.sheet = index;
        self.row = None;
        self.col = 0;
    }

    fn push_clean(&mut self, s: &str) {
        if memchr::memchr3(b'\t', b'\n', b'\r', s.as_bytes()).is_none() {
            self.out.push_str(s);
            return;
        }
        let mut tmp = String::with_capacity(s.len());
        for ch in s.chars() {
            tmp.push(if matches!(ch, '\t' | '\n' | '\r') {
                ' '
            } else {
                ch
            });
        }
        self.out.push_str(&tmp);
    }

    /// Writes one cell; empty text is skipped.
    pub(crate) fn cell(&mut self, row: u32, col: u32, text: &str) {
        let text = text.trim();
        if text.is_empty() || self.out.is_full() {
            return;
        }
        let tabs = match self.row {
            Some(r) if r == row => {
                if col > self.col {
                    1 + (col - self.col - 1).min(MAX_GAP)
                } else {
                    1
                }
            }
            _ => {
                self.out.push('\n');
                col.min(MAX_GAP)
            }
        };
        const TABS: &str = "\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t";
        self.out.push_str(&TABS[..(tabs as usize).min(TABS.len())]);
        let start = self.out.len();
        self.push_clean(text);
        let end = self.out.len();
        if end > start {
            self.anchors.push(CellAnchor {
                range: start..end,
                sheet: self.sheet,
                row,
                column: col,
            });
        }
        self.row = Some(row);
        self.col = col;
    }

    pub(crate) fn mark_truncated(&mut self) {
        self.out.mark_truncated();
    }

    pub(crate) fn finish(self, title: Option<String>) -> Extracted {
        Extracted {
            truncated: self.out.truncated,
            text: self.out.text,
            format: ContentFormat::Plaintext,
            pages: Vec::new(),
            anchors: self.anchors,
            title,
        }
    }
}

/// Renders a number the way a spreadsheet shows it in a General cell: up
/// to 15 significant digits, no exponent for ordinary magnitudes.
pub(crate) fn format_number(v: f64) -> String {
    if !v.is_finite() {
        return v.to_string();
    }
    if v == v.trunc() && v.abs() < 1e15 {
        return format!("{}", v as i64);
    }
    let s = format!("{v:.14e}");
    let (mant, exp) = s.split_once('e').unwrap_or((&s, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(char::is_ascii_digit).collect();
    let digits = digits.trim_end_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if (-7..21).contains(&exp) {
        if exp >= 0 {
            let e = exp as usize;
            if digits.len() > e + 1 {
                out.push_str(&digits[..=e]);
                out.push('.');
                out.push_str(&digits[e + 1..]);
            } else {
                out.push_str(digits);
                out.extend(std::iter::repeat_n('0', e + 1 - digits.len()));
            }
        } else {
            out.push_str("0.");
            out.extend(std::iter::repeat_n('0', (-exp - 1) as usize));
            out.push_str(digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push_str(&format!(
            "E{}{:02}",
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        ));
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DateKind {
    Date,
    Time,
    DateTime,
}

/// Built-in number formats that display dates or times.
pub(crate) fn builtin_date_kind(id: u32) -> Option<DateKind> {
    match id {
        14..=17 | 27..=31 | 34..=36 | 50..=58 => Some(DateKind::Date),
        22 => Some(DateKind::DateTime),
        18..=21 | 32 | 33 | 45..=47 => Some(DateKind::Time),
        _ => None,
    }
}

/// Classifies a custom format code (first section) as a date/time format.
pub(crate) fn custom_date_kind(code: &str) -> Option<DateKind> {
    let section = code.split(';').next().unwrap_or("");
    if section.eq_ignore_ascii_case("general") || section.contains("E+") || section.contains("E-") {
        return None;
    }
    let (mut date, mut time, mut month) = (false, false, false);
    let mut chars = section.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                for d in chars.by_ref() {
                    if d == '"' {
                        break;
                    }
                }
            }
            '\\' | '_' | '*' => {
                chars.next();
            }
            '[' => {
                let mut inner = String::new();
                for d in chars.by_ref() {
                    if d == ']' {
                        break;
                    }
                    inner.push(d);
                }
                let l = inner.to_ascii_lowercase();
                if !l.is_empty() && l.chars().all(|c| matches!(c, 'h' | 'm' | 's')) {
                    time = true;
                }
            }
            _ => match c.to_ascii_lowercase() {
                'y' | 'd' | 'g' => date = true,
                'h' | 's' => time = true,
                'm' => month = true,
                _ => {}
            },
        }
    }
    match (date || (month && !time), time) {
        (true, true) => Some(DateKind::DateTime),
        (true, false) => Some(DateKind::Date),
        (false, true) => Some(DateKind::Time),
        (false, false) => None,
    }
}

/// Days since 1970-01-01 of a proleptic Gregorian date.
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Renders a spreadsheet date serial (1900 or 1904 date system).
pub(crate) fn format_serial(v: f64, kind: DateKind, date1904: bool) -> Option<String> {
    if !v.is_finite() || !(0.0..2_958_466.0).contains(&v) {
        return None;
    }
    let mut days = v.floor() as i64;
    let mut secs = ((v - v.floor()) * 86_400.0).round() as i64;
    if secs >= 86_400 {
        secs -= 86_400;
        days += 1;
    }
    let (h, mi, s) = (secs / 3600, secs / 60 % 60, secs % 60);
    let mut out = String::with_capacity(19);
    if kind == DateKind::Time {
        push_time(&mut out, h + days * 24, mi, s);
        return Some(out);
    }
    let (y, m, d) = if date1904 {
        civil_from_days(days_from_civil(1904, 1, 1) + days)
    } else if days == 60 {
        // The 1900 date system keeps Lotus 1-2-3's phantom leap day.
        (1900, 2, 29)
    } else if days == 0 {
        (1900, 1, 0)
    } else {
        let base = if days < 60 {
            days_from_civil(1899, 12, 31)
        } else {
            days_from_civil(1899, 12, 30)
        };
        civil_from_days(base + days)
    };
    push_digits(&mut out, y, 4);
    out.push('-');
    push_digits(&mut out, m, 2);
    out.push('-');
    push_digits(&mut out, d, 2);
    if kind == DateKind::DateTime {
        out.push(' ');
        push_time(&mut out, h, mi, s);
    }
    Some(out)
}

/// Zero-padded decimal without going through `format!` (hot in big sheets).
fn push_digits(out: &mut String, v: i64, width: usize) {
    let mut buf = [b'0'; 20];
    let mut n = v.unsigned_abs();
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let start = i.min(buf.len() - width.min(buf.len()));
    if v < 0 {
        out.push('-');
    }
    out.extend(buf[start..].iter().map(|&b| char::from(b)));
}

fn push_time(out: &mut String, h: i64, mi: i64, s: i64) {
    push_digits(out, h, 2);
    out.push(':');
    push_digits(out, mi, 2);
    out.push(':');
    push_digits(out, s, 2);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert_eq!(format_number(42.0), "42");
        assert_eq!(format_number(-3.5), "-3.5");
        assert_eq!(format_number(0.1 + 0.2), "0.3");
        assert_eq!(format_number(std::f64::consts::PI), "3.14159265358979");
        assert_eq!(format_number(1e-10), "1E-10");
        assert_eq!(format_number(1.5e22), "1.5E+22");
        assert_eq!(format_number(0.000_123), "0.000123");
    }

    #[test]
    fn date_formats() {
        assert_eq!(custom_date_kind("yyyy-mm-dd"), Some(DateKind::Date));
        assert_eq!(custom_date_kind("h:mm AM/PM"), Some(DateKind::Time));
        assert_eq!(custom_date_kind("[h]:mm:ss"), Some(DateKind::Time));
        assert_eq!(custom_date_kind("d/m/yy h:mm"), Some(DateKind::DateTime));
        assert_eq!(custom_date_kind("0.00"), None);
        assert_eq!(custom_date_kind("\"days\" 0"), None);
        assert_eq!(custom_date_kind("[Red]0.00"), None);
        assert_eq!(custom_date_kind("0.00E+00"), None);
        assert_eq!(builtin_date_kind(14), Some(DateKind::Date));
    }

    #[test]
    fn serials() {
        assert_eq!(
            format_serial(45_292.0, DateKind::Date, false).unwrap(),
            "2024-01-01"
        );
        assert_eq!(
            format_serial(1.0, DateKind::Date, false).unwrap(),
            "1900-01-01"
        );
        assert_eq!(
            format_serial(61.0, DateKind::Date, false).unwrap(),
            "1900-03-01"
        );
        assert_eq!(
            format_serial(45_292.5, DateKind::DateTime, false).unwrap(),
            "2024-01-01 12:00:00"
        );
        assert_eq!(
            format_serial(0.75, DateKind::Time, false).unwrap(),
            "18:00:00"
        );
        assert_eq!(
            format_serial(0.0, DateKind::Date, true).unwrap(),
            "1904-01-01"
        );
    }

    #[test]
    fn grid_layout() {
        let mut g = Grid::new(1 << 20);
        g.begin_sheet(0, "S1");
        g.cell(0, 0, "a");
        g.cell(0, 2, "c\td");
        g.cell(3, 1, "x");
        let e = g.finish(None);
        assert_eq!(e.text, "S1\na\t\tc d\n\tx");
        assert_eq!(e.anchors.len(), 3);
        assert_eq!(&e.text[e.anchors[1].range.clone()], "c d");
        assert_eq!((e.anchors[2].row, e.anchors[2].column), (3, 1));
    }
}
