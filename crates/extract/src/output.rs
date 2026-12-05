//! The capped text buffer every extractor writes into.

/// Largest index `<= i` that is a char boundary of `s`.
pub(crate) fn floor_char_boundary(s: &str, i: usize) -> usize {
    if i >= s.len() {
        return s.len();
    }
    let mut i = i;
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// A UTF-8 buffer that stops at `cap` bytes (on a char boundary) and
/// remembers that it did.
#[derive(Debug)]
pub(crate) struct Output {
    pub(crate) text: String,
    cap: usize,
    pub(crate) truncated: bool,
}

impl Output {
    pub(crate) fn new(cap: usize) -> Self {
        Output {
            text: String::new(),
            cap,
            truncated: false,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.text.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub(crate) fn remaining(&self) -> usize {
        self.cap.saturating_sub(self.text.len())
    }

    /// True once something had to be cut off.
    pub(crate) fn is_full(&self) -> bool {
        self.truncated
    }

    /// Appends as much of `s` as fits; returns false when it did not fit.
    pub(crate) fn push_str(&mut self, s: &str) -> bool {
        if self.truncated {
            return false;
        }
        let room = self.remaining();
        if s.len() <= room {
            self.text.push_str(s);
            true
        } else {
            let cut = floor_char_boundary(s, room);
            self.text.push_str(&s[..cut]);
            self.truncated = true;
            false
        }
    }

    pub(crate) fn push(&mut self, c: char) -> bool {
        let mut b = [0u8; 4];
        self.push_str(c.encode_utf8(&mut b))
    }

    /// Marks the output as truncated without writing (input was cut short).
    pub(crate) fn mark_truncated(&mut self) {
        self.truncated = true;
    }

    /// Removes trailing ASCII whitespace (used before closing a section).
    pub(crate) fn trim_end(&mut self) {
        let t = self.text.trim_end_matches([' ', '\t', '\n']).len();
        self.text.truncate(t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caps_on_char_boundary() {
        let mut o = Output::new(5);
        assert!(o.push_str("ab"));
        assert!(!o.push_str("cdé"));
        assert_eq!(o.text, "abcd");
        assert!(o.truncated);
        assert!(!o.push_str("x"));
        assert_eq!(o.text, "abcd");
    }

    #[test]
    fn floor_boundary() {
        let s = "aé日";
        assert_eq!(floor_char_boundary(s, 2), 1);
        assert_eq!(floor_char_boundary(s, 3), 3);
        assert_eq!(floor_char_boundary(s, 5), 3);
        assert_eq!(floor_char_boundary(s, 99), 6);
    }
}
