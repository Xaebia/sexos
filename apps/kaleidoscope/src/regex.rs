// SPDX-License-Identifier: GPL-3.0-only
//! Bounded regular expressions for the Browser's script subset, backed by the
//! linear-time Thompson NFA (PikeVM) engine in `sex-js::regexp_engine`.

use crate::regexp_engine::{RegExp, RegExpError};

pub const MAX_PATTERN: usize = 256;
pub const CAPTURES: usize = 10;
const MAX_INSTS: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Syntax,
    Limit,
}

pub struct Regex {
    inner: RegExp,
    pub groups: usize,
}

impl Regex {
    pub fn new(pattern: &[u8], flags: &[u8]) -> Result<Self, Error> {
        if pattern.len() > MAX_PATTERN {
            return Err(Error::Limit);
        }
        let pat = core::str::from_utf8(pattern).map_err(|_| Error::Syntax)?;
        let flg = core::str::from_utf8(flags).map_err(|_| Error::Syntax)?;
        // Kaleidoscope's script subset accepts only `g` and `i` flags.
        for &b in flags {
            if b != b'g' && b != b'i' {
                return Err(Error::Syntax);
            }
        }
        let inner = RegExp::new(pat, flg).map_err(|e| match e {
            RegExpError::NestingTooDeep | RegExpError::PatternTooLarge => Error::Limit,
            _ => Error::Syntax,
        })?;
        let groups = inner.group_count();
        if groups >= CAPTURES || inner.instruction_count() > MAX_INSTS {
            return Err(Error::Limit);
        }
        Ok(Self { inner, groups })
    }

    /// First match at or after `from`: capture spans (0 = whole match).
    pub fn find(
        &self,
        text: &[u8],
        from: usize,
    ) -> Result<Option<[Option<(usize, usize)>; CAPTURES]>, Error> {
        let s = core::str::from_utf8(text).map_err(|_| Error::Syntax)?;
        let Some(m) = self.inner.find_at(s, from) else {
            return Ok(None);
        };
        let mut caps = [None; CAPTURES];
        for (slot, cap) in caps.iter_mut().zip(m.captures.iter()).take(self.groups + 1) {
            *slot = *cap;
        }
        Ok(Some(caps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::boxed::Box;
    use alloc::string::ToString;
    use alloc::vec;
    use alloc::vec::Vec;

    fn m(p: &str, f: &str, t: &str) -> Option<(usize, usize)> {
        Regex::new(p.as_bytes(), f.as_bytes())
            .unwrap()
            .find(t.as_bytes(), 0)
            .unwrap()
            .and_then(|c| c[0])
    }
    fn groups(p: &str, t: &str) -> Vec<Option<&'static str>> {
        let t: &'static str = Box::leak(t.to_string().into_boxed_str());
        let r = Regex::new(p.as_bytes(), b"").unwrap();
        let c = r.find(t.as_bytes(), 0).unwrap().unwrap();
        (0..=r.groups).map(|n| c[n].map(|(a, b)| &t[a..b])).collect()
    }
    #[test]
    fn basics() {
        assert_eq!(m("b+", "", "aabbbc"), Some((2, 5)));
        assert_eq!(m("^a.c$", "", "abc"), Some((0, 3)));
        assert_eq!(m("^a.c$", "", "abcd"), None);
        assert_eq!(m("colou?r", "", "my color"), Some((3, 8)));
        assert_eq!(m("\\d{2,3}", "", "a1234"), Some((1, 4)));
        assert_eq!(m("\\d{2,3}?", "", "a1234"), Some((1, 3)));
        assert_eq!(m("[^a-c ]+", "", "abc xyz"), Some((4, 7)));
        assert_eq!(m("HELLO", "i", "say hello"), Some((4, 9)));
        assert_eq!(m("[a-z]+", "i", "123ABC"), Some((3, 6)));
        assert_eq!(m("cat|dog", "", "hotdog"), Some((3, 6)));
        assert_eq!(m("\\bis\\b", "", "this is it"), Some((5, 7)));
        assert_eq!(m("a.*b", "", "axxbyyb"), Some((0, 7)));
        assert_eq!(m("a.*?b", "", "axxbyyb"), Some((0, 4)));
        assert_eq!(m("x*", "", "abc"), Some((0, 0)));
    }
    #[test]
    fn captures() {
        assert_eq!(
            groups("(\\w+)@(\\w+)\\.com", "mail ann@sex.com now"),
            vec![Some("ann@sex.com"), Some("ann"), Some("sex")]
        );
        assert_eq!(groups("(a)|(b)", "b"), vec![Some("b"), None, Some("b")]);
        assert_eq!(groups("(?:ab)+(c)", "ababc"), vec![Some("ababc"), Some("c")]);
        assert_eq!(
            groups("(a*)+b", "aab"),
            vec![Some("aab"), Some("aa")],
            "an empty iteration is rejected, as in JavaScript"
        );
    }
    #[test]
    fn refuses_bad_patterns_and_handles_adversarial_linearly() {
        for p in ["(", "a)", "*a", "[a-", "a{3,2}", "[z-a]", "a{1000}"] {
            assert!(Regex::new(p.as_bytes(), b"").is_err(), "{p}");
        }
        assert!(Regex::new(b"a", b"x").is_err());
        // PikeVM guarantees linear-time matching with zero catastrophic backtracking.
        let r = Regex::new(b"(a*)*b", b"").unwrap();
        assert_eq!(r.find(&[b'a'; 40], 0), Ok(None));
    }
}
