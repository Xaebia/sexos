// SPDX-License-Identifier: GPL-3.0-only
//! Bounded single-edit search for small Python functions. The caller owns the
//! sandbox, test oracle and approval for applying the returned patch.
use alloc::{format, string::String, vec::Vec};

pub const MAX_TRIALS: usize = 10;
const MAX_SOURCE: usize = 8192;

#[derive(Debug, PartialEq)]
pub enum Trial {
    Failed,
    Passed,
    Stop,
}

#[derive(Debug)]
pub struct Search {
    pub patch: Option<String>,
    pub tested: usize,
}

fn identifier(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Only proposals that differ from the original reach the callback. A public
/// pass is a candidate for review, never permission to modify live files.
pub fn search(source: &str, mut test: impl FnMut(&str) -> Trial) -> Search {
    let mut result = Search {
        patch: None,
        tested: 0,
    };
    if source.len() > MAX_SOURCE || !source.trim_start().starts_with("def ") {
        return result;
    }
    let mut seen: Vec<String> = Vec::new();
    let mut propose = |at: usize, old: &str, new: &str| {
        if old == new || source.len() - old.len() + new.len() > MAX_SOURCE {
            return false;
        }
        let mut candidate = String::from(source);
        candidate.replace_range(at..at + old.len(), new);
        if seen.contains(&candidate) {
            return false;
        }
        result.tested += 1;
        match test(&candidate) {
            Trial::Passed => {
                result.patch = Some(candidate);
                true
            }
            Trial::Stop => true,
            Trial::Failed => {
                seen.push(candidate);
                seen.len() >= MAX_TRIALS
            }
        }
    };

    // Decline to rewrite strings, comments and trailing documentation.
    let mut lines = Vec::new();
    let mut offset = 0;
    for raw in source.split_inclusive('\n') {
        let s = raw.trim();
        if s.contains("\"\"\"") || s.contains("'''") {
            break;
        }
        if !s.is_empty() && !s.starts_with("def ") && !s.contains(['\'', '"', '#']) {
            lines.push((offset + raw.len() - raw.trim_start().len(), s));
        }
        offset += raw.len();
    }
    let mut buffers = Vec::new();
    for &(at, s) in &lines {
        if let Some((name, _)) = s.split_once(" = [") {
            if identifier(name) {
                buffers.push(name)
            }
        }
        // Prefer populated accumulators over the collection originally consumed.
        if let Some((_, arg)) = s.split_once(" in enumerate(") {
            if let Some(arg) = arg.strip_suffix("):").filter(|x| identifier(x)) {
                for buf in &buffers {
                    if lines.iter().any(|(_, l)| l.starts_with(&format!("{buf}[")))
                        && propose(at + s.len() - arg.len() - 2, arg, buf)
                    {
                        return result;
                    }
                }
            }
        }
        if let Some(expr) = s.strip_prefix("yield ") {
            if let Some((name, arg)) = expr.strip_suffix(')').and_then(|x| x.split_once('(')) {
                if identifier(name) && identifier(arg) && propose(at + 6, expr, arg) {
                    return result;
                }
            }
        }
        if let Some(expr) = s.strip_prefix("return ") {
            if let Some((name, args)) = expr.strip_suffix(')').and_then(|x| x.split_once('(')) {
                if !identifier(name) || args.contains(['(', ')']) {
                    continue;
                }
                if let Some((left, right)) = args.split_once(", ") {
                    let pos = at + 7 + name.len() + 1;
                    if !right.contains(',')
                        && identifier(right)
                        && !identifier(left)
                        && propose(pos, args, &format!("{right}, {left}"))
                    {
                        return result;
                    }
                    // A recursive range must shrink on each branch.
                    if identifier(left)
                        && identifier(right)
                        && lines
                            .iter()
                            .any(|(_, l)| l.starts_with(&format!("{left} = ")) && l.contains("//"))
                        && propose(pos, left, &format!("{left} + 1"))
                    {
                        return result;
                    }
                }
            }
        }
        for (from, to) in [(" ^= ", " &= "), (" &= ", " |= "), (" |= ", " &= ")] {
            if let Some(i) = s.find(from) {
                if propose(at + i, from, to) {
                    return result;
                }
            }
        }
    }
    // Off-by-one, polarity, arithmetic and initialization mutations.
    for changes in [
        &[
            (" <= ", " < "),
            (" >= ", " > "),
            (" < ", " <= "),
            (" > ", " >= "),
        ][..],
        &[
            (" == ", " != "),
            (" != ", " == "),
            (" and ", " or "),
            (" or ", " and "),
        ],
        &[
            (" + ", " - "),
            (" - ", " + "),
            (" * ", " + "),
            (" // ", " % "),
            (" % ", " // "),
            (" += ", " -= "),
            (" -= ", " += "),
        ],
        &[
            (" = 0", " = 1"),
            (" = 1", " = 0"),
            ("return 0", "return 1"),
            ("return 1", "return 0"),
            ("True", "False"),
            ("False", "True"),
        ],
    ] {
        for &(at, s) in &lines {
            for &(old, new) in changes {
                for (i, _) in s.match_indices(old) {
                    if propose(at + i, old, new) {
                        return result;
                    }
                }
            }
        }
    }
    result
}

/// For a caller-granted isolated file and a public test command. The host
/// must stage try_patch without changing the working file, and check that
/// the original is still current before accepting write_file.
pub fn speculate(path: &str, mut tool: impl FnMut(&str, &[(&str, &str)]) -> String) -> bool {
    let source = tool("read_file", &[("path", path)]);
    let search = search(&source, |candidate| {
        let response = tool("try_patch", &[("path", path), ("content", candidate)]);
        match response.as_str() {
            "PASS" => Trial::Passed,
            x if x.starts_with("FAIL") => Trial::Failed,
            _ => Trial::Stop,
        }
    });
    if let Some(patch) = search.patch {
        return tool("write_file", &[("path", path), ("content", &patch)]) == "PASS";
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_and_unique() {
        let s = format!("def f(x):\n{}", "    x = x + 1\n".repeat(20));
        let mut tried = Vec::new();
        let r = search(&s, |p| {
            assert!(!tried.contains(&String::from(p)));
            tried.push(String::from(p));
            Trial::Failed
        });
        assert_eq!(r.tested, MAX_TRIALS);
        assert!(r.patch.is_none());
        assert_eq!(search(&s, |_| Trial::Stop).tested, 1);
    }
    #[test]
    fn preserves_other_lines_and_stops() {
        let src = "def clamp(x):\n    if x <= 3:\n        return 0\n    return 1\n";
        let r = search(src, |_| Trial::Passed);
        assert_eq!(r.tested, 1);
        assert_eq!(r.patch.unwrap(), src.replace("<=", "<"));
        assert_eq!(
            search("def f():\n    return 'a + b'\n", |_| panic!()).tested,
            0
        );
    }
}

/// A preview binds the proposal to the source and verification inputs it used.
pub struct Preview {
    pub path: String,
    pub original: String,
    pub patch: String,
    pub spec_path: String,
    pub spec: String,
}

pub const USAGE: &str = "/repair <project-relative.py> <tests.json> or /repair-apply";

pub fn inputs(args: &str) -> Option<(&str, &str)> {
    let mut parts = args.split_whitespace();
    let (source, spec) = (parts.next()?, parts.next()?);
    let relative = |p: &str| {
        p.split('/').all(|part| !matches!(part, "" | "." | ".."))
            && p.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"/_.-".contains(&b))
    };
    (parts.next().is_none()
        && relative(source)
        && relative(spec)
        && source.ends_with(".py")
        && spec.ends_with(".json"))
    .then_some((source, spec))
}

pub fn preview(
    path: &str,
    original: String,
    spec_path: &str,
    spec: String,
    mut verify: impl FnMut(&str, &str, bool) -> Result<bool, String>,
) -> Result<Preview, String> {
    if original.len() > MAX_SOURCE || spec.len() > MAX_SOURCE {
        return Err("Repair source and tests must each fit in 8 KiB.".into());
    }
    if verify(&original, &spec, true)? {
        return Err("The original passes the examples. Supply a failing example.".into());
    }
    let mut error = None;
    let search = search(&original, |candidate| {
        match verify(candidate, &spec, false) {
            Ok(true) => Trial::Passed,
            Ok(false) => Trial::Failed,
            Err(err) => {
                error = Some(err);
                Trial::Stop
            }
        }
    });
    if let Some(err) = error {
        return Err(err);
    }
    let patch = search
        .patch
        .ok_or_else(|| String::from("No local edit passed the examples and counterexamples."))?;
    Ok(Preview {
        path: path.into(),
        original,
        patch,
        spec_path: spec_path.into(),
        spec,
    })
}
