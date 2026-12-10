// SPDX-License-Identifier: GPL-3.0-only
//! POSIX regular expressions: `regcomp`, `regexec`, `regfree`, `regerror` (musl's
//! `<regex.h>` layout). Basic (BRE) and extended (ERE) syntax, bracket expressions with
//! `[:class:]`, intervals, groups, back references, REG_ICASE / REG_NEWLINE / REG_NOSUB,
//! REG_NOTBOL / REG_NOTEOL, and the leftmost-longest match POSIX asks for. GNU's `\|`,
//! `\+` and `\?` work in BRE. Bytes only (the C locale); no multibyte collation.
//!
//! The pattern compiles to a small backtracking program. Without back references every
//! (instruction, position) pair is explored at most once, so a match costs
//! O(program x text) whatever the pattern; with back references a step budget answers
//! REG_ESPACE instead of running away.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::{c_char, c_int, c_void};

pub const REG_EXTENDED: c_int = 1;
pub const REG_ICASE: c_int = 2;
pub const REG_NEWLINE: c_int = 4;
pub const REG_NOSUB: c_int = 8;
pub const REG_NOTBOL: c_int = 1;
pub const REG_NOTEOL: c_int = 2;

pub const REG_NOMATCH: c_int = 1;
pub const REG_BADPAT: c_int = 2;
pub const REG_ECOLLATE: c_int = 3;
pub const REG_ECTYPE: c_int = 4;
pub const REG_EESCAPE: c_int = 5;
pub const REG_ESUBREG: c_int = 6;
pub const REG_EBRACK: c_int = 7;
pub const REG_EPAREN: c_int = 8;
pub const REG_EBRACE: c_int = 9;
pub const REG_BADBR: c_int = 10;
pub const REG_ERANGE: c_int = 11;
pub const REG_ESPACE: c_int = 12;
pub const REG_BADRPT: c_int = 13;

const DUP_MAX: u32 = 255;
const PROGRAM_MAX: usize = 1 << 16;
const STEP_MAX: u64 = 1 << 26;
const BITSET_MAX: usize = 1 << 27;

/// musl's `regex_t`.
#[repr(C)]
pub struct regex_t {
    pub re_nsub: usize,
    opaque: *mut c_void,
    padding: [*mut c_void; 4],
    nsub2: usize,
    padding2: c_char,
}

/// musl's `regmatch_t` (`regoff_t` is `long`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct regmatch_t {
    pub rm_so: isize,
    pub rm_eo: isize,
}

type Set = [u64; 4];
fn has(s: &Set, b: u8) -> bool { s[(b >> 6) as usize] >> (b & 63) & 1 == 1 }
fn add(s: &mut Set, b: u8) { s[(b >> 6) as usize] |= 1 << (b & 63); }

enum Node {
    Lit(u8),
    Any,
    Set(Set),
    Bol,
    Eol,
    Group(usize, Box<Node>),
    Cat(Vec<Node>),
    Alt(Vec<Node>),
    Rep(Box<Node>, u32, Option<u32>),
    Back(usize),
}

struct Parser<'a> {
    p: &'a [u8],
    i: usize,
    ere: bool,
    icase: bool,
    newline: bool,
    nsub: usize,
    /// Groups whose `)` has been read, for back references.
    closed: Vec<bool>,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> { self.p.get(self.i).copied() }
    fn peek2(&self) -> Option<u8> { self.p.get(self.i + 1).copied() }
    fn at_bar(&self) -> bool {
        if self.ere { self.peek() == Some(b'|') } else { self.peek() == Some(b'\\') && self.peek2() == Some(b'|') }
    }
    fn at_close(&self) -> bool {
        if self.ere { self.peek() == Some(b')') } else { self.peek() == Some(b'\\') && self.peek2() == Some(b')') }
    }

    fn alt(&mut self, depth: usize) -> Result<Node, c_int> {
        let mut arms = vec![self.cat(depth)?];
        while self.at_bar() {
            self.i += if self.ere { 1 } else { 2 };
            arms.push(self.cat(depth)?);
        }
        Ok(if arms.len() == 1 { arms.pop().unwrap() } else { Node::Alt(arms) })
    }

    fn cat(&mut self, depth: usize) -> Result<Node, c_int> {
        let mut items = Vec::new();
        let start = self.i;
        loop {
            match self.peek() {
                None => break,
                _ if self.at_bar() => break,
                _ if self.at_close() => {
                    if depth == 0 {
                        // An unmatched `)` is an ordinary character in ERE, an error in BRE.
                        if self.ere { self.i += 1; items.push(self.lit(b')')); continue; }
                        return Err(REG_EPAREN);
                    }
                    break;
                }
                _ => {}
            }
            // `*` right after the start, `\(`, `\|` or a leading `^` is an ordinary character.
            let first = self.i == start || (items.len() == 1 && matches!(items[0], Node::Bol));
            let atom = self.atom(first, depth)?;
            let atom = self.repeats(atom)?;
            items.push(atom);
        }
        Ok(if items.len() == 1 { items.pop().unwrap() } else { Node::Cat(items) })
    }

    fn lit(&self, c: u8) -> Node {
        if self.icase && c.is_ascii_alphabetic() {
            let mut s = [0; 4];
            add(&mut s, c.to_ascii_lowercase());
            add(&mut s, c.to_ascii_uppercase());
            Node::Set(s)
        } else {
            Node::Lit(c)
        }
    }

    fn atom(&mut self, first: bool, depth: usize) -> Result<Node, c_int> {
        let c = self.peek().unwrap();
        self.i += 1;
        Ok(match c {
            b'.' => Node::Any,
            b'[' => self.bracket()?,
            b'^' if self.ere || first => Node::Bol,
            b'$' if self.ere || self.peek().is_none() || self.at_bar() || self.at_close() => Node::Eol,
            b'*' if first => self.lit(b'*'),
            b'*' | b'+' | b'?' if self.ere => return Err(REG_BADRPT),
            b'{' if self.ere && self.peek().is_some_and(|d| d.is_ascii_digit()) => return Err(REG_BADRPT),
            b'(' if self.ere => self.group(depth)?,
            b'\\' => {
                let Some(e) = self.peek() else { return Err(REG_EESCAPE) };
                self.i += 1;
                match e {
                    b'(' if !self.ere => self.group(depth)?,
                    b'{' if !self.ere => {
                        if first { self.lit(b'{') } else { return Err(REG_BADRPT) }
                    }
                    b'1'..=b'9' => {
                        let n = (e - b'0') as usize;
                        if n > self.nsub || !self.closed[n] { return Err(REG_ESUBREG); }
                        Node::Back(n)
                    }
                    _ => self.lit(e),
                }
            }
            _ => self.lit(c),
        })
    }

    fn group(&mut self, depth: usize) -> Result<Node, c_int> {
        self.nsub += 1;
        let n = self.nsub;
        self.closed.push(false);
        let inner = if self.at_close() { Node::Cat(Vec::new()) } else { self.alt(depth + 1)? };
        if !self.at_close() { return Err(REG_EPAREN); }
        self.i += if self.ere { 1 } else { 2 };
        self.closed[n] = true;
        Ok(Node::Group(n, Box::new(inner)))
    }

    fn repeats(&mut self, mut atom: Node) -> Result<Node, c_int> {
        loop {
            let (min, max) = match (self.peek(), self.peek2()) {
                (Some(b'*'), _) => { self.i += 1; (0, None) }
                (Some(b'+'), _) if self.ere => { self.i += 1; (1, None) }
                (Some(b'?'), _) if self.ere => { self.i += 1; (0, Some(1)) }
                (Some(b'{'), Some(d)) if self.ere && d.is_ascii_digit() => { self.i += 1; self.interval()? }
                (Some(b'\\'), Some(b'+')) if !self.ere => { self.i += 2; (1, None) }
                (Some(b'\\'), Some(b'?')) if !self.ere => { self.i += 2; (0, Some(1)) }
                (Some(b'\\'), Some(b'{')) if !self.ere => { self.i += 2; self.interval()? }
                _ => return Ok(atom),
            };
            if matches!(atom, Node::Bol | Node::Eol) && self.ere { return Err(REG_BADRPT); }
            atom = Node::Rep(Box::new(atom), min, max);
        }
    }

    fn number(&mut self) -> Option<u32> {
        let start = self.i;
        let mut n: u32 = 0;
        while let Some(d) = self.peek().filter(u8::is_ascii_digit) {
            n = n.saturating_mul(10).saturating_add((d - b'0') as u32);
            self.i += 1;
        }
        (self.i > start).then_some(n)
    }

    fn interval(&mut self) -> Result<(u32, Option<u32>), c_int> {
        let min = self.number().ok_or(REG_BADBR)?;
        let max = if self.peek() == Some(b',') {
            self.i += 1;
            self.number()
        } else {
            Some(min)
        };
        let closed = if self.ere {
            self.peek() == Some(b'}') && { self.i += 1; true }
        } else {
            self.peek() == Some(b'\\') && self.peek2() == Some(b'}') && { self.i += 2; true }
        };
        if !closed { return Err(if self.peek().is_none() { REG_EBRACE } else { REG_BADBR }); }
        if min > DUP_MAX || max.is_some_and(|m| m > DUP_MAX || m < min) { return Err(REG_BADBR); }
        Ok((min, max))
    }

    /// One element of a bracket expression: a byte, `[.x.]` or `[=x=]`.
    fn bracket_byte(&mut self) -> Result<u8, c_int> {
        let c = self.peek().ok_or(REG_EBRACK)?;
        if c == b'[' && matches!(self.peek2(), Some(b'.') | Some(b'=')) {
            let kind = self.peek2().unwrap();
            self.i += 2;
            let start = self.i;
            while !(self.peek() == Some(kind) && self.peek2() == Some(b']')) {
                if self.peek().is_none() { return Err(REG_EBRACK); }
                self.i += 1;
            }
            let name = &self.p[start..self.i];
            self.i += 2;
            return if name.len() == 1 { Ok(name[0]) } else { Err(REG_ECOLLATE) };
        }
        self.i += 1;
        Ok(c)
    }

    fn bracket(&mut self) -> Result<Node, c_int> {
        let mut set: Set = [0; 4];
        let negate = self.peek() == Some(b'^');
        if negate { self.i += 1; }
        let mut first = true;
        loop {
            let c = self.peek().ok_or(REG_EBRACK)?;
            if c == b']' && !first { self.i += 1; break; }
            first = false;
            if c == b'[' && self.peek2() == Some(b':') {
                self.i += 2;
                let start = self.i;
                while !(self.peek() == Some(b':') && self.peek2() == Some(b']')) {
                    if self.peek().is_none() { return Err(REG_EBRACK); }
                    self.i += 1;
                }
                let name = &self.p[start..self.i];
                self.i += 2;
                let test: fn(u8) -> bool = match name {
                    b"alpha" => |b| b.is_ascii_alphabetic(),
                    b"digit" => |b| b.is_ascii_digit(),
                    b"alnum" => |b| b.is_ascii_alphanumeric(),
                    b"upper" => |b| b.is_ascii_uppercase(),
                    b"lower" => |b| b.is_ascii_lowercase(),
                    b"space" => |b| matches!(b, b' ' | b'\t'..=b'\r'),
                    b"blank" => |b| b == b' ' || b == b'\t',
                    b"punct" => |b| b.is_ascii_punctuation(),
                    b"print" => |b| (0x20..0x7f).contains(&b),
                    b"graph" => |b| b.is_ascii_graphic(),
                    b"cntrl" => |b| b.is_ascii_control(),
                    b"xdigit" => |b| b.is_ascii_hexdigit(),
                    _ => return Err(REG_ECTYPE),
                };
                for b in 0..=255u8 { if test(b) { add(&mut set, b); } }
                continue;
            }
            let lo = self.bracket_byte()?;
            if self.peek() == Some(b'-') && self.peek2().is_some_and(|n| n != b']') {
                self.i += 1;
                let hi = self.bracket_byte()?;
                if hi < lo { return Err(REG_ERANGE); }
                for b in lo..=hi { add(&mut set, b); }
            } else {
                add(&mut set, lo);
            }
        }
        if self.icase {
            for b in 0..=255u8 {
                if has(&set, b) && b.is_ascii_alphabetic() {
                    add(&mut set, b.to_ascii_lowercase());
                    add(&mut set, b.to_ascii_uppercase());
                }
            }
        }
        if negate {
            for w in set.iter_mut() { *w = !*w; }
            set[0] &= !1; // never NUL
            if self.newline { set[0] &= !(1 << b'\n'); }
        }
        Ok(Node::Set(set))
    }
}

#[derive(Clone, Copy)]
enum Inst {
    Byte(u8),
    Any,
    AnyButNewline,
    Set(usize),
    Bol,
    Eol,
    Save(usize),
    Mark(usize),
    Check(usize),
    Split(usize, usize),
    Jmp(usize),
    Back(usize),
    Match,
}

pub struct Program {
    code: Vec<Inst>,
    sets: Vec<Set>,
    nsub: usize,
    loops: usize,
    icase: bool,
    newline: bool,
    nosub: bool,
    backrefs: bool,
}

struct Emit<'a> {
    prog: &'a mut Program,
    newline: bool,
}

impl Emit<'_> {
    fn push(&mut self, i: Inst) -> Result<usize, c_int> {
        if self.prog.code.len() >= PROGRAM_MAX { return Err(REG_ESPACE); }
        self.prog.code.push(i);
        Ok(self.prog.code.len() - 1)
    }

    fn node(&mut self, n: &Node) -> Result<(), c_int> {
        match n {
            Node::Lit(c) => { self.push(Inst::Byte(*c))?; }
            Node::Any => { self.push(if self.newline { Inst::AnyButNewline } else { Inst::Any })?; }
            Node::Set(s) => {
                self.prog.sets.push(*s);
                let i = self.prog.sets.len() - 1;
                self.push(Inst::Set(i))?;
            }
            Node::Bol => { self.push(Inst::Bol)?; }
            Node::Eol => { self.push(Inst::Eol)?; }
            Node::Group(k, inner) => {
                self.push(Inst::Save(2 * k))?;
                self.node(inner)?;
                self.push(Inst::Save(2 * k + 1))?;
            }
            Node::Cat(items) => for item in items { self.node(item)? },
            Node::Alt(arms) => {
                let mut jumps = Vec::new();
                for (idx, arm) in arms.iter().enumerate() {
                    if idx + 1 < arms.len() {
                        let split = self.push(Inst::Split(0, 0))?;
                        self.node(arm)?;
                        jumps.push(self.push(Inst::Jmp(0))?);
                        let next = self.prog.code.len();
                        self.prog.code[split] = Inst::Split(split + 1, next);
                    } else {
                        self.node(arm)?;
                    }
                }
                let end = self.prog.code.len();
                for j in jumps { self.prog.code[j] = Inst::Jmp(end); }
            }
            Node::Rep(inner, min, max) => {
                for _ in 0..*min { self.node(inner)?; }
                match max {
                    None => {
                        let k = self.prog.loops;
                        self.prog.loops += 1;
                        let top = self.push(Inst::Split(0, 0))?;
                        self.push(Inst::Mark(k))?;
                        self.node(inner)?;
                        self.push(Inst::Check(k))?;
                        self.push(Inst::Jmp(top))?;
                        let end = self.prog.code.len();
                        self.prog.code[top] = Inst::Split(top + 1, end);
                    }
                    Some(max) => {
                        let mut splits = Vec::new();
                        for _ in *min..*max {
                            splits.push(self.push(Inst::Split(0, 0))?);
                            self.node(inner)?;
                        }
                        let end = self.prog.code.len();
                        for s in splits { self.prog.code[s] = Inst::Split(s + 1, end); }
                    }
                }
            }
            Node::Back(k) => { self.prog.backrefs = true; self.push(Inst::Back(*k))?; }
        }
        Ok(())
    }
}

/// Compiles a pattern; the error is a REG_* code.
pub fn compile(pattern: &[u8], cflags: c_int) -> Result<Program, c_int> {
    let mut p = Parser {
        p: pattern,
        i: 0,
        ere: cflags & REG_EXTENDED != 0,
        icase: cflags & REG_ICASE != 0,
        newline: cflags & REG_NEWLINE != 0,
        nsub: 0,
        closed: vec![true],
    };
    let tree = p.alt(0)?;
    if p.i != pattern.len() { return Err(if p.ere { REG_BADPAT } else { REG_EPAREN }); }
    let mut prog = Program {
        code: Vec::new(),
        sets: Vec::new(),
        nsub: p.nsub,
        loops: 0,
        icase: p.icase,
        newline: p.newline,
        nosub: cflags & REG_NOSUB != 0,
        backrefs: false,
    };
    let mut e = Emit { prog: &mut prog, newline: p.newline };
    e.node(&tree)?;
    e.push(Inst::Match)?;
    Ok(prog)
}

enum Job {
    Try(usize, usize),
    Cap(usize, isize),
    Loop(usize, isize),
}

impl Program {
    pub fn nsub(&self) -> usize { self.nsub }

    /// Leftmost-longest match: the capture slots (`2 * (nsub + 1)`, -1 where unset),
    /// or None, or the REG_ESPACE error.
    pub fn exec(&self, s: &[u8], notbol: bool, noteol: bool, want_caps: bool) -> Result<Option<Vec<isize>>, c_int> {
        let len = s.len();
        let width = len + 1;
        let use_bits = !self.backrefs && self.code.len().saturating_mul(width) <= BITSET_MAX;
        let mut bits: Vec<u64> = if use_bits { vec![0; (self.code.len() * width).div_ceil(64)] } else { Vec::new() };
        let slots = 2 * (self.nsub + 1);
        let mut caps = vec![-1isize; slots];
        let mut loops = vec![-1isize; self.loops];
        let mut stack: Vec<Job> = Vec::new();
        let mut steps: u64 = 0;
        let anchored = matches!(self.code.first(), Some(Inst::Bol)) && !self.newline;
        for start in 0..=len {
            if anchored && start > 0 { break; }
            caps.iter_mut().for_each(|c| *c = -1);
            caps[0] = start as isize;
            let mut best: Option<Vec<isize>> = None;
            stack.clear();
            stack.push(Job::Try(0, start));
            'jobs: while let Some(job) = stack.pop() {
                let (mut pc, mut pos) = match job {
                    Job::Cap(k, old) => { caps[k] = old; continue; }
                    Job::Loop(k, old) => { loops[k] = old; continue; }
                    Job::Try(pc, pos) => (pc, pos),
                };
                loop {
                    if use_bits {
                        let bit = pc * width + pos;
                        if bits[bit / 64] >> (bit % 64) & 1 == 1 { continue 'jobs; }
                        bits[bit / 64] |= 1 << (bit % 64);
                    }
                    steps += 1;
                    if steps > STEP_MAX { return Err(REG_ESPACE); }
                    match self.code[pc] {
                        Inst::Byte(c) => {
                            if pos < len && s[pos] == c { pc += 1; pos += 1 } else { continue 'jobs }
                        }
                        Inst::Any => if pos < len { pc += 1; pos += 1 } else { continue 'jobs },
                        Inst::AnyButNewline => if pos < len && s[pos] != b'\n' { pc += 1; pos += 1 } else { continue 'jobs },
                        Inst::Set(i) => if pos < len && has(&self.sets[i], s[pos]) { pc += 1; pos += 1 } else { continue 'jobs },
                        Inst::Bol => {
                            let ok = (pos == 0 && !notbol) || (self.newline && pos > 0 && s[pos - 1] == b'\n');
                            if ok { pc += 1 } else { continue 'jobs }
                        }
                        Inst::Eol => {
                            let ok = (pos == len && !noteol) || (self.newline && pos < len && s[pos] == b'\n');
                            if ok { pc += 1 } else { continue 'jobs }
                        }
                        Inst::Save(k) => {
                            stack.push(Job::Cap(k, caps[k]));
                            caps[k] = pos as isize;
                            pc += 1;
                        }
                        Inst::Mark(k) => {
                            stack.push(Job::Loop(k, loops[k]));
                            loops[k] = pos as isize;
                            pc += 1;
                        }
                        Inst::Check(k) => if loops[k] == pos as isize { continue 'jobs } else { pc += 1 },
                        Inst::Split(a, b) => { stack.push(Job::Try(b, pos)); pc = a; }
                        Inst::Jmp(a) => pc = a,
                        Inst::Back(k) => {
                            let (so, eo) = (caps[2 * k], caps[2 * k + 1]);
                            if so < 0 || eo < so { continue 'jobs; }
                            let sub = &s[so as usize..eo as usize];
                            let end = pos + sub.len();
                            if end > len { continue 'jobs; }
                            let same = if self.icase { s[pos..end].eq_ignore_ascii_case(sub) } else { &s[pos..end] == sub };
                            if !same { continue 'jobs; }
                            pc += 1;
                            pos = end;
                        }
                        Inst::Match => {
                            let longer = best.as_ref().is_none_or(|b| pos as isize > b[1]);
                            if longer {
                                caps[1] = pos as isize;
                                best = Some(if want_caps { caps.clone() } else { vec![start as isize, pos as isize] });
                            }
                            if !want_caps || pos == len { break 'jobs; }
                            continue 'jobs;
                        }
                    }
                }
            }
            if let Some(mut b) = best {
                b.resize(slots, -1);
                return Ok(Some(b));
            }
            // Nothing matched from here: every state explored leads to no match from any
            // start, so the visited set carries over.
        }
        Ok(None)
    }
}

// ---- C entry points --------------------------------------------------------------------

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn regcomp(preg: *mut regex_t, pattern: *const c_char, cflags: c_int) -> c_int {
    let pat = unsafe { core::ffi::CStr::from_ptr(pattern) }.to_bytes();
    match compile(pat, cflags) {
        Ok(prog) => unsafe {
            (*preg).re_nsub = prog.nsub;
            (*preg).nsub2 = prog.nsub;
            (*preg).opaque = Box::into_raw(Box::new(prog)).cast();
            0
        },
        Err(e) => {
            unsafe { (*preg).opaque = core::ptr::null_mut() };
            e
        }
    }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn regexec(preg: *const regex_t, string: *const c_char, nmatch: usize, pmatch: *mut regmatch_t, eflags: c_int) -> c_int {
    let prog = unsafe { (*preg).opaque as *const Program };
    if prog.is_null() { return REG_BADPAT; }
    let prog = unsafe { &*prog };
    let s = unsafe { core::ffi::CStr::from_ptr(string) }.to_bytes();
    let nmatch = if prog.nosub || pmatch.is_null() { 0 } else { nmatch };
    match prog.exec(s, eflags & REG_NOTBOL != 0, eflags & REG_NOTEOL != 0, nmatch > 1) {
        Err(e) => e,
        Ok(None) => REG_NOMATCH,
        Ok(Some(caps)) => {
            for i in 0..nmatch {
                let m = if 2 * i + 1 < caps.len() && caps[2 * i] >= 0 && caps[2 * i + 1] >= 0 {
                    regmatch_t { rm_so: caps[2 * i], rm_eo: caps[2 * i + 1] }
                } else {
                    regmatch_t { rm_so: -1, rm_eo: -1 }
                };
                unsafe { *pmatch.add(i) = m };
            }
            0
        }
    }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn regfree(preg: *mut regex_t) {
    let prog = unsafe { (*preg).opaque as *mut Program };
    if !prog.is_null() {
        drop(unsafe { Box::from_raw(prog) });
        unsafe { (*preg).opaque = core::ptr::null_mut() };
    }
}

fn message(code: c_int) -> &'static [u8] {
    match code {
        0 => b"No error",
        REG_NOMATCH => b"No match",
        REG_BADPAT => b"Invalid regexp",
        REG_ECOLLATE => b"Unknown collating element",
        REG_ECTYPE => b"Unknown character class name",
        REG_EESCAPE => b"Trailing backslash",
        REG_ESUBREG => b"Invalid back reference",
        REG_EBRACK => b"Missing ']'",
        REG_EPAREN => b"Missing ')'",
        REG_EBRACE => b"Missing '}'",
        REG_BADBR => b"Invalid contents of {}",
        REG_ERANGE => b"Invalid character range",
        REG_ESPACE => b"Out of memory",
        REG_BADRPT => b"Repetition not preceded by valid expression",
        _ => b"Unknown error",
    }
}

#[cfg_attr(any(target_os = "none", target_os = "hermit"), no_mangle)]
pub unsafe extern "C" fn regerror(code: c_int, _preg: *const regex_t, buf: *mut c_char, size: usize) -> usize {
    let m = message(code);
    if size > 0 && !buf.is_null() {
        let n = m.len().min(size - 1);
        unsafe {
            core::ptr::copy_nonoverlapping(m.as_ptr().cast(), buf, n);
            *buf.add(n) = 0;
        }
    }
    m.len() + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(p: &str, f: c_int, s: &str) -> Option<Vec<isize>> {
        compile(p.as_bytes(), f).unwrap().exec(s.as_bytes(), false, false, true).unwrap()
    }
    fn whole(p: &str, f: c_int, s: &str) -> Option<(isize, isize)> { m(p, f, s).map(|c| (c[0], c[1])) }
    const E: c_int = REG_EXTENDED;

    #[test]
    fn basics() {
        assert_eq!(whole("abc", E, "xxabcx"), Some((2, 5)));
        assert_eq!(whole("a.c", 0, "abc"), Some((0, 3)));
        assert_eq!(whole("^abc$", E, "abc"), Some((0, 3)));
        assert_eq!(whole("^abc$", E, "abcd"), None);
        assert_eq!(whole("a|ab|abc", E, "abcd"), Some((0, 3)), "leftmost longest");
        assert_eq!(whole("(a|ab)(c|bcd)", E, "abcd"), Some((0, 4)));
        assert_eq!(whole("x*", E, "aaa"), Some((0, 0)));
        assert_eq!(whole("a+", E, "baaab"), Some((1, 4)));
        assert_eq!(whole("a{2,3}", E, "aaaa"), Some((0, 3)));
        assert_eq!(whole("a\\{2\\}", 0, "aaaa"), Some((0, 2)));
        assert_eq!(whole("(a*)*", E, "b"), Some((0, 0)));
        assert_eq!(whole("(a*)+b", E, "aab"), Some((0, 3)));
        assert_eq!(whole("[[:digit:]]+", E, "ab123c"), Some((2, 5)));
        assert_eq!(whole("[^a-c]", E, "abcd"), Some((3, 4)));
        assert_eq!(whole("[]a]+", E, "]a]b"), Some((0, 3)));
        assert_eq!(whole("HeLLo", E | REG_ICASE, "say hello"), Some((4, 9)));
        assert_eq!(whole("a\\.b", E, "axb a.b"), Some((4, 7)));
    }

    #[test]
    fn groups_and_backrefs() {
        let c = m("(a)(b)?(c)", E, "zac").unwrap();
        assert_eq!(&c[..8], &[1, 3, 1, 2, -1, -1, 2, 3]);
        assert_eq!(whole("\\(a*\\)b\\1", 0, "aabaa"), Some((0, 5)));
        assert_eq!(whole("(.)\\1", E, "abccd"), Some((2, 4)));
        assert_eq!(whole("\\(ab\\)*c", 0, "ababc"), Some((0, 5)));
    }

    #[test]
    fn bre_specials() {
        assert_eq!(whole("*a", 0, "x*a"), Some((1, 3)));
        assert_eq!(whole("a|b", 0, "a|b"), Some((0, 3)));
        assert_eq!(whole("a\\|b", 0, "b"), Some((0, 1)));
        assert_eq!(whole("a\\+", 0, "aa"), Some((0, 2)));
        assert_eq!(whole("a^b$c", 0, "a^b$c"), Some((0, 5)));
    }

    #[test]
    fn newline_mode() {
        assert_eq!(whole("^b", E | REG_NEWLINE, "a\nb"), Some((2, 3)));
        assert_eq!(whole("^b", E, "a\nb"), None);
        assert_eq!(whole("a.b", E | REG_NEWLINE, "a\nb"), None);
        assert_eq!(whole("a$", E | REG_NEWLINE, "a\nb"), Some((0, 1)));
    }

    #[test]
    fn errors() {
        assert_eq!(compile(b"a(b", E).err(), Some(REG_EPAREN));
        assert_eq!(compile(b"[ab", E).err(), Some(REG_EBRACK));
        assert_eq!(compile(b"a{3,2}", E).err(), Some(REG_BADBR));
        assert_eq!(compile(b"\\1", E).err(), Some(REG_ESUBREG));
        assert_eq!(compile(b"[[:nope:]]", E).err(), Some(REG_ECTYPE));
        assert_eq!(compile(b"[z-a]", E).err(), Some(REG_ERANGE));
        assert_eq!(compile(b"ab\\", E).err(), Some(REG_EESCAPE));
        assert_eq!(compile(b"+a", E).err(), Some(REG_BADRPT));
    }

    #[test]
    fn no_blowup() {
        let p = "(a*)*(a*)*(a*)*b";
        let s = "a".repeat(2000);
        assert_eq!(whole(p, E, &s), None);
    }

    #[test]
    fn c_api() {
        let mut re: regex_t = unsafe { core::mem::zeroed() };
        assert_eq!(unsafe { regcomp(&mut re, c"^(radv|anv|nvk)_".as_ptr(), E | REG_NOSUB) }, 0);
        assert_eq!(re.re_nsub, 1);
        assert_eq!(unsafe { regexec(&re, c"nvk_test".as_ptr(), 0, core::ptr::null_mut(), 0) }, 0);
        assert_eq!(unsafe { regexec(&re, c"xnvk_".as_ptr(), 0, core::ptr::null_mut(), 0) }, REG_NOMATCH);
        unsafe { regfree(&mut re) };
        let mut buf = [0 as c_char; 8];
        assert_eq!(unsafe { regerror(REG_EPAREN, &re, buf.as_mut_ptr(), 8) }, 12);
    }
}
