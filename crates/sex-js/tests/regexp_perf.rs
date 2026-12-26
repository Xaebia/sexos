// SPDX-License-Identifier: GPL-3.0-only
//! Exhaustive parity checks and `--release` micro-benchmarks for `sex_js::RegExp`.

use core::hint::black_box;
use sex_js::regexp_engine::{RegExp, RegExpError, RegExpFlags, RegExpMatch};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Reference baseline Thompson PikeVM oracle (pre-optimization semantics)
// ---------------------------------------------------------------------------

mod oracle {
    use super::{RegExpError, RegExpFlags, RegExpMatch};

    #[derive(Clone, Debug)]
    enum ClassAtom {
        Range(char, char),
        Digit { negated: bool },
        Word { negated: bool },
        Space { negated: bool },
    }

    #[derive(Clone, Debug)]
    struct CharClass {
        atoms: Vec<ClassAtom>,
        negated: bool,
        ignore_case: bool,
    }

    impl CharClass {
        fn matches(&self, ch: char) -> bool {
            let mut hit = false;
            for atom in &self.atoms {
                let m = match *atom {
                    ClassAtom::Range(lo, hi) => {
                        if self.ignore_case {
                            char_in_range_ci(ch, lo, hi)
                        } else {
                            ch >= lo && ch <= hi
                        }
                    }
                    ClassAtom::Digit { negated } => ch.is_ascii_digit() ^ negated,
                    ClassAtom::Word { negated } => is_word_char(ch) ^ negated,
                    ClassAtom::Space { negated } => is_js_whitespace(ch) ^ negated,
                };
                if m {
                    hit = true;
                    break;
                }
            }
            hit ^ self.negated
        }
    }

    fn is_line_terminator(ch: char) -> bool {
        matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}')
    }

    fn is_word_char(ch: char) -> bool {
        ch.is_ascii_alphanumeric() || ch == '_'
    }

    fn is_js_whitespace(ch: char) -> bool {
        matches!(
            ch,
            ' ' | '\t' | '\n' | '\r' | '\x0B' | '\x0C' | '\u{00A0}' | '\u{FEFF}'
        ) || ch.is_whitespace()
    }

    fn chars_eq_ci(a: char, b: char) -> bool {
        if a == b {
            return true;
        }
        if a.is_ascii() && b.is_ascii() {
            return a.eq_ignore_ascii_case(&b);
        }
        a.to_lowercase().eq(b.to_lowercase())
    }

    fn char_in_range_ci(ch: char, lo: char, hi: char) -> bool {
        if ch >= lo && ch <= hi {
            return true;
        }
        if ch.is_ascii() && lo.is_ascii() && hi.is_ascii() {
            let lower = ch.to_ascii_lowercase();
            let upper = ch.to_ascii_uppercase();
            return (lower >= lo && lower <= hi) || (upper >= lo && upper <= hi);
        }
        let mut lower_it = ch.to_lowercase();
        if let Some(lc) = lower_it.next() {
            if lower_it.next().is_none() && lc >= lo && lc <= hi {
                return true;
            }
        }
        let mut upper_it = ch.to_uppercase();
        if let Some(uc) = upper_it.next() {
            if upper_it.next().is_none() && uc >= lo && uc <= hi {
                return true;
            }
        }
        false
    }

    #[derive(Clone, Debug)]
    enum Ast {
        Empty,
        Literal(char),
        Any,
        Class(CharClass),
        AssertStart,
        AssertEnd,
        AssertWordBoundary { negated: bool },
        Concat(Vec<Ast>),
        Alt(Vec<Ast>),
        Repeat {
            expr: Box<Ast>,
            min: usize,
            max: Option<usize>,
            greedy: bool,
        },
        Group {
            index: Option<usize>,
            expr: Box<Ast>,
        },
    }

    struct Parser {
        chars: Vec<char>,
        pos: usize,
        flags: RegExpFlags,
        group_count: usize,
        depth: usize,
    }

    impl Parser {
        fn new(pattern: &str, flags: RegExpFlags) -> Self {
            Self {
                chars: pattern.chars().collect(),
                pos: 0,
                flags,
                group_count: 0,
                depth: 0,
            }
        }

        fn peek(&self) -> Option<char> {
            self.chars.get(self.pos).copied()
        }

        fn bump(&mut self) -> Option<char> {
            let ch = self.chars.get(self.pos).copied()?;
            self.pos += 1;
            Some(ch)
        }

        fn parse(mut self) -> Result<(Ast, usize), RegExpError> {
            let ast = self.parse_alt()?;
            if self.pos < self.chars.len() {
                return Err(RegExpError::UnmatchedParen);
            }
            Ok((ast, self.group_count))
        }

        fn parse_alt(&mut self) -> Result<Ast, RegExpError> {
            let mut branches = vec![self.parse_concat()?];
            while self.peek() == Some('|') {
                self.bump();
                branches.push(self.parse_concat()?);
            }
            Ok(if branches.len() == 1 {
                branches.pop().unwrap()
            } else {
                Ast::Alt(branches)
            })
        }

        fn parse_concat(&mut self) -> Result<Ast, RegExpError> {
            let mut items = Vec::new();
            while let Some(ch) = self.peek() {
                if ch == '|' || ch == ')' {
                    break;
                }
                items.push(self.parse_quantified()?);
            }
            Ok(match items.len() {
                0 => Ast::Empty,
                1 => items.pop().unwrap(),
                _ => Ast::Concat(items),
            })
        }

        fn parse_quantified(&mut self) -> Result<Ast, RegExpError> {
            let mut node = self.parse_atom()?;
            while let Some(ch) = self.peek() {
                let (min, max) = match ch {
                    '*' => {
                        self.bump();
                        (0, None)
                    }
                    '+' => {
                        self.bump();
                        (1, None)
                    }
                    '?' => {
                        self.bump();
                        (0, Some(1))
                    }
                    '{' => {
                        if let Some(bounds) = self.try_parse_brace_quantifier()? {
                            bounds
                        } else {
                            break;
                        }
                    }
                    _ => break,
                };
                let greedy = if self.peek() == Some('?') {
                    self.bump();
                    false
                } else {
                    true
                };
                node = Ast::Repeat {
                    expr: Box::new(node),
                    min,
                    max,
                    greedy,
                };
            }
            Ok(node)
        }

        fn try_parse_brace_quantifier(&mut self) -> Result<Option<(usize, Option<usize>)>, RegExpError> {
            let saved = self.pos;
            if self.bump() != Some('{') {
                return Ok(None);
            }
            let min = match self.parse_uint() {
                Some(v) => v,
                None => {
                    self.pos = saved;
                    return Ok(None);
                }
            };
            let max = match self.peek() {
                Some('}') => {
                    self.bump();
                    Some(min)
                }
                Some(',') => {
                    self.bump();
                    if self.peek() == Some('}') {
                        self.bump();
                        None
                    } else {
                        let hi = match self.parse_uint() {
                            Some(v) => v,
                            None => {
                                self.pos = saved;
                                return Ok(None);
                            }
                        };
                        if self.bump() != Some('}') {
                            self.pos = saved;
                            return Ok(None);
                        }
                        if hi < min {
                            return Err(RegExpError::InvalidQuantifier);
                        }
                        Some(hi)
                    }
                }
                _ => {
                    self.pos = saved;
                    return Ok(None);
                }
            };
            Ok(Some((min, max)))
        }

        fn parse_uint(&mut self) -> Option<usize> {
            let start = self.pos;
            let mut val: usize = 0;
            while let Some(ch) = self.peek() {
                if let Some(d) = ch.to_digit(10) {
                    val = val.saturating_mul(10).saturating_add(d as usize);
                    self.bump();
                } else {
                    break;
                }
            }
            if self.pos == start { None } else { Some(val) }
        }

        fn parse_atom(&mut self) -> Result<Ast, RegExpError> {
            let ch = match self.bump() {
                Some(c) => c,
                None => return Ok(Ast::Empty),
            };
            match ch {
                '.' => Ok(Ast::Any),
                '^' => Ok(Ast::AssertStart),
                '$' => Ok(Ast::AssertEnd),
                '*' | '+' | '?' => Err(RegExpError::NothingToRepeat),
                '(' => {
                    self.depth += 1;
                    if self.depth > 128 {
                        return Err(RegExpError::NestingTooDeep);
                    }
                    let index = if self.peek() == Some('?')
                        && self.chars.get(self.pos + 1).copied() == Some(':')
                    {
                        self.pos += 2;
                        None
                    } else {
                        self.group_count += 1;
                        Some(self.group_count)
                    };
                    let expr = self.parse_alt()?;
                    if self.bump() != Some(')') {
                        return Err(RegExpError::UnclosedGroup);
                    }
                    self.depth -= 1;
                    Ok(Ast::Group {
                        index,
                        expr: Box::new(expr),
                    })
                }
                '[' => self.parse_class(),
                '\\' => self.parse_escape(),
                other => Ok(Ast::Literal(other)),
            }
        }

        fn parse_escape(&mut self) -> Result<Ast, RegExpError> {
            let ch = self.bump().ok_or(RegExpError::TrailingEscape)?;
            match ch {
                'd' => Ok(Ast::Class(CharClass {
                    atoms: vec![ClassAtom::Digit { negated: false }],
                    negated: false,
                    ignore_case: false,
                })),
                'D' => Ok(Ast::Class(CharClass {
                    atoms: vec![ClassAtom::Digit { negated: true }],
                    negated: false,
                    ignore_case: false,
                })),
                'w' => Ok(Ast::Class(CharClass {
                    atoms: vec![ClassAtom::Word { negated: false }],
                    negated: false,
                    ignore_case: false,
                })),
                'W' => Ok(Ast::Class(CharClass {
                    atoms: vec![ClassAtom::Word { negated: true }],
                    negated: false,
                    ignore_case: false,
                })),
                's' => Ok(Ast::Class(CharClass {
                    atoms: vec![ClassAtom::Space { negated: false }],
                    negated: false,
                    ignore_case: false,
                })),
                'S' => Ok(Ast::Class(CharClass {
                    atoms: vec![ClassAtom::Space { negated: true }],
                    negated: false,
                    ignore_case: false,
                })),
                'b' => Ok(Ast::AssertWordBoundary { negated: false }),
                'B' => Ok(Ast::AssertWordBoundary { negated: true }),
                other => Ok(Ast::Literal(self.decode_escaped_char(other))),
            }
        }

        fn decode_escaped_char(&mut self, ch: char) -> char {
            match ch {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'f' => '\x0C',
                'v' => '\x0B',
                '0' => '\0',
                'x' => self.try_parse_hex(2).unwrap_or('x'),
                'u' => self.try_parse_hex(4).unwrap_or('u'),
                other => other,
            }
        }

        fn try_parse_hex(&mut self, digits: usize) -> Option<char> {
            if self.pos + digits > self.chars.len() {
                return None;
            }
            let mut val: u32 = 0;
            for i in 0..digits {
                let d = self.chars[self.pos + i].to_digit(16)?;
                val = (val << 4) | d;
            }
            let c = char::from_u32(val)?;
            self.pos += digits;
            Some(c)
        }

        fn parse_class(&mut self) -> Result<Ast, RegExpError> {
            let negated = if self.peek() == Some('^') {
                self.bump();
                true
            } else {
                false
            };
            let mut atoms = Vec::new();
            let mut first = true;
            loop {
                let ch = self.bump().ok_or(RegExpError::UnclosedClass)?;
                if ch == ']' && !first {
                    break;
                }
                first = false;
                let item = if ch == '\\' {
                    let esc = self.bump().ok_or(RegExpError::TrailingEscape)?;
                    match esc {
                        'd' => {
                            atoms.push(ClassAtom::Digit { negated: false });
                            continue;
                        }
                        'D' => {
                            atoms.push(ClassAtom::Digit { negated: true });
                            continue;
                        }
                        'w' => {
                            atoms.push(ClassAtom::Word { negated: false });
                            continue;
                        }
                        'W' => {
                            atoms.push(ClassAtom::Word { negated: true });
                            continue;
                        }
                        's' => {
                            atoms.push(ClassAtom::Space { negated: false });
                            continue;
                        }
                        'S' => {
                            atoms.push(ClassAtom::Space { negated: true });
                            continue;
                        }
                        other => self.decode_escaped_char(other),
                    }
                } else {
                    ch
                };

                if self.peek() == Some('-') && self.chars.get(self.pos + 1).copied() != Some(']') {
                    self.bump();
                    let end_raw = self.bump().ok_or(RegExpError::UnclosedClass)?;
                    let end_ch = if end_raw == '\\' {
                        let esc = self.bump().ok_or(RegExpError::TrailingEscape)?;
                        self.decode_escaped_char(esc)
                    } else {
                        end_raw
                    };
                    if end_ch < item {
                        return Err(RegExpError::InvalidClassRange);
                    }
                    atoms.push(ClassAtom::Range(item, end_ch));
                } else {
                    atoms.push(ClassAtom::Range(item, item));
                }
            }
            Ok(Ast::Class(CharClass {
                atoms,
                negated,
                ignore_case: self.flags.ignore_case,
            }))
        }
    }

    #[derive(Clone, Debug)]
    enum Inst {
        Char { ch: char, ignore_case: bool },
        Any { dot_all: bool },
        Class(CharClass),
        AssertStart { multiline: bool },
        AssertEnd { multiline: bool },
        AssertWordBoundary { negated: bool },
        Jmp(usize),
        Split(usize, usize),
        Save(usize),
        Match,
    }

    struct Compiler {
        insts: Vec<Inst>,
        flags: RegExpFlags,
    }

    impl Compiler {
        fn emit(&mut self, inst: Inst) -> Result<usize, RegExpError> {
            let idx = self.insts.len();
            self.insts.push(inst);
            Ok(idx)
        }

        fn compile_root(mut self, ast: &Ast) -> Result<Vec<Inst>, RegExpError> {
            let prefix_split = self.emit(Inst::Split(3, 1))?;
            self.emit(Inst::Any { dot_all: true })?;
            self.emit(Inst::Jmp(prefix_split))?;
            self.emit(Inst::Save(0))?;
            self.compile_ast(ast)?;
            self.emit(Inst::Save(1))?;
            self.emit(Inst::Match)?;
            Ok(self.insts)
        }

        fn compile_ast(&mut self, ast: &Ast) -> Result<(), RegExpError> {
            match ast {
                Ast::Empty => Ok(()),
                Ast::Literal(ch) => {
                    self.emit(Inst::Char {
                        ch: *ch,
                        ignore_case: self.flags.ignore_case,
                    })?;
                    Ok(())
                }
                Ast::Any => {
                    self.emit(Inst::Any {
                        dot_all: self.flags.dot_all,
                    })?;
                    Ok(())
                }
                Ast::Class(cls) => {
                    self.emit(Inst::Class(cls.clone()))?;
                    Ok(())
                }
                Ast::AssertStart => {
                    self.emit(Inst::AssertStart {
                        multiline: self.flags.multiline,
                    })?;
                    Ok(())
                }
                Ast::AssertEnd => {
                    self.emit(Inst::AssertEnd {
                        multiline: self.flags.multiline,
                    })?;
                    Ok(())
                }
                Ast::AssertWordBoundary { negated } => {
                    self.emit(Inst::AssertWordBoundary { negated: *negated })?;
                    Ok(())
                }
                Ast::Concat(items) => {
                    for item in items {
                        self.compile_ast(item)?;
                    }
                    Ok(())
                }
                Ast::Alt(branches) => {
                    if branches.len() <= 1 {
                        if let Some(b) = branches.first() {
                            self.compile_ast(b)?;
                        }
                        return Ok(());
                    }
                    let mut end_jmps = Vec::new();
                    for (i, branch) in branches.iter().enumerate() {
                        if i + 1 < branches.len() {
                            let split_idx = self.emit(Inst::Split(0, 0))?;
                            let branch_start = self.insts.len();
                            self.compile_ast(branch)?;
                            let jmp_idx = self.emit(Inst::Jmp(0))?;
                            end_jmps.push(jmp_idx);
                            let next_branch = self.insts.len();
                            self.insts[split_idx] = Inst::Split(branch_start, next_branch);
                        } else {
                            self.compile_ast(branch)?;
                        }
                    }
                    let end = self.insts.len();
                    for jmp_idx in end_jmps {
                        self.insts[jmp_idx] = Inst::Jmp(end);
                    }
                    Ok(())
                }
                Ast::Group { index, expr } => {
                    if let Some(g) = index {
                        self.emit(Inst::Save(g * 2))?;
                        self.compile_ast(expr)?;
                        self.emit(Inst::Save(g * 2 + 1))?;
                    } else {
                        self.compile_ast(expr)?;
                    }
                    Ok(())
                }
                Ast::Repeat {
                    expr,
                    min,
                    max,
                    greedy,
                } => {
                    for _ in 0..*min {
                        self.compile_ast(expr)?;
                    }
                    match *max {
                        None => {
                            let split_idx = self.emit(Inst::Split(0, 0))?;
                            let body = self.insts.len();
                            self.compile_ast(expr)?;
                            self.emit(Inst::Jmp(split_idx))?;
                            let after = self.insts.len();
                            self.insts[split_idx] = if *greedy {
                                Inst::Split(body, after)
                            } else {
                                Inst::Split(after, body)
                            };
                        }
                        Some(max_n) => {
                            for _ in 0..max_n.saturating_sub(*min) {
                                let split_idx = self.emit(Inst::Split(0, 0))?;
                                let body = self.insts.len();
                                self.compile_ast(expr)?;
                                let after = self.insts.len();
                                self.insts[split_idx] = if *greedy {
                                    Inst::Split(body, after)
                                } else {
                                    Inst::Split(after, body)
                                };
                            }
                        }
                    }
                    Ok(())
                }
            }
        }
    }

    #[derive(Clone)]
    struct Thread {
        pc: usize,
        slots: Vec<Option<usize>>,
    }

    pub struct OracleRegExp {
        insts: Vec<Inst>,
        group_count: usize,
    }

    impl OracleRegExp {
        pub fn new(pattern: &str, flags: &str) -> Result<Self, RegExpError> {
            let parsed = RegExpFlags::parse(flags)?;
            let (ast, group_count) = Parser::new(pattern, parsed).parse()?;
            let insts = Compiler {
                insts: Vec::new(),
                flags: parsed,
            }
            .compile_root(&ast)?;
            Ok(Self { insts, group_count })
        }

        pub fn is_match(&self, input: &str) -> bool {
            self.find_at(input, 0).is_some()
        }

        pub fn find(&self, input: &str) -> Option<RegExpMatch> {
            self.find_at(input, 0)
        }

        pub fn find_all(&self, input: &str) -> Vec<RegExpMatch> {
            let mut out = Vec::new();
            let mut pos = 0;
            while pos <= input.len() {
                match self.find_at(input, pos) {
                    Some(m) => {
                        let next_pos = if m.end > m.start {
                            m.end
                        } else if m.end < input.len() {
                            m.end + input[m.end..].chars().next().map_or(1, char::len_utf8)
                        } else {
                            out.push(m);
                            break;
                        };
                        out.push(m);
                        pos = next_pos;
                    }
                    None => break,
                }
            }
            out
        }

        pub fn find_at(&self, input: &str, start_byte: usize) -> Option<RegExpMatch> {
            if start_byte > input.len() || !input.is_char_boundary(start_byte) {
                return None;
            }
            let num_slots = (self.group_count + 1) * 2;
            let mut visited = vec![0u32; self.insts.len()];
            let mut gen = 1u32;
            let mut current = Vec::new();
            let mut next = Vec::new();
            let mut best_match = None;

            let prev_before_start = input[..start_byte].chars().next_back();
            let mut iter = input[start_byte..].char_indices().peekable();
            let first_next_char = iter.peek().map(|&(_, c)| c);
            self.add_thread(
                &mut current,
                0,
                vec![None; num_slots],
                &mut visited,
                gen,
                input.len(),
                start_byte,
                prev_before_start,
                first_next_char,
            );

            let mut byte_pos = start_byte;
            loop {
                let next_char = iter.peek().map(|&(_, c)| c);
                let char_len = next_char.map_or(0, char::len_utf8);
                let next_byte_pos = byte_pos + char_len;
                gen = gen.wrapping_add(1);
                if gen == 0 {
                    visited.fill(0);
                    gen = 1;
                }
                next.clear();
                let after_next_char = if let Some(c) = next_char {
                    input[byte_pos + c.len_utf8()..].chars().next()
                } else {
                    None
                };

                for thread in current.drain(..) {
                    match &self.insts[thread.pc] {
                        Inst::Match => {
                            best_match = Some(thread.slots);
                            break;
                        }
                        Inst::Char { ch, ignore_case } => {
                            if let Some(c) = next_char {
                                let matched = if *ignore_case {
                                    chars_eq_ci(c, *ch)
                                } else {
                                    c == *ch
                                };
                                if matched {
                                    self.add_thread(
                                        &mut next,
                                        thread.pc + 1,
                                        thread.slots,
                                        &mut visited,
                                        gen,
                                        input.len(),
                                        next_byte_pos,
                                        next_char,
                                        after_next_char,
                                    );
                                }
                            }
                        }
                        Inst::Any { dot_all } => {
                            if let Some(c) = next_char {
                                if thread.pc == 1 && best_match.is_some() {
                                    continue;
                                }
                                if *dot_all || !is_line_terminator(c) {
                                    self.add_thread(
                                        &mut next,
                                        thread.pc + 1,
                                        thread.slots,
                                        &mut visited,
                                        gen,
                                        input.len(),
                                        next_byte_pos,
                                        next_char,
                                        after_next_char,
                                    );
                                }
                            }
                        }
                        Inst::Class(cls) => {
                            if let Some(c) = next_char {
                                if cls.matches(c) {
                                    self.add_thread(
                                        &mut next,
                                        thread.pc + 1,
                                        thread.slots,
                                        &mut visited,
                                        gen,
                                        input.len(),
                                        next_byte_pos,
                                        next_char,
                                        after_next_char,
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if next.is_empty() || next_char.is_none() {
                    break;
                }
                core::mem::swap(&mut current, &mut next);
                let _ = iter.next();
                byte_pos = next_byte_pos;
            }

            let slots = best_match?;
            let start = slots[0]?;
            let end = slots[1]?;
            let mut captures = Vec::with_capacity(self.group_count + 1);
            for g in 0..=self.group_count {
                captures.push(match (slots[g * 2], slots[g * 2 + 1]) {
                    (Some(a), Some(b)) => Some((a, b)),
                    _ => None,
                });
            }
            Some(RegExpMatch {
                start,
                end,
                captures,
            })
        }

        #[allow(clippy::too_many_arguments)]
        fn add_thread(
            &self,
            list: &mut Vec<Thread>,
            start_pc: usize,
            start_slots: Vec<Option<usize>>,
            visited: &mut [u32],
            gen: u32,
            input_len: usize,
            byte_pos: usize,
            prev_char: Option<char>,
            next_char: Option<char>,
        ) {
            let mut stack = vec![(start_pc, start_slots)];
            while let Some((pc, mut slots)) = stack.pop() {
                if visited[pc] == gen {
                    continue;
                }
                visited[pc] = gen;
                match &self.insts[pc] {
                    Inst::Jmp(t) => stack.push((*t, slots)),
                    Inst::Split(a, b) => {
                        stack.push((*b, slots.clone()));
                        stack.push((*a, slots));
                    }
                    Inst::Save(s) => {
                        if *s < slots.len() {
                            slots[*s] = Some(byte_pos);
                        }
                        stack.push((pc + 1, slots));
                    }
                    Inst::AssertStart { multiline } => {
                        if byte_pos == 0
                            || (*multiline && prev_char.is_some_and(is_line_terminator))
                        {
                            stack.push((pc + 1, slots));
                        }
                    }
                    Inst::AssertEnd { multiline } => {
                        if byte_pos == input_len
                            || (*multiline && next_char.is_some_and(is_line_terminator))
                        {
                            stack.push((pc + 1, slots));
                        }
                    }
                    Inst::AssertWordBoundary { negated } => {
                        if (prev_char.is_some_and(is_word_char)
                            != next_char.is_some_and(is_word_char))
                            ^ *negated
                        {
                            stack.push((pc + 1, slots));
                        }
                    }
                    Inst::Char { .. } | Inst::Any { .. } | Inst::Class(_) | Inst::Match => {
                        list.push(Thread { pc, slots });
                    }
                }
            }
        }
    }
}

use oracle::OracleRegExp;

fn assert_parity(pattern: &str, flags: &str, input: &str) {
    let re = RegExp::new(pattern, flags).expect("compile RegExp");
    let or = OracleRegExp::new(pattern, flags).expect("compile OracleRegExp");

    assert_eq!(
        re.is_match(input),
        or.is_match(input),
        "is_match mismatch for /{pattern}/{flags} on {input:?}"
    );
    assert_eq!(
        re.find(input),
        or.find(input),
        "find mismatch for /{pattern}/{flags} on {input:?}"
    );
    assert_eq!(
        re.find_all(input),
        or.find_all(input),
        "find_all mismatch for /{pattern}/{flags} on {input:?}"
    );
    for (idx, _) in input.char_indices() {
        assert_eq!(
            re.find_at(input, idx),
            or.find_at(input, idx),
            "find_at({idx}) mismatch for /{pattern}/{flags} on {input:?}"
        );
    }
    assert_eq!(
        re.find_at(input, input.len()),
        or.find_at(input, input.len()),
        "find_at(len) mismatch for /{pattern}/{flags} on {input:?}"
    );
}

#[test]
fn parity_unicode_case_fold_kelvin_and_multibyte() {
    let cases = [
        ("k", "i", "\u{212A}"),
        ("K", "i", "\u{212A}"),
        ("kelvin", "i", "\u{212A}ELVIN"),
        ("kelvin", "i", "prefix \u{212A}elvin suffix"),
        ("hellok", "i", "HELLO\u{212A}"),
        ("\u{212A}", "i", "k"),
        ("\u{212A}", "i", "K"),
        ("\u{212A}", "i", "abc\u{212A}def"),
        ("[a-z]+", "i", "ab\u{212A}cd"),
        ("[A-Z]+", "i", "AB\u{017F}\u{0131}CD"),
        ("[K]", "i", "\u{212A}"),
        ("ω", "i", "Ω\u{2126}ω"),
        ("café", "", "hot café latte"),
        ("café", "i", "CAFÉ"),
        ("日本語", "", "hello日本語world"),
        ("🚀+", "", "ab🚀🔥🚀🚀cd"),
        ("[^a-z]+", "", "abc日本語def🚀123"),
        ("<(.+?)>", "", "<日本語>text</日本語>"),
        ("\\s+", "", "a\u{00A0}\u{FEFF}\t\nb"),
        ("a.b", "", "a\u{2028}b"),
        ("a.b", "s", "a\u{2028}b"),
        ("", "g", "aéb🚀"),
        ("b*", "g", "aéb"),
    ];
    for (pat, flags, inp) in cases {
        assert_parity(pat, flags, inp);
    }

    // Invalid UTF-8 char boundary in find_at must return None cleanly.
    let re = RegExp::new(".", "").unwrap();
    assert_eq!(re.find_at("é", 1), None);
    assert_eq!(re.find_at("é", 3), None);

    // Exhaustive Unicode codepoint parity for `[a-z]` and `[A-Z]` with `i` flag.
    let re_az = RegExp::new("^[a-z]$", "i").unwrap();
    let or_az = OracleRegExp::new("^[a-z]$", "i").unwrap();
    let re_cap_az = RegExp::new("^[A-Z]$", "i").unwrap();
    let or_cap_az = OracleRegExp::new("^[A-Z]$", "i").unwrap();
    let mut buf = [0u8; 4];
    for cp in 0u32..=0x10_FFFF {
        if let Some(ch) = char::from_u32(cp) {
            let s = ch.encode_utf8(&mut buf);
            if cp > 127 {
                // Fast check across all non-ASCII codepoints for special case folds.
                assert_eq!(
                    re_az.is_match(s),
                    or_az.is_match(s),
                    "Unicode [a-z]/i mismatch at U+{cp:04X}"
                );
                assert_eq!(
                    re_cap_az.is_match(s),
                    or_cap_az.is_match(s),
                    "Unicode [A-Z]/i mismatch at U+{cp:04X}"
                );
            }
        }
    }
}

#[test]
fn parity_assertions_anchors_multiline_word_boundary() {
    let patterns = [
        ("^foo", ""),
        ("^foo", "m"),
        ("foo$", ""),
        ("foo$", "m"),
        ("^foo$", ""),
        ("^foo$", "m"),
        ("^foo|^bar", ""),
        ("^foo|bar", ""),
        ("^$", ""),
        ("^$", "m"),
        ("\\bcat\\b", ""),
        ("\\Bcat\\B", ""),
        ("\\bcat", ""),
        ("\\Bcat", ""),
        ("\\b\\w+\\b", "g"),
        ("^item=\\d+$", "mg"),
        ("^[a-zA-Z_][\\w]*\\s*=\\s*[^\\s;]+;$", ""),
        ("(?:^|\\s)(foo|bar)(?:$|\\s)", "m"),
    ];
    let inputs = [
        "",
        "foo",
        "bar",
        "foo\nbar",
        "bar\nfoo",
        "foo\rbar\r\nfoo",
        "x\u{2028}foo\u{2029}bar",
        "cat scat catty _cat_ 123cat cat9",
        "header\nitem=42\nfooter\nitem=99",
        "foo_1 = 42;",
        "\n\n",
    ];
    for pat in patterns {
        for inp in inputs {
            assert_parity(pat.0, pat.1, inp);
        }
    }
}

#[test]
fn parity_lazy_greedy_captures_and_large_nfa() {
    let patterns = [
        ("a|ab", ""),
        ("ab|a", ""),
        ("(abXY)|(ab)", ""),
        ("(a|ab)(b|bc)", ""),
        ("<(.+)>", ""),
        ("<(.+?)>", ""),
        ("(a)?(b*)(c)+", ""),
        ("((a)(b?))", ""),
        ("(cat|dog)-(\\d{2,4})", ""),
        ("(?:https?|ftp)://([^/]+)", ""),
        ("a{0}b", ""),
        ("^a{2,4}b{1,2}?c$", ""),
        // M > 64 NFAs exercising bitset and Vec Thread0/SlotArena paths:
        ("(?:a|b){70}c", ""),
        ("a{75}(b+)", ""),
        ("^(?:[a-z0-9]|_){70}$", ""),
        // M > 2048 NFA exercising runtime DFS fallback when static pool is skipped:
        ("a{2100}(b+)", ""),
        ("(a*)*b", ""),
        ("(.*?)a", ""),
    ];
    let giant_match = format!("{}bb", "a".repeat(2100));
    let inputs = [
        "",
        "a",
        "ab",
        "abXZ",
        "abc",
        "ac",
        "abbc",
        "ccc",
        "<b>one</b><i>two</i>",
        "pet: dog-2026!",
        "https://kaleidoscope.sex/index.html",
        "aaabbc",
        "aaaabbc",
        &format!("{}c", "ab".repeat(35)),
        &format!("{}{}", "a".repeat(75), "bbb"),
        &giant_match,
        &"a_1".repeat(24),
        "bbbb",
    ];
    for (pat, flags) in patterns {
        for inp in inputs {
            assert_parity(pat, flags, inp);
        }
    }

    // Verify stateful exec + replace / replace_all.
    let mut re = RegExp::new("(\\w+)=(\\d+)", "g").unwrap();
    let input = "a=1, b=22, c=333";
    assert_eq!(re.exec(input).unwrap().as_str(input), "a=1");
    assert_eq!(re.exec(input).unwrap().group(input, 2), Some("22"));
    assert_eq!(re.exec(input).unwrap().group(input, 1), Some("c"));
    assert!(re.exec(input).is_none());
    assert_eq!(re.last_index, 0);
    re.last_index = 999;
    assert!(re.exec(input).is_none());
    assert_eq!(re.last_index, 0);
    assert_eq!(re.replace_all(input, "$1:$2"), "a:1, b:22, c:333");
}

#[test]
fn redos_adversarial_a65535_and_html() {
    let mut evil_miss = "a".repeat(65_535);
    evil_miss.push('c');
    let mut evil_hit = "a".repeat(65_535);
    evil_hit.push('b');

    for pat in ["^(a+)+b$", "(a+)+b", "(a|aa)+b", "([a-z]+)*b"] {
        let re = RegExp::new(pat, "").unwrap();
        let t0 = Instant::now();
        assert!(!re.is_match(&evil_miss), "{pat} must not match miss");
        assert!(re.find(&evil_miss).is_none(), "{pat} find must be None");
        let m = re.find(&evil_hit).expect("trailing 'b' must match");
        assert_eq!((m.start, m.end), (0, 65_536));
        assert!(
            t0.elapsed().as_millis() < 1_000,
            "{pat} on 65535 'a's took {:?}",
            t0.elapsed()
        );
    }

    // HTML tag regex against 64KB HTML.
    let mut html = String::with_capacity(66_000);
    for i in 0..1_000 {
        html.push_str(&format!("<div class=\"row-{i}\"><span>item {i}</span></div>"));
    }
    html.push_str("<target id=\"end\">ok</target>");
    let re_html = RegExp::new("<target([^>]*)>(.*?)</target>", "").unwrap();
    let m = re_html.find(&html).unwrap();
    assert_eq!(m.group(&html, 1), Some(" id=\"end\""));
    assert_eq!(m.group(&html, 2), Some("ok"));
}

fn bench_pair<F1, F2>(name: &str, warmup: usize, trials: usize, mut base_fn: F1, mut opt_fn: F2)
where
    F1: FnMut(),
    F2: FnMut(),
{
    for _ in 0..warmup {
        base_fn();
        opt_fn();
    }
    let mut base_us = Vec::with_capacity(trials);
    let mut opt_us = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        base_fn();
        base_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);

        let t1 = Instant::now();
        opt_fn();
        opt_us.push(t1.elapsed().as_secs_f64() * 1_000_000.0);
    }
    base_us.sort_by(|a, b| a.total_cmp(b));
    opt_us.sort_by(|a, b| a.total_cmp(b));
    let b_p50 = base_us[trials / 2];
    let o_p50 = opt_us[trials / 2];
    let speedup = b_p50 / o_p50.max(0.001);
    println!(
        "[bench] {name:<28} baseline_p50={b_p50:9.2}us  opt_p50={o_p50:9.2}us  speedup={speedup:6.1}x"
    );
}

#[test]
fn bench_regexp_release_speedups() {
    // 1 & 2. 64KB haystack with needle near end (literal find & is_match).
    let mut haystack_lit = "lorem ipsum dolor sit amet consectetur adipiscing elit ".repeat(1_200);
    haystack_lit.push_str("needle_token_xyz");
    let re_lit = RegExp::new("needle_token_xyz", "").unwrap();
    let or_lit = OracleRegExp::new("needle_token_xyz", "").unwrap();
    assert_eq!(re_lit.find(&haystack_lit), or_lit.find(&haystack_lit));

    bench_pair(
        "1_literal_find_64kb",
        3,
        21,
        || {
            black_box(or_lit.find(black_box(&haystack_lit)));
        },
        || {
            black_box(re_lit.find(black_box(&haystack_lit)));
        },
    );
    bench_pair(
        "2_literal_is_match_64kb",
        3,
        21,
        || {
            black_box(or_lit.is_match(black_box(&haystack_lit)));
        },
        || {
            black_box(re_lit.is_match(black_box(&haystack_lit)));
        },
    );

    // 3. Alternation on 64KB text.
    let mut haystack_alt = "the quick brown fox jumps over lazy dogs 1234 ".repeat(1_400);
    haystack_alt.push_str("delta-9999");
    let re_alt = RegExp::new("(?:alpha|bravo|charlie|delta)-\\d{2,4}", "").unwrap();
    let or_alt = OracleRegExp::new("(?:alpha|bravo|charlie|delta)-\\d{2,4}", "").unwrap();
    assert_eq!(re_alt.find(&haystack_alt), or_alt.find(&haystack_alt));

    bench_pair(
        "3_alt_find_64kb",
        3,
        21,
        || {
            black_box(or_alt.find(black_box(&haystack_alt)));
        },
        || {
            black_box(re_alt.find(black_box(&haystack_alt)));
        },
    );

    // 4. ReDoS HTML capture scan over 64KB HTML.
    let mut html = "<div class=\"item\"><span>sample text</span></div>".repeat(1_300);
    html.push_str("<section id=\"hero\">final</section>");
    let re_html = RegExp::new("<section([^>]*)>(.*?)</section>", "").unwrap();
    let or_html = OracleRegExp::new("<section([^>]*)>(.*?)</section>", "").unwrap();
    assert_eq!(re_html.find(&html), or_html.find(&html));

    bench_pair(
        "4_redos_html_64kb",
        3,
        15,
        || {
            black_box(or_html.find(black_box(&html)));
        },
        || {
            black_box(re_html.find(black_box(&html)));
        },
    );

    // 5. Evil ReDoS 'a'*65535 miss (both anchored and unanchored).
    let evil = "a".repeat(65_535);
    let re_evil = RegExp::new("^(a+)+b$", "").unwrap();
    let or_evil = OracleRegExp::new("^(a+)+b$", "").unwrap();
    assert!(!re_evil.is_match(&evil) && !or_evil.is_match(&evil));

    let re_evil_unanch = RegExp::new("(a+)+b", "").unwrap();
    let or_evil_unanch = OracleRegExp::new("(a+)+b", "").unwrap();

    bench_pair(
        "5_evil_a65535_is_match",
        2,
        11,
        || {
            black_box(or_evil.is_match(black_box(&evil)));
        },
        || {
            black_box(re_evil.is_match(black_box(&evil)));
        },
    );
    bench_pair(
        "5b_evil_a65535_find",
        2,
        11,
        || {
            black_box(or_evil.find(black_box(&evil)));
        },
        || {
            black_box(re_evil.find(black_box(&evil)));
        },
    );
    bench_pair(
        "5c_evil_unanch_is_match",
        2,
        11,
        || {
            black_box(or_evil_unanch.is_match(black_box(&evil)));
        },
        || {
            black_box(re_evil_unanch.is_match(black_box(&evil)));
        },
    );

    // 6. AsciiRange class scan on 64KB text.
    let mut haystack_digits = "abcdef ghijkl mnopqr stuvwx yz ".repeat(2_000);
    haystack_digits.push_str("9876-token");
    let re_digits = RegExp::new("[0-9]{4}-[a-z]+", "").unwrap();
    let or_digits = OracleRegExp::new("[0-9]{4}-[a-z]+", "").unwrap();
    assert_eq!(re_digits.find(&haystack_digits), or_digits.find(&haystack_digits));

    bench_pair(
        "6_ascii_range_64kb",
        3,
        21,
        || {
            black_box(or_digits.find(black_box(&haystack_digits)));
        },
        || {
            black_box(re_digits.find(black_box(&haystack_digits)));
        },
    );
}
