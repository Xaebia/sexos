// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` + `alloc` line diff engine with unified diff formatting.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

const CONTEXT_LINES: usize = 3;
/// Maximum half-distance explored by bidirectional linear-space Myers (`D <= 2 * MAX_HALF_D`).
/// Two scratch vectors of `2 * MAX_HALF_D + 3` `i32`s use at most ~64 KiB total.
const MAX_HALF_D: usize = 4096;
/// Minimum combined middle line count before computing `u32` line hashes.
const HASH_THRESHOLD: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffLineKind {
    Context,
    Added,
    Removed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffLine {
    pub kind: DiffLineKind,
    pub old_line: Option<usize>,
    pub new_line: Option<usize>,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffHunk {
    pub old_start: usize,
    pub old_count: usize,
    pub new_start: usize,
    pub new_count: usize,
    pub lines: Vec<DiffLine>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EditOp {
    Equal(usize),
    Delete(usize),
    Insert(usize),
}

#[derive(Clone, Copy, Debug)]
enum HunkSeg {
    Context {
        old_start: usize,
        new_start: usize,
        len: usize,
    },
    Removed {
        old_start: usize,
        len: usize,
    },
    Added {
        new_start: usize,
        len: usize,
    },
}

#[derive(Clone, Copy, Debug)]
struct HunkSpec {
    old_start: usize,
    old_count: usize,
    new_start: usize,
    new_count: usize,
    seg_start: usize,
    seg_end: usize,
}

/// Computes unified diff hunks between `old` and `new` with 3 lines of context.
///
/// Uses Myers' linear-space divide-and-conquer algorithm over borrowed `&str` line slices
/// after trimming common prefix/suffix lines, falling back to a bounded linear replace
/// only if a subproblem's edit distance exceeds `2 * MAX_HALF_D` (8,192 edits).
pub fn compute_diff(old: &str, new: &str) -> Vec<DiffHunk> {
    if old == new {
        return Vec::new();
    }

    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let (hunk_specs, segs) = compute_hunk_specs(&old_lines, &new_lines);
    if hunk_specs.is_empty() {
        return Vec::new();
    }

    let mut hunks = Vec::with_capacity(hunk_specs.len());
    for spec in hunk_specs {
        let mut lines = Vec::with_capacity(spec.old_count + spec.new_count);
        for &seg in &segs[spec.seg_start..spec.seg_end] {
            match seg {
                HunkSeg::Context {
                    old_start,
                    new_start,
                    len,
                } => {
                    for i in 0..len {
                        lines.push(DiffLine {
                            kind: DiffLineKind::Context,
                            old_line: Some(old_start + i + 1),
                            new_line: Some(new_start + i + 1),
                            text: String::from(old_lines[old_start + i]),
                        });
                    }
                }
                HunkSeg::Removed { old_start, len } => {
                    for i in 0..len {
                        lines.push(DiffLine {
                            kind: DiffLineKind::Removed,
                            old_line: Some(old_start + i + 1),
                            new_line: None,
                            text: String::from(old_lines[old_start + i]),
                        });
                    }
                }
                HunkSeg::Added { new_start, len } => {
                    for i in 0..len {
                        lines.push(DiffLine {
                            kind: DiffLineKind::Added,
                            old_line: None,
                            new_line: Some(new_start + i + 1),
                            text: String::from(new_lines[new_start + i]),
                        });
                    }
                }
            }
        }
        hunks.push(DiffHunk {
            old_start: spec.old_start,
            old_count: spec.old_count,
            new_start: spec.new_start,
            new_count: spec.new_count,
            lines,
        });
    }
    hunks
}

/// Formats a standard unified diff string for `path` between `old` and `new`.
/// Returns an empty string if there are no line differences.
pub fn format_unified_diff(path: &str, old: &str, new: &str) -> String {
    if old == new {
        return String::new();
    }

    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let (hunk_specs, segs) = compute_hunk_specs(&old_lines, &new_lines);
    if hunk_specs.is_empty() {
        return String::new();
    }

    // Stream directly from borrowed `&str` slices without materializing `DiffHunk`/`DiffLine`.
    let mut est_bytes = path.len() * 2 + 24;
    for spec in &hunk_specs {
        est_bytes += 32;
        for &seg in &segs[spec.seg_start..spec.seg_end] {
            match seg {
                HunkSeg::Context { old_start, len, .. } | HunkSeg::Removed { old_start, len } => {
                    for &l in &old_lines[old_start..old_start + len] {
                        est_bytes += l.len() + 2;
                    }
                }
                HunkSeg::Added { new_start, len } => {
                    for &l in &new_lines[new_start..new_start + len] {
                        est_bytes += l.len() + 2;
                    }
                }
            }
        }
    }

    let mut out = String::with_capacity(est_bytes);
    let _ = write!(&mut out, "--- a/{}\n+++ b/{}\n", path, path);
    for spec in hunk_specs {
        let _ = writeln!(
            &mut out,
            "@@ -{},{} +{},{} @@",
            spec.old_start, spec.old_count, spec.new_start, spec.new_count
        );
        for &seg in &segs[spec.seg_start..spec.seg_end] {
            match seg {
                HunkSeg::Context { old_start, len, .. } => {
                    for &line in &old_lines[old_start..old_start + len] {
                        out.push(' ');
                        out.push_str(line);
                        out.push('\n');
                    }
                }
                HunkSeg::Removed { old_start, len } => {
                    for &line in &old_lines[old_start..old_start + len] {
                        out.push('-');
                        out.push_str(line);
                        out.push('\n');
                    }
                }
                HunkSeg::Added { new_start, len } => {
                    for &line in &new_lines[new_start..new_start + len] {
                        out.push('+');
                        out.push_str(line);
                        out.push('\n');
                    }
                }
            }
        }
    }
    out
}

fn compute_hunk_specs(old_lines: &[&str], new_lines: &[&str]) -> (Vec<HunkSpec>, Vec<HunkSeg>) {
    // Trim common prefix.
    let mut prefix = 0usize;
    let min_len = old_lines.len().min(new_lines.len());
    while prefix < min_len && old_lines[prefix] == new_lines[prefix] {
        prefix += 1;
    }

    // Trim common suffix.
    let mut suffix = 0usize;
    while suffix < (old_lines.len() - prefix)
        && suffix < (new_lines.len() - prefix)
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let old_mid = &old_lines[prefix..old_lines.len() - suffix];
    let new_mid = &new_lines[prefix..new_lines.len() - suffix];

    if old_mid.is_empty() && new_mid.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut ops = Vec::with_capacity(16);
    if prefix > 0 {
        ops.push(EditOp::Equal(prefix));
    }

    if old_mid.is_empty() {
        ops.push(EditOp::Insert(new_mid.len()));
    } else if new_mid.is_empty() {
        ops.push(EditOp::Delete(old_mid.len()));
    } else {
        myers_linear_space(old_mid, new_mid, &mut ops);
    }

    if suffix > 0 {
        push_op(&mut ops, EditOp::Equal(suffix));
    }

    normalize_ops(&mut ops);
    group_hunk_specs(&ops)
}

#[inline]
fn push_op(ops: &mut Vec<EditOp>, op: EditOp) {
    match (ops.last_mut(), op) {
        (_, EditOp::Equal(0) | EditOp::Delete(0) | EditOp::Insert(0)) => {}
        (Some(EditOp::Equal(prev)), EditOp::Equal(n)) => *prev += n,
        (Some(EditOp::Delete(prev)), EditOp::Delete(n)) => *prev += n,
        (Some(EditOp::Insert(prev)), EditOp::Insert(n)) => *prev += n,
        _ => ops.push(op),
    }
}

/// Canonicalizes contiguous non-Equal edit regions so deletions precede insertions
/// and merges adjacent runs of the same op kind.
fn normalize_ops(ops: &mut Vec<EditOp>) {
    let mut write = 0usize;
    let mut read = 0usize;
    while read < ops.len() {
        match ops[read] {
            EditOp::Equal(n) => {
                if n > 0 {
                    if write > 0 {
                        if let EditOp::Equal(prev) = &mut ops[write - 1] {
                            *prev += n;
                            read += 1;
                            continue;
                        }
                    }
                    ops[write] = EditOp::Equal(n);
                    write += 1;
                }
                read += 1;
            }
            EditOp::Delete(_) | EditOp::Insert(_) => {
                let mut dels = 0usize;
                let mut ins = 0usize;
                while read < ops.len() {
                    match ops[read] {
                        EditOp::Delete(n) => {
                            dels += n;
                            read += 1;
                        }
                        EditOp::Insert(n) => {
                            ins += n;
                            read += 1;
                        }
                        EditOp::Equal(_) => break,
                    }
                }
                if dels > 0 {
                    ops[write] = EditOp::Delete(dels);
                    write += 1;
                }
                if ins > 0 {
                    ops[write] = EditOp::Insert(ins);
                    write += 1;
                }
            }
        }
    }
    ops.truncate(write);
}

#[inline]
fn hash_line(s: &str) -> u32 {
    let bytes = s.as_bytes();
    let mut h: u64 = (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_ne_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h = (h ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h = (h ^ tail).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^= h >> 32;
    h as u32
}

struct MyersCtx<'a> {
    a: &'a [&'a str],
    b: &'a [&'a str],
    a_hash: Vec<u32>,
    b_hash: Vec<u32>,
    vf: Vec<i32>,
    vb: Vec<i32>,
}

impl<'a> MyersCtx<'a> {
    fn new(a: &'a [&'a str], b: &'a [&'a str]) -> Self {
        let use_hash = a.len() + b.len() >= HASH_THRESHOLD;
        let (a_hash, b_hash) = if use_hash {
            (
                a.iter().map(|s| hash_line(s)).collect(),
                b.iter().map(|s| hash_line(s)).collect(),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        Self {
            a,
            b,
            a_hash,
            b_hash,
            vf: Vec::new(),
            vb: Vec::new(),
        }
    }

    #[inline(always)]
    fn eq(&self, ai: usize, bi: usize) -> bool {
        if !self.a_hash.is_empty() {
            self.a_hash[ai] == self.b_hash[bi] && self.a[ai] == self.b[bi]
        } else {
            self.a[ai] == self.b[bi]
        }
    }

    /// Finds the middle snake of an optimal edit script between `a[a0..a1]` and `b[b0..b1]`.
    /// Preconditions: `a1 - a0 >= 2`, `b1 - b0 >= 2`, `a[a0] != b[b0]`, `a[a1 - 1] != b[b1 - 1]`.
    /// Returns `Some((u, v, x, y))` in local coordinates `[0..=n] x [0..=m]` where
    /// `(u, v) -> (x, y)` is an equal diagonal snake (`x - u == y - v >= 0`),
    /// or `None` if edit distance exceeds `2 * MAX_HALF_D`.
    fn find_middle_snake(
        &mut self,
        a0: usize,
        a1: usize,
        b0: usize,
        b1: usize,
    ) -> Option<(usize, usize, usize, usize)> {
        let aa = &self.a[a0..a1];
        let bb = &self.b[b0..b1];
        if !self.a_hash.is_empty() {
            let ah = &self.a_hash[a0..a1];
            let bh = &self.b_hash[b0..b1];
            find_middle_snake_with(aa.len(), bb.len(), &mut self.vf, &mut self.vb, |x, y| {
                ah[x] == bh[y] && aa[x] == bb[y]
            })
        } else {
            find_middle_snake_with(aa.len(), bb.len(), &mut self.vf, &mut self.vb, |x, y| {
                aa[x] == bb[y]
            })
        }
    }
}

fn find_middle_snake_with<F: Fn(usize, usize) -> bool>(
    n: usize,
    m: usize,
    vf: &mut Vec<i32>,
    vb: &mut Vec<i32>,
    eq: F,
) -> Option<(usize, usize, usize, usize)> {
    if n > (i32::MAX / 2) as usize || m > (i32::MAX / 2) as usize {
        return None;
    }
    let n_i32 = n as i32;
    let m_i32 = m as i32;
    let delta = n as isize - m as isize;
    let odd = (delta & 1) != 0;
    let max_d = (n + m + 1) / 2;
    let d_limit = max_d.min(MAX_HALF_D);

    // Start L1-resident and grow exponentially only if edit distance actually needs more diagonals.
    let mut cur_cap = d_limit.min(64);
    let mut offset = cur_cap as isize + 1;
    let init_len = 2 * cur_cap + 3;
    if vf.len() < init_len {
        vf.resize(init_len, 0);
        vb.resize(init_len, 0);
    }

    const NEG_INF: i32 = i32::MIN / 2;
    const POS_INF: i32 = i32::MAX / 2;

    // d = 0: because prefix and suffix are already trimmed, both snakes have length 0.
    vf[offset as usize] = 0;
    vb[offset as usize] = n_i32;

    for d in 1..=(d_limit as isize) {
        let d_u = d as usize;
        if d_u > cur_cap {
            let new_cap = (cur_cap * 2).min(d_limit);
            let new_offset = new_cap as isize + 1;
            let new_len = 2 * new_cap + 3;
            let prev_d = d_u - 1;
            if vf.len() < new_len {
                vf.resize(new_len, 0);
                vb.resize(new_len, 0);
            }
            let src_start = (offset as usize) - prev_d;
            let src_end = (offset as usize) + prev_d + 1;
            let dst_start = (new_offset as usize) - prev_d;
            vf.copy_within(src_start..src_end, dst_start);
            vb.copy_within(src_start..src_end, dst_start);
            cur_cap = new_cap;
            offset = new_offset;
        }

        // Forward step at distance `d`.
        let mut k = -d;
        while k <= d {
            let ki = (k + offset) as usize;
            let k_i32 = k as i32;
            let mut down_x = NEG_INF;
            if k < d {
                let prev = vf[ki + 1];
                if prev >= 0 && prev - k_i32 <= m_i32 {
                    down_x = prev;
                }
            }
            let mut right_x = NEG_INF;
            if k > -d {
                let prev = vf[ki - 1];
                if prev >= 0 && prev + 1 <= n_i32 {
                    right_x = prev + 1;
                }
            }

            let x_start = if down_x >= right_x { down_x } else { right_x };
            if x_start < 0 {
                vf[ki] = NEG_INF;
                k += 2;
                continue;
            }

            let y_start = x_start - k_i32;
            let mut x = x_start as usize;
            let mut y = y_start as usize;
            while x < n && y < m && eq(x, y) {
                x += 1;
                y += 1;
            }
            vf[ki] = x as i32;

            if odd {
                let c = k - delta;
                if c >= -(d - 1) && c <= d - 1 {
                    let rev_x = vb[(c + offset) as usize];
                    if rev_x <= n_i32 && (x as i32) >= rev_x {
                        return Some((x_start as usize, y_start as usize, x, y));
                    }
                }
            }
            k += 2;
        }

        // Reverse step at distance `d`.
        let mut c = -d;
        while c <= d {
            let ci = (c + offset) as usize;
            let k_i32 = (c + delta) as i32;
            let mut up_x = POS_INF;
            if c > -d {
                let prev = vb[ci - 1];
                if prev <= n_i32 && prev >= k_i32 {
                    up_x = prev;
                }
            }
            let mut left_x = POS_INF;
            if c < d {
                let prev = vb[ci + 1];
                if prev <= n_i32 && prev >= 1 {
                    left_x = prev - 1;
                }
            }

            let x_end = if up_x <= left_x { up_x } else { left_x };
            if x_end > n_i32 {
                vb[ci] = POS_INF;
                c += 2;
                continue;
            }

            let y_end = x_end - k_i32;
            let mut x = x_end as usize;
            let mut y = y_end as usize;
            while x > 0 && y > 0 && eq(x - 1, y - 1) {
                x -= 1;
                y -= 1;
            }
            vb[ci] = x as i32;

            if !odd {
                let kf = c + delta;
                if kf >= -d && kf <= d {
                    let fwd_x = vf[(kf + offset) as usize];
                    if fwd_x >= 0 && fwd_x >= (x as i32) {
                        return Some((x, y, x_end as usize, y_end as usize));
                    }
                }
            }
            c += 2;
        }
    }

    None
}

enum WorkItem {
    Diff {
        a0: usize,
        a1: usize,
        b0: usize,
        b1: usize,
    },
    EmitEqual(usize),
}

/// Iterative linear-space Myers divide-and-conquer (zero recursion stack risk on `no_std`).
fn myers_linear_space(a: &[&str], b: &[&str], ops: &mut Vec<EditOp>) {
    let mut ctx = MyersCtx::new(a, b);
    let mut stack = Vec::with_capacity(64);
    stack.push(WorkItem::Diff {
        a0: 0,
        a1: a.len(),
        b0: 0,
        b1: b.len(),
    });

    while let Some(item) = stack.pop() {
        let (mut a0, mut a1, mut b0, mut b1) = match item {
            WorkItem::EmitEqual(n) => {
                push_op(ops, EditOp::Equal(n));
                continue;
            }
            WorkItem::Diff { a0, a1, b0, b1 } => (a0, a1, b0, b1),
        };

        // Trim common prefix.
        let mut prefix = 0usize;
        while a0 < a1 && b0 < b1 && ctx.eq(a0, b0) {
            a0 += 1;
            b0 += 1;
            prefix += 1;
        }
        if prefix > 0 {
            push_op(ops, EditOp::Equal(prefix));
        }

        // Trim common suffix (deferred onto stack so output stays strictly in order).
        let mut suffix = 0usize;
        while a0 < a1 && b0 < b1 && ctx.eq(a1 - 1, b1 - 1) {
            a1 -= 1;
            b1 -= 1;
            suffix += 1;
        }
        if suffix > 0 {
            stack.push(WorkItem::EmitEqual(suffix));
        }

        let n = a1 - a0;
        let m = b1 - b0;

        if n == 0 {
            if m > 0 {
                push_op(ops, EditOp::Insert(m));
            }
            continue;
        }
        if m == 0 {
            push_op(ops, EditOp::Delete(n));
            continue;
        }
        if n == 1 && m == 1 {
            // Prefix/suffix already trimmed, so `a[a0] != b[b0]`.
            push_op(ops, EditOp::Delete(1));
            push_op(ops, EditOp::Insert(1));
            continue;
        }
        if n == 1 {
            // Endpoints already checked; scan interior of `b`.
            let mut found = None;
            for j in (b0 + 1)..(b1 - 1) {
                if ctx.eq(a0, j) {
                    found = Some(j);
                    break;
                }
            }
            if let Some(j) = found {
                push_op(ops, EditOp::Insert(j - b0));
                push_op(ops, EditOp::Equal(1));
                push_op(ops, EditOp::Insert(b1 - 1 - j));
            } else {
                push_op(ops, EditOp::Delete(1));
                push_op(ops, EditOp::Insert(m));
            }
            continue;
        }
        if m == 1 {
            let mut found = None;
            for i in (a0 + 1)..(a1 - 1) {
                if ctx.eq(i, b0) {
                    found = Some(i);
                    break;
                }
            }
            if let Some(i) = found {
                push_op(ops, EditOp::Delete(i - a0));
                push_op(ops, EditOp::Equal(1));
                push_op(ops, EditOp::Delete(a1 - 1 - i));
            } else {
                push_op(ops, EditOp::Delete(n));
                push_op(ops, EditOp::Insert(1));
            }
            continue;
        }

        if let Some((u, v, x, y)) = ctx.find_middle_snake(a0, a1, b0, b1) {
            // Push in reverse execution order: right half, middle snake, left half.
            if a0 + x < a1 || b0 + y < b1 {
                stack.push(WorkItem::Diff {
                    a0: a0 + x,
                    a1,
                    b0: b0 + y,
                    b1,
                });
            }
            if x > u {
                stack.push(WorkItem::EmitEqual(x - u));
            }
            if u > 0 || v > 0 {
                stack.push(WorkItem::Diff {
                    a0,
                    a1: a0 + u,
                    b0,
                    b1: b0 + v,
                });
            }
        } else {
            // Safe bounded fallback when edit distance exceeds `2 * MAX_HALF_D`.
            push_op(ops, EditOp::Delete(n));
            push_op(ops, EditOp::Insert(m));
        }
    }
}

fn group_hunk_specs(ops: &[EditOp]) -> (Vec<HunkSpec>, Vec<HunkSeg>) {
    let mut hunks = Vec::new();
    let mut segs = Vec::new();

    let mut old_pos = 0usize;
    let mut new_pos = 0usize;

    let mut in_hunk = false;
    let mut hunk_old_origin = 0usize;
    let mut hunk_new_origin = 0usize;
    let mut hunk_old_count = 0usize;
    let mut hunk_new_count = 0usize;
    let mut hunk_seg_start = 0usize;

    let close_hunk = |hunks: &mut Vec<HunkSpec>,
                      old_origin: usize,
                      new_origin: usize,
                      old_count: usize,
                      new_count: usize,
                      seg_start: usize,
                      seg_end: usize| {
        let old_start = if old_count > 0 {
            old_origin + 1
        } else {
            old_origin
        };
        let new_start = if new_count > 0 {
            new_origin + 1
        } else {
            new_origin
        };
        hunks.push(HunkSpec {
            old_start,
            old_count,
            new_start,
            new_count,
            seg_start,
            seg_end,
        });
    };

    for (idx, &op) in ops.iter().enumerate() {
        match op {
            EditOp::Equal(len) => {
                if in_hunk {
                    let has_more_changes = idx + 1 < ops.len();
                    if has_more_changes && len <= 2 * CONTEXT_LINES {
                        segs.push(HunkSeg::Context {
                            old_start: old_pos,
                            new_start: new_pos,
                            len,
                        });
                        hunk_old_count += len;
                        hunk_new_count += len;
                    } else {
                        let trail = len.min(CONTEXT_LINES);
                        if trail > 0 {
                            segs.push(HunkSeg::Context {
                                old_start: old_pos,
                                new_start: new_pos,
                                len: trail,
                            });
                            hunk_old_count += trail;
                            hunk_new_count += trail;
                        }
                        close_hunk(
                            &mut hunks,
                            hunk_old_origin,
                            hunk_new_origin,
                            hunk_old_count,
                            hunk_new_count,
                            hunk_seg_start,
                            segs.len(),
                        );
                        in_hunk = false;
                    }
                }
                old_pos += len;
                new_pos += len;
            }
            EditOp::Delete(len) => {
                if !in_hunk {
                    let lead = if idx > 0 {
                        match ops[idx - 1] {
                            EditOp::Equal(prev_len) => prev_len.min(CONTEXT_LINES),
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    hunk_old_origin = old_pos - lead;
                    hunk_new_origin = new_pos - lead;
                    hunk_old_count = lead;
                    hunk_new_count = lead;
                    hunk_seg_start = segs.len();
                    if lead > 0 {
                        segs.push(HunkSeg::Context {
                            old_start: hunk_old_origin,
                            new_start: hunk_new_origin,
                            len: lead,
                        });
                    }
                    in_hunk = true;
                }
                segs.push(HunkSeg::Removed {
                    old_start: old_pos,
                    len,
                });
                hunk_old_count += len;
                old_pos += len;
            }
            EditOp::Insert(len) => {
                if !in_hunk {
                    let lead = if idx > 0 {
                        match ops[idx - 1] {
                            EditOp::Equal(prev_len) => prev_len.min(CONTEXT_LINES),
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    hunk_old_origin = old_pos - lead;
                    hunk_new_origin = new_pos - lead;
                    hunk_old_count = lead;
                    hunk_new_count = lead;
                    hunk_seg_start = segs.len();
                    if lead > 0 {
                        segs.push(HunkSeg::Context {
                            old_start: hunk_old_origin,
                            new_start: hunk_new_origin,
                            len: lead,
                        });
                    }
                    in_hunk = true;
                }
                segs.push(HunkSeg::Added {
                    new_start: new_pos,
                    len,
                });
                hunk_new_count += len;
                new_pos += len;
            }
        }
    }

    if in_hunk {
        close_hunk(
            &mut hunks,
            hunk_old_origin,
            hunk_new_origin,
            hunk_old_count,
            hunk_new_count,
            hunk_seg_start,
            segs.len(),
        );
    }

    (hunks, segs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn identical_inputs_produce_no_hunks() {
        let text = "line 1\nline 2\nline 3\n";
        assert!(compute_diff(text, text).is_empty());
        assert!(format_unified_diff("a.rs", text, text).is_empty());
    }

    #[test]
    fn computes_single_line_replacement_with_context() {
        let old = "a\nb\nc\nd\ne\nf\ng\n";
        let new = "a\nb\nc\nD\ne\nf\ng\n";
        let hunks = compute_diff(old, new);
        assert_eq!(hunks.len(), 1);
        let h = &hunks[0];
        assert_eq!(h.old_start, 1);
        assert_eq!(h.old_count, 7);
        assert_eq!(h.new_start, 1);
        assert_eq!(h.new_count, 7);

        let unified = format_unified_diff("src/lib.rs", old, new);
        assert!(unified.contains("--- a/src/lib.rs\n+++ b/src/lib.rs\n"));
        assert!(unified.contains("@@ -1,7 +1,7 @@\n"));
        assert!(unified.contains("-d\n+D\n"));
    }

    #[test]
    fn separates_distant_hunks() {
        let mut old_lines = Vec::new();
        let mut new_lines = Vec::new();
        for i in 1..=20 {
            old_lines.push(format!("line {}", i));
            if i == 2 {
                new_lines.push(String::from("LINE 2"));
            } else if i == 19 {
                new_lines.push(String::from("LINE 19"));
            } else {
                new_lines.push(format!("line {}", i));
            }
        }
        let old = old_lines.join("\n");
        let new = new_lines.join("\n");
        let hunks = compute_diff(&old, &new);
        assert_eq!(hunks.len(), 2);
        assert_eq!(hunks[0].old_start, 1);
        assert_eq!(hunks[1].old_start, 16);
    }

    #[test]
    fn handles_pure_addition_and_deletion() {
        let add = format_unified_diff("new.txt", "", "hello\nworld\n");
        assert!(add.contains("+hello\n+world\n"));

        let del = format_unified_diff("old.txt", "hello\nworld\n", "");
        assert!(del.contains("-hello\n-world\n"));
    }

    #[test]
    fn large_diff_uses_linear_fallback_without_oom() {
        let mut old = String::new();
        let mut new = String::new();
        for i in 0..2100 {
            let _ = writeln!(&mut old, "old_{}", i);
            let _ = writeln!(&mut new, "new_{}", i);
        }
        let hunks = compute_diff(&old, &new);
        assert_eq!(hunks.len(), 1);
        assert_eq!(hunks[0].old_count, 2100);
        assert_eq!(hunks[0].new_count, 2100);
    }
}
