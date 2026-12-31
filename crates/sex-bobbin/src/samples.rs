// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Sample compute shaders as SPIR-V, written with [`crate::spirv::Builder`] the way
//! glslang emits the GLSL in each comment. Tests, the CI oracle and Satin's simulated
//! GPU all run these.

use alloc::vec;
use alloc::vec::Vec;

use crate::spirv::{builtin, deco, op, storage, string_words, Builder, EXEC_MODEL_GL_COMPUTE, EXEC_MODE_LOCAL_SIZE, GLSL_FMA};

pub struct Common {
    pub b: Builder,
    pub main: u32,
    pub uint: u32,
    pub float: u32,
    pub boolean: u32,
    pub c0: u32,
    pub gid: u32,
    pub ptr_in_uint: u32,
    pub ptr_pc: u32,
    pub ptr_sb_scalar: [u32; 2],
    pub glsl: u32,
}

/// Header, types, `gl_GlobalInvocationID`, and `local_size_x = lx`.
pub fn common(lx: u32) -> Common {
    let mut b = Builder::new();
    let main = b.id();
    let glsl = b.id();
    let gid = b.id();
    b.head(op::CAPABILITY, &[1]);
    let mut ext = vec![glsl];
    ext.extend(string_words("GLSL.std.450"));
    b.head(op::EXT_INST_IMPORT, &ext);
    b.head(op::MEMORY_MODEL, &[0, 1]);
    let mut ep = vec![EXEC_MODEL_GL_COMPUTE, main];
    ep.extend(string_words("main"));
    ep.push(gid);
    b.head(op::ENTRY_POINT, &ep);
    b.head(op::EXECUTION_MODE, &[main, EXEC_MODE_LOCAL_SIZE, lx, 1, 1]);
    b.deco(op::DECORATE, &[gid, deco::BUILT_IN, builtin::GLOBAL_INVOCATION_ID]);
    let void = b.ty(op::TYPE_VOID, &[]);
    let _fnty = b.ty(op::TYPE_FUNCTION, &[void]);
    let uint = b.ty(op::TYPE_INT, &[32, 0]);
    let float = b.ty(op::TYPE_FLOAT, &[32]);
    let boolean = b.ty(op::TYPE_BOOL, &[]);
    let v3 = b.ty(op::TYPE_VECTOR, &[uint, 3]);
    let ptr_in_v3 = b.ty(op::TYPE_POINTER, &[storage::INPUT, v3]);
    let ptr_in_uint = b.ty(op::TYPE_POINTER, &[storage::INPUT, uint]);
    b.global(op::VARIABLE, &[ptr_in_v3, gid, storage::INPUT]);
    let ptr_pc = b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, uint]);
    let ptr_sb_u = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, uint]);
    let ptr_sb_f = b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, float]);
    let c0 = b.constant(uint, 0);
    Common { b, main, uint, float, boolean, c0, gid, ptr_in_uint, ptr_pc, ptr_sb_scalar: [ptr_sb_u, ptr_sb_f], glsl }
}

/// `layout(binding = n) buffer { T data[]; }` for T = uint (0) or float (1).
fn buffer(c: &mut Common, binding: u32, float: bool) -> u32 {
    buffer_in(c, 0, binding, float)
}

fn buffer_in(c: &mut Common, set: u32, binding: u32, float: bool) -> u32 {
    let elem = if float { c.float } else { c.uint };
    let rta = c.b.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
    c.b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
    let st = c.b.ty(op::TYPE_STRUCT, &[rta]);
    c.b.deco(op::DECORATE, &[st, deco::BLOCK]);
    c.b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
    let ptr = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
    let var = c.b.id();
    c.b.global(op::VARIABLE, &[ptr, var, storage::STORAGE_BUFFER]);
    c.b.deco(op::DECORATE, &[var, deco::DESCRIPTOR_SET, set]);
    c.b.deco(op::DECORATE, &[var, deco::BINDING, binding]);
    var
}

/// `layout(push_constant) uniform { T m0; T m1; ... }`, all 32-bit.
fn push_block(c: &mut Common, members: &[u32]) -> u32 {
    let st = c.b.ty(op::TYPE_STRUCT, members);
    c.b.deco(op::DECORATE, &[st, deco::BLOCK]);
    for (n, _) in members.iter().enumerate() {
        c.b.deco(op::MEMBER_DECORATE, &[st, n as u32, deco::OFFSET, 4 * n as u32]);
    }
    let ptr = c.b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, st]);
    let var = c.b.id();
    c.b.global(op::VARIABLE, &[ptr, var, storage::PUSH_CONSTANT]);
    var
}

pub fn begin(c: &mut Common) {
    let void = 4; // TYPE_VOID is the 4th id handed out by `common`
    let fnty = 5;
    let main = c.main;
    c.b.code(op::FUNCTION, &[void, main, 0, fnty]);
    let l = c.b.id();
    c.b.code(op::LABEL, &[l]);
}

fn gid_x(c: &mut Common) -> u32 {
    let (p_in, gid, c0, uint) = (c.ptr_in_uint, c.gid, c.c0, c.uint);
    let p = c.b.val(op::ACCESS_CHAIN, p_in, &[gid, c0]);
    c.b.val(op::LOAD, uint, &[p])
}

/// `if (i >= pc.m) return;`
fn guard(c: &mut Common, pc: u32, member: u32, i: u32) {
    let (ptr_pc, uint, boolean) = (c.ptr_pc, c.uint, c.boolean);
    let k = c.b.constant(uint, member);
    let p = c.b.val(op::ACCESS_CHAIN, ptr_pc, &[pc, k]);
    let n = c.b.val(op::LOAD, uint, &[p]);
    let cond = c.b.val(op::U_GREATER_THAN_EQUAL, boolean, &[i, n]);
    let ret = c.b.id();
    let merge = c.b.id();
    c.b.code(op::SELECTION_MERGE, &[merge, 0]);
    c.b.code(op::BRANCH_CONDITIONAL, &[cond, ret, merge]);
    c.b.code(op::LABEL, &[ret]);
    c.b.code(op::RETURN, &[]);
    c.b.code(op::LABEL, &[merge]);
}

fn elem(c: &mut Common, buf: u32, i: u32, float: bool) -> u32 {
    let ptr = c.ptr_sb_scalar[float as usize];
    let c0 = c.c0;
    c.b.val(op::ACCESS_CHAIN, ptr, &[buf, c0, i])
}

pub fn end(mut c: Common) -> Vec<u32> {
    c.b.code(op::RETURN, &[]);
    c.b.code(op::FUNCTION_END, &[]);
    c.b.finish()
}

/// ```glsl
/// layout(local_size_x = 64) in;
/// layout(binding = 0) buffer A { float a[]; }; // and B, C
/// layout(push_constant) uniform P { uint n; };
/// void main() { uint i = gl_GlobalInvocationID.x; if (i >= n) return; c[i] = a[i] + b[i]; }
/// ```
pub fn vector_add() -> Vec<u32> {
    let mut c = common(64);
    let a = buffer(&mut c, 0, true);
    let b = buffer(&mut c, 1, true);
    let out = buffer(&mut c, 2, true);
    let uint = c.uint;
    let pc = push_block(&mut c, &[uint]);
    begin(&mut c);
    let i = gid_x(&mut c);
    guard(&mut c, pc, 0, i);
    let float = c.float;
    let pa = elem(&mut c, a, i, true);
    let va = c.b.val(op::LOAD, float, &[pa]);
    let pb = elem(&mut c, b, i, true);
    let vb = c.b.val(op::LOAD, float, &[pb]);
    let s = c.b.val(op::F_ADD, float, &[va, vb]);
    let po = elem(&mut c, out, i, true);
    c.b.code(op::STORE, &[po, s]);
    end(c)
}

/// ```glsl
/// layout(local_size_x = 128) in;
/// layout(binding = 0) buffer X { float x[]; }; layout(binding = 1) buffer Y { float y[]; };
/// layout(push_constant) uniform P { uint n; float a; };
/// void main() { uint i = gl_GlobalInvocationID.x; if (i >= n) return; y[i] = fma(a, x[i], y[i]); }
/// ```
pub fn saxpy() -> Vec<u32> {
    let mut c = common(128);
    let x = buffer(&mut c, 0, true);
    let y = buffer(&mut c, 1, true);
    let (uint, float) = (c.uint, c.float);
    let pc = push_block(&mut c, &[uint, float]);
    let ptr_pc_f = c.b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, float]);
    let one = c.b.constant(uint, 1);
    begin(&mut c);
    let i = gid_x(&mut c);
    guard(&mut c, pc, 0, i);
    let pa = c.b.val(op::ACCESS_CHAIN, ptr_pc_f, &[pc, one]);
    let a = c.b.val(op::LOAD, float, &[pa]);
    let px = elem(&mut c, x, i, true);
    let vx = c.b.val(op::LOAD, float, &[px]);
    let py = elem(&mut c, y, i, true);
    let vy = c.b.val(op::LOAD, float, &[py]);
    let glsl = c.glsl;
    let r = c.b.val(op::EXT_INST, float, &[glsl, GLSL_FMA, a, vx, vy]);
    let py2 = elem(&mut c, y, i, true);
    c.b.code(op::STORE, &[py2, r]);
    end(c)
}

/// Integer ops: `o[i] = ((x[i] << 3) ^ (x[i] >> 1)) & 0xff | (x[i] * 7 - 5)`.
pub fn int_mix() -> Vec<u32> {
    let mut c = common(32);
    let x = buffer(&mut c, 0, false);
    let o = buffer(&mut c, 1, false);
    let uint = c.uint;
    let k3 = c.b.constant(uint, 3);
    let k1 = c.b.constant(uint, 1);
    let kff = c.b.constant(uint, 0xff);
    let k7 = c.b.constant(uint, 7);
    let k5 = c.b.constant(uint, 5);
    begin(&mut c);
    let i = gid_x(&mut c);
    let px = elem(&mut c, x, i, false);
    let v = c.b.val(op::LOAD, uint, &[px]);
    let s1 = c.b.val(op::SHIFT_LEFT_LOGICAL, uint, &[v, k3]);
    let s2 = c.b.val(op::SHIFT_RIGHT_LOGICAL, uint, &[v, k1]);
    let x1 = c.b.val(op::BITWISE_XOR, uint, &[s1, s2]);
    let a1 = c.b.val(op::BITWISE_AND, uint, &[x1, kff]);
    let m = c.b.val(op::I_MUL, uint, &[v, k7]);
    let d = c.b.val(op::I_SUB, uint, &[m, k5]);
    let r = c.b.val(op::BITWISE_OR, uint, &[a1, d]);
    let po = elem(&mut c, o, i, false);
    c.b.code(op::STORE, &[po, r]);
    end(c)
}

/// Unsigned division: `o[i] = a[i] / b[i]; o[i + 64] = a[i] % b[i];` (64 threads).
pub fn udiv_umod() -> Vec<u32> {
    let mut c = common(64);
    let a = buffer(&mut c, 0, false);
    let b = buffer(&mut c, 1, false);
    let o = buffer(&mut c, 2, false);
    let uint = c.uint;
    let k64 = c.b.constant(uint, 64);
    begin(&mut c);
    let i = gid_x(&mut c);
    let pa = elem(&mut c, a, i, false);
    let x = c.b.val(op::LOAD, uint, &[pa]);
    let pb = elem(&mut c, b, i, false);
    let y = c.b.val(op::LOAD, uint, &[pb]);
    let q = c.b.val(op::U_DIV, uint, &[x, y]);
    let r = c.b.val(op::U_MOD, uint, &[x, y]);
    let po = elem(&mut c, o, i, false);
    c.b.code(op::STORE, &[po, q]);
    let j = c.b.val(op::I_ADD, uint, &[i, k64]);
    let pr = elem(&mut c, o, j, false);
    c.b.code(op::STORE, &[pr, r]);
    end(c)
}

/// One residue slice of an Ozaki-II GEMM (`crates/sex-ozaki`): `c = a * b` over
/// signed 8-bit residues held one per 32-bit word, summed in 32 bits. The modulus
/// schedule keeps every sum inside i32, so wrapping unsigned arithmetic gives the
/// exact signed result.
/// ```glsl
/// layout(local_size_x = 64) in;
/// layout(binding = 0) buffer A { uint a[]; };   // m x k, row-major
/// layout(binding = 1) buffer B { uint b[]; };   // k x n, row-major
/// layout(binding = 2) buffer C { uint c[]; };   // m x n
/// layout(push_constant) uniform P { uint mn; uint n; uint k; };
/// void main() {
///     uint i = gl_GlobalInvocationID.x; if (i >= mn) return;
///     uint row = i / n, col = i % n;
///     uint acc = 0u;
///     for (uint t = 0u; t < k; ++t) acc += a[row * k + t] * b[t * n + col];
///     c[i] = acc;
/// }
/// ```
pub fn residue_gemm() -> Vec<u32> {
    let mut c = common(64);
    let a = buffer(&mut c, 0, false);
    let b = buffer(&mut c, 1, false);
    let out = buffer(&mut c, 2, false);
    let uint = c.uint;
    let boolean = c.boolean;
    let pc = push_block(&mut c, &[uint, uint, uint]);
    let ptr_fn = c.b.ty(op::TYPE_POINTER, &[storage::FUNCTION, uint]);
    let k1 = c.b.constant(uint, 1);
    let k2 = c.b.constant(uint, 2);
    let c0 = c.c0;
    begin(&mut c);
    let acc_v = c.b.id();
    c.b.code(op::VARIABLE, &[ptr_fn, acc_v, storage::FUNCTION]);
    let t_v = c.b.id();
    c.b.code(op::VARIABLE, &[ptr_fn, t_v, storage::FUNCTION]);
    let i = gid_x(&mut c);
    guard(&mut c, pc, 0, i);
    let ptr_pc = c.ptr_pc;
    let pn = c.b.val(op::ACCESS_CHAIN, ptr_pc, &[pc, k1]);
    let n = c.b.val(op::LOAD, uint, &[pn]);
    let pk = c.b.val(op::ACCESS_CHAIN, ptr_pc, &[pc, k2]);
    let k = c.b.val(op::LOAD, uint, &[pk]);
    let row = c.b.val(op::U_DIV, uint, &[i, n]);
    let col = c.b.val(op::U_MOD, uint, &[i, n]);
    let a_base = c.b.val(op::I_MUL, uint, &[row, k]);
    c.b.code(op::STORE, &[acc_v, c0]);
    c.b.code(op::STORE, &[t_v, c0]);
    let (header, test, body, cont, merge) = (c.b.id(), c.b.id(), c.b.id(), c.b.id(), c.b.id());
    c.b.code(op::BRANCH, &[header]);
    c.b.code(op::LABEL, &[header]);
    c.b.code(op::LOOP_MERGE, &[merge, cont, 0]);
    c.b.code(op::BRANCH, &[test]);
    c.b.code(op::LABEL, &[test]);
    let t = c.b.val(op::LOAD, uint, &[t_v]);
    let more = c.b.val(op::U_LESS_THAN, boolean, &[t, k]);
    c.b.code(op::BRANCH_CONDITIONAL, &[more, body, merge]);
    c.b.code(op::LABEL, &[body]);
    let t = c.b.val(op::LOAD, uint, &[t_v]);
    let ai = c.b.val(op::I_ADD, uint, &[a_base, t]);
    let tn = c.b.val(op::I_MUL, uint, &[t, n]);
    let bi = c.b.val(op::I_ADD, uint, &[tn, col]);
    let pa = elem(&mut c, a, ai, false);
    let va = c.b.val(op::LOAD, uint, &[pa]);
    let pb = elem(&mut c, b, bi, false);
    let vb = c.b.val(op::LOAD, uint, &[pb]);
    let p = c.b.val(op::I_MUL, uint, &[va, vb]);
    let acc = c.b.val(op::LOAD, uint, &[acc_v]);
    let sum = c.b.val(op::I_ADD, uint, &[acc, p]);
    c.b.code(op::STORE, &[acc_v, sum]);
    c.b.code(op::BRANCH, &[cont]);
    c.b.code(op::LABEL, &[cont]);
    let t = c.b.val(op::LOAD, uint, &[t_v]);
    let t1 = c.b.val(op::I_ADD, uint, &[t, k1]);
    c.b.code(op::STORE, &[t_v, t1]);
    c.b.code(op::BRANCH, &[header]);
    c.b.code(op::LABEL, &[merge]);
    let acc = c.b.val(op::LOAD, uint, &[acc_v]);
    let po = elem(&mut c, out, i, false);
    c.b.code(op::STORE, &[po, acc]);
    end(c)
}

// ---- Stage V4: the rest of the shader language, one kernel per area ----

/// 64 threads, one workgroup: buffers 0 (`a`), 1 (`b`) and 2 (`o`, `per` words per
/// thread), each float or uint as asked. Returns the ids and `i`.
struct V4 {
    c: Common,
    a: u32,
    b: u32,
    o: u32,
    fo: bool,
    i: u32,
    x: u32,
    y: u32,
}

fn v4(fa: bool, fb: bool, fo: bool, per: u32) -> V4 {
    let mut c = common(64);
    let a = buffer(&mut c, 0, fa);
    let b = buffer(&mut c, 1, fb);
    let o = buffer(&mut c, 2, fo);
    let _ = per;
    V4 { c, a, b, o, fo, i: 0, x: 0, y: 0 }
}

impl V4 {
    fn k(&mut self, v: u32) -> u32 {
        let uint = self.c.uint;
        self.c.b.constant(uint, v)
    }
    fn kf(&mut self, v: f32) -> u32 {
        let float = self.c.float;
        self.c.b.constant(float, v.to_bits())
    }
    /// Starts `main`: `i = gl_GlobalInvocationID.x; x = a[i]; y = b[i];` (after the
    /// constants the body needs are made).
    fn begin(&mut self, fa: bool, fb: bool) {
        begin(&mut self.c);
        self.i = gid_x(&mut self.c);
        let (a, b, i) = (self.a, self.b, self.i);
        let (ta, tb) = (if fa { self.c.float } else { self.c.uint }, if fb { self.c.float } else { self.c.uint });
        let pa = elem(&mut self.c, a, i, fa);
        self.x = self.c.b.val(op::LOAD, ta, &[pa]);
        let pb = elem(&mut self.c, b, i, fb);
        self.y = self.c.b.val(op::LOAD, tb, &[pb]);
    }
    /// `o[i * per + j] = v` (`kper`, `kj` made before `begin`).
    fn out(&mut self, kper: u32, kj: u32, v: u32) {
        let uint = self.c.uint;
        let i = self.i;
        let base = self.c.b.val(op::I_MUL, uint, &[i, kper]);
        let at = self.c.b.val(op::I_ADD, uint, &[base, kj]);
        let (o, fo) = (self.o, self.fo);
        let p = elem(&mut self.c, o, at, fo);
        self.c.b.code(op::STORE, &[p, v]);
    }
    fn v(&mut self, opc: u16, ty: u32, args: &[u32]) -> u32 {
        self.c.b.val(opc, ty, args)
    }
    fn ext(&mut self, ty: u32, f: u32, args: &[u32]) -> u32 {
        let mut a = vec![self.c.glsl, f];
        a.extend_from_slice(args);
        self.c.b.val(op::EXT_INST, ty, &a)
    }
}

/// Conditions and selects (`int x = a[i], y = b[i]`):
/// ```glsl
/// bool c1 = x < y, c2 = uint(x) > 5u, c3 = c1 && c2, c4 = c1 || !c2, c5 = c3 != c4, c6 = c1 == c2;
/// o[8i] = c5 ? x : y;  o[8i+1] = c3 ? 7 : x;  o[8i+2] = c6 ? 9 : 11;  o[8i+3] = -x;
/// o[8i+4] = ~y;  o[8i+5] = c4 ? x : y;  o[8i+6] = (c1 ? c2 : c6) ? 1 : 0;
/// o[8i+7] = (x == y || x <= y) ? 100 : 200;
/// ```
pub fn logic_select() -> Vec<u32> {
    let mut s = v4(false, false, false, 8);
    let (uint, boolean) = (s.c.uint, s.c.boolean);
    let kper = s.k(8);
    let kj: Vec<u32> = (0..8).map(|j| s.k(j)).collect();
    let (k5, k7, k9, k11, k1, k100, k200) = (s.k(5), s.k(7), s.k(9), s.k(11), s.k(1), s.k(100), s.k(200));
    let k0 = s.c.c0;
    s.begin(false, false);
    let (x, y) = (s.x, s.y);
    let c1 = s.v(op::S_LESS_THAN, boolean, &[x, y]);
    let c2 = s.v(op::U_GREATER_THAN, boolean, &[x, k5]);
    let c3 = s.v(op::LOGICAL_AND, boolean, &[c1, c2]);
    let nc2 = s.v(op::LOGICAL_NOT, boolean, &[c2]);
    let c4 = s.v(op::LOGICAL_OR, boolean, &[c1, nc2]);
    let c5 = s.v(op::LOGICAL_NOT_EQUAL, boolean, &[c3, c4]);
    let c6 = s.v(op::LOGICAL_EQUAL, boolean, &[c1, c2]);
    let o0 = s.v(op::SELECT, uint, &[c5, x, y]);
    let o1 = s.v(op::SELECT, uint, &[c3, k7, x]);
    let o2 = s.v(op::SELECT, uint, &[c6, k9, k11]);
    let o3 = s.v(op::S_NEGATE, uint, &[x]);
    let o4 = s.v(op::NOT, uint, &[y]);
    let o5 = s.v(op::SELECT, uint, &[c4, x, y]);
    let cb = s.v(op::SELECT, boolean, &[c1, c2, c6]);
    let o6 = s.v(op::SELECT, uint, &[cb, k1, k0]);
    let e = s.v(op::I_EQUAL, boolean, &[x, y]);
    let le = s.v(op::S_LESS_THAN_EQUAL, boolean, &[x, y]);
    let or = s.v(op::LOGICAL_OR, boolean, &[e, le]);
    let o7 = s.v(op::SELECT, uint, &[or, k100, k200]);
    for (j, v) in [o0, o1, o2, o3, o4, o5, o6, o7].into_iter().enumerate() {
        s.out(kper, kj[j], v);
    }
    end(s.c)
}

/// Signed integer math and conversions (`int x = a[i], y = b[i]`, y != 0):
/// `x / y, x % y, mod(x, y)` (GLSL's on ints is SMod), `abs(x)`, `min(x, y)`,
/// `max(uint x, uint y)`, `clamp(x, -50, 50)`, `clamp(uint x, 10u, 1000u)`,
/// `min(uint x, uint y)`, `max(x, y)`, `int(float(x) * 0.5)`, `uint(abs(float(x)))`.
pub fn int_math() -> Vec<u32> {
    let mut s = v4(false, false, false, 12);
    let (uint, float) = (s.c.uint, s.c.float);
    let kper = s.k(12);
    let kj: Vec<u32> = (0..12).map(|j| s.k(j)).collect();
    let (km50, k50, k10, k1000) = (s.k((-50i32) as u32), s.k(50), s.k(10), s.k(1000));
    let half = s.kf(0.5);
    s.begin(false, false);
    let (x, y) = (s.x, s.y);
    use crate::spirv::glsl;
    let mut o = Vec::new();
    o.push(s.v(op::S_DIV, uint, &[x, y]));
    o.push(s.v(op::S_REM, uint, &[x, y]));
    o.push(s.v(op::S_MOD, uint, &[x, y]));
    o.push(s.ext(uint, glsl::S_ABS, &[x]));
    o.push(s.ext(uint, glsl::S_MIN, &[x, y]));
    o.push(s.ext(uint, glsl::U_MAX, &[x, y]));
    o.push(s.ext(uint, glsl::S_CLAMP, &[x, km50, k50]));
    o.push(s.ext(uint, glsl::U_CLAMP, &[x, k10, k1000]));
    o.push(s.ext(uint, glsl::U_MIN, &[x, y]));
    o.push(s.ext(uint, glsl::S_MAX, &[x, y]));
    let fx = s.v(op::CONVERT_S_TO_F, float, &[x]);
    let h = s.v(op::F_MUL, float, &[fx, half]);
    o.push(s.v(op::CONVERT_F_TO_S, uint, &[h]));
    let ax = s.ext(float, glsl::F_ABS, &[fx]);
    o.push(s.v(op::CONVERT_F_TO_U, uint, &[ax]));
    for (j, v) in o.into_iter().enumerate() {
        s.out(kper, kj[j], v);
    }
    end(s.c)
}

/// Float math, GLSL.std.450 and every float comparison (`float x = a[i], y = b[i]`):
/// `abs floor ceil trunc fract min clamp(x,-1,2) mix(x,y,0.25) pow(|x|+1,1.5)
/// log(|x|+1) exp2(y*0.1) log2(|y|+2) sqrt(|x|) tanh(x) -x`, then a bit mask of
/// `x == y` (ordered, unordered), `!=`, `<`, `<=`, `>`, `>=` (each both ways),
/// `isnan(x)`, `isinf(y)`.
pub fn float_math() -> Vec<u32> {
    let mut s = v4(true, true, false, 16);
    let (uint, float, boolean) = (s.c.uint, s.c.float, s.c.boolean);
    let kper = s.k(16);
    let kj: Vec<u32> = (0..16).map(|j| s.k(j)).collect();
    let bits: Vec<u32> = (0..14).map(|j| s.k(1 << j)).collect();
    let (m1, two, q, one, p15, tenth, ftwo) = (s.kf(-1.0), s.kf(2.0), s.kf(0.25), s.kf(1.0), s.kf(1.5), s.kf(0.1), s.kf(2.0));
    let k0 = s.c.c0;
    s.begin(true, true);
    let (x, y) = (s.x, s.y);
    use crate::spirv::glsl;
    let mut o = Vec::new();
    let ax = s.ext(float, glsl::F_ABS, &[x]);
    o.push(ax);
    o.push(s.ext(float, glsl::FLOOR, &[x]));
    o.push(s.ext(float, glsl::CEIL, &[x]));
    o.push(s.ext(float, glsl::TRUNC, &[x]));
    o.push(s.ext(float, glsl::FRACT, &[x]));
    o.push(s.ext(float, glsl::F_MIN, &[x, y]));
    o.push(s.ext(float, glsl::F_CLAMP, &[x, m1, two]));
    o.push(s.ext(float, glsl::F_MIX, &[x, y, q]));
    let ax1 = s.v(op::F_ADD, float, &[ax, one]);
    o.push(s.ext(float, glsl::POW, &[ax1, p15]));
    o.push(s.ext(float, glsl::LOG, &[ax1]));
    let yt = s.v(op::F_MUL, float, &[y, tenth]);
    o.push(s.ext(float, glsl::EXP2, &[yt]));
    let ay = s.ext(float, glsl::F_ABS, &[y]);
    let ay2 = s.v(op::F_ADD, float, &[ay, ftwo]);
    o.push(s.ext(float, glsl::LOG2, &[ay2]));
    o.push(s.ext(float, glsl::SQRT, &[ax]));
    o.push(s.ext(float, glsl::TANH, &[x]));
    o.push(s.v(op::F_NEGATE, float, &[x]));
    let mut mask = k0;
    let cmps = [
        op::F_ORD_EQUAL,
        op::F_UNORD_EQUAL,
        op::F_ORD_NOT_EQUAL,
        op::F_UNORD_NOT_EQUAL,
        op::F_ORD_LESS_THAN,
        op::F_UNORD_LESS_THAN,
        op::F_ORD_LESS_THAN_EQUAL,
        op::F_UNORD_LESS_THAN_EQUAL,
        op::F_ORD_GREATER_THAN,
        op::F_UNORD_GREATER_THAN,
        op::F_ORD_GREATER_THAN_EQUAL,
        op::F_UNORD_GREATER_THAN_EQUAL,
    ];
    for (j, &c) in cmps.iter().enumerate() {
        let p = s.v(c, boolean, &[x, y]);
        let b = s.v(op::SELECT, uint, &[p, bits[j], k0]);
        mask = s.v(op::BITWISE_OR, uint, &[mask, b]);
    }
    let n = s.v(op::IS_NAN, boolean, &[x]);
    let b = s.v(op::SELECT, uint, &[n, bits[12], k0]);
    mask = s.v(op::BITWISE_OR, uint, &[mask, b]);
    let inf = s.v(op::IS_INF, boolean, &[y]);
    let b = s.v(op::SELECT, uint, &[inf, bits[13], k0]);
    mask = s.v(op::BITWISE_OR, uint, &[mask, b]);
    let outs = o.len();
    for (j, v) in o.into_iter().enumerate() {
        let fb = s.v(op::BITCAST, uint, &[v]);
        s.out(kper, kj[j], fb);
    }
    s.out(kper, kj[outs], mask);
    end(s.c)
}

/// Optimised-SPIR-V control flow: phis instead of variables, `continue`, `break`,
/// and `if`s nested two deep (`uint n = a[i], lim = b[i]`):
/// ```glsl
/// uint sum = 0u, k = 0u;
/// for (; k < n; ++k) {
///     if (k % 3u == 1u) continue;
///     if ((k & 1u) == 0u) { if (k > 4u) sum += 2u * k; } else { sum += 1u; }
///     if (sum > lim) break;
/// }
/// o[2i] = sum; o[2i+1] = k;
/// ```
pub fn control_flow() -> Vec<u32> {
    let mut s = v4(false, false, false, 2);
    let (uint, boolean) = (s.c.uint, s.c.boolean);
    let kper = s.k(2);
    let (kj0, kj1) = (s.c.c0, s.k(1));
    let (k1, k2, k3, k4) = (s.k(1), s.k(2), s.k(3), s.k(4));
    let k0 = s.c.c0;
    s.begin(false, false);
    let (n, lim) = (s.x, s.y);
    let b = &mut s.c.b;
    let entry = 6; // `begin`'s label (the id after main's function type)
    let _ = entry;
    let [h, body, t1, s1, t2, t3, s3, e2, s2, t4, s4, cont, merge] = core::array::from_fn(|_| b.id());
    // The entry block's label: find it (the last label in the body so far).
    let entry = {
        let mut i = 0;
        let mut last = 0;
        while i < b.body.len() {
            let w = b.body[i];
            if (w & 0xffff) as u16 == op::LABEL {
                last = b.body[i + 1];
            }
            i += (w >> 16) as usize;
        }
        last
    };
    let (sum0, kk, sum1, k_next, s3v, s3a, sev, s2v, res, kres) =
        (b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id(), b.id());
    b.code(op::BRANCH, &[h]);
    // H: sum0 = phi(0, sum1), k = phi(0, k + 1); while (k < n)
    b.code(op::LABEL, &[h]);
    b.code(op::PHI, &[uint, sum0, k0, entry, sum1, cont]);
    b.code(op::PHI, &[uint, kk, k0, entry, k_next, cont]);
    b.code(op::LOOP_MERGE, &[merge, cont, 0]);
    let more = b.val(op::U_LESS_THAN, boolean, &[kk, n]);
    b.code(op::BRANCH_CONDITIONAL, &[more, body, merge]);
    // body: if (k % 3 == 1) continue;
    b.code(op::LABEL, &[body]);
    let m3 = b.val(op::U_MOD, uint, &[kk, k3]);
    let c1 = b.val(op::I_EQUAL, boolean, &[m3, k1]);
    b.code(op::SELECTION_MERGE, &[s1, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[c1, t1, s1]);
    b.code(op::LABEL, &[t1]);
    b.code(op::BRANCH, &[cont]);
    // s1: if ((k & 1) == 0) { if (k > 4) sum += 2k; } else sum += 1;
    b.code(op::LABEL, &[s1]);
    let a1 = b.val(op::BITWISE_AND, uint, &[kk, k1]);
    let c2 = b.val(op::I_EQUAL, boolean, &[a1, k0]);
    b.code(op::SELECTION_MERGE, &[s2, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[c2, t2, e2]);
    b.code(op::LABEL, &[t2]);
    let c3 = b.val(op::U_GREATER_THAN, boolean, &[kk, k4]);
    b.code(op::SELECTION_MERGE, &[s3, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[c3, t3, s3]);
    b.code(op::LABEL, &[t3]);
    let k2x = b.val(op::I_MUL, uint, &[kk, k2]);
    b.code(op::I_ADD, &[uint, s3a, sum0, k2x]);
    b.code(op::BRANCH, &[s3]);
    b.code(op::LABEL, &[s3]);
    b.code(op::PHI, &[uint, s3v, s3a, t3, sum0, t2]);
    b.code(op::BRANCH, &[s2]);
    b.code(op::LABEL, &[e2]);
    b.code(op::I_ADD, &[uint, sev, sum0, k1]);
    b.code(op::BRANCH, &[s2]);
    // s2: if (sum > lim) break;
    b.code(op::LABEL, &[s2]);
    b.code(op::PHI, &[uint, s2v, s3v, s3, sev, e2]);
    let c4 = b.val(op::U_GREATER_THAN, boolean, &[s2v, lim]);
    b.code(op::SELECTION_MERGE, &[s4, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[c4, t4, s4]);
    b.code(op::LABEL, &[t4]);
    b.code(op::BRANCH, &[merge]);
    b.code(op::LABEL, &[s4]);
    b.code(op::BRANCH, &[cont]);
    // continue: sum1 = phi(sum0 from t1, s2 from s4); ++k
    b.code(op::LABEL, &[cont]);
    b.code(op::PHI, &[uint, sum1, sum0, t1, s2v, s4]);
    b.code(op::I_ADD, &[uint, k_next, kk, k1]);
    b.code(op::BRANCH, &[h]);
    // merge
    b.code(op::LABEL, &[merge]);
    b.code(op::PHI, &[uint, res, sum0, h, s2v, t4]);
    b.code(op::PHI, &[uint, kres, kk, h, kk, t4]);
    s.out(kper, kj0, res);
    s.out(kper, kj1, kres);
    end(s.c)
}

/// Vectors: construct, swizzle, insert, extract, vector-times-scalar, dot, GLSL on a
/// vector, and a constant vector (`float x = a[i], y = b[i]`):
/// ```glsl
/// vec4 v = vec4(x, y, x + y, 1.0), w = v.wzyx, u = v + w * 2.0; u.y = 5.0;
/// vec2 h = vec2(u.x, w.w); const vec4 c = vec4(1, 2, 3, 4);
/// o[8i..8i+3] = u; o[8i+4] = dot(u, w); o[8i+5] = h.x + h.y;
/// o[8i+6] = floor(v * 0.5).z; o[8i+7] = c.y * x;
/// ```
pub fn vectors() -> Vec<u32> {
    let mut s = v4(true, true, true, 8);
    let float = s.c.float;
    let v4t = s.c.b.ty(op::TYPE_VECTOR, &[float, 4]);
    let v2t = s.c.b.ty(op::TYPE_VECTOR, &[float, 2]);
    let kper = s.k(8);
    let kj: Vec<u32> = (0..8).map(|j| s.k(j)).collect();
    let (one, two, five, half) = (s.kf(1.0), s.kf(2.0), s.kf(5.0), s.kf(0.5));
    let (c1, c2, c3, c4) = (s.kf(1.0), s.kf(2.0), s.kf(3.0), s.kf(4.0));
    let cvec = s.c.b.id();
    s.c.b.global(op::CONSTANT_COMPOSITE, &[v4t, cvec, c1, c2, c3, c4]);
    s.begin(true, true);
    let (x, y) = (s.x, s.y);
    use crate::spirv::glsl;
    let xy = s.v(op::F_ADD, float, &[x, y]);
    let v = s.v(op::COMPOSITE_CONSTRUCT, v4t, &[x, y, xy, one]);
    let w = s.v(op::VECTOR_SHUFFLE, v4t, &[v, v, 3, 2, 1, 0]);
    let w2 = s.v(op::VECTOR_TIMES_SCALAR, v4t, &[w, two]);
    let u0 = s.v(op::F_ADD, v4t, &[v, w2]);
    let u = s.v(op::COMPOSITE_INSERT, v4t, &[five, u0, 1]);
    let h = s.v(op::VECTOR_SHUFFLE, v2t, &[u, w, 0, 7]);
    for k in 0..4 {
        let e = s.v(op::COMPOSITE_EXTRACT, float, &[u, k]);
        s.out(kper, kj[k as usize], e);
    }
    let d = s.v(op::DOT, float, &[u, w]);
    s.out(kper, kj[4], d);
    let (h0, h1) = (s.v(op::COMPOSITE_EXTRACT, float, &[h, 0]), s.v(op::COMPOSITE_EXTRACT, float, &[h, 1]));
    let hs = s.v(op::F_ADD, float, &[h0, h1]);
    s.out(kper, kj[5], hs);
    let vh = s.v(op::VECTOR_TIMES_SCALAR, v4t, &[v, half]);
    let fv = s.ext(v4t, glsl::FLOOR, &[vh]);
    let fz = s.v(op::COMPOSITE_EXTRACT, float, &[fv, 2]);
    s.out(kper, kj[6], fz);
    let cy = s.v(op::COMPOSITE_EXTRACT, float, &[cvec, 1]);
    let cx = s.v(op::F_MUL, float, &[cy, x]);
    s.out(kper, kj[7], cx);
    end(s.c)
}

/// Atomics on storage buffers and shared memory (64 threads; `a` = counters,
/// `b` = slots, `o` = per-thread results):
/// ```glsl
/// shared uint sh[4];
/// if (i < 4u) sh[i] = 0u; barrier();
/// atomicAdd(a[i % 4u], 1u); atomicMax(a[4], (i * 7u) % 61u); atomicMin(int a[5], int(i) - 20);
/// atomicMax(int a[6], int(i) - 20); atomicMin(a[7], i + 10u); atomicAdd(a[8], -i);
/// o[2i] = atomicExchange(b[i], i * 3u);
/// o[2i+1] = atomicCompSwap(b[64 + i], i, 1000u + i);
/// atomicAdd(sh[i % 4u], i); barrier();
/// if (i < 4u) a[9 + i] = atomicMax(sh[i], 0u) + atomicOr(...)? -> a[9 + i] = sh[i];
/// ```
pub fn atomics() -> Vec<u32> {
    let mut s = v4(false, false, false, 2);
    let (uint, boolean) = (s.c.uint, s.c.boolean);
    let kper = s.k(2);
    let (kj0, kj1) = (s.c.c0, s.k(1));
    let (k1, k3, k4, k5, k6, k7, k8, k9, k10, k20, k61, k64, k1000) =
        (s.k(1), s.k(3), s.k(4), s.k(5), s.k(6), s.k(7), s.k(8), s.k(9), s.k(10), s.k(20), s.k(61), s.k(64), s.k(1000));
    let (scope_dev, scope_wg, sem0, sem_bar) = (s.k(1), s.k(2), s.k(0), s.k(0x108));
    let k0 = s.c.c0;
    let arr = s.c.b.ty(op::TYPE_ARRAY, &[uint, k4]);
    let ptr_arr = s.c.b.ty(op::TYPE_POINTER, &[storage::WORKGROUP, arr]);
    let ptr_wg = s.c.b.ty(op::TYPE_POINTER, &[storage::WORKGROUP, uint]);
    let sh = s.c.b.id();
    s.c.b.global(op::VARIABLE, &[ptr_arr, sh, storage::WORKGROUP]);
    begin(&mut s.c);
    s.i = gid_x(&mut s.c);
    let i = s.i;
    let (a, b) = (s.a, s.b);
    let c = &mut s.c;
    // if (i < 4) sh[i] = 0;
    let lt4 = c.b.val(op::U_LESS_THAN, boolean, &[i, k4]);
    let (t, m) = (c.b.id(), c.b.id());
    c.b.code(op::SELECTION_MERGE, &[m, 0]);
    c.b.code(op::BRANCH_CONDITIONAL, &[lt4, t, m]);
    c.b.code(op::LABEL, &[t]);
    let p = c.b.val(op::ACCESS_CHAIN, ptr_wg, &[sh, i]);
    c.b.code(op::STORE, &[p, k0]);
    c.b.code(op::BRANCH, &[m]);
    c.b.code(op::LABEL, &[m]);
    c.b.code(op::CONTROL_BARRIER, &[scope_wg, scope_wg, sem_bar]);
    let at = |c: &mut Common, opc: u16, ptr: u32, scope: u32, v: u32| c.b.val(opc, uint, &[ptr, scope, sem0, v]);
    let i4 = c.b.val(op::U_MOD, uint, &[i, k4]);
    let p = elem(c, a, i4, false);
    at(c, op::ATOMIC_I_ADD, p, scope_dev, k1);
    let i7 = c.b.val(op::I_MUL, uint, &[i, k7]);
    let v = c.b.val(op::U_MOD, uint, &[i7, k61]);
    let p = elem(c, a, k4, false);
    at(c, op::ATOMIC_U_MAX, p, scope_dev, v);
    let im = c.b.val(op::I_SUB, uint, &[i, k20]);
    let p = elem(c, a, k5, false);
    at(c, op::ATOMIC_S_MIN, p, scope_dev, im);
    let p = elem(c, a, k6, false);
    at(c, op::ATOMIC_S_MAX, p, scope_dev, im);
    let i10 = c.b.val(op::I_ADD, uint, &[i, k10]);
    let p = elem(c, a, k7, false);
    at(c, op::ATOMIC_U_MIN, p, scope_dev, i10);
    let p = elem(c, a, k8, false);
    at(c, op::ATOMIC_I_SUB, p, scope_dev, i);
    let i3 = c.b.val(op::I_MUL, uint, &[i, k3]);
    let p = elem(c, b, i, false);
    let old = at(c, op::ATOMIC_EXCHANGE, p, scope_dev, i3);
    let j = c.b.val(op::I_ADD, uint, &[i, k64]);
    let p = elem(c, b, j, false);
    let nv = c.b.val(op::I_ADD, uint, &[i, k1000]);
    let cas = c.b.val(op::ATOMIC_COMPARE_EXCHANGE, uint, &[p, scope_dev, sem0, sem0, nv, i]);
    let p = c.b.val(op::ACCESS_CHAIN, ptr_wg, &[sh, i4]);
    at(c, op::ATOMIC_I_ADD, p, scope_wg, i);
    c.b.code(op::CONTROL_BARRIER, &[scope_wg, scope_wg, sem_bar]);
    let (t, m) = (c.b.id(), c.b.id());
    let lt4 = c.b.val(op::U_LESS_THAN, boolean, &[i, k4]);
    c.b.code(op::SELECTION_MERGE, &[m, 0]);
    c.b.code(op::BRANCH_CONDITIONAL, &[lt4, t, m]);
    c.b.code(op::LABEL, &[t]);
    let p = c.b.val(op::ACCESS_CHAIN, ptr_wg, &[sh, i]);
    let v = c.b.val(op::LOAD, uint, &[p]);
    let ai = c.b.val(op::I_ADD, uint, &[i, k9]);
    let p = elem(c, a, ai, false);
    c.b.code(op::STORE, &[p, v]);
    c.b.code(op::BRANCH, &[m]);
    c.b.code(op::LABEL, &[m]);
    s.out(kper, kj0, old);
    s.out(kper, kj1, cas);
    end(s.c)
}

/// The stage V4 kernels with their inputs and expected outputs, shared by Satin's
/// simulator tests and `run bobbinsuite` on the RTX 3070. Float references need
/// rounding and transcendental functions, which `core` lacks: the caller passes them.
/// `layout(binding = n) buffer { T data[]; }` with any element type and stride.
fn typed_buffer(c: &mut Common, binding: u32, elem: u32, stride: u32) -> u32 {
    let rta = c.b.ty(op::TYPE_RUNTIME_ARRAY, &[elem]);
    c.b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, stride]);
    let st = c.b.ty(op::TYPE_STRUCT, &[rta]);
    c.b.deco(op::DECORATE, &[st, deco::BLOCK]);
    c.b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
    let ptr = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
    let var = c.b.id();
    c.b.global(op::VARIABLE, &[ptr, var, storage::STORAGE_BUFFER]);
    c.b.deco(op::DECORATE, &[var, deco::DESCRIPTOR_SET, 0]);
    c.b.deco(op::DECORATE, &[var, deco::BINDING, binding]);
    var
}

/// 8- and 16-bit integers, as llama.cpp's quantized blocks use them
/// (GL_EXT_shader_8bit_storage / 16bit_storage), 64 threads:
/// ```glsl
/// buffer { uint8_t q[]; }; buffer { uint16_t h[]; }; buffer { int8_t s[]; };
/// buffer { uint o[]; }; buffer { uint8_t o8[]; }; buffer { uint16_t o16[]; };
/// uint8_t x = q[i]; int8_t y = s[i]; uint16_t z = h[i];
/// o[9i..] = { x & 15, x >> 4, int(y), uint(z), uint(uint8_t(x + 200)),
///             int(-y), int(int16_t(y) + int16_t(-300)), uint(uint8_t(uint(x) * 37 + uint(z))),
///             y < 0 ? 1 : 0 };
/// o8[i] = x * 3;  o16[i] = uint16_t(uint(z) * 3 + 1);
/// ```
pub fn narrow_ints() -> Vec<u32> {
    let mut c = common(64);
    let (uint, boolean) = (c.uint, c.boolean);
    let u8t = c.b.ty(op::TYPE_INT, &[8, 0]);
    let i8t = c.b.ty(op::TYPE_INT, &[8, 1]);
    let u16t = c.b.ty(op::TYPE_INT, &[16, 0]);
    let i16t = c.b.ty(op::TYPE_INT, &[16, 1]);
    let i32t = c.b.ty(op::TYPE_INT, &[32, 1]);
    let bq = typed_buffer(&mut c, 0, u8t, 1);
    let bh = typed_buffer(&mut c, 1, u16t, 2);
    let bs = typed_buffer(&mut c, 2, i8t, 1);
    let bo = buffer(&mut c, 3, false);
    let bo8 = typed_buffer(&mut c, 4, u8t, 1);
    let bo16 = typed_buffer(&mut c, 5, u16t, 2);
    let p8 = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, u8t]);
    let pi8 = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, i8t]);
    let p16 = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, u16t]);
    let k = |c: &mut Common, t: u32, v: u32| c.b.constant(t, v);
    let (k15, k4, k9, k37, k1, k3u) = (k(&mut c, uint, 15), k(&mut c, uint, 4), k(&mut c, uint, 9), k(&mut c, uint, 37), k(&mut c, uint, 1), k(&mut c, uint, 3));
    let (k200, k3) = (k(&mut c, u8t, 200), k(&mut c, u8t, 3));
    let km300 = k(&mut c, i16t, (-300i32) as u32);
    let k0i8 = k(&mut c, i8t, 0);
    let kj: Vec<u32> = (0..9).map(|j| k(&mut c, uint, j)).collect();
    let k0 = c.c0;
    begin(&mut c);
    let i = gid_x(&mut c);
    let ld = |c: &mut Common, ptr: u32, buf: u32, ty: u32| {
        let p = c.b.val(op::ACCESS_CHAIN, ptr, &[buf, k0, i]);
        c.b.val(op::LOAD, ty, &[p])
    };
    let x = ld(&mut c, p8, bq, u8t);
    let y = ld(&mut c, pi8, bs, i8t);
    let z = ld(&mut c, p16, bh, u16t);
    let v = |c: &mut Common, o: u16, t: u32, a: &[u32]| c.b.val(o, t, a);
    let xu = v(&mut c, op::U_CONVERT, uint, &[x]);
    let o0 = v(&mut c, op::BITWISE_AND, uint, &[xu, k15]);
    let o1 = v(&mut c, op::SHIFT_RIGHT_LOGICAL, uint, &[xu, k4]);
    let o2 = v(&mut c, op::S_CONVERT, i32t, &[y]);
    let o3 = v(&mut c, op::U_CONVERT, uint, &[z]);
    let w = v(&mut c, op::I_ADD, u8t, &[x, k200]);
    let o4 = v(&mut c, op::U_CONVERT, uint, &[w]);
    let ny = v(&mut c, op::S_NEGATE, i8t, &[y]);
    let o5 = v(&mut c, op::S_CONVERT, i32t, &[ny]);
    let y16 = v(&mut c, op::S_CONVERT, i16t, &[y]);
    let s16 = v(&mut c, op::I_ADD, i16t, &[y16, km300]);
    let o6 = v(&mut c, op::S_CONVERT, i32t, &[s16]);
    let t = v(&mut c, op::I_MUL, uint, &[xu, k37]);
    let t = v(&mut c, op::I_ADD, uint, &[t, o3]);
    let t8 = v(&mut c, op::U_CONVERT, u8t, &[t]);
    let o7 = v(&mut c, op::U_CONVERT, uint, &[t8]);
    let neg = v(&mut c, op::S_LESS_THAN, boolean, &[y, k0i8]);
    let o8 = v(&mut c, op::SELECT, uint, &[neg, k1, k0]);
    let base = v(&mut c, op::I_MUL, uint, &[i, k9]);
    for (j, o) in [o0, o1, o2, o3, o4, o5, o6, o7, o8].into_iter().enumerate() {
        let at = v(&mut c, op::I_ADD, uint, &[base, kj[j]]);
        let p = elem(&mut c, bo, at, false);
        c.b.code(op::STORE, &[p, o]);
    }
    let m = v(&mut c, op::I_MUL, u8t, &[x, k3]);
    let p = c.b.val(op::ACCESS_CHAIN, p8, &[bo8, k0, i]);
    c.b.code(op::STORE, &[p, m]);
    let h = v(&mut c, op::I_MUL, uint, &[o3, k3u]);
    let h = v(&mut c, op::I_ADD, uint, &[h, k1]);
    let h16 = v(&mut c, op::U_CONVERT, u16t, &[h]);
    let p = c.b.val(op::ACCESS_CHAIN, p16, &[bo16, k0, i]);
    c.b.code(op::STORE, &[p, h16]);
    end(c)
}

/// 64-bit integers (GL_EXT_shader_explicit_arithmetic_types_int64), 64 threads:
/// ```glsl
/// buffer { uint64_t a[]; }; buffer { uint64_t b[]; }; buffer { uint64_t o[]; };
/// buffer { uint c[]; };
/// uint64_t x = a[i], y = b[i]; int64_t sx = int64_t(x), sy = int64_t(y); uint s = i;
/// o[16i..] = { x + y, x - y, x * y, (x & y) | (~y ^ x), x << s, x >> s, uint64_t(sx >> s),
///   x << 13, x >> 40ul, uint64_t(-sx), x ^ 0x0123456789abcdeful,
///   uint64_t(i) * 0x100000001ul, uint64_t(int64_t(int(i) - 32)),
///   x < y ? x : y, uint64_t(sx < sy ? sx : sy), acc };
/// // acc: for (k = 0; k < i % 5; ++k) acc = acc * 3 + x;  (a 64-bit loop phi)
/// c[8i..] = { x < y, x == y, sx < sy, x <= y, sx >= sy, x != y, uint(x), uint(x >> 32) };
/// ```
pub fn int64_math() -> Vec<u32> {
    let mut c = common(64);
    let (uint, boolean) = (c.uint, c.boolean);
    let u64t = c.b.ty(op::TYPE_INT, &[64, 0]);
    let i64t = c.b.ty(op::TYPE_INT, &[64, 1]);
    let i32t = c.b.ty(op::TYPE_INT, &[32, 1]);
    let ba = typed_buffer(&mut c, 0, u64t, 8);
    let bb = typed_buffer(&mut c, 1, u64t, 8);
    let bo = typed_buffer(&mut c, 2, u64t, 8);
    let bc = buffer(&mut c, 3, false);
    let p64 = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, u64t]);
    let k64 = |c: &mut Common, v: u64| {
        let id = c.b.id();
        c.b.global(op::CONSTANT, &[u64t, id, v as u32, (v >> 32) as u32]);
        id
    };
    let (k13, k40, kx, kmul, k3, k0_64) = (c.b.constant(uint, 13), k64(&mut c, 40), k64(&mut c, 0x0123_4567_89ab_cdef), k64(&mut c, 0x1_0000_0001), k64(&mut c, 3), k64(&mut c, 0));
    let (k16, k8, k32i, k5, k1) = (c.b.constant(uint, 16), c.b.constant(uint, 8), c.b.constant(i32t, 32), c.b.constant(uint, 5), c.b.constant(uint, 1));
    let k32u = k64(&mut c, 32);
    let kj: Vec<u32> = (0..16).map(|j| c.b.constant(uint, j)).collect();
    let k0 = c.c0;
    begin(&mut c);
    let i = gid_x(&mut c);
    let b = &mut c.b;
    let pa = b.val(op::ACCESS_CHAIN, p64, &[ba, k0, i]);
    let x = b.val(op::LOAD, u64t, &[pa]);
    let pb = b.val(op::ACCESS_CHAIN, p64, &[bb, k0, i]);
    let y = b.val(op::LOAD, u64t, &[pb]);
    let sx = b.val(op::BITCAST, i64t, &[x]);
    let sy = b.val(op::BITCAST, i64t, &[y]);
    let o0 = b.val(op::I_ADD, u64t, &[x, y]);
    let o1 = b.val(op::I_SUB, u64t, &[x, y]);
    let o2 = b.val(op::I_MUL, u64t, &[x, y]);
    let t = b.val(op::BITWISE_AND, u64t, &[x, y]);
    let ny = b.val(op::NOT, u64t, &[y]);
    let t2 = b.val(op::BITWISE_XOR, u64t, &[ny, x]);
    let o3 = b.val(op::BITWISE_OR, u64t, &[t, t2]);
    let o4 = b.val(op::SHIFT_LEFT_LOGICAL, u64t, &[x, i]);
    let o5 = b.val(op::SHIFT_RIGHT_LOGICAL, u64t, &[x, i]);
    let t = b.val(op::SHIFT_RIGHT_ARITHMETIC, i64t, &[sx, i]);
    let o6 = b.val(op::BITCAST, u64t, &[t]);
    let o7 = b.val(op::SHIFT_LEFT_LOGICAL, u64t, &[x, k13]);
    let o8 = b.val(op::SHIFT_RIGHT_LOGICAL, u64t, &[x, k40]);
    let t = b.val(op::S_NEGATE, i64t, &[sx]);
    let o9 = b.val(op::BITCAST, u64t, &[t]);
    let o10 = b.val(op::BITWISE_XOR, u64t, &[x, kx]);
    let t = b.val(op::U_CONVERT, u64t, &[i]);
    let o11 = b.val(op::I_MUL, u64t, &[t, kmul]);
    let ii = b.val(op::BITCAST, i32t, &[i]);
    let t = b.val(op::I_SUB, i32t, &[ii, k32i]);
    let t = b.val(op::S_CONVERT, i64t, &[t]);
    let o12 = b.val(op::BITCAST, u64t, &[t]);
    let lt = b.val(op::U_LESS_THAN, boolean, &[x, y]);
    let o13 = b.val(op::SELECT, u64t, &[lt, x, y]);
    let slt = b.val(op::S_LESS_THAN, boolean, &[sx, sy]);
    let t = b.val(op::SELECT, i64t, &[slt, sx, sy]);
    let o14 = b.val(op::BITCAST, u64t, &[t]);
    // The loop: acc = phi(0, acc * 3 + x), k = phi(0, k + 1) while k < i % 5.
    let n = b.val(op::U_MOD, uint, &[i, k5]);
    let entry = {
        let (mut at, mut last) = (0, 0);
        while at < b.body.len() {
            let w = b.body[at];
            if (w & 0xffff) as u16 == op::LABEL {
                last = b.body[at + 1];
            }
            at += (w >> 16) as usize;
        }
        last
    };
    let [h, body, cont, merge, acc, kk, acc1, k_next] = core::array::from_fn(|_| b.id());
    b.code(op::BRANCH, &[h]);
    b.code(op::LABEL, &[h]);
    b.code(op::PHI, &[u64t, acc, k0_64, entry, acc1, cont]);
    b.code(op::PHI, &[uint, kk, k0, entry, k_next, cont]);
    b.code(op::LOOP_MERGE, &[merge, cont, 0]);
    let more = b.val(op::U_LESS_THAN, boolean, &[kk, n]);
    b.code(op::BRANCH_CONDITIONAL, &[more, body, merge]);
    b.code(op::LABEL, &[body]);
    let t = b.val(op::I_MUL, u64t, &[acc, k3]);
    b.code(op::I_ADD, &[u64t, acc1, t, x]);
    b.code(op::BRANCH, &[cont]);
    b.code(op::LABEL, &[cont]);
    b.code(op::I_ADD, &[uint, k_next, kk, k1]);
    b.code(op::BRANCH, &[h]);
    b.code(op::LABEL, &[merge]);
    let o15 = acc;
    let base = b.val(op::I_MUL, uint, &[i, k16]);
    for (j, o) in [o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15].into_iter().enumerate() {
        let b = &mut c.b;
        let at = b.val(op::I_ADD, uint, &[base, kj[j]]);
        let p = b.val(op::ACCESS_CHAIN, p64, &[bo, k0, at]);
        b.code(op::STORE, &[p, o]);
    }
    let b = &mut c.b;
    let eq = b.val(op::I_EQUAL, boolean, &[x, y]);
    let le = b.val(op::U_LESS_THAN_EQUAL, boolean, &[x, y]);
    let sge = b.val(op::S_GREATER_THAN_EQUAL, boolean, &[sx, sy]);
    let ne = b.val(op::I_NOT_EQUAL, boolean, &[x, y]);
    let lo = b.val(op::U_CONVERT, uint, &[x]);
    let t = b.val(op::SHIFT_RIGHT_LOGICAL, u64t, &[x, k32u]);
    let hi = b.val(op::U_CONVERT, uint, &[t]);
    let base = b.val(op::I_MUL, uint, &[i, k8]);
    let mut outs = Vec::new();
    for cnd in [lt, eq, slt, le, sge, ne] {
        let b = &mut c.b;
        outs.push(b.val(op::SELECT, uint, &[cnd, k1, k0]));
    }
    outs.extend([lo, hi]);
    for (j, o) in outs.into_iter().enumerate() {
        let at = c.b.val(op::I_ADD, uint, &[base, kj[j]]);
        let p = elem(&mut c, bc, at, false);
        c.b.code(op::STORE, &[p, o]);
    }
    end(c)
}

/// Buffers in three descriptor sets (64 threads). Root-table slots: set 0 binding 0 is
/// slot 0; set 1 bindings 0 and 2 are slots 1 and 2; set 2 binding 1 is slot 3.
/// ```glsl
/// layout(set = 0, binding = 0) buffer { uint a[]; };
/// layout(set = 1, binding = 0) buffer { uint b[]; };
/// layout(set = 1, binding = 2) buffer { uint o[]; };
/// layout(set = 2, binding = 1) buffer { uint p[]; };
/// o[i] = a[i] * 3 + b[i]; p[i] = a[i] ^ b[i];
/// ```
pub fn descriptor_sets() -> Vec<u32> {
    let mut c = common(64);
    let uint = c.uint;
    let ba = buffer_in(&mut c, 0, 0, false);
    let bb = buffer_in(&mut c, 1, 0, false);
    let bo = buffer_in(&mut c, 1, 2, false);
    let bp = buffer_in(&mut c, 2, 1, false);
    let k3 = c.b.constant(uint, 3);
    begin(&mut c);
    let i = gid_x(&mut c);
    let pa = elem(&mut c, ba, i, false);
    let x = c.b.val(op::LOAD, uint, &[pa]);
    let pb = elem(&mut c, bb, i, false);
    let y = c.b.val(op::LOAD, uint, &[pb]);
    let t = c.b.val(op::I_MUL, uint, &[x, k3]);
    let o = c.b.val(op::I_ADD, uint, &[t, y]);
    let po = elem(&mut c, bo, i, false);
    c.b.code(op::STORE, &[po, o]);
    let q = c.b.val(op::BITWISE_XOR, uint, &[x, y]);
    let pp = elem(&mut c, bp, i, false);
    c.b.code(op::STORE, &[pp, q]);
    end(c)
}

/// Buffer device addresses (GL_EXT_buffer_reference), 64 threads. The push constants
/// hold the GPU addresses of slots 2 and 3 ([`lang::Case::addresses`]):
/// ```glsl
/// layout(buffer_reference, std430) buffer Words { uint v[]; };
/// layout(binding = 0) buffer Ptrs { Words p[]; };
/// layout(binding = 1) buffer O { uint o[]; };
/// layout(push_constant) uniform PC { Words src; Words dst; } pc;
/// uint x = pc.src.v[i];
/// p[i] = pc.dst; Words d = p[i];          // a pointer through memory
/// d.v[i] = x * 5 + 1;
/// Words q = Words(uint64_t(pc.src) + 4ul * i);
/// Words s = (i & 1) == 0 ? pc.src : d;
/// o[3i..] = { q.v[1], s.v[i], q.v[0] };
/// ```
pub fn buffer_addresses() -> Vec<u32> {
    let mut c = common(64);
    let (uint, boolean) = (c.uint, c.boolean);
    c.b.head(op::CAPABILITY, &[11]); // Int64
    c.b.head(op::CAPABILITY, &[5347]); // PhysicalStorageBufferAddresses
    let psb = storage::PHYSICAL_STORAGE_BUFFER;
    let u64t = c.b.ty(op::TYPE_INT, &[64, 0]);
    // Words: struct { uint v[]; } at a buffer address.
    let rta = c.b.ty(op::TYPE_RUNTIME_ARRAY, &[uint]);
    c.b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 4]);
    let words = c.b.ty(op::TYPE_STRUCT, &[rta]);
    c.b.deco(op::DECORATE, &[words, deco::BLOCK]);
    c.b.deco(op::MEMBER_DECORATE, &[words, 0, deco::OFFSET, 0]);
    let pw = c.b.ty(op::TYPE_POINTER, &[psb, words]);
    let pu = c.b.ty(op::TYPE_POINTER, &[psb, uint]);
    // Ptrs: buffer { Words p[]; } at binding 0.
    let rtp = c.b.ty(op::TYPE_RUNTIME_ARRAY, &[pw]);
    c.b.deco(op::DECORATE, &[rtp, deco::ARRAY_STRIDE, 8]);
    let ptrs = c.b.ty(op::TYPE_STRUCT, &[rtp]);
    c.b.deco(op::DECORATE, &[ptrs, deco::BLOCK]);
    c.b.deco(op::MEMBER_DECORATE, &[ptrs, 0, deco::OFFSET, 0]);
    let sp = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, ptrs]);
    let bp = c.b.id();
    c.b.global(op::VARIABLE, &[sp, bp, storage::STORAGE_BUFFER]);
    c.b.deco(op::DECORATE, &[bp, deco::DESCRIPTOR_SET, 0]);
    c.b.deco(op::DECORATE, &[bp, deco::BINDING, 0]);
    let sb_pw = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, pw]);
    let bo = buffer(&mut c, 1, false);
    // PC { Words src; Words dst; }
    let pcs = c.b.ty(op::TYPE_STRUCT, &[pw, pw]);
    c.b.deco(op::DECORATE, &[pcs, deco::BLOCK]);
    c.b.deco(op::MEMBER_DECORATE, &[pcs, 0, deco::OFFSET, 0]);
    c.b.deco(op::MEMBER_DECORATE, &[pcs, 1, deco::OFFSET, 8]);
    let ppc = c.b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, pcs]);
    let pc = c.b.id();
    c.b.global(op::VARIABLE, &[ppc, pc, storage::PUSH_CONSTANT]);
    let pc_pw = c.b.ty(op::TYPE_POINTER, &[storage::PUSH_CONSTANT, pw]);
    let (k1, k3, k5, k2) = (c.b.constant(uint, 1), c.b.constant(uint, 3), c.b.constant(uint, 5), c.b.constant(uint, 2));
    let k4 = c.b.id();
    c.b.global(op::CONSTANT, &[u64t, k4, 4, 0]);
    let k0 = c.c0;
    begin(&mut c);
    let i = gid_x(&mut c);
    let b = &mut c.b;
    let m = b.val(op::ACCESS_CHAIN, pc_pw, &[pc, k0]);
    let src = b.val(op::LOAD, pw, &[m]);
    let m = b.val(op::ACCESS_CHAIN, pc_pw, &[pc, k1]);
    let dst = b.val(op::LOAD, pw, &[m]);
    let at = b.val(op::ACCESS_CHAIN, pu, &[src, k0, i]);
    let x = b.val(op::LOAD, uint, &[at, 2, 4]); // Aligned 4
    let slot = b.val(op::ACCESS_CHAIN, sb_pw, &[bp, k0, i]);
    b.code(op::STORE, &[slot, dst]);
    let d = b.val(op::LOAD, pw, &[slot]);
    let t = b.val(op::I_MUL, uint, &[x, k5]);
    let t = b.val(op::I_ADD, uint, &[t, k1]);
    let at = b.val(op::ACCESS_CHAIN, pu, &[d, k0, i]);
    b.code(op::STORE, &[at, t, 2, 4]);
    let a = b.val(op::CONVERT_PTR_TO_U, u64t, &[src]);
    let i64v = b.val(op::U_CONVERT, u64t, &[i]);
    let off = b.val(op::I_MUL, u64t, &[k4, i64v]);
    let a = b.val(op::I_ADD, u64t, &[a, off]);
    let q = b.val(op::CONVERT_U_TO_PTR, pw, &[a]);
    let odd = b.val(op::BITWISE_AND, uint, &[i, k1]);
    let even = b.val(op::I_EQUAL, boolean, &[odd, k0]);
    let sel = b.val(op::SELECT, pw, &[even, src, d]);
    let at = b.val(op::ACCESS_CHAIN, pu, &[q, k0, k1]);
    let o0 = b.val(op::LOAD, uint, &[at, 2, 4]);
    let at = b.val(op::ACCESS_CHAIN, pu, &[sel, k0, i]);
    let o1 = b.val(op::LOAD, uint, &[at, 2, 4]);
    let at = b.val(op::ACCESS_CHAIN, pu, &[q, k0, k0]);
    let o2 = b.val(op::LOAD, uint, &[at, 2, 4]);
    let base = b.val(op::I_MUL, uint, &[i, k3]);
    for (j, (o, kj)) in [(o0, k0), (o1, k1), (o2, k2)].into_iter().enumerate() {
        let _ = j;
        let at = c.b.val(op::I_ADD, uint, &[base, kj]);
        let p = elem(&mut c, bo, at, false);
        c.b.code(op::STORE, &[p, o]);
    }
    end(c)
}

/// Shaders compiled from `shaders/*.comp` and `shaders/*.spvasm` by `shaders/build.sh`.
macro_rules! built {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {$(
        $(#[$doc])*
        pub fn $name() -> Vec<u32> {
            crate::spirv::words_from_bytes(include_bytes!(concat!("../shaders/", stringify!($name), ".spv"))).unwrap_or_default()
        }
    )*};
}
built! {
    /// Matrices, whole structs, vectors of conditions.
    matrices,
    /// Geometry, trigonometry, bit fields, wide products, packing.
    math,
    /// A vertex shader that pulls its vertices from a buffer.
    scene_vert,
    /// Its fragment shader: smooth and flat inputs, discard, an early return.
    scene_frag,
    /// A picture at an implicit level; the second instance darkens it.
    poster_frag,
    /// A triangle over the whole target.
    resolve_vert,
    /// Averages four samples a pixel.
    resolve_frag,
    /// Three colors of different kinds, and a depth.
    targets_frag,
    /// Implicit levels, bias, derivatives, a depth of its own.
    textured_frag,
    /// findLSB/findMSB and run-time indices into local vectors.
    vector_index,
    /// Functions with branches and early returns; loops and barriers inside ifs.
    function_branches,
    /// Vectors, structs and arrayLength in bound and addressed buffers.
    buffer_vectors,
    /// Every 32-bit atomic: bound buffers, buffer addresses and shared memory.
    buffer_atomics,
    /// OpPtrAccessChain with positive, negative and run-time steps.
    pointer_steps,
    /// Combined image samplers: filtering, wrapping, gather, fetch, sizes.
    image_sample,
    /// Textures and samplers in separate bindings and sets.
    image_separate,
    /// Storage image loads and stores in four formats.
    image_store,
    /// Sampled textures of every shape, with mip levels.
    texture_shapes,
    /// Storage images of every shape.
    texture_store,
    /// Atomics on storage images.
    texture_atomics,
    /// Every ray query instruction.
    ray_queries,
    /// The nearest hits, and what the ray tracing cores say word for word.
    ray_closest,
    ray_slots,
    /// A picture made of rays: camera, shadows, open sky.
    ray_picture,
    /// The same picture, its rays sent by the fragment shaders of a grid of squares.
    ray_drawn_vert,
    ray_drawn_frag,
    /// And by their vertex shaders, a square a pixel.
    ray_vertex_vert,
    ray_vertex_frag,
    /// Words from one buffer to another.
    copy_words,
    /// Texture samples and little else, to time them.
    texture_speed,
    /// Rays and little else, to time them.
    ray_speed,
    /// Gradients of 3D and cube textures, offsets chosen at run time.
    texture_gradients,
    /// Packed and compressed formats.
    texture_formats,
    /// Requests to the program through a ring (`requests.glsl`).
    requests,
    /// A tree of the CPU's, walked through the CPU's own pointers.
    shared_tree,
}

/// Subgroup operations on 32-lane warps (64 threads = 2 warps; `uint x = a[i]`,
/// `float y = b[i]`, `lane = gl_SubgroupInvocationID`):
/// ```glsl
/// bool c = x % 3u == 0u; uvec4 bl = subgroupBallot(c);
/// o[24i..] = { bl.x, subgroupAny(x == 7u) ? 1 : 0, subgroupAll(x < 1000u) ? 1 : 0,
///   subgroupBroadcast(x, 5u), subgroupShuffle(x, (lane * 7u) % 32u), subgroupShuffleXor(x, lane % 4u),
///   subgroupShuffleUp(x, 3u), subgroupShuffleDown(x, 5u), subgroupAdd(x), subgroupMax(x),
///   floatBitsToUint(subgroupMax(y)), uint(subgroupMin(int(x) - 500)), subgroupInclusiveAdd(x),
///   subgroupExclusiveAdd(x), subgroupBallotBitCount(bl), subgroupBallotFindLSB(bl),
///   subgroupBallotFindMSB(bl), subgroupBallotBitExtract(bl, lane ^ 1u) ? 1 : 0,
///   subgroupElect() ? 1 : 0, bitCount(x), bitfieldReverse(x), subgroupAnd(c) ? 1 : 0,
///   subgroupXor(c) ? 1 : 0, subgroupBroadcastFirst(x) };
/// ```
pub fn subgroups() -> Vec<u32> {
    let mut s = v4(false, true, false, 24);
    let (uint, float, boolean) = (s.c.uint, s.c.float, s.c.boolean);
    let int = s.c.b.ty(op::TYPE_INT, &[32, 1]);
    let uvec4 = s.c.b.ty(op::TYPE_VECTOR, &[uint, 4]);
    let lane_var = s.c.b.id();
    let ptr_in_uint = s.c.ptr_in_uint;
    s.c.b.global(op::VARIABLE, &[ptr_in_uint, lane_var, storage::INPUT]);
    s.c.b.deco(op::DECORATE, &[lane_var, deco::BUILT_IN, builtin::SUBGROUP_LOCAL_INVOCATION_ID]);
    let kper = s.k(24);
    let kj: Vec<u32> = (0..24).map(|j| s.k(j)).collect();
    let (k3, k7, k1000, k5, k32, k4, k1, k500) = (s.k(3), s.k(7), s.k(1000), s.k(5), s.k(32), s.k(4), s.k(1), s.k(500));
    let k0 = s.c.c0;
    let k500i = s.c.b.constant(int, 500);
    let _ = k500;
    s.begin(false, true);
    let (x, y) = (s.x, s.y);
    let lane = s.v(op::LOAD, uint, &[lane_var]);
    let g = |s: &mut V4, o: u16, ty: u32, args: &[u32]| {
        let mut a = vec![k3];
        a.extend_from_slice(args);
        s.v(o, ty, &a)
    };
    let sel = |s: &mut V4, c: u32| s.v(op::SELECT, uint, &[c, k1, k0]);
    let m3 = s.v(op::U_MOD, uint, &[x, k3]);
    let c = s.v(op::I_EQUAL, boolean, &[m3, k0]);
    let bl = g(&mut s, op::GROUP_NON_UNIFORM_BALLOT, uvec4, &[c]);
    let o0 = s.v(op::COMPOSITE_EXTRACT, uint, &[bl, 0]);
    let e7 = s.v(op::I_EQUAL, boolean, &[x, k7]);
    let any = g(&mut s, op::GROUP_NON_UNIFORM_ANY, boolean, &[e7]);
    let o1 = sel(&mut s, any);
    let lt = s.v(op::U_LESS_THAN, boolean, &[x, k1000]);
    let all = g(&mut s, op::GROUP_NON_UNIFORM_ALL, boolean, &[lt]);
    let o2 = sel(&mut s, all);
    let o3 = g(&mut s, op::GROUP_NON_UNIFORM_BROADCAST, uint, &[x, k5]);
    let l7 = s.v(op::I_MUL, uint, &[lane, k7]);
    let l7 = s.v(op::U_MOD, uint, &[l7, k32]);
    let o4 = g(&mut s, op::GROUP_NON_UNIFORM_SHUFFLE, uint, &[x, l7]);
    let l4 = s.v(op::U_MOD, uint, &[lane, k4]);
    let o5 = g(&mut s, op::GROUP_NON_UNIFORM_SHUFFLE_XOR, uint, &[x, l4]);
    let o6 = g(&mut s, op::GROUP_NON_UNIFORM_SHUFFLE_UP, uint, &[x, k3]);
    let o7 = g(&mut s, op::GROUP_NON_UNIFORM_SHUFFLE_DOWN, uint, &[x, k5]);
    let o8 = g(&mut s, op::GROUP_NON_UNIFORM_I_ADD, uint, &[0, x]);
    let o9 = g(&mut s, op::GROUP_NON_UNIFORM_U_MAX, uint, &[0, x]);
    let fm = g(&mut s, op::GROUP_NON_UNIFORM_F_MAX, float, &[0, y]);
    let o10 = s.v(op::BITCAST, uint, &[fm]);
    let xi = s.v(op::BITCAST, int, &[x]);
    let xs = s.v(op::I_SUB, int, &[xi, k500i]);
    let mn = g(&mut s, op::GROUP_NON_UNIFORM_S_MIN, int, &[0, xs]);
    let o11 = s.v(op::BITCAST, uint, &[mn]);
    let o12 = g(&mut s, op::GROUP_NON_UNIFORM_I_ADD, uint, &[1, x]);
    let o13 = g(&mut s, op::GROUP_NON_UNIFORM_I_ADD, uint, &[2, x]);
    let o14 = g(&mut s, op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, uint, &[0, bl]);
    let o15 = g(&mut s, op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB, uint, &[bl]);
    let o16 = g(&mut s, op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB, uint, &[bl]);
    let lx = s.v(op::BITWISE_XOR, uint, &[lane, k1]);
    let be = g(&mut s, op::GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT, boolean, &[bl, lx]);
    let o17 = sel(&mut s, be);
    let el = g(&mut s, op::GROUP_NON_UNIFORM_ELECT, boolean, &[]);
    let o18 = sel(&mut s, el);
    let o19 = s.v(op::BIT_COUNT, uint, &[x]);
    let o20 = s.v(op::BIT_REVERSE, uint, &[x]);
    let la = g(&mut s, op::GROUP_NON_UNIFORM_LOGICAL_AND, boolean, &[0, c]);
    let o21 = sel(&mut s, la);
    let lxr = g(&mut s, op::GROUP_NON_UNIFORM_LOGICAL_XOR, boolean, &[0, c]);
    let o22 = sel(&mut s, lxr);
    let o23 = g(&mut s, op::GROUP_NON_UNIFORM_BROADCAST_FIRST, uint, &[x]);
    let outs = [o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15, o16, o17, o18, o19, o20, o21, o22, o23];
    for (j, v) in outs.into_iter().enumerate() {
        s.out(kper, kj[j], v);
    }
    end(s.c)
}

/// Function-local arrays in local memory, constant and dynamic indices, 64 threads
/// (`uint x = a[i]; float y = b[i]`):
/// ```glsl
/// float t[8]; uint h[4][3]; const uint lut[5] = uint[](3, 1, 4, 1, 5);
/// for k in 0..8: t[k] = y * k;  for r, c: h[r][c] = r * 10 + c + x;
/// uint j = x % 8; o[7i] = floatBitsToUint(t[j]); t[j] = y + 100.0;
/// o[7i+1] = floatBitsToUint(t[(j + 1) % 8]); o[7i+2] = floatBitsToUint(t[j]);
/// uint r = i % 4, c = x % 3; h[r][c] = 7777; o[7i+3] = h[r][c];
/// o[7i+4] = h[(r + 1) % 4][c]; o[7i+5] = h[r][(c + 1) % 3]; o[7i+6] = lut[i % 5];
/// ```
pub fn local_arrays() -> Vec<u32> {
    let mut s = v4(false, true, false, 7);
    let (uint, float) = (s.c.uint, s.c.float);
    let kn = |s: &mut V4, n: u32| s.k(n);
    let (k8, k3, k4, k5, k1, k10, k7777) = (kn(&mut s, 8), kn(&mut s, 3), kn(&mut s, 4), kn(&mut s, 5), kn(&mut s, 1), kn(&mut s, 10), kn(&mut s, 7777));
    let arr8 = s.c.b.ty(op::TYPE_ARRAY, &[float, k8]);
    let arr3 = s.c.b.ty(op::TYPE_ARRAY, &[uint, k3]);
    let arr43 = s.c.b.ty(op::TYPE_ARRAY, &[arr3, k4]);
    let arr5 = s.c.b.ty(op::TYPE_ARRAY, &[uint, k5]);
    let p8 = s.c.b.ty(op::TYPE_POINTER, &[storage::FUNCTION, arr8]);
    let p43 = s.c.b.ty(op::TYPE_POINTER, &[storage::FUNCTION, arr43]);
    let p5 = s.c.b.ty(op::TYPE_POINTER, &[storage::FUNCTION, arr5]);
    let pf = s.c.b.ty(op::TYPE_POINTER, &[storage::FUNCTION, float]);
    let pu = s.c.b.ty(op::TYPE_POINTER, &[storage::FUNCTION, uint]);
    let kidx: Vec<u32> = (0..8).map(|j| s.k(j)).collect();
    let kfl: Vec<u32> = (0..8).map(|j| s.kf(j as f32)).collect();
    let k100 = s.kf(100.0);
    let lut_vals: Vec<u32> = [3u32, 1, 4, 1, 5].iter().map(|&v| s.k(v)).collect();
    let lut = s.c.b.id();
    let mut ca = vec![arr5, lut];
    ca.extend(&lut_vals);
    s.c.b.global(op::CONSTANT_COMPOSITE, &ca);
    let kper = s.k(7);
    s.begin(false, true);
    let (x, y, i) = (s.x, s.y, s.i);
    let t = s.v(op::VARIABLE, p8, &[storage::FUNCTION]);
    let h = s.v(op::VARIABLE, p43, &[storage::FUNCTION]);
    let l5 = s.v(op::VARIABLE, p5, &[storage::FUNCTION]);
    for k in 0..8 {
        let p = s.v(op::ACCESS_CHAIN, pf, &[t, kidx[k]]);
        let v = s.v(op::F_MUL, float, &[y, kfl[k]]);
        s.c.b.code(op::STORE, &[p, v]);
    }
    for r in 0..4 {
        for c in 0..3 {
            let p = s.v(op::ACCESS_CHAIN, pu, &[h, kidx[r], kidx[c]]);
            let rc = s.k((r * 10 + c) as u32);
            let v = s.v(op::I_ADD, uint, &[rc, x]);
            s.c.b.code(op::STORE, &[p, v]);
        }
    }
    s.c.b.code(op::STORE, &[l5, lut]);
    let j = s.v(op::U_MOD, uint, &[x, k8]);
    let pj = s.v(op::ACCESS_CHAIN, pf, &[t, j]);
    let tj = s.v(op::LOAD, float, &[pj]);
    let o0 = s.v(op::BITCAST, uint, &[tj]);
    let y100 = s.v(op::F_ADD, float, &[y, k100]);
    s.c.b.code(op::STORE, &[pj, y100]);
    let j1 = s.v(op::I_ADD, uint, &[j, k1]);
    let j1 = s.v(op::U_MOD, uint, &[j1, k8]);
    let pj1 = s.v(op::ACCESS_CHAIN, pf, &[t, j1]);
    let tj1 = s.v(op::LOAD, float, &[pj1]);
    let o1 = s.v(op::BITCAST, uint, &[tj1]);
    let tj2 = s.v(op::LOAD, float, &[pj]);
    let o2 = s.v(op::BITCAST, uint, &[tj2]);
    let r = s.v(op::U_MOD, uint, &[i, k4]);
    let c = s.v(op::U_MOD, uint, &[x, k3]);
    let prc = s.v(op::ACCESS_CHAIN, pu, &[h, r, c]);
    s.c.b.code(op::STORE, &[prc, k7777]);
    let o3 = s.v(op::LOAD, uint, &[prc]);
    let r1 = s.v(op::I_ADD, uint, &[r, k1]);
    let r1 = s.v(op::U_MOD, uint, &[r1, k4]);
    let p = s.v(op::ACCESS_CHAIN, pu, &[h, r1, c]);
    let o4 = s.v(op::LOAD, uint, &[p]);
    let c1 = s.v(op::I_ADD, uint, &[c, k1]);
    let c1 = s.v(op::U_MOD, uint, &[c1, k3]);
    let p = s.v(op::ACCESS_CHAIN, pu, &[h, r, c1]);
    let o5 = s.v(op::LOAD, uint, &[p]);
    let i5 = s.v(op::U_MOD, uint, &[i, k5]);
    let p = s.v(op::ACCESS_CHAIN, pu, &[l5, i5]);
    let o6 = s.v(op::LOAD, uint, &[p]);
    let _ = k10;
    for (n, v) in [o0, o1, o2, o3, o4, o5, o6].into_iter().enumerate() {
        s.out(kper, kidx[n], v);
    }
    end(s.c)
}

/// `switch`, 64 threads (`uint x = a[i]`):
/// ```glsl
/// uint r; switch (x % 6u) { case 0: r = x * 2; break; case 1: case 4: r = x + 100; break;
///   case 3: r = 7; break; default: r = 999; }                      // o[4i] = r (a phi)
/// uint q = 3; if (x > 20u) { switch (i % 3u) { case 2: q = 1; break; default: q = 2; } }
/// uint t = 5; switch (x % 4u) { case 1: t = 11; break; case 2: t = 22; break; }
/// uint acc = 0; for (uint k = 0; k < 4; k++) switch (k) { case 0: acc += x; break;
///   case 2: acc += 1000; break; default: acc += k; }
/// o[4i+1] = q; o[4i+2] = t; o[4i+3] = acc;
/// ```
pub fn switches() -> Vec<u32> {
    let mut s = v4(false, false, false, 4);
    let (uint, boolean) = (s.c.uint, s.c.boolean);
    let kper = s.k(4);
    let kj: Vec<u32> = (0..4).map(|j| s.k(j)).collect();
    let (k6, k2, k100, k7, k999, k3, k20, k1, k5, k4, k11, k22, k1000) =
        (s.k(6), s.k(2), s.k(100), s.k(7), s.k(999), s.k(3), s.k(20), s.k(1), s.k(5), s.k(4), s.k(11), s.k(22), s.k(1000));
    let k0 = s.c.c0;
    let pu = s.c.b.ty(op::TYPE_POINTER, &[storage::FUNCTION, uint]);
    s.begin(false, false);
    let (x, i) = (s.x, s.i);
    let qv = s.v(op::VARIABLE, pu, &[storage::FUNCTION]);
    let tv = s.v(op::VARIABLE, pu, &[storage::FUNCTION]);
    let av = s.v(op::VARIABLE, pu, &[storage::FUNCTION]);
    let kv = s.v(op::VARIABLE, pu, &[storage::FUNCTION]);
    let b = &mut s.c.b;
    let id = |b: &mut Builder| b.id();
    // 1: switch with a phi at the merge.
    let (c0, c14, c3, cd, m1) = (id(b), id(b), id(b), id(b), id(b));
    let sel = b.val(op::U_MOD, uint, &[x, k6]);
    b.code(op::SELECTION_MERGE, &[m1, 0]);
    b.code(op::SWITCH, &[sel, cd, 0, c0, 1, c14, 4, c14, 3, c3]);
    b.code(op::LABEL, &[c0]);
    let r0 = b.val(op::I_MUL, uint, &[x, k2]);
    b.code(op::BRANCH, &[m1]);
    b.code(op::LABEL, &[c14]);
    let r1 = b.val(op::I_ADD, uint, &[x, k100]);
    b.code(op::BRANCH, &[m1]);
    b.code(op::LABEL, &[c3]);
    b.code(op::BRANCH, &[m1]);
    b.code(op::LABEL, &[cd]);
    b.code(op::BRANCH, &[m1]);
    b.code(op::LABEL, &[m1]);
    let r = b.val(op::PHI, uint, &[r0, c0, r1, c14, k7, c3, k999, cd]);
    // 2: a switch inside an if.
    b.code(op::STORE, &[qv, k3]);
    let big = b.val(op::U_GREATER_THAN, boolean, &[x, k20]);
    let (then, m2, c2, d2, m2s) = (id(b), id(b), id(b), id(b), id(b));
    b.code(op::SELECTION_MERGE, &[m2, 0]);
    b.code(op::BRANCH_CONDITIONAL, &[big, then, m2]);
    b.code(op::LABEL, &[then]);
    let i3 = b.val(op::U_MOD, uint, &[i, k3]);
    b.code(op::SELECTION_MERGE, &[m2s, 0]);
    b.code(op::SWITCH, &[i3, d2, 2, c2]);
    b.code(op::LABEL, &[c2]);
    b.code(op::STORE, &[qv, k1]);
    b.code(op::BRANCH, &[m2s]);
    b.code(op::LABEL, &[d2]);
    b.code(op::STORE, &[qv, k2]);
    b.code(op::BRANCH, &[m2s]);
    b.code(op::LABEL, &[m2s]);
    b.code(op::BRANCH, &[m2]);
    b.code(op::LABEL, &[m2]);
    // 3: default straight to the merge.
    b.code(op::STORE, &[tv, k5]);
    let x4 = b.val(op::U_MOD, uint, &[x, k4]);
    let (c31, c32, m3) = (id(b), id(b), id(b));
    b.code(op::SELECTION_MERGE, &[m3, 0]);
    b.code(op::SWITCH, &[x4, m3, 1, c31, 2, c32]);
    b.code(op::LABEL, &[c31]);
    b.code(op::STORE, &[tv, k11]);
    b.code(op::BRANCH, &[m3]);
    b.code(op::LABEL, &[c32]);
    b.code(op::STORE, &[tv, k22]);
    b.code(op::BRANCH, &[m3]);
    b.code(op::LABEL, &[m3]);
    // 4: a switch in a loop.
    b.code(op::STORE, &[av, k0]);
    b.code(op::STORE, &[kv, k0]);
    let (h, body, cont, lm, l0, l2, ld, ms) = (id(b), id(b), id(b), id(b), id(b), id(b), id(b), id(b));
    b.code(op::BRANCH, &[h]);
    b.code(op::LABEL, &[h]);
    b.code(op::LOOP_MERGE, &[lm, cont, 0]);
    let kk = b.val(op::LOAD, uint, &[kv]);
    let more = b.val(op::U_LESS_THAN, boolean, &[kk, k4]);
    b.code(op::BRANCH_CONDITIONAL, &[more, body, lm]);
    b.code(op::LABEL, &[body]);
    let kk2 = b.val(op::LOAD, uint, &[kv]);
    b.code(op::SELECTION_MERGE, &[ms, 0]);
    b.code(op::SWITCH, &[kk2, ld, 0, l0, 2, l2]);
    b.code(op::LABEL, &[l0]);
    let a0 = b.val(op::LOAD, uint, &[av]);
    let a0 = b.val(op::I_ADD, uint, &[a0, x]);
    b.code(op::STORE, &[av, a0]);
    b.code(op::BRANCH, &[ms]);
    b.code(op::LABEL, &[l2]);
    let a2 = b.val(op::LOAD, uint, &[av]);
    let a2 = b.val(op::I_ADD, uint, &[a2, k1000]);
    b.code(op::STORE, &[av, a2]);
    b.code(op::BRANCH, &[ms]);
    b.code(op::LABEL, &[ld]);
    let a3 = b.val(op::LOAD, uint, &[av]);
    let a3 = b.val(op::I_ADD, uint, &[a3, kk2]);
    b.code(op::STORE, &[av, a3]);
    b.code(op::BRANCH, &[ms]);
    b.code(op::LABEL, &[ms]);
    b.code(op::BRANCH, &[cont]);
    b.code(op::LABEL, &[cont]);
    let kn = b.val(op::LOAD, uint, &[kv]);
    let kn = b.val(op::I_ADD, uint, &[kn, k1]);
    b.code(op::STORE, &[kv, kn]);
    b.code(op::BRANCH, &[h]);
    b.code(op::LABEL, &[lm]);
    let q = b.val(op::LOAD, uint, &[qv]);
    let t = b.val(op::LOAD, uint, &[tv]);
    let acc = b.val(op::LOAD, uint, &[av]);
    for (n, v) in [r, q, t, acc].into_iter().enumerate() {
        s.out(kper, kj[n], v);
    }
    end(s.c)
}

#[path = "image_cases.rs"]
mod image_cases;
#[path = "math_cases.rs"]
mod math_cases;

pub mod lang {
    use alloc::vec;
    use alloc::vec::Vec;
    use super::math_cases::{math, matrices};

    pub trait FloatMath {
        fn floor(&self, x: f32) -> f32;
        fn ceil(&self, x: f32) -> f32;
        fn trunc(&self, x: f32) -> f32;
        fn fma(&self, a: f32, b: f32, c: f32) -> f32;
        fn powf(&self, x: f32, y: f32) -> f32;
        fn ln(&self, x: f32) -> f32;
        fn exp2(&self, x: f32) -> f32;
        fn log2(&self, x: f32) -> f32;
        fn sqrt(&self, x: f32) -> f32;
        fn tanh(&self, x: f32) -> f32;
        fn atan2(&self, y: f32, x: f32) -> f32;
        fn sin(&self, x: f32) -> f32;
        fn cos(&self, x: f32) -> f32;
    }

    /// How a word is compared: bit for bit, as floats (NaN equals NaN), or as floats
    /// within 1e-5 relative to max(|want|, floor) (MUFU-based math).
    pub const EXACT: f32 = -1.0;
    pub const FLOAT: f32 = 0.0;

    pub struct Case {
        pub name: &'static str,
        pub spirv: Vec<u32>,
        /// Initial contents of each root-table slot (= binding in set 0), from 0. One
        /// workgroup of 64 threads.
        pub buffers: Vec<Vec<u32>>,
        /// (binding, want, tolerance per word).
        pub checks: Vec<(usize, Vec<u32>, Vec<f32>)>,
        /// Push constants: the GPU address of each listed slot, as (low, high) words
        /// (buffer device addresses). Empty for most cases.
        pub addresses: Vec<usize>,
        /// Images over some of the buffers, and samplers.
        pub images: Vec<Image>,
        pub samplers: Vec<Sampler>,
    }

    /// A linear 2D image whose texels are one of the case's buffers.
    #[derive(Clone, Copy, Debug)]
    pub struct Image {
        pub slot: u32,
        pub texels: usize,
        pub width: u32,
        pub height: u32,
        /// Bytes from row to row.
        pub pitch: u32,
        /// `VkFormat`.
        pub format: u32,
    }

    /// A sampler, in its own slot or in its combined image's.
    #[derive(Clone, Copy, Debug)]
    pub struct Sampler {
        pub slot: u32,
        pub linear: bool,
        /// `VkSamplerAddressMode`, across and down.
        pub address: [u32; 2],
        pub border: [u32; 4],
    }

    /// Whether `got` passes against `want` under tolerance `tol`.
    pub fn close(got: u32, want: u32, tol: f32) -> bool {
        let (g, w) = (f32::from_bits(got), f32::from_bits(want));
        if got == want || (tol >= 0.0 && g.is_nan() && w.is_nan()) {
            return true;
        }
        if tol <= 0.0 {
            return tol == 0.0 && g == w;
        }
        if g.is_infinite() || w.is_infinite() || g.is_nan() || w.is_nan() {
            return false;
        }
        (g - w).abs() <= 1e-5 * w.abs().max(tol)
    }

    fn ints(f: impl Fn(u32) -> i32) -> Vec<u32> {
        (0..64).map(|i| f(i) as u32).collect()
    }

    /// `function_branches.comp`, written again in Rust.
    fn function_branches_case() -> Case {
        fn steps(mut x: u32, limit: u32) -> u32 {
            for n in 0..limit {
                match x {
                    1 => return n,
                    0 => return 1000,
                    _ => x = if x & 1 != 0 { x.wrapping_mul(3).wrapping_add(1) } else { x >> 1 },
                }
            }
            limit + 500
        }
        fn find(mut x: u32) -> u32 {
            for i in 0..4 {
                for j in 0..12 {
                    if ((x >> i) ^ j) % 11 == 3 {
                        return i * 16 + j;
                    }
                    if j > x & 31 {
                        break;
                    }
                }
                x = x.wrapping_add(i);
            }
            77
        }
        let odd_bits = |x: u32| x.count_ones() & 1 != 0;
        let pick = |x: u32| match x & 3 {
            0 => [1.0f32, 2.0],
            1 => [(x & 255) as f32, 3.0],
            _ => [0.5, 0.5],
        };
        let both = |x: u32| if x & 4 != 0 { steps(x & 15, 9) + 1 } else { find(x) + if odd_bits(x) { 100 } else { 0 } };
        let a: Vec<u32> = (0..64u32).map(|i| if i == 9 { 0 } else { i.wrapping_mul(0x9e37_79b9).rotate_left(i) >> (i % 27) }).collect();
        let mut s = a.clone();
        let mut seen = [0u32; 64];
        for k in 0..6 {
            if a[k] & 1 != 0 {
                s = (0..64).map(|i| s[(i + k + 1) & 63].wrapping_add(k as u32)).collect();
            }
            for (i, v) in seen.iter_mut().enumerate() {
                *v = v.wrapping_mul(3).wrapping_add(s[63 - i]);
            }
        }
        let mut want = Vec::new();
        for i in 0..64u32 {
            let x = a[i as usize];
            let (v, w) = (pick(x), pick(x >> 2));
            let (p, q) = (x & 255, i * 4);
            let (mut sum, mut last) = (0u32, 5u32);
            for k in 0..10 {
                if (x >> k) & 1 != 0 {
                    for j in 0..steps(k + i, 3) % 4 {
                        if j == 2 {
                            continue;
                        }
                        sum = sum.wrapping_add(both(x.wrapping_add(j))).wrapping_add(k);
                        last = j + k * 10;
                    }
                    sum ^= last;
                } else if odd_bits(k ^ i) {
                    let mut y = x | 1;
                    loop {
                        y >>= 3;
                        sum = sum.wrapping_add(y & 7);
                        if y <= 40 {
                            break;
                        }
                    }
                }
                sum = sum.wrapping_add(last);
            }
            let t = match x & 3 {
                0 => (0..i & 15).fold(i, |t, k| t.wrapping_mul(5).wrapping_add(k)),
                1 => both(i),
                _ if i > 3 => (i - 1) % 3 + 1,
                _ => i,
            };
            let (mut kept, mut all) = (0u32, 0u32);
            for k in 0..12 {
                if k % 3 == i % 3 || k == 0 {
                    kept = k * 16 + (i & 3);
                }
                all = all.wrapping_mul(7).wrapping_add(kept);
            }
            want.extend([steps(x & 63, 40), find(x), (v[0] + w[0] + (v[1] + w[1]) * 256.0).to_bits(), p.min(q) * 256 + p.max(q), sum, t, seen[i as usize], all]);
        }
        Case {
            images: Vec::new(),
            samplers: Vec::new(),
            name: "lang_function_branches",
            addresses: Vec::new(),
            spirv: super::function_branches(),
            checks: vec![(1, want, vec![EXACT; 512])],
            buffers: vec![a, vec![0; 512]],
        }
    }

    pub fn cases(m: &dyn FloatMath) -> Vec<Case> {
        let mut out = Vec::new();

        // Conditions and selects.
        let x = ints(|i| (i * 37 % 23) as i32 - 11);
        let y = ints(|i| (i * 11 % 17) as i32 - 8);
        let mut want = Vec::new();
        for i in 0..64 {
            let (xs, ys) = (x[i] as i32, y[i] as i32);
            let c1 = xs < ys;
            let c2 = x[i] > 5;
            let (c3, c4) = (c1 && c2, c1 || !c2);
            let (c5, c6) = (c3 != c4, c1 == c2);
            let cb = if c1 { c2 } else { c6 };
            want.extend([
                if c5 { x[i] } else { y[i] },
                if c3 { 7 } else { x[i] },
                if c6 { 9 } else { 11 },
                xs.wrapping_neg() as u32,
                !y[i],
                if c4 { x[i] } else { y[i] },
                cb as u32,
                if xs == ys || xs <= ys { 100 } else { 200 },
            ]);
        }
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(), name: "lang_logic_select", spirv: super::logic_select(), buffers: vec![x, y, vec![0; 512]], checks: vec![(2, want, vec![EXACT; 512])] });

        // Signed integer math and conversions.
        let xs = [0, 1, -1, 7, -7, 100, -100, i32::MAX, i32::MIN, 12345, -54321, 3];
        let ys = [1, -1, 3, -3, 7, -7, 2, -2, 1000, -1000, i32::MAX, i32::MIN];
        let x = ints(|i| xs[(i % 12) as usize]);
        let y = ints(|i| ys[(i / 12 % 12) as usize ^ (i as usize % 3)].max(i32::MIN));
        let mut want = Vec::new();
        for i in 0..64 {
            let (a, b) = (x[i] as i32, y[i] as i32);
            let r = a.wrapping_rem(b);
            let md = if r != 0 && (r < 0) != (b < 0) { r.wrapping_add(b) } else { r };
            let fx = a as f32;
            want.extend([
                a.wrapping_div(b) as u32,
                r as u32,
                md as u32,
                a.wrapping_abs() as u32,
                a.min(b) as u32,
                x[i].max(y[i]),
                a.clamp(-50, 50) as u32,
                x[i].clamp(10, 1000),
                x[i].min(y[i]),
                a.max(b) as u32,
                (fx * 0.5) as i32 as u32,
                fx.abs() as u32,
            ]);
        }
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(), name: "lang_int_math", spirv: super::int_math(), buffers: vec![x, y, vec![0; 768]], checks: vec![(2, want, vec![EXACT; 768])] });

        // Float math and comparisons.
        let specials = [0.0f32, -0.0, 1.5, -1.5, 2.75, -3.25, 0.1, -0.7, 100.25, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e-3, -2.0, 7.0, 0.5];
        let x: Vec<u32> = (0..64).map(|i| specials[i % 16].to_bits()).collect();
        let y: Vec<u32> = (0..64).map(|i| specials[(i * 5 + i / 16) % 16].to_bits()).collect();
        let (mut want, mut tol) = (Vec::new(), Vec::new());
        for i in 0..64 {
            let (a, b) = (f32::from_bits(x[i]), f32::from_bits(y[i]));
            let ax1 = a.abs() + 1.0;
            let row = [
                (a.abs(), EXACT),
                (m.floor(a), FLOAT),
                (m.ceil(a), FLOAT),
                (m.trunc(a), FLOAT),
                (a - m.floor(a), FLOAT),
                (a.min(b), FLOAT),
                (a.max(-1.0).min(2.0), FLOAT),
                (m.fma(0.25, b - a, a), FLOAT),
                (m.powf(ax1, 1.5), 1.0),
                (m.ln(ax1), 1.0),
                (m.exp2(b * 0.1), 1.0),
                (m.log2(b.abs() + 2.0), 1.0),
                (m.sqrt(a.abs()), 1.0),
                (m.tanh(a), 1.0),
                (-a, EXACT),
            ];
            for (v, t) in row {
                want.push(v.to_bits());
                tol.push(t);
            }
            let o = a.partial_cmp(&b);
            use core::cmp::Ordering::*;
            let u = o.is_none();
            let bits = [
                o == Some(Equal),
                u || o == Some(Equal),
                o.is_some() && o != Some(Equal),
                u || o != Some(Equal),
                o == Some(Less),
                u || o == Some(Less),
                o.is_some() && o != Some(Greater),
                u || o != Some(Greater),
                o == Some(Greater),
                u || o == Some(Greater),
                o.is_some() && o != Some(Less),
                u || o != Some(Less),
                a.is_nan(),
                b.is_infinite(),
            ];
            want.push(bits.iter().enumerate().map(|(k, &on)| (on as u32) << k).sum());
            tol.push(EXACT);
        }
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(), name: "lang_float_math", spirv: super::float_math(), buffers: vec![x, y, vec![0; 1024]], checks: vec![(2, want, tol)] });

        // Control flow with phis, continue, break and nested ifs.
        let n: Vec<u32> = (0..64).map(|i| i % 21).collect();
        let lim: Vec<u32> = (0..64).map(|i| (i * 13) % 40 + 1).collect();
        let mut want = Vec::new();
        for i in 0..64 {
            let (mut sum, mut k) = (0u32, 0u32);
            while k < n[i] {
                if k % 3 == 1 {
                    k += 1;
                    continue;
                }
                if k & 1 == 0 {
                    if k > 4 {
                        sum += 2 * k;
                    }
                } else {
                    sum += 1;
                }
                if sum > lim[i] {
                    break;
                }
                k += 1;
            }
            want.extend([sum, k]);
        }
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(), name: "lang_control_flow", spirv: super::control_flow(), buffers: vec![n, lim, vec![0; 128]], checks: vec![(2, want, vec![EXACT; 128])] });

        // Vectors.
        let x: Vec<u32> = (0..64).map(|i| (i as f32 * 0.75 - 20.0).to_bits()).collect();
        let y: Vec<u32> = (0..64).map(|i| (3.5 - i as f32 * 0.125).to_bits()).collect();
        let mut want = Vec::new();
        for i in 0..64 {
            let (a, b) = (f32::from_bits(x[i]), f32::from_bits(y[i]));
            let v = [a, b, a + b, 1.0];
            let w = [v[3], v[2], v[1], v[0]];
            let mut u = [0f32; 4];
            for k in 0..4 {
                u[k] = m.fma(w[k], 2.0, v[k]);
            }
            u[1] = 5.0;
            let mut d = u[0] * w[0];
            for k in 1..4 {
                d = m.fma(u[k], w[k], d);
            }
            want.extend(u.iter().map(|t| t.to_bits()));
            want.extend([d.to_bits(), (u[0] + w[3]).to_bits(), m.floor(v[2] * 0.5).to_bits(), (2.0 * a).to_bits()]);
        }
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(), name: "lang_vectors", spirv: super::vectors(), buffers: vec![x, y, vec![0; 512]], checks: vec![(2, want, vec![FLOAT; 512])] });

        // Atomics.
        let mut a = vec![0u32; 16];
        a[5] = 100;
        a[6] = (-100i32) as u32;
        a[7] = u32::MAX;
        a[8] = 1000;
        let mut b = vec![0u32; 128];
        for i in 0..64u32 {
            b[i as usize] = 5000 + i;
            b[64 + i as usize] = if i % 2 == 0 { i } else { 0 };
        }
        let mut wa = a.clone();
        for i in 0..64u32 {
            wa[(i % 4) as usize] += 1;
            wa[4] = wa[4].max(i * 7 % 61);
            wa[5] = (wa[5] as i32).min(i as i32 - 20) as u32;
            wa[6] = (wa[6] as i32).max(i as i32 - 20) as u32;
            wa[7] = wa[7].min(i + 10);
            wa[8] = wa[8].wrapping_sub(i);
            wa[9 + (i % 4) as usize] += i;
        }
        let mut wo = Vec::new();
        for i in 0..64u32 {
            wo.extend([5000 + i, if i % 2 == 0 { i } else { 0 }]);
        }
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(),
            name: "lang_atomics",
            spirv: super::atomics(),
            buffers: vec![a, b, vec![0; 128]],
            checks: vec![(0, wa, vec![EXACT; 16]), (2, wo, vec![EXACT; 128])],
        });
        // 8- and 16-bit integers.
        let bytes = |f: &dyn Fn(u32) -> u8| -> Vec<u32> { (0..16u32).map(|w| u32::from_le_bytes([f(4 * w), f(4 * w + 1), f(4 * w + 2), f(4 * w + 3)])).collect() };
        let qf = |i: u32| (i * 73 + 5) as u8;
        let sf = |i: u32| (i as i32 * 9 - 290) as i8;
        let hf = |i: u32| (i * 1031 + 7) as u16;
        let halves = |f: &dyn Fn(u32) -> u16| -> Vec<u32> { (0..32u32).map(|w| f(2 * w) as u32 | (f(2 * w + 1) as u32) << 16).collect() };
        let mut want = Vec::new();
        for i in 0..64u32 {
            let (x, y, z) = (qf(i), sf(i), hf(i));
            want.extend([
                x as u32 & 15,
                x as u32 >> 4,
                y as i32 as u32,
                z as u32,
                x.wrapping_add(200) as u32,
                y.wrapping_neg() as i32 as u32,
                (y as i16).wrapping_add(-300) as i32 as u32,
                (x as u32 * 37 + z as u32) as u8 as u32,
                (y < 0) as u32,
            ]);
        }
        let w8 = bytes(&|i| qf(i).wrapping_mul(3));
        let w16 = halves(&|i| (hf(i) as u32 * 3 + 1) as u16);
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(),
            name: "lang_narrow_ints",
            spirv: super::narrow_ints(),
            buffers: vec![bytes(&qf), halves(&hf), bytes(&|i| sf(i) as u8), vec![0; 64 * 9], vec![0; 16], vec![0; 32]],
            checks: vec![(3, want, vec![EXACT; 64 * 9]), (4, w8, vec![EXACT; 16]), (5, w16, vec![EXACT; 32])],
        });
        // Descriptor sets: buffers by root-table slot (see `descriptor_sets`).
        let a: Vec<u32> = (0..64u32).map(|i| i.wrapping_mul(2654435761) ^ 0x5a5a).collect();
        let b: Vec<u32> = (0..64u32).map(|i| i * 40503 + 7).collect();
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(),
            name: "lang_descriptor_sets",
            spirv: super::descriptor_sets(),
            checks: vec![
                (2, (0..64).map(|i| a[i].wrapping_mul(3).wrapping_add(b[i])).collect(), vec![EXACT; 64]),
                (3, (0..64).map(|i| a[i] ^ b[i]).collect(), vec![EXACT; 64]),
            ],
            buffers: vec![a, b, vec![0; 64], vec![0; 64]],
        });
        // Buffer device addresses: slot 2 = src (65 words), slot 3 = dst.
        let src: Vec<u32> = (0..65u32).map(|i| i * 7919 + 13).collect();
        let mut o = Vec::new();
        for i in 0..64usize {
            o.extend([src[i + 1], if i % 2 == 0 { src[i] } else { src[i] * 5 + 1 }, src[i]]);
        }
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            name: "lang_buffer_addresses",
            addresses: vec![2, 3],
            spirv: super::buffer_addresses(),
            checks: vec![(1, o, vec![EXACT; 192]), (3, (0..64).map(|i| src[i] * 5 + 1).collect(), vec![EXACT; 64])],
            buffers: vec![vec![0; 128], vec![0; 192], src, vec![0; 64]],
        });
        // Find-bit functions and run-time vector indices.
        let a: Vec<u32> = (0..64u32).map(|i| if i == 5 { 0 } else if i == 6 { u32::MAX } else { i.wrapping_mul(0x9e37_79b9).rotate_left(i) >> (i % 29) }).collect();
        let msb = |v: u32| 31u32.wrapping_sub(v.leading_zeros());
        let smsb = |v: i32| msb((v ^ (v >> 31)) as u32);
        let mut want = Vec::new();
        for i in 0..64u32 {
            let x = a[i as usize];
            let mut v = [x, x.wrapping_add(1), x.wrapping_mul(3), x ^ 0x55];
            let picked = v[i as usize & 3];
            v[(i as usize >> 2) & 3] = i + 1000;
            if x & 1 != 0 {
                let k = (i as usize >> 1) & 3;
                v[k] = v[k].wrapping_add(7);
            }
            let mix = v[0].wrapping_add(v[1].wrapping_mul(3)).wrapping_add(v[2].wrapping_mul(5)).wrapping_add(v[3].wrapping_mul(7));
            let mut f = [1.5f32, 2.5, 4.0];
            f[i as usize % 3] *= 2.0;
            want.extend([
                if x == 0 { u32::MAX } else { x.trailing_zeros() },
                msb(x),
                smsb(x as i32),
                picked,
                mix,
                (f[0] + f[1] * 10.0 + f[2] * 100.0).to_bits(),
                smsb(i as i32 - 32),
                smsb((x >> 9) as i32),
            ]);
        }
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            name: "lang_vector_index",
            addresses: Vec::new(),
            spirv: super::vector_index(),
            checks: vec![(1, want, vec![EXACT; 512])],
            buffers: vec![a, vec![0; 512]],
        });
        out.push(function_branches_case());
        // Vectors and structs in buffers: 48-byte particles { pos, vel, id, cell[2] }.
        let part = |i: usize| -> [u32; 12] {
            let f = |k: usize| ((i * 7 + k * 3) as f32 * 0.25 - 20.0).to_bits();
            let i = i as u32;
            [f(0), f(1), f(2), f(3), f(4), f(5), f(6), i * 31 + 5, i * 3, i * 5 + 1, i * 7 + 2, i * 11 + 3]
        };
        let fl = f32::from_bits;
        let bytes = |i: u32| (i * 37 + 9).wrapping_mul(0x0103_0507);
        let (mut o, mut o3) = (Vec::new(), Vec::new());
        for i in 0..64usize {
            let (p, q) = (part(i), part(63 - i));
            for k in 0..3 {
                o.push((fl(p[k]) + fl(p[4 + k]) * 0.5).to_bits());
                o3.push((fl(p[4 + k]) * 2.0).to_bits());
            }
            o.push(p[3]);
            o.extend([p[8 + 2 * (i & 1)], p[9 + 2 * (i & 1)], q[7], 64 + 64 * 1000]);
            o.extend([(fl(q[0]) + fl(q[1])).to_bits(), (fl(q[2]) * fl(q[3])).to_bits(), q[8 + 2 * ((i >> 1) & 1)], q[10 + (i & 1)]]);
        }
        let swapped = core::iter::once(64).chain((0..64).map(|i| {
            let e = bytes(i).to_le_bytes();
            u32::from_le_bytes([e[3], e[2], e[1], e[0].wrapping_add(1)])
        }));
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            name: "lang_buffer_vectors",
            addresses: vec![0, 3],
            spirv: super::buffer_vectors(),
            checks: vec![(1, o, vec![EXACT; 768]), (2, swapped.collect(), vec![EXACT; 65]), (3, o3, vec![EXACT; 192])],
            buffers: vec![(0..64).flat_map(part).collect(), vec![0; 768], core::iter::once(64).chain((0..64).map(bytes)).collect(), vec![0; 192]],
        });
        out.push(matrices());
        out.push(math(m));
        // Atomics. The buffer's last five words are shared by all threads.
        let start = |i: u32| i.wrapping_mul(0x0101_4bb1) ^ 0x55;
        let (mut o, mut t) = (Vec::new(), Vec::new());
        let mut ends = [0u32, 0, u32::MAX, 0, u32::MAX];
        let mut shared = [u32::MAX, 0, 0];
        for i in 0..64u32 {
            ends[0] |= 1 << (i & 31);
            ends[1] ^= i * 77;
            ends[2] &= !(1 << (i & 15));
            ends[3] = ends[3].max(i * 5);
            ends[4] = ends[4].min(1000 - i);
            shared[0] &= !(1 << (i & 7));
            shared[1] |= 1 << (i >> 2);
            shared[2] ^= i * 13;
        }
        for i in 0..64u32 {
            let a = start(i);
            let b = a.wrapping_add(7);
            let c = b & 0xff;
            let d = c | i << 8;
            let e = d ^ 0xf0f0;
            o.extend([a, b, c, d, e, if e == i { 1 } else { e }, shared[i as usize % 3], i * 3]);
            t.push(i * 3);
        }
        t.extend(ends);
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            name: "lang_buffer_atomics",
            addresses: vec![1],
            spirv: super::buffer_atomics(),
            checks: vec![(0, o, vec![EXACT; 512]), (1, t, vec![EXACT; 69])],
            buffers: vec![vec![0; 512], (0..64).map(start).chain([0, 0, u32::MAX, 0, u32::MAX]).collect()],
        });
        // Pointer arithmetic over 8-byte pairs: o[i] = pair[i].y + pair[i + 1].x * 3.
        let pairs: Vec<u32> = (0..130u32).map(|k| k * k + 17).collect();
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            name: "lang_pointer_steps",
            addresses: vec![0],
            spirv: super::pointer_steps(),
            checks: vec![(1, (0..64).map(|i| pairs[2 * i + 1] + pairs[2 * i + 2] * 3).collect(), vec![EXACT; 64])],
            buffers: vec![pairs, vec![0; 64]],
        });
        // 64-bit integers.
        let xf = |i: u64| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (i << 7)).rotate_left(i as u32 % 61);
        let yf = |i: u64| if i % 7 == 3 { xf(i) } else { xf(i + 100).wrapping_add(i * 0xffff_0000_1234) };
        let words = |v: &[u64]| -> Vec<u32> { v.iter().flat_map(|&q| [q as u32, (q >> 32) as u32]).collect() };
        let (mut w64, mut w32) = (Vec::new(), Vec::new());
        for i in 0..64u64 {
            let (x, y) = (xf(i), yf(i));
            let (sx, sy) = (x as i64, y as i64);
            let mut acc = 0u64;
            for _ in 0..i % 5 {
                acc = acc.wrapping_mul(3).wrapping_add(x);
            }
            w64.extend([
                x.wrapping_add(y),
                x.wrapping_sub(y),
                x.wrapping_mul(y),
                (x & y) | (!y ^ x),
                x << i,
                x >> i,
                (sx >> i) as u64,
                x << 13,
                x >> 40,
                sx.wrapping_neg() as u64,
                x ^ 0x0123_4567_89ab_cdef,
                i.wrapping_mul(0x1_0000_0001),
                (i as i64 - 32) as u64,
                x.min(y),
                sx.min(sy) as u64,
                acc,
            ]);
            w32.extend([(x < y) as u32, (x == y) as u32, (sx < sy) as u32, (x <= y) as u32, (sx >= sy) as u32, (x != y) as u32, x as u32, (x >> 32) as u32]);
        }
        let xs: Vec<u64> = (0..64).map(xf).collect();
        let ys: Vec<u64> = (0..64).map(yf).collect();
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(),
            name: "lang_int64",
            spirv: super::int64_math(),
            buffers: vec![words(&xs), words(&ys), vec![0; 64 * 32], vec![0; 64 * 8]],
            checks: vec![(2, words(&w64), vec![EXACT; 64 * 32]), (3, w32, vec![EXACT; 64 * 8])],
        });
        // Subgroups.
        let x: Vec<u32> = (0..64u32).map(|i| (i * 37 + 11) % 997).collect();
        let y: Vec<f32> = (0..64u32).map(|i| ((i * 29) % 31) as f32 * 0.75 - 9.0).collect();
        let mut want = Vec::new();
        for i in 0..64usize {
            let (w0, lane) = (i / 32 * 32, (i % 32) as u32);
            let wx = &x[w0..w0 + 32];
            let wy = &y[w0..w0 + 32];
            let bl = (0..32).fold(0u32, |m, j| if wx[j] % 3 == 0 { m | 1 << j } else { m });
            let at = |j: i64| -> u32 { if (0..32).contains(&j) { wx[j as usize] } else { wx[lane as usize] } };
            let incl: u32 = wx[..=lane as usize].iter().sum();
            want.extend([
                bl,
                wx.iter().any(|&v| v == 7) as u32,
                wx.iter().all(|&v| v < 1000) as u32,
                wx[5],
                wx[((lane * 7) % 32) as usize],
                wx[(lane ^ (lane % 4)) as usize],
                at(lane as i64 - 3),
                at(lane as i64 + 5),
                wx.iter().sum::<u32>(),
                *wx.iter().max().unwrap(),
                wy.iter().cloned().fold(f32::MIN, f32::max).to_bits(),
                wx.iter().map(|&v| v as i32 - 500).min().unwrap() as u32,
                incl,
                incl - wx[lane as usize],
                bl.count_ones(),
                if bl == 0 { u32::MAX } else { bl.trailing_zeros() },
                if bl == 0 { u32::MAX } else { 31 - bl.leading_zeros() },
                (bl >> (lane ^ 1) & 1),
                (lane == 0) as u32,
                x[i].count_ones(),
                x[i].reverse_bits(),
                (bl == u32::MAX) as u32,
                bl.count_ones() & 1,
                wx[0],
            ]);
        }
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(),
            name: "lang_subgroups",
            spirv: super::subgroups(),
            buffers: vec![x, y.iter().map(|v| v.to_bits()).collect(), vec![0; 64 * 24]],
            checks: vec![(2, want, vec![EXACT; 64 * 24])],
        });
        // Local arrays.
        let x: Vec<u32> = (0..64u32).map(|i| i * 13 + 2).collect();
        let y: Vec<f32> = (0..64u32).map(|i| i as f32 * 0.5 - 3.0).collect();
        let mut want = Vec::new();
        for i in 0..64usize {
            let mut t: Vec<f32> = (0..8).map(|k| y[i] * k as f32).collect();
            let mut h = [[0u32; 3]; 4];
            for (r, row) in h.iter_mut().enumerate() {
                for (c, v) in row.iter_mut().enumerate() {
                    *v = (r * 10 + c) as u32 + x[i];
                }
            }
            let j = (x[i] % 8) as usize;
            let o0 = t[j].to_bits();
            t[j] = y[i] + 100.0;
            let (r, c) = (i % 4, (x[i] % 3) as usize);
            h[r][c] = 7777;
            want.extend([o0, t[(j + 1) % 8].to_bits(), t[j].to_bits(), h[r][c], h[(r + 1) % 4][c], h[r][(c + 1) % 3], [3, 1, 4, 1, 5][i % 5]]);
        }
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(),
            name: "lang_local_arrays",
            spirv: super::local_arrays(),
            buffers: vec![x, y.iter().map(|v| v.to_bits()).collect(), vec![0; 64 * 7]],
            checks: vec![(2, want, vec![EXACT; 64 * 7])],
        });
        // Switches.
        let x: Vec<u32> = (0..64u32).map(|i| i * 7 + 3).collect();
        let mut want = Vec::new();
        for i in 0..64u32 {
            let x = x[i as usize];
            let r = match x % 6 { 0 => x * 2, 1 | 4 => x + 100, 3 => 7, _ => 999 };
            let q = if x > 20 { if i % 3 == 2 { 1 } else { 2 } } else { 3 };
            let t = match x % 4 { 1 => 11, 2 => 22, _ => 5 };
            let acc = x + 1 + 1000 + 3;
            want.extend([r, q, t, acc]);
        }
        out.push(Case {
            images: Vec::new(),
            samplers: Vec::new(),
            addresses: Vec::new(), name: "lang_switches", spirv: super::switches(), buffers: vec![x, vec![0; 64], vec![0; 256]], checks: vec![(2, want, vec![EXACT; 256])] });
        out.extend(super::image_cases::cases());
        out
    }
}

/// Half floats (`GL_EXT_shader_explicit_arithmetic_types_float16` + 16-bit storage):
/// ```glsl
/// layout(local_size_x = 64) in;
/// layout(binding = 0) buffer A { float16_t a[]; }; // and B, O (halves)
/// layout(binding = 3) buffer F { float f[]; };
/// layout(push_constant) uniform P { uint n; };
/// void main() {
///     uint i = gl_GlobalInvocationID.x; if (i >= n) return;
///     float16_t x = a[i], y = b[i];
///     float16_t s = x + y, p = s * x, q = fma(p, y, s);
///     o[i] = -q;
///     f[i] = float(q) + float(x - y) * float16_t(0.5);   // the product in f32
/// }
/// ```
pub fn half_math() -> Vec<u32> {
    let mut c = common(64);
    c.b.head(op::CAPABILITY, &[9]); // Float16
    c.b.head(op::CAPABILITY, &[4433]); // StorageBuffer16BitAccess
    let half = c.b.ty(op::TYPE_FLOAT, &[16]);
    let ptr_sb_h = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, half]);
    let hbuf = |c: &mut Common, binding: u32| -> u32 {
        let rta = c.b.ty(op::TYPE_RUNTIME_ARRAY, &[half]);
        c.b.deco(op::DECORATE, &[rta, deco::ARRAY_STRIDE, 2]);
        let st = c.b.ty(op::TYPE_STRUCT, &[rta]);
        c.b.deco(op::DECORATE, &[st, deco::BLOCK]);
        c.b.deco(op::MEMBER_DECORATE, &[st, 0, deco::OFFSET, 0]);
        let ptr = c.b.ty(op::TYPE_POINTER, &[storage::STORAGE_BUFFER, st]);
        let var = c.b.id();
        c.b.global(op::VARIABLE, &[ptr, var, storage::STORAGE_BUFFER]);
        c.b.deco(op::DECORATE, &[var, deco::DESCRIPTOR_SET, 0]);
        c.b.deco(op::DECORATE, &[var, deco::BINDING, binding]);
        var
    };
    let a = hbuf(&mut c, 0);
    let b = hbuf(&mut c, 1);
    let o = hbuf(&mut c, 2);
    let f = buffer(&mut c, 3, true);
    let uint = c.uint;
    let pc = push_block(&mut c, &[uint]);
    let half_k = c.b.constant(half, 0x3800); // 0.5
    begin(&mut c);
    let i = gid_x(&mut c);
    guard(&mut c, pc, 0, i);
    let (float, c0, glsl) = (c.float, c.c0, c.glsl);
    let pa = c.b.val(op::ACCESS_CHAIN, ptr_sb_h, &[a, c0, i]);
    let x = c.b.val(op::LOAD, half, &[pa]);
    let pb = c.b.val(op::ACCESS_CHAIN, ptr_sb_h, &[b, c0, i]);
    let y = c.b.val(op::LOAD, half, &[pb]);
    let s = c.b.val(op::F_ADD, half, &[x, y]);
    let p = c.b.val(op::F_MUL, half, &[s, x]);
    let q = c.b.val(op::EXT_INST, half, &[glsl, GLSL_FMA, p, y, s]);
    let nq = c.b.val(op::F_NEGATE, half, &[q]);
    let po = c.b.val(op::ACCESS_CHAIN, ptr_sb_h, &[o, c0, i]);
    c.b.code(op::STORE, &[po, nq]);
    let d = c.b.val(op::F_SUB, half, &[x, y]);
    let qf = c.b.val(op::F_CONVERT, float, &[q]);
    let df = c.b.val(op::F_CONVERT, float, &[d]);
    let kf = c.b.val(op::F_CONVERT, float, &[half_k]);
    let m = c.b.val(op::F_MUL, float, &[df, kf]);
    let r = c.b.val(op::F_ADD, float, &[qf, m]);
    let pf = elem(&mut c, f, i, true);
    c.b.code(op::STORE, &[pf, r]);
    end(c)
}
