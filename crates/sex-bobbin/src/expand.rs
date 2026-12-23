// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! What lowering does not know, rewritten SPIR-V to SPIR-V into what it does: matrices;
//! structs, arrays and vectors of conditions handled as values; geometry and
//! trigonometry functions; bit fields; wide products and carries.
//!
//! A matrix type is an array of its columns. A value of a type with parts is a list of
//! its parts' ids; loading one loads its parts, and matrix operations become vector ones.
//! Local variables of struct or matrix type that no run-time index reaches become one
//! variable per part, which lives in registers.

use super::*;
use crate::inline::{names_id, Inst};
use alloc::vec;

/// Parts of parts of one value, all told.
const MAX_PARTS: usize = 256;

/// Whether `body` needs [`expand`].
pub(super) fn used(l: &Lower, body: &[Inst]) -> bool {
    let parts = |t: Option<&u32>| t.is_some_and(|&t| l.parts(t).is_some());
    body.iter().any(|(o, a)| match *o {
        op::MATRIX_TIMES_SCALAR..=op::OUTER_PRODUCT | op::I_ADD_CARRY..=op::S_MUL_EXTENDED => true,
        op::BIT_FIELD_INSERT..=op::BIT_FIELD_U_EXTRACT => true,
        op::TRANSPOSE | op::ANY | op::ALL | op::F_MOD | op::F_REM | op::COPY_OBJECT | op::COPY_LOGICAL => true,
        op::VARIABLE => a.len() > 3 || matches!(l.tys.get(&a[0]), Some(Ty::Ptr { pointee, .. }) if l.splits(*pointee)),
        op::STORE => a.get(1).and_then(|v| l.id_ty.get(v)).is_some_and(|&t| l.splits(t)),
        op::EXT_INST => l.glsl == a.get(2).copied() && a.get(3).is_some_and(|&f| known(f) || scalar_only(f) && matches!(l.tys.get(&a[0]), Some(Ty::Vector { .. }))),
        _ => parts(a.first()),
    })
}

/// The GLSL functions made of others here.
fn known(f: u32) -> bool {
    use glsl::*;
    matches!(
        f,
        F_SIGN | S_SIGN | RADIANS | DEGREES | TAN | ASIN | ACOS | ATAN | SINH | COSH | ASINH | ACOSH | ATANH | ATAN2
            | DETERMINANT | MATRIX_INVERSE | MODF | MODF_STRUCT | STEP | SMOOTH_STEP | FMA | LDEXP
            | PACK_SNORM_4X8..=PACK_UNORM_2X16 | UNPACK_SNORM_2X16 | UNPACK_UNORM_2X16 | UNPACK_SNORM_4X8 | UNPACK_UNORM_4X8
            | LENGTH..=REFRACT | N_MIN | N_MAX | N_CLAMP
    )
}

/// The ones lowering takes one component at a time.
fn scalar_only(f: u32) -> bool {
    matches!(f, glsl::SIN | glsl::COS | glsl::EXP | glsl::INVERSE_SQRT | glsl::F_MAX)
}

/// The constant 0 of type `ty`, as `id`.
pub(super) fn null(l: &mut Lower, ty: u32, id: u32, next: &mut u32) -> Result<(), Error> {
    l.id_ty.insert(id, ty);
    let parts = match (l.tys.get(&ty), l.elem_ty.get(&ty)) {
        (Some(Ty::Vector { n }), Some(&e)) => vec![e; *n as usize],
        _ => match l.parts(ty) {
            Some(p) => p,
            None if matches!(l.tys.get(&ty), Some(Ty::Bool)) => {
                l.bconsts.insert(id, false);
                return Ok(());
            }
            None if l.is_i64(ty) => {
                l.consts64.insert(id, (0, 0));
                return Ok(());
            }
            None => {
                l.consts.insert(id, 0);
                return Ok(());
            }
        },
    };
    let mut ids = Vec::new();
    for t in parts {
        ids.push(*next);
        *next += 1;
        null(l, t, *next - 1, next)?;
    }
    l.cconsts.insert(id, ids);
    Ok(())
}

impl Lower {
    /// The parts of a type that is not a scalar, vector or handle.
    fn parts(&self, ty: u32) -> Option<Vec<u32>> {
        match self.tys.get(&ty)? {
            Ty::Struct { members } => Some(members.clone()),
            Ty::Array { elem } => Some(vec![*elem; *self.array_len.get(&ty)? as usize]),
            Ty::Vector { n } => {
                let elem = *self.elem_ty.get(&ty)?;
                matches!(self.tys.get(&elem), Some(Ty::Bool)).then(|| vec![elem; *n as usize])
            }
            _ => None,
        }
    }

    /// Whether a local variable of this type is better off as one per part. (Arrays stay
    /// whole, for run-time indices.)
    fn splits(&self, ty: u32) -> bool {
        self.matrices.contains(&ty) || self.parts(ty).is_some() && !matches!(self.tys.get(&ty), Some(Ty::Array { .. }))
    }
}

struct Expand<'a> {
    l: &'a mut Lower,
    next: u32,
    out: Vec<Inst>,
    /// Values made of parts.
    made: BTreeMap<u32, Vec<u32>>,
    /// Ids that are now another one.
    same: BTreeMap<u32, u32>,
    ty_of: BTreeMap<u32, u32>,
    index: BTreeMap<u32, u32>,
    pointers: BTreeMap<(u32, u32), u32>,
}

pub(super) fn expand(l: &mut Lower, body: Vec<Inst>, next: &mut u32) -> Result<Vec<Inst>, Error> {
    let mut s = Expand { next: *next, l, out: Vec::with_capacity(body.len()), made: BTreeMap::new(), same: BTreeMap::new(), ty_of: BTreeMap::new(), index: BTreeMap::new(), pointers: BTreeMap::new() };
    for (o, mut a) in body {
        for k in 0..a.len() {
            if names_id(o, &a, k) {
                a[k] = s.find(a[k]);
            }
        }
        if let (Some(&t), Some(&id)) = (a.first(), a.get(1)) {
            if s.l.tys.contains_key(&t) {
                s.ty_of.insert(id, t);
            }
        }
        s.inst(o, a)?;
    }
    let mut out = core::mem::take(&mut s.out);
    while let Some(o) = s.split_variable(&mut out)? {
        out = o;
    }
    *next = s.next;
    Ok(out)
}

impl Expand<'_> {
    fn find(&self, mut id: u32) -> u32 {
        while let Some(&n) = self.same.get(&id) {
            id = n;
        }
        id
    }

    fn fresh(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn type_of(&self, id: u32) -> Result<u32, Error> {
        self.ty_of.get(&id).or_else(|| self.l.id_ty.get(&id)).copied().ok_or(Error::BadId(id))
    }

    /// The constant `k`, as an index.
    fn index(&mut self, k: u32) -> u32 {
        if let Some(&id) = self.index.get(&k) {
            return id;
        }
        let id = self.fresh();
        self.l.consts.insert(id, k);
        self.index.insert(k, id);
        id
    }

    fn pointer(&mut self, class: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.pointers.get(&(class, pointee)) {
            return id;
        }
        let id = self.fresh();
        self.l.tys.insert(id, Ty::Ptr { pointee, class });
        self.pointers.insert((class, pointee), id);
        id
    }

    /// `o` with a fresh result of type `ty`.
    fn emit(&mut self, o: u16, ty: u32, rest: &[u32]) -> u32 {
        let id = self.fresh();
        self.emit_to(o, ty, id, rest);
        id
    }

    fn emit_to(&mut self, o: u16, ty: u32, id: u32, rest: &[u32]) {
        let mut a = vec![ty, id];
        a.extend_from_slice(rest);
        self.ty_of.insert(id, ty);
        self.out.push((o, a));
    }

    /// The parts of value `id`.
    fn made(&mut self, id: u32) -> Result<Vec<u32>, Error> {
        if let Some(p) = self.made.get(&id) {
            return Ok(p.clone());
        }
        self.l.cconsts.get(&id).cloned().ok_or(Error::Shape("a whole struct, array or matrix from this operation"))
    }

    /// [`Self::made`], or a vector's components.
    fn comps(&mut self, id: u32) -> Result<Vec<u32>, Error> {
        let ty = self.type_of(id)?;
        if self.l.parts(ty).is_some() || self.l.cconsts.contains_key(&id) {
            return self.made(id);
        }
        let (elem, n) = self.shape(ty)?;
        Ok((0..n).map(|k| self.comp(elem, id, k)).collect())
    }

    fn make(&mut self, ty: u32, id: u32, parts: Vec<u32>) {
        self.ty_of.insert(id, ty);
        self.made.insert(id, parts);
    }

    fn load(&mut self, ty: u32, id: u32, ptr: u32, more: &[u32], budget: &mut usize) -> Result<(), Error> {
        let Some(parts) = self.l.parts(ty) else {
            let mut a = vec![ptr];
            a.extend_from_slice(more);
            self.emit_to(op::LOAD, ty, id, &a);
            return Ok(());
        };
        let class = self.class_of(ptr)?;
        let mut ids = Vec::new();
        for (k, t) in parts.into_iter().enumerate() {
            *budget = budget.checked_sub(1).ok_or(Error::Shape("a struct or array too large to copy whole"))?;
            let at = self.part(class, t, ptr, k as u32);
            let v = self.fresh();
            self.load(t, v, at, more, budget)?;
            ids.push(v);
        }
        self.make(ty, id, ids);
        Ok(())
    }

    /// Where part `k`, of type `ty`, of what `ptr` points at is.
    fn part(&mut self, class: u32, ty: u32, ptr: u32, k: u32) -> u32 {
        let (p, k) = (self.pointer(class, ty), self.index(k));
        self.emit(op::ACCESS_CHAIN, p, &[ptr, k])
    }

    fn class_of(&self, ptr: u32) -> Result<u32, Error> {
        if let Some(v) = self.l.vars.get(&ptr) {
            return Ok(v.1);
        }
        match self.l.tys.get(&self.type_of(ptr)?) {
            Some(Ty::Ptr { class, .. }) => Ok(*class),
            _ => Err(Error::Shape("pointer type")),
        }
    }

    /// The type `ptr` points at. (A value copied from memory laid out differently may
    /// still go by the other type.)
    fn pointee(&self, ptr: u32) -> Result<u32, Error> {
        match self.ty_of.get(&ptr).and_then(|t| self.l.tys.get(t)) {
            Some(Ty::Ptr { pointee, .. }) => Ok(*pointee),
            _ => self.l.pointee(ptr),
        }
    }

    fn store(&mut self, ty: u32, ptr: u32, v: u32, more: &[u32], budget: &mut usize) -> Result<(), Error> {
        let Some(parts) = self.l.parts(ty) else {
            let mut a = vec![ptr, v];
            a.extend_from_slice(more);
            self.out.push((op::STORE, a));
            return Ok(());
        };
        let (class, from) = (self.class_of(ptr)?, self.made(v)?);
        for (k, (t, v)) in parts.into_iter().zip(from).enumerate() {
            *budget = budget.checked_sub(1).ok_or(Error::Shape("a struct or array too large to copy whole"))?;
            let at = self.part(class, t, ptr, k as u32);
            self.store(t, at, v, more, budget)?;
        }
        Ok(())
    }

    /// Applies `o` to every part of values of type `ty`.
    fn each(&mut self, o: u16, ty: u32, id: u32, args: &[u32], whole: usize) -> Result<(), Error> {
        let Some(parts) = self.l.parts(ty) else {
            self.emit_to(o, ty, id, args);
            return Ok(());
        };
        let from = args[whole..].iter().map(|&x| self.comps(x)).collect::<Result<Vec<_>, _>>()?;
        let mut ids = Vec::new();
        for (k, t) in parts.into_iter().enumerate() {
            let mut a = args[..whole].to_vec();
            for f in &from {
                a.push(*f.get(k).ok_or(Error::Truncated)?);
            }
            let v = self.fresh();
            self.each(o, t, v, &a, whole)?;
            ids.push(v);
        }
        self.make(ty, id, ids);
        Ok(())
    }

    /// The vector type of `n` of `elem`.
    fn vector(&mut self, elem: u32, n: u32) -> u32 {
        let found = self.l.tys.iter().find(|(id, t)| matches!(t, Ty::Vector { n: m } if *m == n) && self.l.elem_ty.get(id) == Some(&elem)).map(|(&id, _)| id);
        found.unwrap_or_else(|| {
            let id = self.fresh();
            self.l.tys.insert(id, Ty::Vector { n });
            self.l.elem_ty.insert(id, elem);
            id
        })
    }

    /// A vector type's element type and size.
    fn shape(&self, ty: u32) -> Result<(u32, u32), Error> {
        match (self.l.tys.get(&ty), self.l.elem_ty.get(&ty)) {
            (Some(Ty::Vector { n }), Some(&e)) => Ok((e, *n)),
            _ => Err(Error::Shape("matrix column type")),
        }
    }

    fn comp(&mut self, elem: u32, v: u32, k: u32) -> u32 {
        self.emit(op::COMPOSITE_EXTRACT, elem, &[v, k])
    }

    /// Row `k` of the matrix with these columns.
    fn row(&mut self, elem: u32, cols: &[u32], k: u32) -> u32 {
        let c: Vec<u32> = cols.iter().map(|&c| self.comp(elem, c, k)).collect();
        let ty = self.vector(elem, c.len() as u32);
        self.emit(op::COMPOSITE_CONSTRUCT, ty, &c)
    }

    /// cols * v, into `id`.
    fn times(&mut self, ty: u32, id: u32, cols: &[u32], v: u32) -> Result<(), Error> {
        let (elem, _) = self.shape(ty)?;
        let mut sum = None;
        for (k, &c) in cols.iter().enumerate() {
            let x = self.comp(elem, v, k as u32);
            let p = self.emit(op::VECTOR_TIMES_SCALAR, ty, &[c, x]);
            sum = Some(match sum {
                None => p,
                Some(s) if k + 1 == cols.len() => {
                    self.emit_to(op::F_ADD, ty, id, &[s, p]);
                    return Ok(());
                }
                Some(s) => self.emit(op::F_ADD, ty, &[s, p]),
            });
        }
        Err(Error::Shape("matrix of one column"))
    }

    /// The determinant of the minor of `m[col][row]` that these rows and columns make.
    fn minor(&mut self, f: u32, m: &[Vec<u32>], cols: &[usize], rows: &[usize]) -> u32 {
        if let ([c], [r]) = (cols, rows) {
            return m[*c][*r];
        }
        let mut sum = None;
        for (k, &r) in rows.iter().enumerate() {
            let rest: Vec<usize> = rows.iter().copied().filter(|&x| x != r).collect();
            let d = self.minor(f, m, &cols[1..], &rest);
            let p = self.emit(op::F_MUL, f, &[m[cols[0]][r], d]);
            sum = Some(match sum {
                None => p,
                Some(s) => self.emit(if k % 2 == 1 { op::F_SUB } else { op::F_ADD }, f, &[s, p]),
            });
        }
        sum.unwrap_or(0)
    }

    /// The scalars of a square matrix, by column.
    fn scalars(&mut self, m: u32) -> Result<(u32, Vec<Vec<u32>>), Error> {
        let cols = self.made(m)?;
        let ty = self.type_of(cols[0])?;
        let (elem, n) = self.shape(ty)?;
        Ok((elem, cols.iter().map(|&c| (0..n).map(|k| self.comp(elem, c, k)).collect()).collect()))
    }

    fn inst(&mut self, o: u16, a: Vec<u32>) -> Result<(), Error> {
        let arg = |k: usize| a.get(k).copied().ok_or(Error::Truncated);
        let mut budget = MAX_PARTS;
        let whole = a.first().is_some_and(|&t| self.l.parts(t).is_some());
        match o {
            op::LOAD if whole => return self.load(arg(0)?, arg(1)?, arg(2)?, &[], &mut budget),
            op::STORE => {
                let v = arg(1)?;
                let ty = self.type_of(v).ok().filter(|&t| self.l.parts(t).is_some());
                if let Some(ty) = ty {
                    // Arrays of constants go to local memory word by word.
                    if self.l.splits(ty) || self.made.contains_key(&v) {
                        let ty = self.pointee(arg(0)?)?;
                        return self.store(ty, arg(0)?, v, &[], &mut budget);
                    }
                }
            }
            op::VARIABLE if a.len() > 3 => {
                let (ty, id, class, from) = (arg(0)?, arg(1)?, arg(2)?, arg(3)?);
                self.out.push((o, vec![ty, id, class]));
                return self.inst(op::STORE, vec![id, from]);
            }
            op::COMPOSITE_CONSTRUCT if whole => {
                let mut parts = Vec::new();
                for &x in &a[2..] {
                    // Vectors of conditions join into longer ones.
                    if matches!(self.l.tys.get(&a[0]), Some(Ty::Vector { .. })) && self.made.contains_key(&x) {
                        parts.extend(self.made(x)?);
                    } else {
                        parts.push(x);
                    }
                }
                self.make(arg(0)?, arg(1)?, parts);
                return Ok(());
            }
            op::UNDEF if whole => return self.each(o, arg(0)?, arg(1)?, &[], 0),
            op::COPY_OBJECT | op::COPY_LOGICAL => {
                self.same.insert(arg(1)?, arg(2)?);
                return Ok(());
            }
            op::SELECT if self.type_of(arg(2)?).is_ok_and(|t| self.l.parts(t).is_some()) => {
                let (c, x, y) = (self.comps(arg(2)?)?, self.comps(arg(3)?)?, self.comps(arg(4)?)?);
                let elem = self.type_of(x[0])?;
                let v: Vec<u32> = (0..c.len()).map(|k| self.emit(o, elem, &[c[k], x[k], y[k]])).collect();
                return self.inst(op::COMPOSITE_CONSTRUCT, [&a[..2], &v].concat());
            }
            op::SELECT if whole => return self.each(o, arg(0)?, arg(1)?, &a[2..], 1),
            op::VECTOR_SHUFFLE if whole => {
                let all = [self.comps(arg(2)?)?, self.comps(arg(3)?)?].concat();
                let v = a[4..].iter().map(|&k| all.get(k as usize).copied().unwrap_or(all[0])).collect();
                self.make(arg(0)?, arg(1)?, v);
                return Ok(());
            }
            op::ANY | op::ALL => {
                let c = self.comps(arg(2)?)?;
                let join = if o == op::ANY { op::LOGICAL_OR } else { op::LOGICAL_AND };
                let mut all = c[0];
                for &x in &c[1..] {
                    all = self.emit(join, a[0], &[all, x]);
                }
                self.same.insert(arg(1)?, all);
                return Ok(());
            }
            // Comparisons and logic on vectors.
            op::IS_NAN | op::IS_INF | op::LOGICAL_EQUAL..=op::LOGICAL_NOT | op::I_EQUAL..=op::F_UNORD_GREATER_THAN_EQUAL if whole => {
                return self.each(o, arg(0)?, arg(1)?, &a[2..], 0);
            }
            op::COMPOSITE_EXTRACT => {
                let (mut from, mut at) = (arg(2)?, 3);
                while at < a.len() && (self.made.contains_key(&from) || self.l.cconsts.contains_key(&from)) {
                    from = *self.made(from)?.get(a[at] as usize).ok_or(Error::Shape("part of a composite"))?;
                    from = self.find(from);
                    at += 1;
                }
                if at == a.len() {
                    self.same.insert(arg(1)?, from);
                    return Ok(());
                }
                if at > 3 {
                    self.emit_to(o, arg(0)?, arg(1)?, &[from, a[at]]);
                    return Ok(());
                }
            }
            op::COMPOSITE_INSERT if whole => return self.insert(arg(0)?, arg(1)?, arg(2)?, arg(3)?, &a[4..]),
            op::MATRIX_TIMES_VECTOR => {
                let cols = self.made(arg(2)?)?;
                return self.times(arg(0)?, arg(1)?, &cols, arg(3)?);
            }
            op::MATRIX_TIMES_MATRIX => {
                let (x, y) = (self.made(arg(2)?)?, self.made(arg(3)?)?);
                let ty = self.l.parts(arg(0)?).ok_or(Error::Shape("matrix type"))?[0];
                let mut cols = Vec::new();
                for c in y {
                    let id = self.fresh();
                    self.times(ty, id, &x, c)?;
                    cols.push(id);
                }
                self.make(arg(0)?, arg(1)?, cols);
                return Ok(());
            }
            op::MATRIX_TIMES_SCALAR => {
                let ty = self.l.parts(arg(0)?).ok_or(Error::Shape("matrix type"))?[0];
                let cols = self.made(arg(2)?)?;
                let cols = cols.iter().map(|&c| self.emit(op::VECTOR_TIMES_SCALAR, ty, &[c, a[3]])).collect();
                self.make(arg(0)?, arg(1)?, cols);
                return Ok(());
            }
            op::VECTOR_TIMES_MATRIX => {
                let (elem, _) = self.shape(arg(0)?)?;
                let cols = self.made(arg(3)?)?;
                let dots: Vec<u32> = cols.iter().map(|&c| self.emit(op::DOT, elem, &[a[2], c])).collect();
                self.emit_to(op::COMPOSITE_CONSTRUCT, arg(0)?, arg(1)?, &dots);
                return Ok(());
            }
            op::OUTER_PRODUCT => {
                let parts = self.l.parts(arg(0)?).ok_or(Error::Shape("matrix type"))?;
                let (elem, _) = self.shape(parts[0])?;
                let mut cols = Vec::new();
                for k in 0..parts.len() as u32 {
                    let x = self.comp(elem, arg(3)?, k);
                    cols.push(self.emit(op::VECTOR_TIMES_SCALAR, parts[0], &[arg(2)?, x]));
                }
                self.make(arg(0)?, arg(1)?, cols);
                return Ok(());
            }
            op::TRANSPOSE => {
                let from = self.made(arg(2)?)?;
                let parts = self.l.parts(arg(0)?).ok_or(Error::Shape("matrix type"))?;
                let (elem, _) = self.shape(parts[0])?;
                let cols = (0..parts.len() as u32).map(|k| self.row(elem, &from, k)).collect();
                self.make(arg(0)?, arg(1)?, cols);
                return Ok(());
            }
            op::EXT_INST if a.get(3) == Some(&glsl::DETERMINANT) => {
                let (f, m) = self.scalars(arg(4)?)?;
                let all: Vec<usize> = (0..m.len()).collect();
                let d = self.minor(f, &m, &all, &all);
                self.same.insert(arg(1)?, d);
                return Ok(());
            }
            op::EXT_INST if a.get(3) == Some(&glsl::MATRIX_INVERSE) => {
                let (f, m) = self.scalars(arg(4)?)?;
                let n = m.len();
                let ty = self.l.parts(arg(0)?).ok_or(Error::Shape("matrix type"))?[0];
                // The cofactors; the first column's give the determinant.
                let but = |k: usize| (0..n).filter(|&x| x != k).collect::<Vec<usize>>();
                let mut cof = vec![vec![0; n]; n];
                for (c, line) in cof.iter_mut().enumerate() {
                    for (r, x) in line.iter_mut().enumerate() {
                        *x = self.minor(f, &m, &but(c), &but(r));
                        if (c + r) % 2 == 1 {
                            *x = self.emit(op::F_NEGATE, f, &[*x]);
                        }
                    }
                }
                let mut det = self.emit(op::F_MUL, f, &[m[0][0], cof[0][0]]);
                for r in 1..n {
                    let p = self.emit(op::F_MUL, f, &[m[0][r], cof[0][r]]);
                    det = self.emit(op::F_ADD, f, &[det, p]);
                }
                let one = self.fresh();
                self.l.consts.insert(one, 1f32.to_bits());
                self.ty_of.insert(one, f);
                self.l.id_ty.insert(one, f);
                let over = self.emit(op::F_DIV, f, &[one, det]);
                let mut cols = Vec::new();
                for r in 0..n {
                    let line: Vec<u32> = cof.iter().map(|c| c[r]).collect();
                    let v = self.emit(op::COMPOSITE_CONSTRUCT, ty, &line);
                    cols.push(self.emit(op::VECTOR_TIMES_SCALAR, ty, &[v, over]));
                }
                self.make(arg(0)?, arg(1)?, cols);
                return Ok(());
            }
            op::PHI if whole => return Err(Error::Shape("phi of a whole struct, array or matrix")),
            _ => {
                if let Some(v) = self.function(o, &a)? {
                    self.same.insert(arg(1)?, v);
                    return Ok(());
                }
            }
        }
        self.out.push((o, a));
        Ok(())
    }

    /// `v` as a constant of type `ty`, a scalar or in every component of a vector.
    fn constant(&mut self, ty: u32, v: u32) -> u32 {
        let id = self.fresh();
        let Ok((elem, n)) = self.shape(ty) else {
            self.l.consts.insert(id, v);
            self.l.id_ty.insert(id, ty);
            return id;
        };
        let k = self.constant(elem, v);
        self.emit_to(op::COMPOSITE_CONSTRUCT, ty, id, &vec![k; n as usize]);
        id
    }

    fn float(&mut self, ty: u32, v: f32) -> u32 {
        self.constant(ty, v.to_bits())
    }

    fn glsl(&mut self, f: u32, ty: u32, args: &[u32]) -> u32 {
        let set = self.l.glsl.unwrap_or(0);
        if let (true, Ok((elem, n))) = (scalar_only(f), self.shape(ty)) {
            let mut v = Vec::new();
            for k in 0..n {
                let mut a = vec![set, f];
                for &x in args {
                    a.push(self.comp(elem, x, k));
                }
                v.push(self.emit(op::EXT_INST, elem, &a));
            }
            return self.emit(op::COMPOSITE_CONSTRUCT, ty, &v);
        }
        self.emit(op::EXT_INST, ty, &[&[set, f], args].concat())
    }

    /// The condition type for `ty`'s comparisons.
    fn truth(&mut self, ty: u32) -> u32 {
        let found = self.l.tys.iter().find(|(_, t)| matches!(t, Ty::Bool)).map(|(&id, _)| id);
        let b = found.unwrap_or_else(|| {
            let id = self.fresh();
            self.l.tys.insert(id, Ty::Bool);
            id
        });
        match self.shape(ty) {
            Ok((_, n)) => self.vector(b, n),
            Err(_) => b,
        }
    }

    /// `if x (o) y { a } else { b }`, component by component.
    fn choose(&mut self, o: u16, ty: u32, [x, y, a, b]: [u32; 4]) -> Result<u32, Error> {
        let at = self.type_of(x)?;
        let (cond, c, id) = (self.truth(at), self.fresh(), self.fresh());
        self.inst(o, vec![cond, c, x, y])?;
        self.ty_of.insert(c, cond);
        self.inst(op::SELECT, vec![ty, id, c, a, b])?;
        self.ty_of.insert(id, ty);
        Ok(id)
    }

    fn int(&mut self, signed: bool, width: u32) -> u32 {
        let found = self.l.tys.iter().find(|(_, t)| matches!(t, Ty::Int { signed: s, width: w } if (*s, *w) == (signed, width))).map(|(&id, _)| id);
        found.unwrap_or_else(|| {
            let id = self.fresh();
            self.l.tys.insert(id, Ty::Int { signed, width });
            id
        })
    }

    /// atan(y / x) for y and x >= 0, times nothing: the polynomial Mesa uses (MIT), on
    /// the smaller over the larger.
    fn arc(&mut self, ty: u32, y: u32, x: u32) -> Result<u32, Error> {
        let (small, large) = (self.glsl(glsl::F_MIN, ty, &[y, x]), self.glsl(glsl::F_MAX, ty, &[y, x]));
        let q = self.emit(op::F_DIV, ty, &[small, large]);
        // 0 / 0 is 0 here, infinity over itself 1.
        let one = self.float(ty, 1.0);
        let q = self.choose(op::F_ORD_EQUAL, ty, [y, x, one, q])?;
        let zero = self.float(ty, 0.0);
        let q = self.choose(op::F_ORD_EQUAL, ty, [small, zero, zero, q])?;
        let s = self.emit(op::F_MUL, ty, &[q, q]);
        let mut p = self.float(ty, -0.012_132_321_317_3);
        for c in [0.053_681_378_4, -0.117_350_319_5, 0.193_892_497_7, -0.332_675_641_8, 0.999_979_312_8] {
            let c = self.float(ty, c);
            let m = self.emit(op::F_MUL, ty, &[p, s]);
            p = self.emit(op::F_ADD, ty, &[m, c]);
        }
        let r = self.emit(op::F_MUL, ty, &[p, q]);
        let quarter = self.float(ty, core::f32::consts::FRAC_PI_2);
        let far = self.emit(op::F_SUB, ty, &[quarter, r]);
        self.choose(op::F_ORD_GREATER_THAN, ty, [y, x, far, r])
    }

    /// `r` with the sign bit of `s`.
    fn sign_of(&mut self, ty: u32, r: u32, s: u32) -> u32 {
        let u = self.int(false, 32);
        let ut = match self.shape(ty) {
            Ok((_, n)) => self.vector(u, n),
            Err(_) => u,
        };
        let (r, s) = (self.emit(op::BITCAST, ut, &[r]), self.emit(op::BITCAST, ut, &[s]));
        let top = self.constant(ut, 1 << 31);
        let s = self.emit(op::BITWISE_AND, ut, &[s, top]);
        let r = self.emit(op::BITWISE_XOR, ut, &[r, s]);
        self.emit(op::BITCAST, ty, &[r])
    }

    /// atan2(y, x).
    fn atan2(&mut self, ty: u32, y: u32, x: u32) -> Result<u32, Error> {
        let (ay, ax) = (self.glsl(glsl::F_ABS, ty, &[y]), self.glsl(glsl::F_ABS, ty, &[x]));
        let r = self.arc(ty, ay, ax)?;
        let (pi, zero) = (self.float(ty, core::f32::consts::PI), self.float(ty, 0.0));
        let left = self.emit(op::F_SUB, ty, &[pi, r]);
        let r = self.choose(op::F_ORD_LESS_THAN, ty, [x, zero, left, r])?;
        Ok(self.sign_of(ty, r, y))
    }

    /// The value of `o` when it is one of the operations made of others.
    fn function(&mut self, o: u16, a: &[u32]) -> Result<Option<u32>, Error> {
        let arg = |k: usize| a.get(k).copied().ok_or(Error::Truncated);
        match o {
            op::F_MOD | op::F_REM => {
                let (ty, x, y) = (arg(0)?, arg(2)?, arg(3)?);
                let q = self.emit(op::F_DIV, ty, &[x, y]);
                let q = self.glsl(if o == op::F_MOD { glsl::FLOOR } else { glsl::TRUNC }, ty, &[q]);
                let p = self.emit(op::F_MUL, ty, &[y, q]);
                Ok(Some(self.emit(op::F_SUB, ty, &[x, p])))
            }
            op::I_ADD_CARRY | op::I_SUB_BORROW => {
                let (x, y) = (arg(2)?, arg(3)?);
                let ty = self.type_of(x)?;
                let (one, zero) = (self.constant(ty, 1), self.constant(ty, 0));
                let (r, over) = if o == op::I_ADD_CARRY {
                    let r = self.emit(op::I_ADD, ty, &[x, y]);
                    (r, self.choose(op::U_LESS_THAN, ty, [r, x, one, zero])?)
                } else {
                    (self.emit(op::I_SUB, ty, &[x, y]), self.choose(op::U_LESS_THAN, ty, [x, y, one, zero])?)
                };
                self.pair(a, ty, r, over)
            }
            op::U_MUL_EXTENDED | op::S_MUL_EXTENDED => {
                let ty = self.type_of(arg(2)?)?;
                let signed = o == op::S_MUL_EXTENDED;
                let (long, uint) = (self.int(signed, 64), self.int(false, 32));
                let widen = if signed { op::S_CONVERT } else { op::U_CONVERT };
                let vector = self.shape(ty).ok();
                let (x, y) = match vector {
                    Some(_) => (self.comps(a[2])?, self.comps(arg(3)?)?),
                    None => (vec![a[2]], vec![arg(3)?]),
                };
                let elem = vector.map_or(ty, |v| v.0);
                let by = self.constant(uint, 32);
                let (mut low, mut high) = (Vec::new(), Vec::new());
                for (x, y) in x.into_iter().zip(y) {
                    let (x, y) = (self.emit(widen, long, &[x]), self.emit(widen, long, &[y]));
                    let p = self.emit(op::I_MUL, long, &[x, y]);
                    low.push(self.emit(op::U_CONVERT, elem, &[p]));
                    let h = self.emit(op::SHIFT_RIGHT_LOGICAL, long, &[p, by]);
                    high.push(self.emit(op::U_CONVERT, elem, &[h]));
                }
                let (low, high) = match vector {
                    Some(_) => (self.emit(op::COMPOSITE_CONSTRUCT, ty, &low), self.emit(op::COMPOSITE_CONSTRUCT, ty, &high)),
                    None => (low[0], high[0]),
                };
                self.pair(a, ty, low, high)
            }
            op::BIT_FIELD_INSERT | op::BIT_FIELD_U_EXTRACT | op::BIT_FIELD_S_EXTRACT => {
                let (ty, base) = (arg(0)?, arg(2)?);
                let k = if o == op::BIT_FIELD_INSERT { 4 } else { 3 };
                let (mut at, mut count) = (arg(k)?, arg(k + 1)?);
                let small = self.type_of(count)?;
                let (full, none) = (self.constant(small, 32), self.constant(small, 0));
                if let Ok((_, n)) = self.shape(ty) {
                    let t = self.vector(small, n);
                    at = self.emit(op::COMPOSITE_CONSTRUCT, t, &vec![at; n as usize]);
                    let c = self.emit(op::COMPOSITE_CONSTRUCT, t, &vec![count; n as usize]);
                    if o == op::BIT_FIELD_S_EXTRACT {
                        let (w, z) = (self.constant(t, 32), self.constant(ty, 0));
                        let up = self.emit(op::I_SUB, t, &[w, c]);
                        let left = self.emit(op::I_SUB, t, &[up, at]);
                        let r = self.emit(op::SHIFT_LEFT_LOGICAL, ty, &[base, left]);
                        let r = self.emit(op::SHIFT_RIGHT_ARITHMETIC, ty, &[r, up]);
                        let zero = self.constant(t, 0);
                        return Ok(Some(self.choose(op::I_EQUAL, ty, [c, zero, z, r])?));
                    }
                    count = c;
                } else if o == op::BIT_FIELD_S_EXTRACT {
                    let z = self.constant(ty, 0);
                    let up = self.emit(op::I_SUB, small, &[full, count]);
                    let left = self.emit(op::I_SUB, small, &[up, at]);
                    let r = self.emit(op::SHIFT_LEFT_LOGICAL, ty, &[base, left]);
                    let r = self.emit(op::SHIFT_RIGHT_ARITHMETIC, ty, &[r, up]);
                    return Ok(Some(self.choose(op::I_EQUAL, ty, [count, none, z, r])?));
                }
                let t = self.type_of(count)?;
                let (one, ones, w) = (self.constant(ty, 1), self.constant(ty, u32::MAX), self.constant(t, 32));
                let m = self.emit(op::SHIFT_LEFT_LOGICAL, ty, &[one, count]);
                let m = self.emit(op::I_SUB, ty, &[m, one]);
                let mask = self.choose(op::I_EQUAL, ty, [count, w, ones, m])?;
                if o == op::BIT_FIELD_U_EXTRACT {
                    let r = self.emit(op::SHIFT_RIGHT_LOGICAL, ty, &[base, at]);
                    return Ok(Some(self.emit(op::BITWISE_AND, ty, &[r, mask])));
                }
                let v = self.emit(op::BITWISE_AND, ty, &[arg(3)?, mask]);
                let v = self.emit(op::SHIFT_LEFT_LOGICAL, ty, &[v, at]);
                let hole = self.emit(op::SHIFT_LEFT_LOGICAL, ty, &[mask, at]);
                let hole = self.emit(op::BITWISE_XOR, ty, &[hole, ones]);
                let rest = self.emit(op::BITWISE_AND, ty, &[base, hole]);
                Ok(Some(self.emit(op::BITWISE_OR, ty, &[rest, v])))
            }
            op::EXT_INST if self.l.glsl == a.get(2).copied() => self.glsl_function(arg(3)?, a),
            _ => Ok(None),
        }
    }

    /// A struct of two results of type `ty`.
    fn pair(&mut self, a: &[u32], _ty: u32, x: u32, y: u32) -> Result<Option<u32>, Error> {
        let id = self.fresh();
        self.make(a[0], id, vec![x, y]);
        Ok(Some(id))
    }

    fn glsl_function(&mut self, f: u32, a: &[u32]) -> Result<Option<u32>, Error> {
        let arg = |k: usize| a.get(4 + k).copied().ok_or(Error::Truncated);
        if scalar_only(f) && self.shape(a[0]).is_ok() {
            return Ok(Some(self.glsl(f, a[0], &a[4..])));
        }
        if !known(f) {
            return Ok(None);
        }
        let (ty, x) = (a[0], arg(0)?);
        let xt = self.type_of(x)?;
        let r = match f {
            glsl::F_SIGN | glsl::S_SIGN => {
                let float = f == glsl::F_SIGN;
                let (one, less, zero) = match float {
                    true => (self.float(ty, 1.0), self.float(ty, -1.0), self.float(ty, 0.0)),
                    false => (self.constant(ty, 1), self.constant(ty, u32::MAX), self.constant(ty, 0)),
                };
                let (gt, lt) = if float { (op::F_ORD_GREATER_THAN, op::F_ORD_LESS_THAN) } else { (op::S_GREATER_THAN, op::S_LESS_THAN) };
                let r = self.choose(lt, ty, [x, zero, less, zero])?;
                self.choose(gt, ty, [x, zero, one, r])?
            }
            glsl::RADIANS | glsl::DEGREES => {
                let k = self.float(ty, if f == glsl::RADIANS { core::f32::consts::PI / 180.0 } else { 180.0 / core::f32::consts::PI });
                self.emit(op::F_MUL, ty, &[x, k])
            }
            glsl::TAN => {
                let (s, c) = (self.glsl(glsl::SIN, ty, &[x]), self.glsl(glsl::COS, ty, &[x]));
                self.emit(op::F_DIV, ty, &[s, c])
            }
            glsl::ASIN | glsl::ACOS => {
                let one = self.float(ty, 1.0);
                // (1 - x) (1 + x) keeps the bits near the ends.
                let (m, p) = (self.emit(op::F_SUB, ty, &[one, x]), self.emit(op::F_ADD, ty, &[one, x]));
                let s = self.emit(op::F_MUL, ty, &[m, p]);
                let c = self.glsl(glsl::SQRT, ty, &[s]);
                if f == glsl::ASIN { self.atan2(ty, x, c)? } else { self.atan2(ty, c, x)? }
            }
            glsl::ATAN => {
                let (ax, one) = (self.glsl(glsl::F_ABS, ty, &[x]), self.float(ty, 1.0));
                let r = self.arc(ty, ax, one)?;
                self.sign_of(ty, r, x)
            }
            glsl::ATAN2 => self.atan2(ty, x, arg(1)?)?,
            glsl::SINH | glsl::COSH => {
                let n = self.emit(op::F_NEGATE, ty, &[x]);
                let (e, i, half) = (self.glsl(glsl::EXP, ty, &[x]), self.glsl(glsl::EXP, ty, &[n]), self.float(ty, 0.5));
                let s = self.emit(if f == glsl::SINH { op::F_SUB } else { op::F_ADD }, ty, &[e, i]);
                self.emit(op::F_MUL, ty, &[s, half])
            }
            // log(|x| + sqrt(x^2 +- 1)).
            glsl::ASINH | glsl::ACOSH => {
                let ax = self.glsl(glsl::F_ABS, ty, &[x]);
                let (s, one) = (self.emit(op::F_MUL, ty, &[x, x]), self.float(ty, 1.0));
                let s = self.emit(if f == glsl::ASINH { op::F_ADD } else { op::F_SUB }, ty, &[s, one]);
                let s = self.glsl(glsl::SQRT, ty, &[s]);
                let s = self.emit(op::F_ADD, ty, &[ax, s]);
                let r = self.glsl(glsl::LOG, ty, &[s]);
                if f == glsl::ASINH { self.sign_of(ty, r, x) } else { r }
            }
            glsl::ATANH => {
                let (one, half) = (self.float(ty, 1.0), self.float(ty, 0.5));
                let (p, m) = (self.emit(op::F_ADD, ty, &[one, x]), self.emit(op::F_SUB, ty, &[one, x]));
                let q = self.emit(op::F_DIV, ty, &[p, m]);
                let r = self.glsl(glsl::LOG, ty, &[q]);
                self.emit(op::F_MUL, ty, &[r, half])
            }
            glsl::MODF | glsl::MODF_STRUCT => {
                let t = self.glsl(glsl::TRUNC, xt, &[x]);
                let r = self.emit(op::F_SUB, xt, &[x, t]);
                if f == glsl::MODF_STRUCT {
                    return self.pair(a, xt, r, t);
                }
                self.out.push((op::STORE, vec![arg(1)?, t]));
                r
            }
            glsl::STEP => {
                let (one, zero) = (self.float(ty, 1.0), self.float(ty, 0.0));
                self.choose(op::F_ORD_LESS_THAN, ty, [arg(1)?, x, zero, one])?
            }
            glsl::SMOOTH_STEP => {
                let (span, up) = (self.emit(op::F_SUB, ty, &[arg(1)?, x]), self.emit(op::F_SUB, ty, &[arg(2)?, x]));
                let t = self.emit(op::F_DIV, ty, &[up, span]);
                let (zero, one, two, three) = (self.float(ty, 0.0), self.float(ty, 1.0), self.float(ty, 2.0), self.float(ty, 3.0));
                let t = self.glsl(glsl::F_CLAMP, ty, &[t, zero, one]);
                let s = self.emit(op::F_MUL, ty, &[t, t]);
                let k = self.emit(op::F_MUL, ty, &[two, t]);
                let k = self.emit(op::F_SUB, ty, &[three, k]);
                self.emit(op::F_MUL, ty, &[s, k])
            }
            glsl::FMA => {
                let Ok((elem, _)) = self.shape(ty) else { return Ok(None) };
                let (x, y, z) = (self.comps(x)?, self.comps(arg(1)?)?, self.comps(arg(2)?)?);
                let set = a[2];
                let v: Vec<u32> = (0..x.len()).map(|k| self.emit(op::EXT_INST, elem, &[set, glsl::FMA, x[k], y[k], z[k]])).collect();
                self.emit(op::COMPOSITE_CONSTRUCT, ty, &v)
            }
            // In two steps, so the ends of the range are reached.
            glsl::LDEXP => {
                let n = arg(1)?;
                let t = self.type_of(n)?;
                let (one, bias, at) = (self.constant(t, 1), self.constant(t, 127), self.constant(t, 23));
                let (low, high) = (self.constant(t, -252i32 as u32), self.constant(t, 254));
                let n = self.glsl(glsl::S_CLAMP, t, &[n, low, high]);
                let h = self.emit(op::SHIFT_RIGHT_ARITHMETIC, t, &[n, one]);
                let rest = self.emit(op::I_SUB, t, &[n, h]);
                let mut r = x;
                for n in [h, rest] {
                    let e = self.emit(op::I_ADD, t, &[n, bias]);
                    let e = self.emit(op::SHIFT_LEFT_LOGICAL, t, &[e, at]);
                    let e = self.emit(op::BITCAST, ty, &[e]);
                    r = self.emit(op::F_MUL, ty, &[r, e]);
                }
                r
            }
            glsl::PACK_SNORM_4X8 | glsl::PACK_UNORM_4X8 | glsl::PACK_SNORM_2X16 | glsl::PACK_UNORM_2X16 => {
                let signed = matches!(f, glsl::PACK_SNORM_4X8 | glsl::PACK_SNORM_2X16);
                let bits = if matches!(f, glsl::PACK_SNORM_4X8 | glsl::PACK_UNORM_4X8) { 8 } else { 16 };
                let top = (1u32 << (bits - signed as u32)) - 1;
                let (low, one, k) = (self.float(xt, -(signed as u32 as f32)), self.float(xt, 1.0), self.float(xt, top as f32));
                let v = self.glsl(glsl::F_CLAMP, xt, &[x, low, one]);
                let v = self.emit(op::F_MUL, xt, &[v, k]);
                let v = self.glsl(glsl::ROUND_EVEN, xt, &[v]);
                let int = self.int(signed, 32);
                let (elem, n) = self.shape(xt)?;
                let mask = self.constant(ty, (1 << bits) - 1);
                let mut all = None;
                for c in 0..n {
                    let c0 = self.comp(elem, v, c);
                    let i = self.emit(if signed { op::CONVERT_F_TO_S } else { op::CONVERT_F_TO_U }, int, &[c0]);
                    let i = self.emit(op::BITCAST, ty, &[i]);
                    let i = self.emit(op::BITWISE_AND, ty, &[i, mask]);
                    let by = self.constant(ty, c * bits);
                    let i = self.emit(op::SHIFT_LEFT_LOGICAL, ty, &[i, by]);
                    all = Some(all.map_or(i, |r| self.emit(op::BITWISE_OR, ty, &[r, i])));
                }
                all.ok_or(Error::Truncated)?
            }
            glsl::UNPACK_SNORM_4X8 | glsl::UNPACK_UNORM_4X8 | glsl::UNPACK_SNORM_2X16 | glsl::UNPACK_UNORM_2X16 => {
                let signed = matches!(f, glsl::UNPACK_SNORM_4X8 | glsl::UNPACK_SNORM_2X16);
                let bits = if matches!(f, glsl::UNPACK_SNORM_4X8 | glsl::UNPACK_UNORM_4X8) { 8 } else { 16 };
                let int = self.int(signed, 32);
                let (elem, n) = self.shape(ty)?;
                let i = self.emit(op::BITCAST, int, &[x]);
                let down = self.constant(xt, 32 - bits);
                let mut v = Vec::new();
                for c in 0..n {
                    let up = self.constant(xt, 32 - bits - c * bits);
                    let i = self.emit(op::SHIFT_LEFT_LOGICAL, int, &[i, up]);
                    let i = self.emit(if signed { op::SHIFT_RIGHT_ARITHMETIC } else { op::SHIFT_RIGHT_LOGICAL }, int, &[i, down]);
                    v.push(self.emit(if signed { op::CONVERT_S_TO_F } else { op::CONVERT_U_TO_F }, elem, &[i]));
                }
                let v = self.emit(op::COMPOSITE_CONSTRUCT, ty, &v);
                let k = self.float(ty, ((1u32 << (bits - signed as u32)) - 1) as f32);
                let v = self.emit(op::F_DIV, ty, &[v, k]);
                if signed {
                    let low = self.float(ty, -1.0);
                    self.glsl(glsl::F_MAX, ty, &[v, low])
                } else {
                    v
                }
            }
            glsl::LENGTH => self.length(ty, xt, x),
            glsl::DISTANCE => {
                let d = self.emit(op::F_SUB, xt, &[x, arg(1)?]);
                self.length(ty, xt, d)
            }
            glsl::CROSS => {
                let y = arg(1)?;
                let turn = |s: &mut Self, v: u32, by: [u32; 3]| s.emit(op::VECTOR_SHUFFLE, ty, &[v, v, by[0], by[1], by[2]]);
                let (x1, y1) = (turn(self, x, [1, 2, 0]), turn(self, y, [2, 0, 1]));
                let (x2, y2) = (turn(self, x, [2, 0, 1]), turn(self, y, [1, 2, 0]));
                let (p, q) = (self.emit(op::F_MUL, ty, &[x1, y1]), self.emit(op::F_MUL, ty, &[x2, y2]));
                self.emit(op::F_SUB, ty, &[p, q])
            }
            glsl::NORMALIZE => match self.shape(ty) {
                Ok((elem, _)) => {
                    let d = self.emit(op::DOT, elem, &[x, x]);
                    let k = self.glsl(glsl::INVERSE_SQRT, elem, &[d]);
                    self.emit(op::VECTOR_TIMES_SCALAR, ty, &[x, k])
                }
                Err(_) => self.glsl_function(glsl::F_SIGN, a)?.ok_or(Error::Truncated)?,
            },
            glsl::FACE_FORWARD => {
                let (i, r) = (arg(1)?, arg(2)?);
                let (elem, d) = self.dot(ty, r, i);
                let n = self.emit(op::F_NEGATE, ty, &[x]);
                let zero = self.float(elem, 0.0);
                self.choose(op::F_ORD_LESS_THAN, ty, [d, zero, x, n])?
            }
            glsl::REFLECT => {
                let n = arg(1)?;
                let (elem, d) = self.dot(ty, n, x);
                let d = self.emit(op::F_ADD, elem, &[d, d]);
                let p = self.scale(ty, n, d);
                self.emit(op::F_SUB, ty, &[x, p])
            }
            glsl::REFRACT => {
                let (n, eta) = (arg(1)?, arg(2)?);
                let (e, d) = self.dot(ty, n, x);
                let (one, zero, none) = (self.float(e, 1.0), self.float(e, 0.0), self.float(ty, 0.0));
                // k = 1 - eta^2 (1 - d^2)
                let s = self.emit(op::F_MUL, e, &[d, d]);
                let s = self.emit(op::F_SUB, e, &[one, s]);
                let q = self.emit(op::F_MUL, e, &[eta, eta]);
                let s = self.emit(op::F_MUL, e, &[q, s]);
                let k = self.emit(op::F_SUB, e, &[one, s]);
                let r = self.glsl(glsl::SQRT, e, &[k]);
                let m = self.emit(op::F_MUL, e, &[eta, d]);
                let m = self.emit(op::F_ADD, e, &[m, r]);
                let (p, m) = (self.scale(ty, x, eta), self.scale(ty, n, m));
                let r = self.emit(op::F_SUB, ty, &[p, m]);
                self.choose(op::F_ORD_LESS_THAN, ty, [k, zero, none, r])?
            }
            glsl::N_MIN => self.glsl(glsl::F_MIN, ty, &a[4..]),
            glsl::N_MAX => self.glsl(glsl::F_MAX, ty, &a[4..]),
            glsl::N_CLAMP => self.glsl(glsl::F_CLAMP, ty, &a[4..]),
            _ => return Ok(None),
        };
        Ok(Some(r))
    }

    /// The dot product of two vectors (or scalars) and its type.
    fn dot(&mut self, ty: u32, x: u32, y: u32) -> (u32, u32) {
        match self.shape(ty) {
            Ok((e, _)) => (e, self.emit(op::DOT, e, &[x, y])),
            Err(_) => (ty, self.emit(op::F_MUL, ty, &[x, y])),
        }
    }

    fn scale(&mut self, ty: u32, v: u32, k: u32) -> u32 {
        let o = if self.shape(ty).is_ok() { op::VECTOR_TIMES_SCALAR } else { op::F_MUL };
        self.emit(o, ty, &[v, k])
    }

    fn length(&mut self, ty: u32, xt: u32, x: u32) -> u32 {
        if self.shape(xt).is_err() {
            return self.glsl(glsl::F_ABS, ty, &[x]);
        }
        let d = self.emit(op::DOT, ty, &[x, x]);
        self.glsl(glsl::SQRT, ty, &[d])
    }

    fn insert(&mut self, ty: u32, id: u32, v: u32, into: u32, at: &[u32]) -> Result<(), Error> {
        let Some((&k, rest)) = at.split_first() else {
            self.same.insert(id, v);
            return Ok(());
        };
        if self.l.parts(ty).is_none() {
            self.emit_to(op::COMPOSITE_INSERT, ty, id, &[v, into, k]);
            return Ok(());
        }
        let mut parts = self.made(into)?;
        let old = *parts.get(k as usize).ok_or(Error::Shape("part of a composite"))?;
        let t = self.l.parts(ty).and_then(|p| p.get(k as usize).copied()).ok_or(Error::Truncated)?;
        let new = self.fresh();
        self.insert(t, new, v, old, rest)?;
        parts[k as usize] = self.find(new);
        self.make(ty, id, parts);
        Ok(())
    }

    /// Replaces one local variable of struct or matrix type by a variable per part, if
    /// there is one that is only reached by constant indices.
    fn split_variable(&mut self, body: &mut Vec<Inst>) -> Result<Option<Vec<Inst>>, Error> {
        let constant = |s: &Self, id: u32| s.l.consts.contains_key(&id);
        let pick = body.iter().find_map(|(o, a)| {
            if *o != op::VARIABLE {
                return None;
            }
            let Some(Ty::Ptr { pointee, .. }) = self.l.tys.get(&a[0]) else { return None };
            if !self.l.splits(*pointee) {
                return None;
            }
            let fine = body.iter().all(|(o, b)| match *o {
                op::VARIABLE => true,
                op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN if b[2] == a[1] => b.get(3).is_some_and(|&k| constant(self, k)),
                o => !(0..b.len()).any(|k| b[k] == a[1] && names_id(o, b, k)),
            });
            fine.then_some((a[1], *pointee))
        });
        let Some((var, ty)) = pick else { return Ok(None) };
        let parts = self.l.parts(ty).ok_or(Error::Shape("local variable of this type"))?;
        let vars: Vec<(u32, u32)> = parts.iter().map(|&t| (self.pointer(storage::FUNCTION, t), self.fresh())).collect();
        let mut out: Vec<Inst> = Vec::with_capacity(body.len() + vars.len());
        let mut same = BTreeMap::new();
        for (o, mut a) in core::mem::take(body) {
            for k in 0..a.len() {
                if names_id(o, &a, k) {
                    a[k] = same.get(&a[k]).copied().unwrap_or(a[k]);
                }
            }
            match o {
                op::VARIABLE if a[1] == var => out.extend(vars.iter().map(|&(t, v)| (o, vec![t, v, storage::FUNCTION]))),
                op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN if a[2] == var => {
                    let k = self.l.consts[&a[3]] as usize;
                    let part = vars.get(k).ok_or(Error::Shape("part of a composite"))?.1;
                    if a.len() == 4 {
                        same.insert(a[1], part);
                    } else {
                        a[2] = part;
                        a.remove(3);
                        out.push((o, a));
                    }
                }
                _ => out.push((o, a)),
            }
        }
        Ok(Some(out))
    }
}
