// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests and release micro-benchmarks for `sex_js::es2024_parser`.

use core::hint::black_box;
use sex_js::es2024_parser::{
    ArrayElement, ArrowBody, AssignOp, AssignTarget, BigIntLit, BinaryOp, BindingInfo, BindingKind,
    CallArg, CapturedVar, CatchClause, ClassDecl, ClassMember, Es2024Parser, ExportDecl,
    ExportSpecifier, Expr, FieldDef, ForEachLeft, ForInit, FuncDecl, ImportDecl, ImportSpecifier,
    LogicalOp, MemberProp, MethodDef, MethodKind, ObjectPatProp, ObjectProp, Param, ParseError,
    Pattern, Program, PropertyKey, Scope, ScopeAnalyzer, ScopeError, ScopeKind, ScopeTree,
    SourceType, Span, Stmt, SwitchCase, TemplatePart, UnaryOp, UpdateOp, VarDeclarator, VarKind,
    MAX_PARSE_DEPTH,
};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Deterministic FNV-1a structural digest covering every AST / Span / Scope field
// ---------------------------------------------------------------------------

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn fnv_u8(h: u64, v: u8) -> u64 {
    fnv_bytes(h, &[v])
}

fn fnv_usize(h: u64, v: usize) -> u64 {
    fnv_bytes(h, &(v as u64).to_le_bytes())
}

fn fnv_str(h: u64, s: &str) -> u64 {
    let h = fnv_usize(h, s.len());
    fnv_bytes(h, s.as_bytes())
}

fn fnv_f64(h: u64, v: f64) -> u64 {
    let bits = if v.is_nan() {
        0x7ff8_0000_0000_0000u64
    } else {
        v.to_bits()
    };
    fnv_bytes(h, &bits.to_le_bytes())
}

fn hash_span(mut h: u64, s: Span) -> u64 {
    h = fnv_usize(h, s.start);
    h = fnv_usize(h, s.end);
    h = fnv_usize(h, s.line);
    fnv_usize(h, s.col)
}

fn hash_program(prog: &Program) -> u64 {
    let mut h = FNV_OFFSET;
    h = fnv_u8(h, prog.strict as u8);
    h = fnv_u8(
        h,
        match prog.source_type {
            SourceType::Script => 0,
            SourceType::Module => 1,
        },
    );
    h = fnv_usize(h, prog.body.len());
    for stmt in &prog.body {
        h = hash_stmt(h, stmt);
    }
    h
}

fn hash_var_kind(h: u64, k: VarKind) -> u64 {
    fnv_u8(
        h,
        match k {
            VarKind::Var => 0,
            VarKind::Let => 1,
            VarKind::Const => 2,
        },
    )
}

fn hash_var_decl(mut h: u64, d: &VarDeclarator) -> u64 {
    h = hash_pattern(h, &d.id);
    match &d.init {
        None => h = fnv_u8(h, 0),
        Some(e) => {
            h = fnv_u8(h, 1);
            h = hash_expr(h, e);
        }
    }
    hash_span(h, d.span)
}

fn hash_prop_key(mut h: u64, k: &PropertyKey) -> u64 {
    match k {
        PropertyKey::Ident(s) => fnv_str(fnv_u8(h, 1), s),
        PropertyKey::Private(s) => fnv_str(fnv_u8(h, 2), s),
        PropertyKey::String(s) => fnv_str(fnv_u8(h, 3), s),
        PropertyKey::Number(n) => fnv_f64(fnv_u8(h, 4), *n),
        PropertyKey::Computed(e) => {
            h = fnv_u8(h, 5);
            hash_expr(h, e)
        }
    }
}

fn hash_param(mut h: u64, p: &Param) -> u64 {
    h = hash_pattern(h, &p.pattern);
    match &p.default {
        None => h = fnv_u8(h, 0),
        Some(e) => {
            h = fnv_u8(h, 1);
            h = hash_expr(h, e);
        }
    }
    h = fnv_u8(h, p.is_rest as u8);
    hash_span(h, p.span)
}

fn hash_pattern(mut h: u64, p: &Pattern) -> u64 {
    match p {
        Pattern::Ident(s) => fnv_str(fnv_u8(h, 1), s),
        Pattern::Array { elements, rest } => {
            h = fnv_usize(fnv_u8(h, 2), elements.len());
            for el in elements {
                match el {
                    None => h = fnv_u8(h, 0),
                    Some(sub) => {
                        h = fnv_u8(h, 1);
                        h = hash_pattern(h, sub);
                    }
                }
            }
            match rest {
                None => fnv_u8(h, 0),
                Some(r) => hash_pattern(fnv_u8(h, 1), r),
            }
        }
        Pattern::Object { props, rest } => {
            h = fnv_usize(fnv_u8(h, 3), props.len());
            for ObjectPatProp {
                key,
                value,
                shorthand,
            } in props
            {
                h = hash_prop_key(h, key);
                h = hash_pattern(h, value);
                h = fnv_u8(h, *shorthand as u8);
            }
            match rest {
                None => fnv_u8(h, 0),
                Some(r) => hash_pattern(fnv_u8(h, 1), r),
            }
        }
        Pattern::Assign { left, right } => {
            h = fnv_u8(h, 4);
            h = hash_pattern(h, left);
            hash_expr(h, right)
        }
        Pattern::Member(e) => hash_expr(fnv_u8(h, 5), e),
    }
}

fn hash_func_decl(mut h: u64, f: &FuncDecl) -> u64 {
    h = fnv_str(h, &f.name);
    h = fnv_usize(h, f.params.len());
    for p in &f.params {
        h = hash_param(h, p);
    }
    h = fnv_usize(h, f.body.len());
    for s in &f.body {
        h = hash_stmt(h, s);
    }
    h = fnv_u8(h, f.is_async as u8);
    h = fnv_u8(h, f.is_generator as u8);
    hash_span(h, f.span)
}

fn hash_method_def(mut h: u64, m: &MethodDef) -> u64 {
    h = hash_prop_key(h, &m.key);
    h = fnv_u8(
        h,
        match m.kind {
            MethodKind::Constructor => 0,
            MethodKind::Method => 1,
            MethodKind::Get => 2,
            MethodKind::Set => 3,
        },
    );
    h = fnv_u8(h, m.is_static as u8);
    h = fnv_u8(h, m.is_async as u8);
    h = fnv_u8(h, m.is_generator as u8);
    h = fnv_usize(h, m.params.len());
    for p in &m.params {
        h = hash_param(h, p);
    }
    h = fnv_usize(h, m.body.len());
    for s in &m.body {
        h = hash_stmt(h, s);
    }
    hash_span(h, m.span)
}

fn hash_class_decl(mut h: u64, c: &ClassDecl) -> u64 {
    match &c.name {
        None => h = fnv_u8(h, 0),
        Some(n) => h = fnv_str(fnv_u8(h, 1), n),
    }
    match &c.super_class {
        None => h = fnv_u8(h, 0),
        Some(sc) => h = hash_expr(fnv_u8(h, 1), sc),
    }
    h = fnv_usize(h, c.members.len());
    for m in &c.members {
        match m {
            ClassMember::Method(md) => h = hash_method_def(fnv_u8(h, 1), md),
            ClassMember::Field(FieldDef {
                key,
                is_static,
                init,
                span,
            }) => {
                h = fnv_u8(h, 2);
                h = hash_prop_key(h, key);
                h = fnv_u8(h, *is_static as u8);
                match init {
                    None => h = fnv_u8(h, 0),
                    Some(e) => h = hash_expr(fnv_u8(h, 1), e),
                }
                h = hash_span(h, *span);
            }
            ClassMember::StaticBlock(stmts) => {
                h = fnv_usize(fnv_u8(h, 3), stmts.len());
                for s in stmts {
                    h = hash_stmt(h, s);
                }
            }
        }
    }
    hash_span(h, c.span)
}

fn hash_for_each_left(mut h: u64, l: &ForEachLeft) -> u64 {
    match l {
        ForEachLeft::VarDecl { kind, id } => {
            h = hash_var_kind(fnv_u8(h, 1), *kind);
            hash_pattern(h, id)
        }
        ForEachLeft::Pattern(p) => hash_pattern(fnv_u8(h, 2), p),
    }
}

fn hash_stmt(mut h: u64, s: &Stmt) -> u64 {
    match s {
        Stmt::Empty => fnv_u8(h, 1),
        Stmt::Block(stmts) => {
            h = fnv_usize(fnv_u8(h, 2), stmts.len());
            for st in stmts {
                h = hash_stmt(h, st);
            }
            h
        }
        Stmt::Expr(e) => hash_expr(fnv_u8(h, 3), e),
        Stmt::VarDecl { kind, decls, span } => {
            h = hash_var_kind(fnv_u8(h, 4), *kind);
            h = fnv_usize(h, decls.len());
            for d in decls {
                h = hash_var_decl(h, d);
            }
            hash_span(h, *span)
        }
        Stmt::If {
            test,
            consequent,
            alternate,
        } => {
            h = hash_expr(fnv_u8(h, 5), test);
            h = hash_stmt(h, consequent);
            match alternate {
                None => fnv_u8(h, 0),
                Some(a) => hash_stmt(fnv_u8(h, 1), a),
            }
        }
        Stmt::While { test, body } => {
            h = hash_expr(fnv_u8(h, 6), test);
            hash_stmt(h, body)
        }
        Stmt::DoWhile { body, test } => {
            h = hash_stmt(fnv_u8(h, 7), body);
            hash_expr(h, test)
        }
        Stmt::For {
            init,
            test,
            update,
            body,
        } => {
            h = fnv_u8(h, 8);
            match init {
                None => h = fnv_u8(h, 0),
                Some(ForInit::VarDecl { kind, decls }) => {
                    h = hash_var_kind(fnv_u8(h, 1), *kind);
                    h = fnv_usize(h, decls.len());
                    for d in decls {
                        h = hash_var_decl(h, d);
                    }
                }
                Some(ForInit::Expr(e)) => h = hash_expr(fnv_u8(h, 2), e),
            }
            match test {
                None => h = fnv_u8(h, 0),
                Some(e) => h = hash_expr(fnv_u8(h, 1), e),
            }
            match update {
                None => h = fnv_u8(h, 0),
                Some(e) => h = hash_expr(fnv_u8(h, 1), e),
            }
            hash_stmt(h, body)
        }
        Stmt::ForIn { left, right, body } => {
            h = hash_for_each_left(fnv_u8(h, 9), left);
            h = hash_expr(h, right);
            hash_stmt(h, body)
        }
        Stmt::ForOf {
            is_await,
            left,
            right,
            body,
        } => {
            h = fnv_u8(fnv_u8(h, 10), *is_await as u8);
            h = hash_for_each_left(h, left);
            h = hash_expr(h, right);
            hash_stmt(h, body)
        }
        Stmt::Switch {
            discriminant,
            cases,
        } => {
            h = hash_expr(fnv_u8(h, 11), discriminant);
            h = fnv_usize(h, cases.len());
            for SwitchCase { test, consequent } in cases {
                match test {
                    None => h = fnv_u8(h, 0),
                    Some(e) => h = hash_expr(fnv_u8(h, 1), e),
                }
                h = fnv_usize(h, consequent.len());
                for c in consequent {
                    h = hash_stmt(h, c);
                }
            }
            h
        }
        Stmt::Return(e) => match e {
            None => fnv_u8(fnv_u8(h, 12), 0),
            Some(ex) => hash_expr(fnv_u8(fnv_u8(h, 12), 1), ex),
        },
        Stmt::Break(l) => match l {
            None => fnv_u8(fnv_u8(h, 13), 0),
            Some(s) => fnv_str(fnv_u8(fnv_u8(h, 13), 1), s),
        },
        Stmt::Continue(l) => match l {
            None => fnv_u8(fnv_u8(h, 14), 0),
            Some(s) => fnv_str(fnv_u8(fnv_u8(h, 14), 1), s),
        },
        Stmt::Throw(e) => hash_expr(fnv_u8(h, 15), e),
        Stmt::Try {
            block,
            handler,
            finalizer,
        } => {
            h = fnv_usize(fnv_u8(h, 16), block.len());
            for st in block {
                h = hash_stmt(h, st);
            }
            match handler {
                None => h = fnv_u8(h, 0),
                Some(CatchClause { param, body, span }) => {
                    h = fnv_u8(h, 1);
                    match param {
                        None => h = fnv_u8(h, 0),
                        Some(p) => h = hash_pattern(fnv_u8(h, 1), p),
                    }
                    h = fnv_usize(h, body.len());
                    for st in body {
                        h = hash_stmt(h, st);
                    }
                    h = hash_span(h, *span);
                }
            }
            match finalizer {
                None => fnv_u8(h, 0),
                Some(fin) => {
                    h = fnv_usize(fnv_u8(h, 1), fin.len());
                    for st in fin {
                        h = hash_stmt(h, st);
                    }
                    h
                }
            }
        }
        Stmt::FuncDecl(f) => hash_func_decl(fnv_u8(h, 17), f),
        Stmt::ClassDecl(c) => hash_class_decl(fnv_u8(h, 18), c),
        Stmt::Import(ImportDecl {
            specifiers,
            source,
            span,
        }) => {
            h = fnv_usize(fnv_u8(h, 19), specifiers.len());
            for sp in specifiers {
                match sp {
                    ImportSpecifier::Default(s) => h = fnv_str(fnv_u8(h, 1), s),
                    ImportSpecifier::Namespace(s) => h = fnv_str(fnv_u8(h, 2), s),
                    ImportSpecifier::Named { imported, local } => {
                        h = fnv_str(fnv_str(fnv_u8(h, 3), imported), local);
                    }
                }
            }
            h = fnv_str(h, source);
            hash_span(h, *span)
        }
        Stmt::Export(exp) => {
            h = fnv_u8(h, 20);
            match exp {
                ExportDecl::DefaultExpr(e) => hash_expr(fnv_u8(h, 1), e),
                ExportDecl::DefaultFunc(f) => hash_func_decl(fnv_u8(h, 2), f),
                ExportDecl::DefaultClass(c) => hash_class_decl(fnv_u8(h, 3), c),
                ExportDecl::Decl(st) => hash_stmt(fnv_u8(h, 4), st),
                ExportDecl::Named { specifiers, source } => {
                    h = fnv_usize(fnv_u8(h, 5), specifiers.len());
                    for ExportSpecifier { local, exported } in specifiers {
                        h = fnv_str(fnv_str(h, local), exported);
                    }
                    match source {
                        None => fnv_u8(h, 0),
                        Some(s) => fnv_str(fnv_u8(h, 1), s),
                    }
                }
                ExportDecl::All { exported, source } => {
                    h = fnv_u8(h, 6);
                    match exported {
                        None => h = fnv_u8(h, 0),
                        Some(e) => h = fnv_str(fnv_u8(h, 1), e),
                    }
                    fnv_str(h, source)
                }
            }
        }
        Stmt::Labeled { label, body } => {
            h = fnv_str(fnv_u8(h, 21), label);
            hash_stmt(h, body)
        }
        Stmt::Debugger => fnv_u8(h, 22),
    }
}

fn hash_expr(mut h: u64, e: &Expr) -> u64 {
    match e {
        Expr::Null => fnv_u8(h, 1),
        Expr::Bool(b) => fnv_u8(fnv_u8(h, 2), *b as u8),
        Expr::Number(n) => fnv_f64(fnv_u8(h, 3), *n),
        Expr::BigInt(BigIntLit { digits, radix }) => fnv_u8(fnv_str(fnv_u8(h, 4), digits), *radix),
        Expr::String(s) => fnv_str(fnv_u8(h, 5), s),
        Expr::Template { tag, parts } => {
            h = fnv_u8(h, 6);
            match tag {
                None => h = fnv_u8(h, 0),
                Some(t) => h = hash_expr(fnv_u8(h, 1), t),
            }
            h = fnv_usize(h, parts.len());
            for p in parts {
                match p {
                    TemplatePart::Cooked(s) => h = fnv_str(fnv_u8(h, 1), s),
                    TemplatePart::Expr(ex) => h = hash_expr(fnv_u8(h, 2), ex),
                }
            }
            h
        }
        Expr::Ident(s) => fnv_str(fnv_u8(h, 7), s),
        Expr::PrivateIdent(s) => fnv_str(fnv_u8(h, 8), s),
        Expr::This => fnv_u8(h, 9),
        Expr::Super => fnv_u8(h, 10),
        Expr::Array(elems) => {
            h = fnv_usize(fnv_u8(h, 11), elems.len());
            for el in elems {
                match el {
                    None => h = fnv_u8(h, 0),
                    Some(ArrayElement::Expr(ex)) => h = hash_expr(fnv_u8(h, 1), ex),
                    Some(ArrayElement::Spread(ex)) => h = hash_expr(fnv_u8(h, 2), ex),
                }
            }
            h
        }
        Expr::Object(props) => {
            h = fnv_usize(fnv_u8(h, 12), props.len());
            for p in props {
                match p {
                    ObjectProp::KeyValue { key, value } => {
                        h = hash_prop_key(fnv_u8(h, 1), key);
                        h = hash_expr(h, value);
                    }
                    ObjectProp::Shorthand(s) => h = fnv_str(fnv_u8(h, 2), s),
                    ObjectProp::Method(m) => h = hash_method_def(fnv_u8(h, 3), m),
                    ObjectProp::Spread(ex) => h = hash_expr(fnv_u8(h, 4), ex),
                }
            }
            h
        }
        Expr::Function {
            name,
            params,
            body,
            is_async,
            is_generator,
        } => {
            h = fnv_u8(h, 13);
            match name {
                None => h = fnv_u8(h, 0),
                Some(n) => h = fnv_str(fnv_u8(h, 1), n),
            }
            h = fnv_usize(h, params.len());
            for p in params {
                h = hash_param(h, p);
            }
            h = fnv_usize(h, body.len());
            for st in body {
                h = hash_stmt(h, st);
            }
            fnv_u8(fnv_u8(h, *is_async as u8), *is_generator as u8)
        }
        Expr::Arrow {
            params,
            body,
            is_async,
        } => {
            h = fnv_u8(fnv_u8(h, 14), *is_async as u8);
            h = fnv_usize(h, params.len());
            for p in params {
                h = hash_param(h, p);
            }
            match body {
                ArrowBody::Expr(ex) => hash_expr(fnv_u8(h, 1), ex),
                ArrowBody::Block(stmts) => {
                    h = fnv_usize(fnv_u8(h, 2), stmts.len());
                    for st in stmts {
                        h = hash_stmt(h, st);
                    }
                    h
                }
            }
        }
        Expr::Class(c) => hash_class_decl(fnv_u8(h, 15), c),
        Expr::Unary { op, arg } => {
            let code = match op {
                UnaryOp::Not => 1,
                UnaryOp::BitNot => 2,
                UnaryOp::Plus => 3,
                UnaryOp::Neg => 4,
                UnaryOp::TypeOf => 5,
                UnaryOp::Void => 6,
                UnaryOp::Delete => 7,
            };
            hash_expr(fnv_u8(fnv_u8(h, 16), code), arg)
        }
        Expr::Update { op, arg, prefix } => {
            let code = match op {
                UpdateOp::Inc => 1,
                UpdateOp::Dec => 2,
            };
            hash_expr(fnv_u8(fnv_u8(fnv_u8(h, 17), code), *prefix as u8), arg)
        }
        Expr::Binary { op, left, right } => {
            let code = match op {
                BinaryOp::Add => 1,
                BinaryOp::Sub => 2,
                BinaryOp::Mul => 3,
                BinaryOp::Div => 4,
                BinaryOp::Mod => 5,
                BinaryOp::Exp => 6,
                BinaryOp::Eq => 7,
                BinaryOp::Neq => 8,
                BinaryOp::StrictEq => 9,
                BinaryOp::StrictNeq => 10,
                BinaryOp::Lt => 11,
                BinaryOp::Lte => 12,
                BinaryOp::Gt => 13,
                BinaryOp::Gte => 14,
                BinaryOp::BitAnd => 15,
                BinaryOp::BitOr => 16,
                BinaryOp::BitXor => 17,
                BinaryOp::Shl => 18,
                BinaryOp::Shr => 19,
                BinaryOp::UShr => 20,
                BinaryOp::In => 21,
                BinaryOp::InstanceOf => 22,
            };
            h = hash_expr(fnv_u8(fnv_u8(h, 18), code), left);
            hash_expr(h, right)
        }
        Expr::Logical { op, left, right } => {
            let code = match op {
                LogicalOp::And => 1,
                LogicalOp::Or => 2,
                LogicalOp::Nullish => 3,
            };
            h = hash_expr(fnv_u8(fnv_u8(h, 19), code), left);
            hash_expr(h, right)
        }
        Expr::Assign { op, left, right } => {
            let code = match op {
                AssignOp::Assign => 1,
                AssignOp::AddAssign => 2,
                AssignOp::SubAssign => 3,
                AssignOp::MulAssign => 4,
                AssignOp::DivAssign => 5,
                AssignOp::ModAssign => 6,
                AssignOp::ExpAssign => 7,
                AssignOp::BitAndAssign => 8,
                AssignOp::BitOrAssign => 9,
                AssignOp::BitXorAssign => 10,
                AssignOp::ShlAssign => 11,
                AssignOp::ShrAssign => 12,
                AssignOp::UShrAssign => 13,
                AssignOp::AndAssign => 14,
                AssignOp::OrAssign => 15,
                AssignOp::NullishAssign => 16,
            };
            h = fnv_u8(fnv_u8(h, 20), code);
            h = match left {
                AssignTarget::Expr(ex) => hash_expr(fnv_u8(h, 1), ex),
                AssignTarget::Pattern(p) => hash_pattern(fnv_u8(h, 2), p),
            };
            hash_expr(h, right)
        }
        Expr::Conditional {
            test,
            consequent,
            alternate,
        } => {
            h = hash_expr(fnv_u8(h, 21), test);
            h = hash_expr(h, consequent);
            hash_expr(h, alternate)
        }
        Expr::Sequence(items) => {
            h = fnv_usize(fnv_u8(h, 22), items.len());
            for ex in items {
                h = hash_expr(h, ex);
            }
            h
        }
        Expr::Member {
            object,
            property,
            optional,
        } => {
            h = fnv_u8(fnv_u8(h, 23), *optional as u8);
            h = hash_expr(h, object);
            match property {
                MemberProp::Ident(s) => fnv_str(fnv_u8(h, 1), s),
                MemberProp::Private(s) => fnv_str(fnv_u8(h, 2), s),
                MemberProp::Computed(ex) => hash_expr(fnv_u8(h, 3), ex),
            }
        }
        Expr::Call {
            callee,
            args,
            optional,
        } => {
            h = fnv_u8(fnv_u8(h, 24), *optional as u8);
            h = hash_expr(h, callee);
            h = fnv_usize(h, args.len());
            for a in args {
                match a {
                    CallArg::Expr(ex) => h = hash_expr(fnv_u8(h, 1), ex),
                    CallArg::Spread(ex) => h = hash_expr(fnv_u8(h, 2), ex),
                }
            }
            h
        }
        Expr::New { callee, args } => {
            h = hash_expr(fnv_u8(h, 25), callee);
            h = fnv_usize(h, args.len());
            for a in args {
                match a {
                    CallArg::Expr(ex) => h = hash_expr(fnv_u8(h, 1), ex),
                    CallArg::Spread(ex) => h = hash_expr(fnv_u8(h, 2), ex),
                }
            }
            h
        }
        Expr::Await(ex) => hash_expr(fnv_u8(h, 26), ex),
        Expr::Yield { arg, delegate } => {
            h = fnv_u8(fnv_u8(h, 27), *delegate as u8);
            match arg {
                None => fnv_u8(h, 0),
                Some(ex) => hash_expr(fnv_u8(h, 1), ex),
            }
        }
        Expr::ImportCall(ex) => hash_expr(fnv_u8(h, 28), ex),
    }
}

fn hash_scope_tree(tree: &ScopeTree) -> u64 {
    let mut h = FNV_OFFSET;
    h = fnv_usize(h, tree.scopes.len());
    for Scope {
        id,
        parent,
        kind,
        strict,
        bindings,
        hoisted_vars,
        captures,
        children,
    } in &tree.scopes
    {
        h = fnv_usize(h, *id);
        match parent {
            None => h = fnv_u8(h, 0),
            Some(p) => h = fnv_usize(fnv_u8(h, 1), *p),
        }
        h = fnv_u8(
            h,
            match kind {
                ScopeKind::Global => 0,
                ScopeKind::Module => 1,
                ScopeKind::Function => 2,
                ScopeKind::Block => 3,
                ScopeKind::Class => 4,
                ScopeKind::Catch => 5,
                ScopeKind::StaticBlock => 6,
            },
        );
        h = fnv_u8(h, *strict as u8);
        h = fnv_usize(h, bindings.len());
        for (
            k,
            BindingInfo {
                name,
                kind,
                initialized,
                captured,
            },
        ) in bindings
        {
            h = fnv_str(fnv_str(h, k), name);
            h = fnv_u8(
                h,
                match kind {
                    BindingKind::Var => 0,
                    BindingKind::Let => 1,
                    BindingKind::Const => 2,
                    BindingKind::Function => 3,
                    BindingKind::Class => 4,
                    BindingKind::Param => 5,
                    BindingKind::CatchParam => 6,
                    BindingKind::Import => 7,
                },
            );
            h = fnv_u8(fnv_u8(h, *initialized as u8), *captured as u8);
        }
        h = fnv_usize(h, hoisted_vars.len());
        for v in hoisted_vars {
            h = fnv_str(h, v);
        }
        h = fnv_usize(h, captures.len());
        for CapturedVar {
            name,
            from_scope,
            to_scope,
            is_mutable,
        } in captures
        {
            h = fnv_str(h, name);
            h = fnv_usize(h, *from_scope);
            h = fnv_usize(h, *to_scope);
            h = fnv_u8(h, *is_mutable as u8);
        }
        h = fnv_usize(h, children.len());
        for &c in children {
            h = fnv_usize(h, c);
        }
    }
    h = fnv_usize(h, tree.errors.len());
    for err in &tree.errors {
        match err {
            ScopeError::DuplicateDeclaration { scope, name } => {
                h = fnv_str(fnv_usize(fnv_u8(h, 1), *scope), name)
            }
            ScopeError::TdzViolation { scope, name } => {
                h = fnv_str(fnv_usize(fnv_u8(h, 2), *scope), name)
            }
            ScopeError::ConstReassignment { scope, name } => {
                h = fnv_str(fnv_usize(fnv_u8(h, 3), *scope), name)
            }
            ScopeError::ConstMissingInitializer { scope, name } => {
                h = fnv_str(fnv_usize(fnv_u8(h, 4), *scope), name)
            }
            ScopeError::DuplicateParameter { scope, name } => {
                h = fnv_str(fnv_usize(fnv_u8(h, 5), *scope), name)
            }
            ScopeError::StrictReservedName { scope, name } => {
                h = fnv_str(fnv_usize(fnv_u8(h, 6), *scope), name)
            }
            ScopeError::StrictDeleteIdent { scope, name } => {
                h = fnv_str(fnv_usize(fnv_u8(h, 7), *scope), name)
            }
        }
    }
    h
}

// ---------------------------------------------------------------------------
// Synthetic Realistic ES2024 Workloads
// ---------------------------------------------------------------------------

fn build_large_app_bundle() -> String {
    let mut s = String::with_capacity(72 * 1024);
    s.push_str(
        r#"// Realistic ES2024 web application module bundle
import "core-js/stable";
import React, { useState, useEffect as onMount, useMemo } from "react";
import * as Telemetry from "./telemetry.js";
export * as PublicApi from "./api.js";

const DEFAULT_TIMEOUT = 30_000;
const MAX_EPOCH = 9_007_199_254_740_991n;
const MASK_HEX = 0xff_00_ab_cd;
const MASK_BIN = 0b1010_0101_1111_0000;
const MASK_OCT = 0o755_000;

"#,
    );
    for i in 0..42usize {
        s.push_str(&format!(
            r#"/* Component module block #{i}: manages state, async pipelines, and derived views */
export class ServiceWorker_{i} extends EventTarget {{
    #cache = new Map();
    #pending = 0;
    static #registryCount = {i};
    static {{
        ServiceWorker_{i}.#registryCount += 1;
    }}

    constructor(config = {{}}, ...plugins) {{
        super();
        const {{ endpoint = "https://api.example.com/v{i}", retries = 3, headers: hdrs = {{}}, ...extra }} = config;
        this.endpoint = endpoint;
        this.retries = retries ?? 3;
        this.headers = {{ ...hdrs, "x-worker": `worker-{i}-${{retries}}` }};
        this.plugins = [null, ...plugins, extra];
        this.#pending = 0;
    }}

    get pendingCount() {{ return this.#pending; }}
    set pendingCount(val) {{ this.#pending = val >= 0 ? val : 0; }}

    async #fetchPage(url, attempt = 0) {{
        const café = attempt + 1;
        this.#pending++;
        try {{
            const resp = await fetch(`${{this.endpoint}}/${{url}}?try=${{café}}&tag=${{`inner_${{attempt * 2 + 1}}`}}`);
            const data = resp?.body?.items?.[0]?.payload ?? null;
            if (!data && attempt < this.retries) {{
                return await this.#fetchPage(url, attempt + 1);
            }}
            return data;
        }} catch (err) {{
            Telemetry.report(err?.message ?? "unknown\terror\nline\u00e9");
            throw err;
        }} finally {{
            this.#pending--;
        }}
    }}

    async *streamBatch(urls) {{
        let idx = 0;
        for await (const raw of urls) {{
            const [head, , tail = "default", ...rest] = raw.split("/");
            let score = (idx + 1) * 2.5 - .25 + (1e-3 * idx);
            score /= 1 + (idx & 7);
            score ??= 0;
            const ok = (score > 0 && idx < 100) || (head === "force");
            if (ok) {{
                yield* await this.#fetchPage(`${{head}}/${{tail}}`, rest.length);
            }} else {{
                yield {{ head, tail, idx }};
            }}
            idx++;
        }}
    }}

    transform(items) {{
        const factor = 1 + ({i} % 5);
        return items
            .filter(x => x !== null && x?.active !== false)
            .map((item, k) => ({{
                id: item?.id ?? k,
                label: `item_${{k}}_${{item?.name ?? "anon"}}`,
                weight: ((item?.w ?? 1) ** 2) * factor + (k << 1) - (k >>> 1),
                nested: async v => await Promise.resolve(v + factor),
            }}));
    }}
}}

function computeMetrics_{i}(records, opts = {{}}) {{
    let total = 0;
    let count = 0;
    const seen = [];
    outer_{i}: for (let j = 0; j < records.length; j++) {{
        const rec = records[j];
        if (!rec) continue outer_{i};
        switch (rec.kind) {{
            case "alpha":
                total += rec.value ?? 0;
                break;
            case "beta":
                total -= (rec.value ?? 0) * 0.5;
                break;
            default:
                total += 1;
        }}
        count++;
        seen.push(rec.id);
    }}
    let extra = 0;
    for (const k in opts) {{
        extra += k.length;
    }}
    for (const v of seen) {{
        extra ^= (v & 0xff);
    }}
    return {{ total, count, extra, ratio: count > 0 ? total / count : 0 }};
}}

"#
        ));
    }
    s.push_str("export default function bootstrap(env) { return computeMetrics_0(env?.records ?? []); }\n");
    s
}

fn build_expr_heavy_script() -> String {
    let mut s = String::with_capacity(48 * 1024);
    for i in 0..160usize {
        s.push_str(&format!(
            "const r_{i} = (a_{i} + b_{i} * 3 - c_{i} / 2.5 + (d_{i} % 7)) << 2 ^ (e_{i} >>> 1 & 0xff_ff) | (f_{i} ** 2 ** 1);\n\
             const q_{i} = (r_{i} === 0 || r_{i} !== 1 && r_{i} >= -10 && r_{i} <= 1_000_000) ? obj?.a?.b?.[k_{i}]?.fn(1, 2, ...args_{i}) : (fallback_{i} ?? .75);\n\
             const fn_{i} = (x, y = a_{i} + 2 * 3, ...z) => x + y + z.length + (v => v * 2)(x);\n\
             acc_{i} += (q_{i} ?? 0); acc_{i} ||= 1; acc_{i} &&= (acc_{i} + 1); acc_{i} ??= 0x10;\n"
        ));
    }
    s
}

fn build_string_comment_template_script() -> String {
    let mut s = String::with_capacity(56 * 1024);
    for i in 0..180usize {
        s.push_str(&format!(
            "// Line comment #{i}: explaining configuration table entries and cache keys for rendering pipeline\n\
             /* Block comment #{i}\n\
                spanning multiple lines with * stars * and / slashes / inside before closing */\n\
             const plain_dq_{i} = \"The quick brown fox jumps over the lazy dog 0123456789 component_key_{i}_abcdef\";\n\
             const plain_sq_{i} = 'Another unescaped single-quoted payload with path /api/v2/items/{i}/details?full=true';\n\
             const esc_{i} = \"line1\\nline2\\t\\\"quoted\\\"\\\\slash\\x41\\u00e9\\u{{1F680}} end_{i}\";\n\
             const tpl_{i} = `prefix chunk for record {i} with ${{a_{i} + b_{i}}} middle ${{`nested ${{c_{i}}}`}} suffix`;\n"
        ));
    }
    s
}

fn build_small_scripts() -> Vec<String> {
    (0..200usize)
        .map(|i| {
            format!(
                r#"const x = {i} + 1_000;
const fn_{i} = (a, b = 2) => (a + b) * x;
const res = obj?.prop?.[{i}] ?? fn_{i}(x, 3);
if (res > 10) {{ log(`ok: ${{res}}`); }} else {{ log("small"); }}
"#
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Parity & Correctness Tests
// ---------------------------------------------------------------------------

#[test]
fn test_real_world_es2024_module_ast_and_scope() {
    let src = build_large_app_bundle();
    assert!(src.len() > 60_000, "expected >= 60 KB bundle, got {}", src.len());
    let prog = Es2024Parser::parse_module(&src).expect("parse large ES2024 bundle");
    assert!(prog.strict);
    assert_eq!(prog.source_type, SourceType::Module);
    assert!(prog.body.len() > 80);

    let tree = ScopeAnalyzer::analyze(&prog);
    assert_eq!(tree.root().kind, ScopeKind::Module);
    assert!(tree.scopes.len() > 200);
    assert!(
        tree.errors.is_empty(),
        "unexpected scope errors in valid bundle: {:?}",
        tree.errors
    );
    // Closures in `transform` capture `factor`
    let captures = tree.all_captures();
    assert!(
        captures.iter().any(|c| c.name == "factor" && !c.is_mutable),
        "expected immutable closure capture of `factor`"
    );

    // Deterministic re-parse must produce identical digest
    let prog2 = Es2024Parser::parse_module(&src).expect("re-parse");
    let tree2 = ScopeAnalyzer::analyze(&prog2);
    assert_eq!(hash_program(&prog), hash_program(&prog2));
    assert_eq!(hash_scope_tree(&tree), hash_scope_tree(&tree2));
}

#[test]
fn test_spans_exact_line_col_crlf_comments() {
    let src = "const a = 1;\r\n/* multi\nline */\nconst b = 2;\n// line comment\nfunction foo(x, y) {\n  let z = `hi\nthere`;\n  const w = \"a\\\nb\";\n}\n";
    let prog = Es2024Parser::parse_script(src).expect("parse span test");
    assert_eq!(prog.body.len(), 3);

    // Statement 0: `const a = 1;` at line 1, col 1
    match &prog.body[0] {
        Stmt::VarDecl { span, decls, .. } => {
            assert_eq!(*span, Span { start: 0, end: 5, line: 1, col: 1 });
            assert_eq!(decls[0].span, Span { start: 6, end: 7, line: 1, col: 7 });
        }
        other => panic!("expected VarDecl, got {other:?}"),
    }

    // Statement 1: `const b = 2;` after \r\n + /* multi\nline */\n => line 4, col 1
    let b_offset = src.find("const b").unwrap();
    match &prog.body[1] {
        Stmt::VarDecl { span, decls, .. } => {
            assert_eq!(
                *span,
                Span {
                    start: b_offset,
                    end: b_offset + 5,
                    line: 4,
                    col: 1,
                }
            );
            assert_eq!(
                decls[0].span,
                Span {
                    start: b_offset + 6,
                    end: b_offset + 7,
                    line: 4,
                    col: 7,
                }
            );
        }
        other => panic!("expected VarDecl, got {other:?}"),
    }

    // Statement 2: `function foo(x, y)` at line 6, col 1
    let fn_offset = src.find("function foo").unwrap();
    match &prog.body[2] {
        Stmt::FuncDecl(f) => {
            assert_eq!(
                f.span,
                Span {
                    start: fn_offset,
                    end: fn_offset + 8,
                    line: 6,
                    col: 1,
                }
            );
            assert_eq!(f.params.len(), 2);
            assert_eq!(f.params[0].span.line, 6);
            assert_eq!(f.params[0].span.col, 14);
            assert_eq!(f.params[1].span.line, 6);
            assert_eq!(f.params[1].span.col, 17);

            // `let z = `hi\nthere`;` starts at line 7, col 3; template spans newline -> `const w` is at line 9, col 3
            match &f.body[0] {
                Stmt::VarDecl { span, .. } => {
                    assert_eq!(span.line, 7);
                    assert_eq!(span.col, 3);
                }
                other => panic!("expected let z, got {other:?}"),
            }
            match &f.body[1] {
                Stmt::VarDecl { span, .. } => {
                    assert_eq!(span.line, 9);
                    assert_eq!(span.col, 3);
                }
                other => panic!("expected const w, got {other:?}"),
            }
        }
        other => panic!("expected FuncDecl, got {other:?}"),
    }
}

#[test]
fn test_asi_and_arrow_vs_paren_disambiguation() {
    let src = r#"
        function f(a, b) {
            const sum = (a + b) * (a - b)
            const nested = ((a + (b * 2)))
            const arrow1 = x => x + 1
            const arrow2 = (x, y = (1 + 2)) => x * y
            const arrow3 = async x => await g(x)
            const arrow4 = async (x) => { return await g(x) }
            const notArrow = async(a, b)
            return
            42
        }
        outer: for (let i = 0; i < 10; i++) {
            if (i === 5) break
            outer
            continue outer
        }
    "#;
    let prog = Es2024Parser::parse_script(src).expect("parse ASI and arrows");
    assert_eq!(prog.body.len(), 2);
    match &prog.body[0] {
        Stmt::FuncDecl(f) => {
            // `return\n42` splits into `Return(None)` and `Expr(42)`
            assert_eq!(f.body.len(), 9);
            assert!(matches!(f.body[2], Stmt::VarDecl { .. }));
            assert!(matches!(
                f.body[6],
                Stmt::VarDecl { ref decls, .. }
                if matches!(decls[0].init, Some(Expr::Call { .. }))
            ));
            assert_eq!(f.body[7], Stmt::Return(None));
            assert_eq!(f.body[8], Stmt::Expr(Expr::Number(42.0)));
        }
        other => panic!("expected FuncDecl, got {other:?}"),
    }
}

#[test]
fn test_utf8_identifiers_and_unicode_escapes() {
    let src = r#"
        const café = 1;
        const π = 3.14159;
        const 变量 = café + π;
        const esc = "caf\u00e9 \u{1F680} \x41\0\t\n\r";
        const tpl = `val=\u00e9:${变量}:\u{1F680}`;
    "#;
    let prog = Es2024Parser::parse_script(src).expect("parse utf8 idents & escapes");
    assert_eq!(prog.body.len(), 5);
    match &prog.body[3] {
        Stmt::VarDecl { decls, .. } => {
            assert_eq!(
                decls[0].init,
                Some(Expr::String("caf\u{00e9} \u{1F680} A\0\t\n\r".to_string()))
            );
        }
        other => panic!("expected VarDecl, got {other:?}"),
    }
    match &prog.body[4] {
        Stmt::VarDecl { decls, .. } => match &decls[0].init {
            Some(Expr::Template { parts, .. }) => {
                assert_eq!(parts[0], TemplatePart::Cooked("val=\u{00e9}:".to_string()));
                assert_eq!(parts[1], TemplatePart::Expr(Expr::Ident("变量".to_string())));
                assert_eq!(parts[2], TemplatePart::Cooked(":\u{1F680}".to_string()));
            }
            other => panic!("expected Template, got {other:?}"),
        },
        other => panic!("expected VarDecl, got {other:?}"),
    }
}

#[test]
fn test_syntax_errors_exact_variants_and_locations() {
    // UnexpectedEof
    let e = Es2024Parser::parse_script("if (a) {").unwrap_err();
    assert!(matches!(e, ParseError::UnexpectedEof { line: 1, col: 9, .. }), "got {e:?}");

    // UnexpectedToken
    let e = Es2024Parser::parse_script("const = 1;").unwrap_err();
    assert!(matches!(e, ParseError::UnexpectedToken { line: 1, col: 7, .. }), "got {e:?}");

    // InvalidNumber cases
    for bad_num in ["0x", "0b", "0o", "1__0", "1_", "1._5", "1e", "1.5n", "1e5n"] {
        let e = Es2024Parser::parse_script(bad_num).unwrap_err();
        assert!(matches!(e, ParseError::InvalidNumber { .. }), "{bad_num} => {e:?}");
    }

    // UnterminatedString
    let e = Es2024Parser::parse_script("\"hello\nworld\"").unwrap_err();
    assert_eq!(e, ParseError::UnterminatedString { line: 1, col: 1 });
    let e = Es2024Parser::parse_script("'unterminated").unwrap_err();
    assert_eq!(e, ParseError::UnterminatedString { line: 1, col: 1 });

    // UnterminatedTemplate
    let e = Es2024Parser::parse_script("`unterminated").unwrap_err();
    assert_eq!(e, ParseError::UnterminatedTemplate { line: 1, col: 1 });

    // UnterminatedComment
    let e = Es2024Parser::parse_script("  /* unclosed").unwrap_err();
    assert_eq!(e, ParseError::UnterminatedComment { line: 1, col: 3 });

    // InvalidNullishMix
    let e = Es2024Parser::parse_script("a ?? b || c;").unwrap_err();
    assert_eq!(e, ParseError::InvalidNullishMix { line: 1, col: 8 });

    // InvalidSyntax cases
    for bad in [
        "-2 ** 2;",
        "throw\n1;",
        "try {}",
        "function f(...a, b) {}",
        "for await (let x in y) {}",
        "class {}",
        "const [...a, b] = x;",
        "const {...a, b} = x;",
        "({ a } += b);",
        "@",
    ] {
        let e = Es2024Parser::parse_script(bad).unwrap_err();
        assert!(matches!(e, ParseError::InvalidSyntax { .. }), "{bad} => {e:?}");
    }

    // MaxDepthExceeded
    let deep_expr = format!("{}1", "!".repeat(MAX_PARSE_DEPTH + 10));
    let e = Es2024Parser::parse_script(&deep_expr).unwrap_err();
    assert!(matches!(e, ParseError::MaxDepthExceeded { limit: MAX_PARSE_DEPTH, .. }), "got {e:?}");
}

#[test]
fn test_malformed_truncated_inputs_no_panics() {
    let samples = [
        "",
        " ",
        "\r\n\t",
        "/",
        "//",
        "/*",
        "/* *",
        "\"",
        "'",
        "`",
        "`${",
        "`${1}",
        "`${`",
        "#",
        ".",
        "..",
        "...",
        "?",
        "?.",
        "??",
        "??=",
        "0x",
        "0b102",
        "0o78",
        "1e+",
        "1e-",
        "\"\\\"",
        "\"\\x\"",
        "\"\\xG0\"",
        "\"\\u12\"",
        "\"\\u{}\"",
        "\"\\u{ZZZZ}\"",
        "\"\\u{110000}\"",
        "const { a: [b, ...c] = 1",
        "class A extends B { static #x = ",
        "async function* g(a = 1, ...b) { for await (const x of ",
        "(((((a => b => ",
        "const café = \"é",
    ];
    for s in samples {
        let _ = Es2024Parser::parse_script(s);
        let _ = Es2024Parser::parse_module(s);
    }

    // Truncate a realistic snippet at every valid UTF-8 char boundary
    let snippet = r#"export class C extends B { #p = 1_000n; static { this.#p = `a${1+2}b`; } async *m(x = (a => a?.b ?? 0)) { yield* x; } }"#;
    for (idx, _) in snippet.char_indices() {
        let _ = Es2024Parser::parse_module(&snippet[..idx]);
    }
}

#[test]
fn test_utf8_raw_strings_templates_and_no_depth_leak() {
    let src = "const s1 = \"café 東京 🚀\";\nconst s2 = 'résumé\\n日本語';\nconst t1 = `hello café\n東京 ${s1} 🚀`;\nconst t2 = `esc\\t東京\\u{1F680}`;\n";
    let prog = Es2024Parser::parse_script(src).expect("parse UTF-8 strings & templates");
    assert_eq!(prog.body.len(), 4);
    match &prog.body[0] {
        Stmt::VarDecl { decls, .. } => {
            assert_eq!(decls[0].init, Some(Expr::String("café 東京 🚀".to_string())));
        }
        other => panic!("expected VarDecl, got {other:?}"),
    }
    match &prog.body[1] {
        Stmt::VarDecl { decls, .. } => {
            assert_eq!(decls[0].init, Some(Expr::String("résumé\n日本語".to_string())));
        }
        other => panic!("expected VarDecl, got {other:?}"),
    }
    match &prog.body[2] {
        Stmt::VarDecl { decls, .. } => match &decls[0].init {
            Some(Expr::Template { parts, .. }) => {
                assert_eq!(parts[0], TemplatePart::Cooked("hello café\n東京 ".to_string()));
                assert_eq!(parts[1], TemplatePart::Expr(Expr::Ident("s1".to_string())));
                assert_eq!(parts[2], TemplatePart::Cooked(" 🚀".to_string()));
            }
            other => panic!("expected Template, got {other:?}"),
        },
        other => panic!("expected VarDecl, got {other:?}"),
    }
    match &prog.body[3] {
        Stmt::VarDecl { decls, .. } => match &decls[0].init {
            Some(Expr::Template { parts, .. }) => {
                assert_eq!(parts[0], TemplatePart::Cooked("esc\t東京\u{1F680}".to_string()));
            }
            other => panic!("expected Template, got {other:?}"),
        },
        other => panic!("expected VarDecl, got {other:?}"),
    }

    // Regression guard: >200 sequential nested parenthesized expressions must never leak parse depth.
    let mut many_parens = String::new();
    for i in 0..250usize {
        many_parens.push_str(&format!("const v_{i} = (({i} + 1) * (2 + 3));\n"));
    }
    let p2 = Es2024Parser::parse_script(&many_parens).expect("250 parenthesized exprs must succeed");
    assert_eq!(p2.body.len(), 250);
}

// ---------------------------------------------------------------------------
// Release Micro-Benchmarks
// ---------------------------------------------------------------------------

fn summarize(mut samples_us: Vec<f64>) -> (f64, f64, f64) {
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let n = samples_us.len();
    (samples_us[0], samples_us[n / 2], samples_us[(n * 99) / 100])
}

fn bench<F: FnMut() -> u64>(name: &str, warmup: usize, trials: usize, mut f: F) -> u64 {
    let mut digest = 0u64;
    for _ in 0..warmup {
        digest = black_box(f());
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        let d = black_box(f());
        samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        assert_eq!(d, digest, "non-deterministic digest in {name}");
    }
    let (min, p50, p99) = summarize(samples);
    println!(
        "[bench] {name:<42} min={min:10.2}us  p50={p50:10.2}us  p99={p99:10.2}us  digest=0x{digest:016x}"
    );
    digest
}

#[test]
fn perf_es2024_parser_suite() {
    let bundle = build_large_app_bundle();
    let expr_heavy = build_expr_heavy_script();
    let str_tpl = build_string_comment_template_script();
    let small_scripts = build_small_scripts();

    println!(
        "[info] sizes: bundle={}B expr_heavy={}B str_tpl={}B small_batch={}x~{}B",
        bundle.len(),
        expr_heavy.len(),
        str_tpl.len(),
        small_scripts.len(),
        small_scripts[0].len()
    );

    bench("parse_large_app_bundle_64kb", 3, 25, || {
        let prog = Es2024Parser::parse_module(black_box(&bundle)).unwrap();
        hash_program(&prog)
    });

    bench("parse_and_scope_analyze_64kb", 3, 25, || {
        let prog = Es2024Parser::parse_module(black_box(&bundle)).unwrap();
        let tree = ScopeAnalyzer::analyze(&prog);
        hash_program(&prog) ^ hash_scope_tree(&tree)
    });

    bench("parse_expr_heavy_32kb", 3, 30, || {
        let prog = Es2024Parser::parse_script(black_box(&expr_heavy)).unwrap();
        hash_program(&prog)
    });

    bench("parse_string_comment_template_48kb", 3, 30, || {
        let prog = Es2024Parser::parse_script(black_box(&str_tpl)).unwrap();
        hash_program(&prog)
    });

    bench("parse_small_script_batch_200", 3, 25, || {
        let mut acc = 0u64;
        for src in &small_scripts {
            let prog = Es2024Parser::parse_script(black_box(src)).unwrap();
            acc ^= hash_program(&prog);
        }
        acc
    });
}
