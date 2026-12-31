// SPDX-License-Identifier: GPL-3.0-only
//! `#![no_std]` + `alloc` ES2024 Lexer, Recursive-Descent & Pratt Parser, and
//! Static Scope / Hoisting / TDZ / Closure-Capture Analyzer.
//!
//! Designed for modern web applications (React, Next.js, YouTube, Discord, Figma):
//! - Full ES2024 lexical & syntactic coverage: destructuring (object/array, defaults, rest),
//!   classes (`extends`, `static`, `get`/`set`, `#private` fields & methods, `static {}` blocks),
//!   arrow functions, `async` functions, generators (`function*`), async generators
//!   (`async function*`), `yield`/`yield*`, `await`, `for await (const x of y)`,
//!   optional chaining (`?.`, `?.[i]`, `?.()`), nullish coalescing (`??`) with ES spec
//!   prohibition on unparenthesized `??` + `||`/`&&` mixing, logical assignment
//!   (`??=`, `||=`, `&&=`), `try`/`catch`/`finally` (including optional catch binding),
//!   nested template literals (`${...}`), `BigInt` (`123n`), numeric separators (`1_000_000`),
//!   and ES `import`/`export` declarations.
//! - [`ScopeAnalyzer`]: lexical scope tree, `var` hoisting, `let`/`const` TDZ detection,
//!   duplicate lexical binding detection, `const` reassignment checks, closure upvalue
//!   capture resolution, and strict-mode validation.
//! - Depth-limit guard ([`MAX_PARSE_DEPTH`]) preventing stack overflow on adversarial input.

#![forbid(unsafe_code)]

#[cfg(test)]
extern crate alloc;

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

/// Maximum recursion depth allowed by the parser before failing with
/// [`ParseError::MaxDepthExceeded`].
pub const MAX_PARSE_DEPTH: usize = 128;

// ===========================================================================
// Source Spans & Errors
// ===========================================================================

/// Byte-offset and 1-based line/column span in the source text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub line: usize,
    pub col: usize,
}

/// Errors produced by the ES2024 lexer and parser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    UnexpectedEof {
        line: usize,
        col: usize,
        expected: String,
    },
    UnexpectedToken {
        line: usize,
        col: usize,
        found: String,
        expected: String,
    },
    InvalidNumber {
        line: usize,
        col: usize,
        message: String,
    },
    UnterminatedString {
        line: usize,
        col: usize,
    },
    UnterminatedTemplate {
        line: usize,
        col: usize,
    },
    UnterminatedComment {
        line: usize,
        col: usize,
    },
    InvalidNullishMix {
        line: usize,
        col: usize,
    },
    InvalidSyntax {
        line: usize,
        col: usize,
        message: String,
    },
    MaxDepthExceeded {
        line: usize,
        col: usize,
        limit: usize,
    },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseError::UnexpectedEof {
                line,
                col,
                expected,
            } => write!(f, "{}:{}: unexpected EOF, expected {}", line, col, expected),
            ParseError::UnexpectedToken {
                line,
                col,
                found,
                expected,
            } => write!(
                f,
                "{}:{}: unexpected token `{}`, expected {}",
                line, col, found, expected
            ),
            ParseError::InvalidNumber { line, col, message } => {
                write!(f, "{}:{}: invalid number: {}", line, col, message)
            }
            ParseError::UnterminatedString { line, col } => {
                write!(f, "{}:{}: unterminated string literal", line, col)
            }
            ParseError::UnterminatedTemplate { line, col } => {
                write!(f, "{}:{}: unterminated template literal", line, col)
            }
            ParseError::UnterminatedComment { line, col } => {
                write!(f, "{}:{}: unterminated block comment", line, col)
            }
            ParseError::InvalidNullishMix { line, col } => write!(
                f,
                "{}:{}: cannot mix `??` with `||` or `&&` without parentheses",
                line, col
            ),
            ParseError::InvalidSyntax { line, col, message } => {
                write!(f, "{}:{}: {}", line, col, message)
            }
            ParseError::MaxDepthExceeded { line, col, limit } => write!(
                f,
                "{}:{}: maximum parse depth ({}) exceeded",
                line, col, limit
            ),
        }
    }
}

// ===========================================================================
// ES2024 Typed AST
// ===========================================================================

/// Whether the parsed unit is a classic script or an ES module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceType {
    Script,
    Module,
}

/// Top-level parsed ES2024 program.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub body: Vec<Stmt>,
    pub strict: bool,
    pub source_type: SourceType,
}

/// Variable declaration kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarKind {
    Var,
    Let,
    Const,
}

/// A single declarator inside `var` / `let` / `const`.
#[derive(Clone, Debug, PartialEq)]
pub struct VarDeclarator {
    pub id: Pattern,
    pub init: Option<Expr>,
    pub span: Span,
}

/// Initializer clause in a classic `for (init; test; update)` loop.
#[derive(Clone, Debug, PartialEq)]
pub enum ForInit {
    VarDecl {
        kind: VarKind,
        decls: Vec<VarDeclarator>,
    },
    Expr(Expr),
}

/// Left-hand side of a `for..in` or `for..of` loop.
#[derive(Clone, Debug, PartialEq)]
pub enum ForEachLeft {
    VarDecl { kind: VarKind, id: Pattern },
    Pattern(Pattern),
}

/// A `case` or `default` clause inside a `switch` statement.
#[derive(Clone, Debug, PartialEq)]
pub struct SwitchCase {
    pub test: Option<Expr>,
    pub consequent: Vec<Stmt>,
}

/// `catch` clause of a `try` statement (`param` is `None` for ES2019+ optional catch binding).
#[derive(Clone, Debug, PartialEq)]
pub struct CatchClause {
    pub param: Option<Pattern>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// Function declaration (`function`, `async function`, `function*`, `async function*`).
#[derive(Clone, Debug, PartialEq)]
pub struct FuncDecl {
    pub name: String,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
    pub is_async: bool,
    pub is_generator: bool,
    pub span: Span,
}

/// Class declaration or expression body.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassDecl {
    pub name: Option<String>,
    pub super_class: Option<Box<Expr>>,
    pub members: Vec<ClassMember>,
    pub span: Span,
}

/// A member inside a `class { ... }` body.
#[derive(Clone, Debug, PartialEq)]
pub enum ClassMember {
    Method(MethodDef),
    Field(FieldDef),
    StaticBlock(Vec<Stmt>),
}

/// Kind of class or object method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MethodKind {
    Constructor,
    Method,
    Get,
    Set,
}

/// A method definition in a class or object literal.
#[derive(Clone, Debug, PartialEq)]
pub struct MethodDef {
    pub key: PropertyKey,
    pub kind: MethodKind,
    pub is_static: bool,
    pub is_async: bool,
    pub is_generator: bool,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// A class field definition (public, `#private`, or `static`).
#[derive(Clone, Debug, PartialEq)]
pub struct FieldDef {
    pub key: PropertyKey,
    pub is_static: bool,
    pub init: Option<Expr>,
    pub span: Span,
}

/// Property / member key.
#[derive(Clone, Debug, PartialEq)]
pub enum PropertyKey {
    Ident(String),
    Private(String),
    String(String),
    Number(f64),
    Computed(Box<Expr>),
}

/// Function / method / arrow parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub pattern: Pattern,
    pub default: Option<Expr>,
    pub is_rest: bool,
    pub span: Span,
}

/// Binding / destructuring pattern.
#[derive(Clone, Debug, PartialEq)]
pub enum Pattern {
    Ident(String),
    Array {
        elements: Vec<Option<Pattern>>,
        rest: Option<Box<Pattern>>,
    },
    Object {
        props: Vec<ObjectPatProp>,
        rest: Option<Box<Pattern>>,
    },
    Assign {
        left: Box<Pattern>,
        right: Box<Expr>,
    },
    /// Member expression target (valid only in destructuring assignments).
    Member(Box<Expr>),
}

/// Single property in an object destructuring pattern.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectPatProp {
    pub key: PropertyKey,
    pub value: Pattern,
    pub shorthand: bool,
}

/// ES module `import` specifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportSpecifier {
    Default(String),
    Namespace(String),
    Named { imported: String, local: String },
}

/// ES module `import` declaration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportDecl {
    pub specifiers: Vec<ImportSpecifier>,
    pub source: String,
    pub span: Span,
}

/// Named export specifier `local as exported`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportSpecifier {
    pub local: String,
    pub exported: String,
}

/// ES module `export` declaration.
#[derive(Clone, Debug, PartialEq)]
pub enum ExportDecl {
    DefaultExpr(Expr),
    DefaultFunc(FuncDecl),
    DefaultClass(ClassDecl),
    Decl(Box<Stmt>),
    Named {
        specifiers: Vec<ExportSpecifier>,
        source: Option<String>,
    },
    All {
        exported: Option<String>,
        source: String,
    },
}

/// ES2024 Statement AST node.
#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Empty,
    Block(Vec<Stmt>),
    Expr(Expr),
    VarDecl {
        kind: VarKind,
        decls: Vec<VarDeclarator>,
        span: Span,
    },
    If {
        test: Expr,
        consequent: Box<Stmt>,
        alternate: Option<Box<Stmt>>,
    },
    While {
        test: Expr,
        body: Box<Stmt>,
    },
    DoWhile {
        body: Box<Stmt>,
        test: Expr,
    },
    For {
        init: Option<ForInit>,
        test: Option<Expr>,
        update: Option<Expr>,
        body: Box<Stmt>,
    },
    ForIn {
        left: ForEachLeft,
        right: Expr,
        body: Box<Stmt>,
    },
    ForOf {
        is_await: bool,
        left: ForEachLeft,
        right: Expr,
        body: Box<Stmt>,
    },
    Switch {
        discriminant: Expr,
        cases: Vec<SwitchCase>,
    },
    Return(Option<Expr>),
    Break(Option<String>),
    Continue(Option<String>),
    Throw(Expr),
    Try {
        block: Vec<Stmt>,
        handler: Option<CatchClause>,
        finalizer: Option<Vec<Stmt>>,
    },
    FuncDecl(FuncDecl),
    ClassDecl(ClassDecl),
    Import(ImportDecl),
    Export(ExportDecl),
    Labeled {
        label: String,
        body: Box<Stmt>,
    },
    Debugger,
}

/// BigInt literal (e.g. `123n`, `1_000_000n`, `0xffn`, `0b1010n`, `0o77n`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigIntLit {
    /// Normalized digits without underscores, prefix (`0x`/`0b`/`0o`), or trailing `n`.
    pub digits: String,
    /// Numeric radix: 2, 8, 10, or 16.
    pub radix: u8,
}

impl BigIntLit {
    /// Attempts to convert the BigInt literal to `u128`.
    pub fn to_u128(&self) -> Option<u128> {
        u128::from_str_radix(&self.digits, self.radix as u32).ok()
    }
}

/// Segment of a template literal.
#[derive(Clone, Debug, PartialEq)]
pub enum TemplatePart {
    Cooked(String),
    Expr(Expr),
}

/// Element of an array literal.
#[derive(Clone, Debug, PartialEq)]
pub enum ArrayElement {
    Expr(Expr),
    Spread(Expr),
}

/// Property of an object literal.
#[derive(Clone, Debug, PartialEq)]
pub enum ObjectProp {
    KeyValue { key: PropertyKey, value: Expr },
    Shorthand(String),
    Method(MethodDef),
    Spread(Expr),
}

/// Argument in a function or `new` call.
#[derive(Clone, Debug, PartialEq)]
pub enum CallArg {
    Expr(Expr),
    Spread(Expr),
}

/// Property access target in a member expression.
#[derive(Clone, Debug, PartialEq)]
pub enum MemberProp {
    Ident(String),
    Private(String),
    Computed(Box<Expr>),
}

/// Body of an arrow function.
#[derive(Clone, Debug, PartialEq)]
pub enum ArrowBody {
    Expr(Box<Expr>),
    Block(Vec<Stmt>),
}

/// Unary prefix operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Not,
    BitNot,
    Plus,
    Neg,
    TypeOf,
    Void,
    Delete,
}

/// Prefix/postfix update operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateOp {
    Inc,
    Dec,
}

/// Binary arithmetic, comparison, bitwise, and relational operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Exp,
    Eq,
    Neq,
    StrictEq,
    StrictNeq,
    Lt,
    Lte,
    Gt,
    Gte,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
    In,
    InstanceOf,
}

/// Short-circuiting logical operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicalOp {
    And,
    Or,
    Nullish,
}

/// Assignment and compound/logical assignment operators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
    ModAssign,
    ExpAssign,
    BitAndAssign,
    BitOrAssign,
    BitXorAssign,
    ShlAssign,
    ShrAssign,
    UShrAssign,
    AndAssign,
    OrAssign,
    NullishAssign,
}

/// Target of an assignment expression.
#[derive(Clone, Debug, PartialEq)]
pub enum AssignTarget {
    Expr(Box<Expr>),
    Pattern(Pattern),
}

/// ES2024 Expression AST node.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Null,
    Bool(bool),
    Number(f64),
    BigInt(BigIntLit),
    String(String),
    Template {
        tag: Option<Box<Expr>>,
        parts: Vec<TemplatePart>,
    },
    Ident(String),
    PrivateIdent(String),
    This,
    Super,
    Array(Vec<Option<ArrayElement>>),
    Object(Vec<ObjectProp>),
    Function {
        name: Option<String>,
        params: Vec<Param>,
        body: Vec<Stmt>,
        is_async: bool,
        is_generator: bool,
    },
    Arrow {
        params: Vec<Param>,
        body: ArrowBody,
        is_async: bool,
    },
    Class(ClassDecl),
    Unary {
        op: UnaryOp,
        arg: Box<Expr>,
    },
    Update {
        op: UpdateOp,
        arg: Box<Expr>,
        prefix: bool,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Logical {
        op: LogicalOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Assign {
        op: AssignOp,
        left: AssignTarget,
        right: Box<Expr>,
    },
    Conditional {
        test: Box<Expr>,
        consequent: Box<Expr>,
        alternate: Box<Expr>,
    },
    Sequence(Vec<Expr>),
    Member {
        object: Box<Expr>,
        property: MemberProp,
        optional: bool,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<CallArg>,
        optional: bool,
    },
    New {
        callee: Box<Expr>,
        args: Vec<CallArg>,
    },
    Await(Box<Expr>),
    Yield {
        arg: Option<Box<Expr>>,
        delegate: bool,
    },
    ImportCall(Box<Expr>),
}

// ===========================================================================
// Lexer (256-byte ASCII class LUT + SWAR 8-byte scanning + zero-copy tokens)
// ===========================================================================

const CC_IDENT_START: u8 = 1 << 0;
const CC_IDENT_CONT: u8 = 1 << 1;
const CC_HWS: u8 = 1 << 2;

const CHAR_CLASS: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let mut flags = 0u8;
        if b == b' ' || b == b'\t' || b == 0x0B || b == 0x0C {
            flags |= CC_HWS;
        }
        if b >= b'0' && b <= b'9' {
            flags |= CC_IDENT_CONT;
        }
        if (b >= b'a' && b <= b'z')
            || (b >= b'A' && b <= b'Z')
            || b == b'_'
            || b == b'$'
            || b >= 0x80
        {
            flags |= CC_IDENT_START | CC_IDENT_CONT;
        }
        table[i] = flags;
        i += 1;
    }
    table
};

const HEX_TABLE: [u8; 256] = {
    let mut table = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 10 {
        table[b'0' as usize + i] = i as u8;
        i += 1;
    }
    let mut j = 0usize;
    while j < 6 {
        table[b'a' as usize + j] = (10 + j) as u8;
        table[b'A' as usize + j] = (10 + j) as u8;
        j += 1;
    }
    table
};

#[inline(always)]
fn is_ident_start(b: u8) -> bool {
    (CHAR_CLASS[b as usize] & CC_IDENT_START) != 0
}

#[inline(always)]
fn is_ident_continue(b: u8) -> bool {
    (CHAR_CLASS[b as usize] & CC_IDENT_CONT) != 0
}

#[inline(always)]
fn hex_val(b: u8) -> Option<u32> {
    let v = HEX_TABLE[b as usize];
    if v == 0xFF {
        None
    } else {
        Some(v as u32)
    }
}

#[inline(always)]
fn has_zero_byte(v: u64) -> bool {
    (v.wrapping_sub(0x0101_0101_0101_0101) & !v & 0x8080_8080_8080_8080) != 0
}

#[inline(always)]
fn has_byte(v: u64, b: u8) -> bool {
    has_zero_byte(v ^ (0x0101_0101_0101_0101u64 * (b as u64)))
}

#[inline(always)]
fn load_u64(bytes: &[u8], pos: usize) -> u64 {
    let chunk: [u8; 8] = bytes[pos..pos + 8].try_into().unwrap();
    u64::from_ne_bytes(chunk)
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TokenTag {
    Eof = 0,
    Ident,
    PrivateIdent,
    Number,
    BigInt,
    String,
    NoSubTemplate,
    TemplateHead,
    TemplateMiddle,
    TemplateTail,
    // Keywords (contiguous block: KwBreak..=KwYield)
    KwBreak,
    KwCase,
    KwCatch,
    KwClass,
    KwConst,
    KwContinue,
    KwDebugger,
    KwDefault,
    KwDelete,
    KwDo,
    KwElse,
    KwExport,
    KwExtends,
    KwFalse,
    KwFinally,
    KwFor,
    KwFunction,
    KwIf,
    KwImport,
    KwIn,
    KwInstanceOf,
    KwLet,
    KwNew,
    KwNull,
    KwReturn,
    KwSuper,
    KwSwitch,
    KwThis,
    KwThrow,
    KwTrue,
    KwTry,
    KwTypeOf,
    KwVar,
    KwVoid,
    KwWhile,
    KwWith,
    KwYield,
    // Assignment operators (contiguous block: Eq..=NullishAssign)
    Eq,
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,
    PercentAssign,
    StarStarAssign,
    AmpAssign,
    PipeAssign,
    CaretAssign,
    ShlAssign,
    ShrAssign,
    UShrAssign,
    AmpAmpAssign,
    PipePipeAssign,
    NullishAssign,
    // Other punctuators
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Colon,
    Dot,
    Ellipsis,
    Question,
    QuestionDot,
    Nullish,
    Arrow,
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    Percent,
    PlusPlus,
    MinusMinus,
    Bang,
    Tilde,
    EqEq,
    EqEqEq,
    BangEq,
    BangEqEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Shl,
    Shr,
    UShr,
    Amp,
    Pipe,
    Caret,
    AmpAmp,
    PipePipe,
}

const KW_FIRST: u8 = TokenTag::KwBreak as u8;
const KW_LAST: u8 = TokenTag::KwYield as u8;

const KEYWORD_STRS: [&str; 37] = [
    "break",
    "case",
    "catch",
    "class",
    "const",
    "continue",
    "debugger",
    "default",
    "delete",
    "do",
    "else",
    "export",
    "extends",
    "false",
    "finally",
    "for",
    "function",
    "if",
    "import",
    "in",
    "instanceof",
    "let",
    "new",
    "null",
    "return",
    "super",
    "switch",
    "this",
    "throw",
    "true",
    "try",
    "typeof",
    "var",
    "void",
    "while",
    "with",
    "yield",
];

const ASSIGN_FIRST: u8 = TokenTag::Eq as u8;
const ASSIGN_LAST: u8 = TokenTag::NullishAssign as u8;

const ASSIGN_OPS: [AssignOp; 16] = [
    AssignOp::Assign,
    AssignOp::AddAssign,
    AssignOp::SubAssign,
    AssignOp::MulAssign,
    AssignOp::DivAssign,
    AssignOp::ModAssign,
    AssignOp::ExpAssign,
    AssignOp::BitAndAssign,
    AssignOp::BitOrAssign,
    AssignOp::BitXorAssign,
    AssignOp::ShlAssign,
    AssignOp::ShrAssign,
    AssignOp::UShrAssign,
    AssignOp::AndAssign,
    AssignOp::OrAssign,
    AssignOp::NullishAssign,
];

const FLAG_NEWLINE_BEFORE: u8 = 1 << 0;
const FLAG_ESCAPED: u8 = 1 << 1;
const FLAG_RADIX_SHIFT: u8 = 2;

#[derive(Clone, Copy)]
struct Token {
    kind: TokenTag,
    flags: u8,
    start: u32,
    end: u32,
    aux: u32,
}

impl Token {
    #[inline(always)]
    fn had_newline_before(self) -> bool {
        (self.flags & FLAG_NEWLINE_BEFORE) != 0
    }

    #[inline(always)]
    fn is_escaped(self) -> bool {
        (self.flags & FLAG_ESCAPED) != 0
    }

    #[inline(always)]
    fn bigint_radix(self) -> u8 {
        match (self.flags >> FLAG_RADIX_SHIFT) & 3 {
            0 => 10,
            1 => 16,
            2 => 2,
            _ => 8,
        }
    }
}

#[inline(always)]
fn encode_radix_flag(radix: u8) -> u8 {
    let code = match radix {
        10 => 0u8,
        16 => 1u8,
        2 => 2u8,
        _ => 3u8,
    };
    code << FLAG_RADIX_SHIFT
}

struct TokenBuf<'a> {
    src: &'a str,
    tokens: Vec<Token>,
    eof_idx: usize,
    numbers: Vec<f64>,
    escaped_strings: Vec<String>,
    line_starts: Vec<u32>,
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line_starts: Vec<u32>,
    numbers: Vec<f64>,
    escaped_strings: Vec<String>,
    template_brace_depths: Vec<usize>,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        let mut line_starts = Vec::with_capacity((src.len() / 40).clamp(8, 65_536));
        line_starts.push(0);
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line_starts,
            numbers: Vec::new(),
            escaped_strings: Vec::new(),
            template_brace_depths: Vec::new(),
        }
    }

    #[cold]
    fn line_col(&self, pos: usize) -> (usize, usize) {
        let idx = self
            .line_starts
            .partition_point(|&s| (s as usize) <= pos)
            .saturating_sub(1);
        let line_start = self.line_starts[idx] as usize;
        (idx + 1, (pos - line_start) + 1)
    }

    #[inline(always)]
    fn push_number(&mut self, val: f64) -> u32 {
        let idx = self.numbers.len() as u32;
        self.numbers.push(val);
        idx
    }

    #[inline(always)]
    fn push_escaped_string(&mut self, s: String) -> u32 {
        let idx = self.escaped_strings.len() as u32;
        self.escaped_strings.push(s);
        idx
    }

    #[inline]
    fn skip_ws_and_comments(&mut self) -> Result<bool, ParseError> {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut pos = self.pos;
        let mut saw_newline = false;

        loop {
            if pos >= len {
                break;
            }
            let b = bytes[pos];
            if b == b' ' {
                pos += 1;
                while pos + 8 <= len && load_u64(bytes, pos) == 0x2020_2020_2020_2020 {
                    pos += 8;
                }
                while pos < len && (CHAR_CLASS[bytes[pos] as usize] & CC_HWS) != 0 {
                    pos += 1;
                }
                continue;
            }
            if b == b'\n' {
                pos += 1;
                self.line_starts.push(pos as u32);
                saw_newline = true;
                continue;
            }
            if b == b'\r' {
                pos += 1;
                if pos < len && bytes[pos] == b'\n' {
                    pos += 1;
                    self.line_starts.push(pos as u32);
                }
                saw_newline = true;
                continue;
            }
            if (CHAR_CLASS[b as usize] & CC_HWS) != 0 {
                pos += 1;
                while pos < len && (CHAR_CLASS[bytes[pos] as usize] & CC_HWS) != 0 {
                    pos += 1;
                }
                continue;
            }
            if b == b'/' && pos + 1 < len {
                let next = bytes[pos + 1];
                if next == b'/' {
                    pos += 2;
                    while pos + 8 <= len {
                        let w = load_u64(bytes, pos);
                        if !has_byte(w, b'\n') && !has_byte(w, b'\r') {
                            pos += 8;
                        } else {
                            break;
                        }
                    }
                    while pos < len {
                        let c = bytes[pos];
                        if c == b'\n' || c == b'\r' {
                            break;
                        }
                        pos += 1;
                    }
                    continue;
                }
                if next == b'*' {
                    let comment_start = pos;
                    pos += 2;
                    let mut closed = false;
                    while pos < len {
                        while pos + 8 <= len {
                            let w = load_u64(bytes, pos);
                            if !has_byte(w, b'*') && !has_byte(w, b'\n') && !has_byte(w, b'\r') {
                                pos += 8;
                            } else {
                                break;
                            }
                        }
                        if pos >= len {
                            break;
                        }
                        let c = bytes[pos];
                        pos += 1;
                        if c == b'\n' {
                            self.line_starts.push(pos as u32);
                            saw_newline = true;
                        } else if c == b'\r' {
                            saw_newline = true;
                        } else if c == b'*' && pos < len && bytes[pos] == b'/' {
                            pos += 1;
                            closed = true;
                            break;
                        }
                    }
                    if !closed {
                        self.pos = pos;
                        let (line, col) = self.line_col(comment_start);
                        return Err(ParseError::UnterminatedComment { line, col });
                    }
                    continue;
                }
            }
            break;
        }
        self.pos = pos;
        Ok(saw_newline)
    }

    fn tokenize_all(mut self) -> Result<TokenBuf<'a>, ParseError> {
        if self.bytes.len() > u32::MAX as usize {
            return Err(ParseError::InvalidSyntax {
                line: 1,
                col: 1,
                message: "source exceeds 4 GiB limit".to_string(),
            });
        }
        let mut out = Vec::with_capacity((self.bytes.len() / 4).clamp(16, 1 << 20));
        let len = self.bytes.len();

        loop {
            let had_newline = self.skip_ws_and_comments()?;
            let nl_flag = if had_newline { FLAG_NEWLINE_BEFORE } else { 0 };
            let start = self.pos;

            if start >= len {
                let eof_idx = out.len();
                let eof_tok = Token {
                    kind: TokenTag::Eof,
                    flags: nl_flag,
                    start: start as u32,
                    end: start as u32,
                    aux: 0,
                };
                // 3 sentinel Eof tokens allow direct indexing for cur(), peek1(), peek2().
                out.push(eof_tok);
                out.push(eof_tok);
                out.push(eof_tok);
                return Ok(TokenBuf {
                    src: self.src,
                    tokens: out,
                    eof_idx,
                    numbers: self.numbers,
                    escaped_strings: self.escaped_strings,
                    line_starts: self.line_starts,
                });
            }

            let b = self.bytes[start];
            let tok = if is_ident_start(b) {
                let mut pos = start + 1;
                let bytes = self.bytes;
                while pos < len && is_ident_continue(bytes[pos]) {
                    pos += 1;
                }
                self.pos = pos;
                let kind = keyword_or_ident(&bytes[start..pos]);
                Token {
                    kind,
                    flags: nl_flag,
                    start: start as u32,
                    end: pos as u32,
                    aux: 0,
                }
            } else {
                match b {
                    b'"' | b'\'' => self.lex_string(b, nl_flag, start)?,
                    b'`' => {
                        self.pos = start + 1;
                        self.lex_template_chunk(true, nl_flag, start)?
                    }
                    b'{' => {
                        self.pos = start + 1;
                        if let Some(top) = self.template_brace_depths.last_mut() {
                            *top += 1;
                        }
                        Token {
                            kind: TokenTag::LBrace,
                            flags: nl_flag,
                            start: start as u32,
                            end: (start + 1) as u32,
                            aux: 0,
                        }
                    }
                    b'}' => {
                        self.pos = start + 1;
                        if let Some(top) = self.template_brace_depths.last_mut() {
                            if *top > 0 {
                                *top -= 1;
                                Token {
                                    kind: TokenTag::RBrace,
                                    flags: nl_flag,
                                    start: start as u32,
                                    end: (start + 1) as u32,
                                    aux: 0,
                                }
                            } else {
                                self.template_brace_depths.pop();
                                self.lex_template_chunk(false, nl_flag, start)?
                            }
                        } else {
                            Token {
                                kind: TokenTag::RBrace,
                                flags: nl_flag,
                                start: start as u32,
                                end: (start + 1) as u32,
                                aux: 0,
                            }
                        }
                    }
                    b'#' => {
                        self.pos = start + 1;
                        if self.pos >= len || !is_ident_start(self.bytes[self.pos]) {
                            let (line, col) = self.line_col(start);
                            return Err(ParseError::InvalidSyntax {
                                line,
                                col,
                                message: "expected identifier".to_string(),
                            });
                        }
                        let mut pos = self.pos + 1;
                        let bytes = self.bytes;
                        while pos < len && is_ident_continue(bytes[pos]) {
                            pos += 1;
                        }
                        self.pos = pos;
                        Token {
                            kind: TokenTag::PrivateIdent,
                            flags: nl_flag,
                            start: start as u32,
                            end: pos as u32,
                            aux: 0,
                        }
                    }
                    b'0'..=b'9' => self.lex_number(nl_flag, start)?,
                    b'.' if start + 1 < len && self.bytes[start + 1].is_ascii_digit() => {
                        self.lex_number(nl_flag, start)?
                    }
                    _ => self.lex_punct(nl_flag, start)?,
                }
            };
            out.push(tok);
        }
    }

    #[inline]
    fn lex_string(&mut self, quote: u8, nl_flag: u8, start: usize) -> Result<Token, ParseError> {
        let bytes = self.bytes;
        let len = bytes.len();
        let content_start = start + 1;
        let mut pos = content_start;

        // Fast unescaped path: SWAR 8-byte scan, zero heap allocations.
        loop {
            while pos + 8 <= len {
                let w = load_u64(bytes, pos);
                if !has_byte(w, quote)
                    && !has_byte(w, b'\\')
                    && !has_byte(w, b'\n')
                    && !has_byte(w, b'\r')
                {
                    pos += 8;
                } else {
                    break;
                }
            }
            if pos >= len {
                let (line, col) = self.line_col(start);
                return Err(ParseError::UnterminatedString { line, col });
            }
            let c = bytes[pos];
            if c == quote {
                let end = pos + 1;
                self.pos = end;
                return Ok(Token {
                    kind: TokenTag::String,
                    flags: nl_flag,
                    start: start as u32,
                    end: end as u32,
                    aux: 0,
                });
            }
            if c == b'\\' {
                break;
            }
            if c == b'\n' || c == b'\r' {
                let (line, col) = self.line_col(start);
                return Err(ParseError::UnterminatedString { line, col });
            }
            pos += 1;
        }

        // Slow escaped path: copy prefix slice and decode escapes chunk-by-chunk.
        let mut buf = String::with_capacity((pos - content_start) + 16);
        buf.push_str(&self.src[content_start..pos]);
        self.pos = pos;

        loop {
            self.pos += 1; // skip `\`
            self.lex_escape(&mut buf, start)?;
            let seg_start = self.pos;
            let mut p = seg_start;
            loop {
                while p + 8 <= len {
                    let w = load_u64(bytes, p);
                    if !has_byte(w, quote)
                        && !has_byte(w, b'\\')
                        && !has_byte(w, b'\n')
                        && !has_byte(w, b'\r')
                    {
                        p += 8;
                    } else {
                        break;
                    }
                }
                if p >= len {
                    let (line, col) = self.line_col(start);
                    return Err(ParseError::UnterminatedString { line, col });
                }
                let c = bytes[p];
                if c == quote {
                    buf.push_str(&self.src[seg_start..p]);
                    let end = p + 1;
                    self.pos = end;
                    let aux = self.push_escaped_string(buf);
                    return Ok(Token {
                        kind: TokenTag::String,
                        flags: nl_flag | FLAG_ESCAPED,
                        start: start as u32,
                        end: end as u32,
                        aux,
                    });
                }
                if c == b'\\' {
                    buf.push_str(&self.src[seg_start..p]);
                    self.pos = p;
                    break;
                }
                if c == b'\n' || c == b'\r' {
                    let (line, col) = self.line_col(start);
                    return Err(ParseError::UnterminatedString { line, col });
                }
                p += 1;
            }
        }
    }

    #[inline]
    fn lex_template_chunk(
        &mut self,
        is_head: bool,
        nl_flag: u8,
        start: usize,
    ) -> Result<Token, ParseError> {
        let bytes = self.bytes;
        let len = bytes.len();
        let content_start = self.pos;
        let mut pos = content_start;

        // Fast unescaped path: handles multi-line templates with zero allocation.
        loop {
            while pos + 8 <= len {
                let w = load_u64(bytes, pos);
                if !has_byte(w, b'`')
                    && !has_byte(w, b'$')
                    && !has_byte(w, b'\\')
                    && !has_byte(w, b'\n')
                {
                    pos += 8;
                } else {
                    break;
                }
            }
            if pos >= len {
                let (line, col) = self.line_col(start);
                return Err(ParseError::UnterminatedTemplate { line, col });
            }
            let c = bytes[pos];
            if c == b'`' {
                let end = pos + 1;
                self.pos = end;
                let kind = if is_head {
                    TokenTag::NoSubTemplate
                } else {
                    TokenTag::TemplateTail
                };
                return Ok(Token {
                    kind,
                    flags: nl_flag,
                    start: start as u32,
                    end: end as u32,
                    aux: 0,
                });
            }
            if c == b'$' && pos + 1 < len && bytes[pos + 1] == b'{' {
                let end = pos + 2;
                self.pos = end;
                self.template_brace_depths.push(0);
                let kind = if is_head {
                    TokenTag::TemplateHead
                } else {
                    TokenTag::TemplateMiddle
                };
                return Ok(Token {
                    kind,
                    flags: nl_flag,
                    start: start as u32,
                    end: end as u32,
                    aux: 0,
                });
            }
            if c == b'\\' {
                break;
            }
            pos += 1;
            if c == b'\n' {
                self.line_starts.push(pos as u32);
            }
        }

        // Slow escaped path
        let mut buf = String::with_capacity((pos - content_start) + 16);
        buf.push_str(&self.src[content_start..pos]);
        self.pos = pos;

        loop {
            self.pos += 1; // skip `\`
            self.lex_escape(&mut buf, start)?;
            let seg_start = self.pos;
            let mut p = seg_start;
            loop {
                while p + 8 <= len {
                    let w = load_u64(bytes, p);
                    if !has_byte(w, b'`')
                        && !has_byte(w, b'$')
                        && !has_byte(w, b'\\')
                        && !has_byte(w, b'\n')
                    {
                        p += 8;
                    } else {
                        break;
                    }
                }
                if p >= len {
                    let (line, col) = self.line_col(start);
                    return Err(ParseError::UnterminatedTemplate { line, col });
                }
                let c = bytes[p];
                if c == b'`' {
                    buf.push_str(&self.src[seg_start..p]);
                    let end = p + 1;
                    self.pos = end;
                    let aux = self.push_escaped_string(buf);
                    let kind = if is_head {
                        TokenTag::NoSubTemplate
                    } else {
                        TokenTag::TemplateTail
                    };
                    return Ok(Token {
                        kind,
                        flags: nl_flag | FLAG_ESCAPED,
                        start: start as u32,
                        end: end as u32,
                        aux,
                    });
                }
                if c == b'$' && p + 1 < len && bytes[p + 1] == b'{' {
                    buf.push_str(&self.src[seg_start..p]);
                    let end = p + 2;
                    self.pos = end;
                    self.template_brace_depths.push(0);
                    let aux = self.push_escaped_string(buf);
                    let kind = if is_head {
                        TokenTag::TemplateHead
                    } else {
                        TokenTag::TemplateMiddle
                    };
                    return Ok(Token {
                        kind,
                        flags: nl_flag | FLAG_ESCAPED,
                        start: start as u32,
                        end: end as u32,
                        aux,
                    });
                }
                if c == b'\\' {
                    buf.push_str(&self.src[seg_start..p]);
                    self.pos = p;
                    break;
                }
                p += 1;
                if c == b'\n' {
                    self.line_starts.push(p as u32);
                }
            }
        }
    }

    fn lex_escape(&mut self, buf: &mut String, tok_start: usize) -> Result<(), ParseError> {
        let bytes = self.bytes;
        let len = bytes.len();
        if self.pos >= len {
            let (line, col) = self.line_col(tok_start);
            return Err(ParseError::UnterminatedString { line, col });
        }
        let esc = bytes[self.pos];
        self.pos += 1;
        match esc {
            b'n' => buf.push('\n'),
            b'r' => buf.push('\r'),
            b't' => buf.push('\t'),
            b'\\' => buf.push('\\'),
            b'\'' => buf.push('\''),
            b'"' => buf.push('"'),
            b'`' => buf.push('`'),
            b'$' => buf.push('$'),
            b'0' => buf.push('\0'),
            b'\n' => {
                self.line_starts.push(self.pos as u32);
            }
            b'\r' => {
                if self.pos < len && bytes[self.pos] == b'\n' {
                    self.pos += 1;
                    self.line_starts.push(self.pos as u32);
                }
            }
            b'x' => {
                let mut val: u32 = 0;
                for _ in 0..2 {
                    if self.pos >= len {
                        let (line, col) = self.line_col(tok_start);
                        return Err(ParseError::InvalidSyntax {
                            line,
                            col,
                            message: "invalid hex escape".to_string(),
                        });
                    }
                    let b = bytes[self.pos];
                    self.pos += 1;
                    let Some(d) = hex_val(b) else {
                        let (line, col) = self.line_col(tok_start);
                        return Err(ParseError::InvalidSyntax {
                            line,
                            col,
                            message: "invalid hex escape".to_string(),
                        });
                    };
                    val = (val << 4) | d;
                }
                if let Some(ch) = char::from_u32(val) {
                    buf.push(ch);
                }
            }
            b'u' => {
                if self.pos < len && bytes[self.pos] == b'{' {
                    self.pos += 1;
                    let mut val: u32 = 0;
                    let mut count = 0usize;
                    while self.pos < len {
                        let c = bytes[self.pos];
                        self.pos += 1;
                        if c == b'}' {
                            break;
                        }
                        let Some(d) = hex_val(c) else {
                            let (line, col) = self.line_col(tok_start);
                            return Err(ParseError::InvalidSyntax {
                                line,
                                col,
                                message: "invalid unicode escape".to_string(),
                            });
                        };
                        val = (val << 4) | d;
                        count += 1;
                    }
                    if count == 0 {
                        let (line, col) = self.line_col(tok_start);
                        return Err(ParseError::InvalidSyntax {
                            line,
                            col,
                            message: "empty unicode escape".to_string(),
                        });
                    }
                    if let Some(ch) = char::from_u32(val) {
                        buf.push(ch);
                    }
                } else {
                    let mut val: u32 = 0;
                    for _ in 0..4 {
                        if self.pos >= len {
                            let (line, col) = self.line_col(tok_start);
                            return Err(ParseError::InvalidSyntax {
                                line,
                                col,
                                message: "invalid unicode escape".to_string(),
                            });
                        }
                        let b = bytes[self.pos];
                        self.pos += 1;
                        let Some(d) = hex_val(b) else {
                            let (line, col) = self.line_col(tok_start);
                            return Err(ParseError::InvalidSyntax {
                                line,
                                col,
                                message: "invalid unicode escape".to_string(),
                            });
                        };
                        val = (val << 4) | d;
                    }
                    if let Some(ch) = char::from_u32(val) {
                        buf.push(ch);
                    }
                }
            }
            other if other < 0x80 => buf.push(other as char),
            _ => {
                // Multi-byte UTF-8 character after backslash: decode full scalar cleanly.
                if let Some(ch) = self.src[self.pos - 1..].chars().next() {
                    self.pos += ch.len_utf8() - 1;
                    buf.push(ch);
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn scan_digits_radix(
        &mut self,
        radix: u8,
        tok_start: usize,
    ) -> Result<(usize, bool, u128, bool), ParseError> {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut pos = self.pos;
        let mut count = 0usize;
        let mut has_sep = false;
        let mut prev_sep = false;
        let mut acc: u128 = 0;
        let mut overflow = false;
        let radix_u128 = radix as u128;

        while pos < len {
            let c = bytes[pos];
            if c == b'_' {
                if count == 0 || prev_sep {
                    self.pos = pos;
                    let (line, col) = self.line_col(tok_start);
                    return Err(ParseError::InvalidNumber {
                        line,
                        col,
                        message: "invalid numeric separator placement".to_string(),
                    });
                }
                has_sep = true;
                prev_sep = true;
                pos += 1;
                continue;
            }
            let d = HEX_TABLE[c as usize];
            if d < radix {
                prev_sep = false;
                count += 1;
                if !overflow {
                    match acc.checked_mul(radix_u128).and_then(|v| v.checked_add(d as u128)) {
                        Some(v) => acc = v,
                        None => overflow = true,
                    }
                }
                pos += 1;
            } else {
                break;
            }
        }
        self.pos = pos;
        if prev_sep {
            let (line, col) = self.line_col(tok_start);
            return Err(ParseError::InvalidNumber {
                line,
                col,
                message: "trailing numeric separator".to_string(),
            });
        }
        Ok((count, has_sep, acc, overflow))
    }

    #[inline]
    fn scan_dec_digits(&mut self, tok_start: usize) -> Result<(usize, bool, u64), ParseError> {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut pos = self.pos;
        let mut count = 0usize;
        let mut has_sep = false;
        let mut prev_sep = false;
        let mut acc: u64 = 0;

        while pos < len {
            let c = bytes[pos];
            if c.is_ascii_digit() {
                prev_sep = false;
                count += 1;
                if count <= 15 {
                    acc = acc * 10 + (c - b'0') as u64;
                }
                pos += 1;
            } else if c == b'_' {
                if count == 0 || prev_sep {
                    self.pos = pos;
                    let (line, col) = self.line_col(tok_start);
                    return Err(ParseError::InvalidNumber {
                        line,
                        col,
                        message: "invalid numeric separator placement".to_string(),
                    });
                }
                has_sep = true;
                prev_sep = true;
                pos += 1;
            } else {
                break;
            }
        }
        self.pos = pos;
        if prev_sep {
            let (line, col) = self.line_col(tok_start);
            return Err(ParseError::InvalidNumber {
                line,
                col,
                message: "trailing numeric separator".to_string(),
            });
        }
        Ok((count, has_sep, acc))
    }

    fn lex_number(&mut self, nl_flag: u8, start: usize) -> Result<Token, ParseError> {
        let bytes = self.bytes;
        let len = bytes.len();

        // Prefixed integer: 0x, 0b, 0o
        if bytes[start] == b'0' && start + 1 < len {
            let p = bytes[start + 1];
            if matches!(p, b'x' | b'X' | b'b' | b'B' | b'o' | b'O') {
                self.pos = start + 2;
                let radix: u8 = match p {
                    b'x' | b'X' => 16,
                    b'b' | b'B' => 2,
                    _ => 8,
                };
                let digits_start = self.pos;
                let (count, has_sep, acc, overflow) = self.scan_digits_radix(radix, start)?;
                let digits_end = self.pos;
                if count == 0 {
                    let (line, col) = self.line_col(start);
                    return Err(ParseError::InvalidNumber {
                        line,
                        col,
                        message: "expected digits after radix prefix".to_string(),
                    });
                }
                if self.pos < len && bytes[self.pos] == b'n' {
                    self.pos += 1;
                    let rflag = encode_radix_flag(radix);
                    if !has_sep {
                        return Ok(Token {
                            kind: TokenTag::BigInt,
                            flags: nl_flag | rflag,
                            start: start as u32,
                            end: self.pos as u32,
                            aux: 0,
                        });
                    }
                    let mut cleaned = String::with_capacity(count);
                    for &ch in &bytes[digits_start..digits_end] {
                        if ch != b'_' {
                            cleaned.push(ch as char);
                        }
                    }
                    let aux = self.push_escaped_string(cleaned);
                    return Ok(Token {
                        kind: TokenTag::BigInt,
                        flags: nl_flag | rflag | FLAG_ESCAPED,
                        start: start as u32,
                        end: self.pos as u32,
                        aux,
                    });
                }
                if overflow {
                    let (line, col) = self.line_col(start);
                    return Err(ParseError::InvalidNumber {
                        line,
                        col,
                        message: "integer literal overflow".to_string(),
                    });
                }
                let aux = self.push_number(acc as f64);
                return Ok(Token {
                    kind: TokenTag::Number,
                    flags: nl_flag,
                    start: start as u32,
                    end: self.pos as u32,
                    aux,
                });
            }
        }

        let mut has_sep = false;
        let mut is_float = false;
        let mut int_count = 0usize;
        let mut int_acc = 0u64;

        if bytes[start] != b'.' {
            let (c, sep, acc) = self.scan_dec_digits(start)?;
            int_count = c;
            has_sep |= sep;
            int_acc = acc;
        }

        // Fast path: plain decimal integer <= 15 digits (exact in IEEE-754 f64, zero parse/alloc).
        let next = if self.pos < len { bytes[self.pos] } else { 0 };
        if next != b'.' && next != b'e' && next != b'E' && next != b'n' && int_count > 0 && int_count <= 15 {
            let aux = self.push_number(int_acc as f64);
            return Ok(Token {
                kind: TokenTag::Number,
                flags: nl_flag,
                start: start as u32,
                end: self.pos as u32,
                aux,
            });
        }

        if self.pos < len && bytes[self.pos] == b'.' {
            is_float = true;
            self.pos += 1;
            if self.pos < len && bytes[self.pos].is_ascii_digit() {
                let (_, sep, _) = self.scan_dec_digits(start)?;
                has_sep |= sep;
            } else if self.pos < len && bytes[self.pos] == b'_' {
                let (line, col) = self.line_col(start);
                return Err(ParseError::InvalidNumber {
                    line,
                    col,
                    message: "numeric separator cannot follow decimal point".to_string(),
                });
            }
        }

        if self.pos < len && matches!(bytes[self.pos], b'e' | b'E') {
            is_float = true;
            self.pos += 1;
            if self.pos < len && matches!(bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let (exp_count, sep, _) = self.scan_dec_digits(start)?;
            has_sep |= sep;
            if exp_count == 0 {
                let (line, col) = self.line_col(start);
                return Err(ParseError::InvalidNumber {
                    line,
                    col,
                    message: "missing exponent digits".to_string(),
                });
            }
        }

        let num_end = self.pos;

        if self.pos < len && bytes[self.pos] == b'n' {
            if is_float {
                let (line, col) = self.line_col(start);
                return Err(ParseError::InvalidNumber {
                    line,
                    col,
                    message: "BigInt literal cannot have fractional or exponent part".to_string(),
                });
            }
            self.pos += 1;
            if !has_sep {
                return Ok(Token {
                    kind: TokenTag::BigInt,
                    flags: nl_flag,
                    start: start as u32,
                    end: self.pos as u32,
                    aux: 0,
                });
            }
            let mut cleaned = String::with_capacity(int_count);
            for &ch in &bytes[start..num_end] {
                if ch != b'_' {
                    cleaned.push(ch as char);
                }
            }
            let aux = self.push_escaped_string(cleaned);
            return Ok(Token {
                kind: TokenTag::BigInt,
                flags: nl_flag | FLAG_ESCAPED,
                start: start as u32,
                end: self.pos as u32,
                aux,
            });
        }

        let val: f64 = if !has_sep {
            let slice = &self.src[start..num_end];
            slice.parse().map_err(|_| {
                let (line, col) = self.line_col(start);
                ParseError::InvalidNumber {
                    line,
                    col,
                    message: format!("failed to parse number `{}`", slice),
                }
            })?
        } else {
            let raw = &bytes[start..num_end];
            if raw.len() <= 64 {
                let mut stack_buf = [0u8; 64];
                let mut n = 0usize;
                for &ch in raw {
                    if ch != b'_' {
                        stack_buf[n] = ch;
                        n += 1;
                    }
                }
                let s = core::str::from_utf8(&stack_buf[..n]).unwrap();
                s.parse().map_err(|_| {
                    let (line, col) = self.line_col(start);
                    ParseError::InvalidNumber {
                        line,
                        col,
                        message: format!("failed to parse number `{}`", s),
                    }
                })?
            } else {
                let mut cleaned = String::with_capacity(raw.len());
                for &ch in raw {
                    if ch != b'_' {
                        cleaned.push(ch as char);
                    }
                }
                cleaned.parse().map_err(|_| {
                    let (line, col) = self.line_col(start);
                    ParseError::InvalidNumber {
                        line,
                        col,
                        message: format!("failed to parse number `{}`", cleaned),
                    }
                })?
            }
        };

        let aux = self.push_number(val);
        Ok(Token {
            kind: TokenTag::Number,
            flags: nl_flag,
            start: start as u32,
            end: num_end as u32,
            aux,
        })
    }

    #[inline]
    fn lex_punct(&mut self, nl_flag: u8, start: usize) -> Result<Token, ParseError> {
        let bytes = self.bytes;
        let len = bytes.len();
        let b = bytes[start];
        let b1 = if start + 1 < len { bytes[start + 1] } else { 0 };
        let b2 = if start + 2 < len { bytes[start + 2] } else { 0 };
        let b3 = if start + 3 < len { bytes[start + 3] } else { 0 };

        let (kind, width): (TokenTag, usize) = match b {
            b'(' => (TokenTag::LParen, 1),
            b')' => (TokenTag::RParen, 1),
            b'[' => (TokenTag::LBracket, 1),
            b']' => (TokenTag::RBracket, 1),
            b';' => (TokenTag::Semi, 1),
            b',' => (TokenTag::Comma, 1),
            b':' => (TokenTag::Colon, 1),
            b'~' => (TokenTag::Tilde, 1),
            b'.' => {
                if b1 == b'.' && b2 == b'.' {
                    (TokenTag::Ellipsis, 3)
                } else {
                    (TokenTag::Dot, 1)
                }
            }
            b'?' => match b1 {
                b'?' => {
                    if b2 == b'=' {
                        (TokenTag::NullishAssign, 3)
                    } else {
                        (TokenTag::Nullish, 2)
                    }
                }
                b'.' if !(b2 >= b'0' && b2 <= b'9') => (TokenTag::QuestionDot, 2),
                _ => (TokenTag::Question, 1),
            },
            b'+' => match b1 {
                b'+' => (TokenTag::PlusPlus, 2),
                b'=' => (TokenTag::PlusAssign, 2),
                _ => (TokenTag::Plus, 1),
            },
            b'-' => match b1 {
                b'-' => (TokenTag::MinusMinus, 2),
                b'=' => (TokenTag::MinusAssign, 2),
                _ => (TokenTag::Minus, 1),
            },
            b'*' => match b1 {
                b'*' => {
                    if b2 == b'=' {
                        (TokenTag::StarStarAssign, 3)
                    } else {
                        (TokenTag::StarStar, 2)
                    }
                }
                b'=' => (TokenTag::StarAssign, 2),
                _ => (TokenTag::Star, 1),
            },
            b'/' => {
                if b1 == b'=' {
                    (TokenTag::SlashAssign, 2)
                } else {
                    (TokenTag::Slash, 1)
                }
            }
            b'%' => {
                if b1 == b'=' {
                    (TokenTag::PercentAssign, 2)
                } else {
                    (TokenTag::Percent, 1)
                }
            }
            b'=' => match b1 {
                b'>' => (TokenTag::Arrow, 2),
                b'=' => {
                    if b2 == b'=' {
                        (TokenTag::EqEqEq, 3)
                    } else {
                        (TokenTag::EqEq, 2)
                    }
                }
                _ => (TokenTag::Eq, 1),
            },
            b'!' => match b1 {
                b'=' => {
                    if b2 == b'=' {
                        (TokenTag::BangEqEq, 3)
                    } else {
                        (TokenTag::BangEq, 2)
                    }
                }
                _ => (TokenTag::Bang, 1),
            },
            b'<' => match b1 {
                b'<' => {
                    if b2 == b'=' {
                        (TokenTag::ShlAssign, 3)
                    } else {
                        (TokenTag::Shl, 2)
                    }
                }
                b'=' => (TokenTag::LtEq, 2),
                _ => (TokenTag::Lt, 1),
            },
            b'>' => match b1 {
                b'>' => match b2 {
                    b'>' => {
                        if b3 == b'=' {
                            (TokenTag::UShrAssign, 4)
                        } else {
                            (TokenTag::UShr, 3)
                        }
                    }
                    b'=' => (TokenTag::ShrAssign, 3),
                    _ => (TokenTag::Shr, 2),
                },
                b'=' => (TokenTag::GtEq, 2),
                _ => (TokenTag::Gt, 1),
            },
            b'&' => match b1 {
                b'&' => {
                    if b2 == b'=' {
                        (TokenTag::AmpAmpAssign, 3)
                    } else {
                        (TokenTag::AmpAmp, 2)
                    }
                }
                b'=' => (TokenTag::AmpAssign, 2),
                _ => (TokenTag::Amp, 1),
            },
            b'|' => match b1 {
                b'|' => {
                    if b2 == b'=' {
                        (TokenTag::PipePipeAssign, 3)
                    } else {
                        (TokenTag::PipePipe, 2)
                    }
                }
                b'=' => (TokenTag::PipeAssign, 2),
                _ => (TokenTag::Pipe, 1),
            },
            b'^' => {
                if b1 == b'=' {
                    (TokenTag::CaretAssign, 2)
                } else {
                    (TokenTag::Caret, 1)
                }
            }
            other => {
                let (line, col) = self.line_col(start);
                return Err(ParseError::InvalidSyntax {
                    line,
                    col,
                    message: format!("unexpected character `{}`", other as char),
                });
            }
        };

        let end = start + width;
        self.pos = end;
        Ok(Token {
            kind,
            flags: nl_flag,
            start: start as u32,
            end: end as u32,
            aux: 0,
        })
    }
}

#[inline]
fn keyword_or_ident(word: &[u8]) -> TokenTag {
    match word.len() {
        2 => match word {
            b"do" => TokenTag::KwDo,
            b"if" => TokenTag::KwIf,
            b"in" => TokenTag::KwIn,
            _ => TokenTag::Ident,
        },
        3 => match word {
            b"for" => TokenTag::KwFor,
            b"let" => TokenTag::KwLet,
            b"new" => TokenTag::KwNew,
            b"try" => TokenTag::KwTry,
            b"var" => TokenTag::KwVar,
            _ => TokenTag::Ident,
        },
        4 => match word {
            b"case" => TokenTag::KwCase,
            b"else" => TokenTag::KwElse,
            b"null" => TokenTag::KwNull,
            b"this" => TokenTag::KwThis,
            b"true" => TokenTag::KwTrue,
            b"void" => TokenTag::KwVoid,
            b"with" => TokenTag::KwWith,
            _ => TokenTag::Ident,
        },
        5 => match word {
            b"break" => TokenTag::KwBreak,
            b"catch" => TokenTag::KwCatch,
            b"class" => TokenTag::KwClass,
            b"const" => TokenTag::KwConst,
            b"false" => TokenTag::KwFalse,
            b"super" => TokenTag::KwSuper,
            b"throw" => TokenTag::KwThrow,
            b"while" => TokenTag::KwWhile,
            b"yield" => TokenTag::KwYield,
            _ => TokenTag::Ident,
        },
        6 => match word {
            b"delete" => TokenTag::KwDelete,
            b"export" => TokenTag::KwExport,
            b"import" => TokenTag::KwImport,
            b"return" => TokenTag::KwReturn,
            b"switch" => TokenTag::KwSwitch,
            b"typeof" => TokenTag::KwTypeOf,
            _ => TokenTag::Ident,
        },
        7 => match word {
            b"default" => TokenTag::KwDefault,
            b"extends" => TokenTag::KwExtends,
            b"finally" => TokenTag::KwFinally,
            _ => TokenTag::Ident,
        },
        8 => match word {
            b"continue" => TokenTag::KwContinue,
            b"debugger" => TokenTag::KwDebugger,
            b"function" => TokenTag::KwFunction,
            _ => TokenTag::Ident,
        },
        10 if word == b"instanceof" => TokenTag::KwInstanceOf,
        _ => TokenTag::Ident,
    }
}

// ===========================================================================
// Recursive-Descent & Pratt Expression Parser
// ===========================================================================

/// Tracks unparenthesized logical operator kind for ES2020+ `??` mixing check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LogicalKind {
    None,
    Nullish,
    OrAnd,
}

/// ES2024 Parser.
pub struct Es2024Parser {
    _private: (),
}

impl Es2024Parser {
    /// Parses an ES2024 script or module from source text.
    pub fn parse(src: &str, source_type: SourceType) -> Result<Program, ParseError> {
        let buf = Lexer::new(src).tokenize_all()?;
        let mut parser = Parser {
            buf,
            pos: 0,
            depth: 0,
            speculative: 0,
            last_line_idx: 0,
            source_type,
        };
        parser.parse_program()
    }

    /// Convenience helper for parsing a script (`SourceType::Script`).
    pub fn parse_script(src: &str) -> Result<Program, ParseError> {
        Self::parse(src, SourceType::Script)
    }

    /// Convenience helper for parsing an ES module (`SourceType::Module`).
    pub fn parse_module(src: &str) -> Result<Program, ParseError> {
        Self::parse(src, SourceType::Module)
    }
}

struct Parser<'a> {
    buf: TokenBuf<'a>,
    pos: usize,
    depth: usize,
    speculative: usize,
    last_line_idx: usize,
    source_type: SourceType,
}

impl<'a> Parser<'a> {
    #[inline(always)]
    fn enter_depth(&mut self) -> Result<(), ParseError> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            let sp = self.cur_span();
            return Err(ParseError::MaxDepthExceeded {
                line: sp.line,
                col: sp.col,
                limit: MAX_PARSE_DEPTH,
            });
        }
        Ok(())
    }

    #[inline(always)]
    fn leave_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    #[inline(always)]
    fn cur(&self) -> Token {
        self.buf.tokens[self.pos]
    }

    #[inline(always)]
    fn peek1(&self) -> Token {
        self.buf.tokens[self.pos + 1]
    }

    #[inline(always)]
    fn peek2(&self) -> Token {
        self.buf.tokens[self.pos + 2]
    }

    #[inline]
    fn span_of(&mut self, tok: Token) -> Span {
        let start = tok.start as usize;
        let end = tok.end as usize;
        let ls = &self.buf.line_starts;
        let len = ls.len();
        let mut idx = self.last_line_idx;
        if !(start >= ls[idx] as usize && (idx + 1 == len || start < ls[idx + 1] as usize)) {
            if idx + 1 < len
                && start >= ls[idx + 1] as usize
                && (idx + 2 == len || start < ls[idx + 2] as usize)
            {
                idx += 1;
            } else {
                idx = ls
                    .partition_point(|&s| (s as usize) <= start)
                    .saturating_sub(1);
            }
            self.last_line_idx = idx;
        }
        Span {
            start,
            end,
            line: idx + 1,
            col: (start - ls[idx] as usize) + 1,
        }
    }

    #[inline]
    fn cur_span(&mut self) -> Span {
        let tok = self.cur();
        self.span_of(tok)
    }

    #[inline(always)]
    fn at(&self, kind: TokenTag) -> bool {
        self.cur().kind == kind
    }

    #[inline(always)]
    fn at_eof(&self) -> bool {
        self.cur().kind == TokenTag::Eof
    }

    #[inline(always)]
    fn ident_slice(&self, tok: Token) -> &'a str {
        &self.buf.src[tok.start as usize..tok.end as usize]
    }

    #[inline(always)]
    fn private_ident_slice(&self, tok: Token) -> &'a str {
        &self.buf.src[(tok.start as usize + 1)..tok.end as usize]
    }

    #[inline(always)]
    fn take_escaped(&mut self, idx: usize) -> String {
        if self.speculative == 0 {
            core::mem::take(&mut self.buf.escaped_strings[idx])
        } else {
            self.buf.escaped_strings[idx].clone()
        }
    }

    #[inline(always)]
    fn string_value(&mut self, tok: Token) -> String {
        if tok.is_escaped() {
            self.take_escaped(tok.aux as usize)
        } else {
            self.buf.src[(tok.start as usize + 1)..(tok.end as usize - 1)].to_string()
        }
    }

    #[inline(always)]
    fn template_value(&mut self, tok: Token) -> String {
        if tok.is_escaped() {
            self.take_escaped(tok.aux as usize)
        } else {
            let trim_end = match tok.kind {
                TokenTag::TemplateHead | TokenTag::TemplateMiddle => 2,
                _ => 1,
            };
            self.buf.src[(tok.start as usize + 1)..(tok.end as usize - trim_end)].to_string()
        }
    }

    #[inline(always)]
    fn bigint_value(&mut self, tok: Token) -> BigIntLit {
        let radix = tok.bigint_radix();
        let digits = if tok.is_escaped() {
            self.take_escaped(tok.aux as usize)
        } else {
            let prefix_len = if radix == 10 { 0 } else { 2 };
            self.buf.src[(tok.start as usize + prefix_len)..(tok.end as usize - 1)].to_string()
        };
        BigIntLit { digits, radix }
    }

    #[inline(always)]
    fn number_value(&self, tok: Token) -> f64 {
        self.buf.numbers[tok.aux as usize]
    }

    #[inline(always)]
    fn at_contextual(&self, name: &str) -> bool {
        let tok = self.cur();
        tok.kind == TokenTag::Ident && self.ident_slice(tok) == name
    }

    #[inline(always)]
    fn bump(&mut self) {
        if self.pos < self.buf.eof_idx {
            self.pos += 1;
        }
    }

    #[inline(always)]
    fn eat(&mut self, kind: TokenTag) -> bool {
        if self.cur().kind == kind {
            self.bump();
            true
        } else {
            false
        }
    }

    #[cold]
    fn format_token_debug(&self, tok: Token) -> String {
        match tok.kind {
            TokenTag::Ident => format!("Ident({:?})", self.ident_slice(tok)),
            TokenTag::PrivateIdent => format!("PrivateIdent({:?})", self.private_ident_slice(tok)),
            TokenTag::Number => format!("Number({:?})", self.number_value(tok)),
            TokenTag::BigInt => {
                let radix = tok.bigint_radix();
                let digits = if tok.is_escaped() {
                    self.buf.escaped_strings[tok.aux as usize].clone()
                } else {
                    let prefix_len = if radix == 10 { 0 } else { 2 };
                    self.buf.src[(tok.start as usize + prefix_len)..(tok.end as usize - 1)]
                        .to_string()
                };
                format!("BigInt({:?})", BigIntLit { digits, radix })
            }
            TokenTag::String => {
                let s = if tok.is_escaped() {
                    self.buf.escaped_strings[tok.aux as usize].as_str()
                } else {
                    &self.buf.src[(tok.start as usize + 1)..(tok.end as usize - 1)]
                };
                format!("String({:?})", s)
            }
            TokenTag::NoSubTemplate
            | TokenTag::TemplateHead
            | TokenTag::TemplateMiddle
            | TokenTag::TemplateTail => {
                let s = if tok.is_escaped() {
                    self.buf.escaped_strings[tok.aux as usize].as_str()
                } else {
                    let trim_end = match tok.kind {
                        TokenTag::TemplateHead | TokenTag::TemplateMiddle => 2,
                        _ => 1,
                    };
                    &self.buf.src[(tok.start as usize + 1)..(tok.end as usize - trim_end)]
                };
                format!("{:?}({:?})", tok.kind, s)
            }
            other => format!("{:?}", other),
        }
    }

    #[cold]
    fn unexpected_token(&mut self, tok: Token, expected: &str) -> ParseError {
        let sp = self.span_of(tok);
        let found = self.format_token_debug(tok);
        ParseError::UnexpectedToken {
            line: sp.line,
            col: sp.col,
            found,
            expected: expected.to_string(),
        }
    }

    #[inline]
    fn expect(&mut self, kind: TokenTag, label: &str) -> Result<Token, ParseError> {
        let tok = self.cur();
        if tok.kind == kind {
            self.bump();
            Ok(tok)
        } else if tok.kind == TokenTag::Eof {
            let sp = self.span_of(tok);
            Err(ParseError::UnexpectedEof {
                line: sp.line,
                col: sp.col,
                expected: label.to_string(),
            })
        } else {
            Err(self.unexpected_token(tok, label))
        }
    }

    #[inline]
    fn expect_ident(&mut self) -> Result<String, ParseError> {
        let tok = self.cur();
        match tok.kind {
            TokenTag::Ident => {
                let name = self.ident_slice(tok).to_string();
                self.bump();
                Ok(name)
            }
            TokenTag::KwLet => {
                self.bump();
                Ok("let".to_string())
            }
            TokenTag::KwYield => {
                self.bump();
                Ok("yield".to_string())
            }
            _ => Err(self.unexpected_token(tok, "identifier")),
        }
    }

    #[inline]
    fn expect_property_name_str(&mut self) -> Result<String, ParseError> {
        let tok = self.cur();
        self.bump();
        if tok.kind == TokenTag::Ident {
            return Ok(self.ident_slice(tok).to_string());
        }
        let disc = tok.kind as u8;
        if disc >= KW_FIRST && disc <= KW_LAST {
            return Ok(KEYWORD_STRS[(disc - KW_FIRST) as usize].to_string());
        }
        Err(self.unexpected_token(tok, "property name"))
    }

    #[inline]
    fn consume_semi(&mut self) -> Result<(), ParseError> {
        let tok = self.cur();
        if tok.kind == TokenTag::Semi {
            self.bump();
            return Ok(());
        }
        if tok.kind == TokenTag::Eof || tok.kind == TokenTag::RBrace || tok.had_newline_before() {
            return Ok(());
        }
        Err(self.unexpected_token(tok, "`;` or newline"))
    }

    // -----------------------------------------------------------------------
    // Program & Statements
    // -----------------------------------------------------------------------

    fn parse_program(&mut self) -> Result<Program, ParseError> {
        let cap = (self.buf.eof_idx / 16).clamp(4, 1024);
        let mut body = Vec::with_capacity(cap);
        while !self.at_eof() {
            body.push(self.parse_stmt()?);
        }
        let has_use_strict = has_use_strict_directive(&body);
        let strict = self.source_type == SourceType::Module || has_use_strict;
        Ok(Program {
            body,
            strict,
            source_type: self.source_type,
        })
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.enter_depth()?;
        let res = self.parse_stmt_inner();
        self.leave_depth();
        res
    }

    fn parse_stmt_inner(&mut self) -> Result<Stmt, ParseError> {
        let tok = self.cur();
        match tok.kind {
            TokenTag::Semi => {
                self.bump();
                Ok(Stmt::Empty)
            }
            TokenTag::LBrace => {
                let stmts = self.parse_block_stmts()?;
                Ok(Stmt::Block(stmts))
            }
            TokenTag::KwVar => self.parse_var_stmt(VarKind::Var),
            TokenTag::KwLet => self.parse_var_stmt(VarKind::Let),
            TokenTag::KwConst => self.parse_var_stmt(VarKind::Const),
            TokenTag::KwIf => self.parse_if_stmt(),
            TokenTag::KwWhile => self.parse_while_stmt(),
            TokenTag::KwDo => self.parse_do_while_stmt(),
            TokenTag::KwFor => self.parse_for_stmt(),
            TokenTag::KwSwitch => self.parse_switch_stmt(),
            TokenTag::KwReturn => self.parse_return_stmt(),
            TokenTag::KwBreak => self.parse_break_stmt(),
            TokenTag::KwContinue => self.parse_continue_stmt(),
            TokenTag::KwThrow => self.parse_throw_stmt(),
            TokenTag::KwTry => self.parse_try_stmt(),
            TokenTag::KwFunction => {
                let f = self.parse_func_decl(false)?;
                Ok(Stmt::FuncDecl(f))
            }
            TokenTag::KwClass => {
                let c = self.parse_class(true)?;
                Ok(Stmt::ClassDecl(c))
            }
            TokenTag::KwImport
                if !matches!(self.peek1().kind, TokenTag::LParen | TokenTag::Dot) =>
            {
                let imp = self.parse_import_decl()?;
                Ok(Stmt::Import(imp))
            }
            TokenTag::KwExport => {
                let exp = self.parse_export_decl()?;
                Ok(Stmt::Export(exp))
            }
            TokenTag::KwDebugger => {
                self.bump();
                self.consume_semi()?;
                Ok(Stmt::Debugger)
            }
            TokenTag::Ident => {
                let next = self.peek1();
                if next.kind == TokenTag::KwFunction
                    && !next.had_newline_before()
                    && self.ident_slice(tok) == "async"
                {
                    self.bump(); // consume `async`
                    let f = self.parse_func_decl(true)?;
                    return Ok(Stmt::FuncDecl(f));
                }
                if next.kind == TokenTag::Colon {
                    let label = self.ident_slice(tok).to_string();
                    self.bump(); // ident
                    self.bump(); // `:`
                    let body = self.parse_stmt()?;
                    return Ok(Stmt::Labeled {
                        label,
                        body: Box::new(body),
                    });
                }
                let expr = self.parse_expr()?;
                self.consume_semi()?;
                Ok(Stmt::Expr(expr))
            }
            _ => {
                let expr = self.parse_expr()?;
                self.consume_semi()?;
                Ok(Stmt::Expr(expr))
            }
        }
    }

    fn parse_block_stmts(&mut self) -> Result<Vec<Stmt>, ParseError> {
        self.enter_depth()?;
        let res = (|| {
            self.expect(TokenTag::LBrace, "`{`")?;
            if self.eat(TokenTag::RBrace) {
                return Ok(Vec::new());
            }
            let mut stmts = Vec::with_capacity(4);
            while !self.at(TokenTag::RBrace) && !self.at_eof() {
                stmts.push(self.parse_stmt()?);
            }
            self.expect(TokenTag::RBrace, "`}`")?;
            Ok(stmts)
        })();
        self.leave_depth();
        res
    }

    fn parse_var_stmt(&mut self, kind: VarKind) -> Result<Stmt, ParseError> {
        let span = self.cur_span();
        self.bump(); // var / let / const
        let decls = self.parse_var_declarators(true)?;
        self.consume_semi()?;
        Ok(Stmt::VarDecl { kind, decls, span })
    }

    fn parse_var_declarators(&mut self, allow_in: bool) -> Result<Vec<VarDeclarator>, ParseError> {
        let mut decls = Vec::with_capacity(1);
        loop {
            let span = self.cur_span();
            let id = self.parse_pattern()?;
            let init = if self.eat(TokenTag::Eq) {
                Some(self.parse_assignment_expr(allow_in)?)
            } else {
                None
            };
            decls.push(VarDeclarator { id, init, span });
            if !self.eat(TokenTag::Comma) {
                break;
            }
        }
        Ok(decls)
    }

    fn parse_if_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.bump(); // `if`
        self.expect(TokenTag::LParen, "`(`")?;
        let test = self.parse_expr()?;
        self.expect(TokenTag::RParen, "`)`")?;
        let consequent = Box::new(self.parse_stmt()?);
        let alternate = if self.eat(TokenTag::KwElse) {
            Some(Box::new(self.parse_stmt()?))
        } else {
            None
        };
        Ok(Stmt::If {
            test,
            consequent,
            alternate,
        })
    }

    fn parse_while_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.bump(); // `while`
        self.expect(TokenTag::LParen, "`(`")?;
        let test = self.parse_expr()?;
        self.expect(TokenTag::RParen, "`)`")?;
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::While { test, body })
    }

    fn parse_do_while_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.bump(); // `do`
        let body = Box::new(self.parse_stmt()?);
        self.expect(TokenTag::KwWhile, "`while`")?;
        self.expect(TokenTag::LParen, "`(`")?;
        let test = self.parse_expr()?;
        self.expect(TokenTag::RParen, "`)`")?;
        let _ = self.eat(TokenTag::Semi);
        Ok(Stmt::DoWhile { body, test })
    }

    fn parse_for_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.bump(); // `for`
        let is_await = if self.at_contextual("await") {
            self.bump();
            true
        } else {
            false
        };
        self.expect(TokenTag::LParen, "`(`")?;

        if is_await {
            let left = self.parse_for_each_left()?;
            if !self.at_contextual("of") {
                let sp = self.cur_span();
                return Err(ParseError::InvalidSyntax {
                    line: sp.line,
                    col: sp.col,
                    message: "`for await` requires `of`".to_string(),
                });
            }
            self.bump(); // `of`
            let right = self.parse_assignment_expr(true)?;
            self.expect(TokenTag::RParen, "`)`")?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::ForOf {
                is_await: true,
                left,
                right,
                body,
            });
        }

        // Empty init: `for (; ...)`
        if self.eat(TokenTag::Semi) {
            return self.finish_classic_for(None);
        }

        // `for (var/let/const ...)` — single-pass pattern parse, zero backtrack/re-parse!
        if matches!(
            self.cur().kind,
            TokenTag::KwVar | TokenTag::KwLet | TokenTag::KwConst
        ) {
            let kind = match self.cur().kind {
                TokenTag::KwVar => VarKind::Var,
                TokenTag::KwLet => VarKind::Let,
                _ => VarKind::Const,
            };
            self.bump();
            let first_span = self.cur_span();
            let pat = self.parse_pattern()?;
            if self.eat(TokenTag::KwIn) {
                let right = self.parse_expr()?;
                self.expect(TokenTag::RParen, "`)`")?;
                let body = Box::new(self.parse_stmt()?);
                return Ok(Stmt::ForIn {
                    left: ForEachLeft::VarDecl { kind, id: pat },
                    right,
                    body,
                });
            }
            if self.at_contextual("of") {
                self.bump();
                let right = self.parse_assignment_expr(true)?;
                self.expect(TokenTag::RParen, "`)`")?;
                let body = Box::new(self.parse_stmt()?);
                return Ok(Stmt::ForOf {
                    is_await: false,
                    left: ForEachLeft::VarDecl { kind, id: pat },
                    right,
                    body,
                });
            }
            let first_init = if self.eat(TokenTag::Eq) {
                Some(self.parse_assignment_expr(false)?)
            } else {
                None
            };
            let mut decls = Vec::with_capacity(1);
            decls.push(VarDeclarator {
                id: pat,
                init: first_init,
                span: first_span,
            });
            while self.eat(TokenTag::Comma) {
                let span = self.cur_span();
                let id = self.parse_pattern()?;
                let init = if self.eat(TokenTag::Eq) {
                    Some(self.parse_assignment_expr(false)?)
                } else {
                    None
                };
                decls.push(VarDeclarator { id, init, span });
            }
            self.expect(TokenTag::Semi, "`;`")?;
            return self.finish_classic_for(Some(ForInit::VarDecl { kind, decls }));
        }

        // Expression or destructuring target
        let expr = self.parse_expr_no_in()?;
        if self.eat(TokenTag::KwIn) {
            let sp = self.cur_span();
            let pat = expr_to_pattern(expr, sp)?;
            let right = self.parse_expr()?;
            self.expect(TokenTag::RParen, "`)`")?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::ForIn {
                left: ForEachLeft::Pattern(pat),
                right,
                body,
            });
        }
        if self.at_contextual("of") {
            self.bump();
            let sp = self.cur_span();
            let pat = expr_to_pattern(expr, sp)?;
            let right = self.parse_assignment_expr(true)?;
            self.expect(TokenTag::RParen, "`)`")?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::ForOf {
                is_await: false,
                left: ForEachLeft::Pattern(pat),
                right,
                body,
            });
        }
        self.expect(TokenTag::Semi, "`;`")?;
        self.finish_classic_for(Some(ForInit::Expr(expr)))
    }

    fn parse_for_each_left(&mut self) -> Result<ForEachLeft, ParseError> {
        if matches!(
            self.cur().kind,
            TokenTag::KwVar | TokenTag::KwLet | TokenTag::KwConst
        ) {
            let kind = match self.cur().kind {
                TokenTag::KwVar => VarKind::Var,
                TokenTag::KwLet => VarKind::Let,
                _ => VarKind::Const,
            };
            self.bump();
            let id = self.parse_pattern()?;
            Ok(ForEachLeft::VarDecl { kind, id })
        } else {
            let pat = self.parse_pattern()?;
            Ok(ForEachLeft::Pattern(pat))
        }
    }

    fn finish_classic_for(&mut self, init: Option<ForInit>) -> Result<Stmt, ParseError> {
        let test = if !self.at(TokenTag::Semi) {
            Some(self.parse_expr()?)
        } else {
            None
        };
        self.expect(TokenTag::Semi, "`;`")?;
        let update = if !self.at(TokenTag::RParen) {
            Some(self.parse_expr()?)
        } else {
            None
        };
        self.expect(TokenTag::RParen, "`)`")?;
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::For {
            init,
            test,
            update,
            body,
        })
    }

    fn parse_switch_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.bump(); // `switch`
        self.expect(TokenTag::LParen, "`(`")?;
        let discriminant = self.parse_expr()?;
        self.expect(TokenTag::RParen, "`)`")?;
        self.expect(TokenTag::LBrace, "`{`")?;
        let mut cases = Vec::with_capacity(4);
        while !self.at(TokenTag::RBrace) && !self.at_eof() {
            let test = if self.eat(TokenTag::KwCase) {
                let e = self.parse_expr()?;
                self.expect(TokenTag::Colon, "`:`")?;
                Some(e)
            } else {
                self.expect(TokenTag::KwDefault, "`case` or `default`")?;
                self.expect(TokenTag::Colon, "`:`")?;
                None
            };
            let mut consequent = Vec::new();
            while !matches!(
                self.cur().kind,
                TokenTag::KwCase | TokenTag::KwDefault | TokenTag::RBrace | TokenTag::Eof
            ) {
                consequent.push(self.parse_stmt()?);
            }
            cases.push(SwitchCase { test, consequent });
        }
        self.expect(TokenTag::RBrace, "`}`")?;
        Ok(Stmt::Switch {
            discriminant,
            cases,
        })
    }

    fn parse_return_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.bump(); // `return`
        let tok = self.cur();
        if tok.kind == TokenTag::Semi
            || tok.kind == TokenTag::RBrace
            || tok.kind == TokenTag::Eof
            || tok.had_newline_before()
        {
            if tok.kind == TokenTag::Semi {
                self.bump();
            }
            return Ok(Stmt::Return(None));
        }
        let expr = self.parse_expr()?;
        self.consume_semi()?;
        Ok(Stmt::Return(Some(expr)))
    }

    fn parse_break_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.bump(); // `break`
        let tok = self.cur();
        let label = if !tok.had_newline_before() && tok.kind == TokenTag::Ident {
            let name = self.ident_slice(tok).to_string();
            self.bump();
            Some(name)
        } else {
            None
        };
        self.consume_semi()?;
        Ok(Stmt::Break(label))
    }

    fn parse_continue_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.bump(); // `continue`
        let tok = self.cur();
        let label = if !tok.had_newline_before() && tok.kind == TokenTag::Ident {
            let name = self.ident_slice(tok).to_string();
            self.bump();
            Some(name)
        } else {
            None
        };
        self.consume_semi()?;
        Ok(Stmt::Continue(label))
    }

    fn parse_throw_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.bump(); // `throw`
        if self.cur().had_newline_before() {
            let sp = self.cur_span();
            return Err(ParseError::InvalidSyntax {
                line: sp.line,
                col: sp.col,
                message: "illegal newline after `throw`".to_string(),
            });
        }
        let expr = self.parse_expr()?;
        self.consume_semi()?;
        Ok(Stmt::Throw(expr))
    }

    fn parse_try_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.bump(); // `try`
        let block = self.parse_block_stmts()?;
        let handler = if self.at(TokenTag::KwCatch) {
            let span = self.cur_span();
            self.bump(); // `catch`
            let param = if self.eat(TokenTag::LParen) {
                let p = self.parse_pattern()?;
                self.expect(TokenTag::RParen, "`)`")?;
                Some(p)
            } else {
                None
            };
            let body = self.parse_block_stmts()?;
            Some(CatchClause { param, body, span })
        } else {
            None
        };
        let finalizer = if self.eat(TokenTag::KwFinally) {
            Some(self.parse_block_stmts()?)
        } else {
            None
        };
        if handler.is_none() && finalizer.is_none() {
            let sp = self.cur_span();
            return Err(ParseError::InvalidSyntax {
                line: sp.line,
                col: sp.col,
                message: "`try` statement requires `catch` or `finally`".to_string(),
            });
        }
        Ok(Stmt::Try {
            block,
            handler,
            finalizer,
        })
    }

    // -----------------------------------------------------------------------
    // Functions & Classes
    // -----------------------------------------------------------------------

    fn parse_func_decl(&mut self, is_async: bool) -> Result<FuncDecl, ParseError> {
        let span = self.cur_span();
        self.expect(TokenTag::KwFunction, "`function`")?;
        let is_generator = self.eat(TokenTag::Star);
        let name = self.expect_ident()?;
        let params = self.parse_param_list()?;
        let body = self.parse_block_stmts()?;
        Ok(FuncDecl {
            name,
            params,
            body,
            is_async,
            is_generator,
            span,
        })
    }

    fn parse_param_list(&mut self) -> Result<Vec<Param>, ParseError> {
        self.expect(TokenTag::LParen, "`(`")?;
        if self.eat(TokenTag::RParen) {
            return Ok(Vec::new());
        }
        let mut params = Vec::with_capacity(2);
        while !self.at(TokenTag::RParen) && !self.at_eof() {
            let span = self.cur_span();
            let is_rest = self.eat(TokenTag::Ellipsis);
            let pattern = self.parse_pattern()?;
            let default = if !is_rest && self.eat(TokenTag::Eq) {
                Some(self.parse_assignment_expr(true)?)
            } else {
                None
            };
            params.push(Param {
                pattern,
                default,
                is_rest,
                span,
            });
            if is_rest {
                if self.at(TokenTag::Comma) {
                    let sp = self.cur_span();
                    return Err(ParseError::InvalidSyntax {
                        line: sp.line,
                        col: sp.col,
                        message: "rest parameter must be last formal parameter".to_string(),
                    });
                }
                break;
            }
            if !self.eat(TokenTag::Comma) {
                break;
            }
        }
        self.expect(TokenTag::RParen, "`)`")?;
        Ok(params)
    }

    fn parse_class(&mut self, require_name: bool) -> Result<ClassDecl, ParseError> {
        self.enter_depth()?;
        let res = (|| {
            let span = self.cur_span();
            self.expect(TokenTag::KwClass, "`class`")?;
            let name = if self.at(TokenTag::Ident) {
                Some(self.expect_ident()?)
            } else if require_name {
                return Err(ParseError::InvalidSyntax {
                    line: span.line,
                    col: span.col,
                    message: "class declaration requires a name".to_string(),
                });
            } else {
                None
            };
            let super_class = if self.eat(TokenTag::KwExtends) {
                Some(Box::new(self.parse_lhs_expr()?))
            } else {
                None
            };
            self.expect(TokenTag::LBrace, "`{`")?;
            let mut members = Vec::with_capacity(4);
            while !self.at(TokenTag::RBrace) && !self.at_eof() {
                if self.eat(TokenTag::Semi) {
                    continue;
                }
                members.push(self.parse_class_member()?);
            }
            self.expect(TokenTag::RBrace, "`}`")?;
            Ok(ClassDecl {
                name,
                super_class,
                members,
                span,
            })
        })();
        self.leave_depth();
        res
    }

    fn parse_class_member(&mut self) -> Result<ClassMember, ParseError> {
        let span = self.cur_span();

        // `static { ... }` initialization block
        if self.at_contextual("static") && self.peek1().kind == TokenTag::LBrace {
            self.bump();
            let stmts = self.parse_block_stmts()?;
            return Ok(ClassMember::StaticBlock(stmts));
        }

        let is_static = if self.at_contextual("static")
            && !matches!(
                self.peek1().kind,
                TokenTag::LParen | TokenTag::Eq | TokenTag::Semi | TokenTag::RBrace
            ) {
            self.bump();
            true
        } else {
            false
        };

        let mut is_async = false;
        let mut is_generator = false;
        let mut kind = MethodKind::Method;

        if self.at_contextual("async")
            && !self.peek1().had_newline_before()
            && !matches!(
                self.peek1().kind,
                TokenTag::LParen | TokenTag::Eq | TokenTag::Semi | TokenTag::RBrace
            )
        {
            self.bump();
            is_async = true;
        }

        if self.eat(TokenTag::Star) {
            is_generator = true;
        } else if !is_async
            && (self.at_contextual("get") || self.at_contextual("set"))
            && !matches!(
                self.peek1().kind,
                TokenTag::LParen | TokenTag::Eq | TokenTag::Semi | TokenTag::RBrace
            )
        {
            let is_get = self.ident_slice(self.cur()) == "get";
            self.bump();
            kind = if is_get {
                MethodKind::Get
            } else {
                MethodKind::Set
            };
        }

        let key = self.parse_property_key()?;

        if self.at(TokenTag::LParen) {
            if !is_static
                && !is_async
                && !is_generator
                && kind == MethodKind::Method
                && matches!(&key, PropertyKey::Ident(n) if n == "constructor")
            {
                kind = MethodKind::Constructor;
            }
            let params = self.parse_param_list()?;
            let body = self.parse_block_stmts()?;
            Ok(ClassMember::Method(MethodDef {
                key,
                kind,
                is_static,
                is_async,
                is_generator,
                params,
                body,
                span,
            }))
        } else {
            if is_async || is_generator || kind != MethodKind::Method {
                return Err(ParseError::InvalidSyntax {
                    line: span.line,
                    col: span.col,
                    message: "expected `(` for class method".to_string(),
                });
            }
            let init = if self.eat(TokenTag::Eq) {
                Some(self.parse_assignment_expr(true)?)
            } else {
                None
            };
            self.consume_semi()?;
            Ok(ClassMember::Field(FieldDef {
                key,
                is_static,
                init,
                span,
            }))
        }
    }

    fn parse_property_key(&mut self) -> Result<PropertyKey, ParseError> {
        let tok = self.cur();
        match tok.kind {
            TokenTag::LBracket => {
                self.bump();
                let expr = self.parse_assignment_expr(true)?;
                self.expect(TokenTag::RBracket, "`]`")?;
                Ok(PropertyKey::Computed(Box::new(expr)))
            }
            TokenTag::PrivateIdent => {
                let n = self.private_ident_slice(tok).to_string();
                self.bump();
                Ok(PropertyKey::Private(n))
            }
            TokenTag::String => {
                let v = self.string_value(tok);
                self.bump();
                Ok(PropertyKey::String(v))
            }
            TokenTag::Number => {
                let v = self.number_value(tok);
                self.bump();
                Ok(PropertyKey::Number(v))
            }
            _ => {
                let name = self.expect_property_name_str()?;
                Ok(PropertyKey::Ident(name))
            }
        }
    }

    // -----------------------------------------------------------------------
    // ES Modules (`import` / `export`)
    // -----------------------------------------------------------------------

    fn parse_import_decl(&mut self) -> Result<ImportDecl, ParseError> {
        let span = self.cur_span();
        self.expect(TokenTag::KwImport, "`import`")?;

        let tok = self.cur();
        if tok.kind == TokenTag::String {
            let source = self.string_value(tok);
            self.bump();
            self.consume_semi()?;
            return Ok(ImportDecl {
                specifiers: Vec::new(),
                source,
                span,
            });
        }

        let mut specifiers = Vec::with_capacity(2);
        if self.at(TokenTag::Ident) {
            let local = self.expect_ident()?;
            specifiers.push(ImportSpecifier::Default(local));
            if self.eat(TokenTag::Comma) {
                self.parse_import_clause_tail(&mut specifiers)?;
            }
        } else {
            self.parse_import_clause_tail(&mut specifiers)?;
        }

        self.expect_contextual("from")?;
        let source = self.expect_string()?;
        self.consume_semi()?;
        Ok(ImportDecl {
            specifiers,
            source,
            span,
        })
    }

    fn parse_import_clause_tail(
        &mut self,
        specifiers: &mut Vec<ImportSpecifier>,
    ) -> Result<(), ParseError> {
        if self.eat(TokenTag::Star) {
            self.expect_contextual("as")?;
            let local = self.expect_ident()?;
            specifiers.push(ImportSpecifier::Namespace(local));
        } else if self.eat(TokenTag::LBrace) {
            while !self.at(TokenTag::RBrace) && !self.at_eof() {
                let imported = self.expect_property_name_str()?;
                let local = if self.at_contextual("as") {
                    self.bump();
                    self.expect_ident()?
                } else {
                    imported.clone()
                };
                specifiers.push(ImportSpecifier::Named { imported, local });
                if !self.eat(TokenTag::Comma) {
                    break;
                }
            }
            self.expect(TokenTag::RBrace, "`}`")?;
        } else {
            let sp = self.cur_span();
            return Err(ParseError::InvalidSyntax {
                line: sp.line,
                col: sp.col,
                message: "expected `* as` or `{ ... }` in import declaration".to_string(),
            });
        }
        Ok(())
    }

    fn parse_export_decl(&mut self) -> Result<ExportDecl, ParseError> {
        self.expect(TokenTag::KwExport, "`export`")?;

        if self.eat(TokenTag::KwDefault) {
            if self.at(TokenTag::KwFunction) {
                let f = self.parse_func_decl_opt_name(false)?;
                return Ok(ExportDecl::DefaultFunc(f));
            }
            if self.at_contextual("async")
                && self.peek1().kind == TokenTag::KwFunction
                && !self.peek1().had_newline_before()
            {
                self.bump();
                let f = self.parse_func_decl_opt_name(true)?;
                return Ok(ExportDecl::DefaultFunc(f));
            }
            if self.at(TokenTag::KwClass) {
                let c = self.parse_class(false)?;
                return Ok(ExportDecl::DefaultClass(c));
            }
            let expr = self.parse_assignment_expr(true)?;
            self.consume_semi()?;
            return Ok(ExportDecl::DefaultExpr(expr));
        }

        if self.eat(TokenTag::Star) {
            let exported = if self.at_contextual("as") {
                self.bump();
                Some(self.expect_property_name_str()?)
            } else {
                None
            };
            self.expect_contextual("from")?;
            let source = self.expect_string()?;
            self.consume_semi()?;
            return Ok(ExportDecl::All { exported, source });
        }

        if self.eat(TokenTag::LBrace) {
            let mut specifiers = Vec::with_capacity(2);
            while !self.at(TokenTag::RBrace) && !self.at_eof() {
                let local = self.expect_property_name_str()?;
                let exported = if self.at_contextual("as") {
                    self.bump();
                    self.expect_property_name_str()?
                } else {
                    local.clone()
                };
                specifiers.push(ExportSpecifier { local, exported });
                if !self.eat(TokenTag::Comma) {
                    break;
                }
            }
            self.expect(TokenTag::RBrace, "`}`")?;
            let source = if self.at_contextual("from") {
                self.bump();
                Some(self.expect_string()?)
            } else {
                None
            };
            self.consume_semi()?;
            return Ok(ExportDecl::Named { specifiers, source });
        }

        let stmt = self.parse_stmt()?;
        Ok(ExportDecl::Decl(Box::new(stmt)))
    }

    fn parse_func_decl_opt_name(&mut self, is_async: bool) -> Result<FuncDecl, ParseError> {
        let span = self.cur_span();
        self.expect(TokenTag::KwFunction, "`function`")?;
        let is_generator = self.eat(TokenTag::Star);
        let name = if self.at(TokenTag::Ident) {
            self.expect_ident()?
        } else {
            "default".to_string()
        };
        let params = self.parse_param_list()?;
        let body = self.parse_block_stmts()?;
        Ok(FuncDecl {
            name,
            params,
            body,
            is_async,
            is_generator,
            span,
        })
    }

    fn expect_contextual(&mut self, word: &str) -> Result<(), ParseError> {
        if self.at_contextual(word) {
            self.bump();
            Ok(())
        } else {
            let tok = self.cur();
            let sp = self.span_of(tok);
            let found = self.format_token_debug(tok);
            Err(ParseError::UnexpectedToken {
                line: sp.line,
                col: sp.col,
                found,
                expected: format!("`{}`", word),
            })
        }
    }

    fn expect_string(&mut self) -> Result<String, ParseError> {
        let tok = self.cur();
        if tok.kind == TokenTag::String {
            let v = self.string_value(tok);
            self.bump();
            Ok(v)
        } else {
            Err(self.unexpected_token(tok, "string literal"))
        }
    }

    // -----------------------------------------------------------------------
    // Patterns (Destructuring)
    // -----------------------------------------------------------------------

    fn parse_pattern(&mut self) -> Result<Pattern, ParseError> {
        self.enter_depth()?;
        let res = match self.cur().kind {
            TokenTag::LBracket => self.parse_array_pattern(),
            TokenTag::LBrace => self.parse_object_pattern(),
            _ => self.expect_ident().map(Pattern::Ident),
        };
        self.leave_depth();
        res
    }

    fn parse_array_pattern(&mut self) -> Result<Pattern, ParseError> {
        self.expect(TokenTag::LBracket, "`[`")?;
        let mut elements = Vec::with_capacity(2);
        let mut rest = None;
        while !self.at(TokenTag::RBracket) && !self.at_eof() {
            if self.eat(TokenTag::Comma) {
                elements.push(None);
                continue;
            }
            if self.eat(TokenTag::Ellipsis) {
                let r = self.parse_pattern()?;
                rest = Some(Box::new(r));
                if self.at(TokenTag::Comma) {
                    let sp = self.cur_span();
                    return Err(ParseError::InvalidSyntax {
                        line: sp.line,
                        col: sp.col,
                        message: "rest element must be last in array pattern".to_string(),
                    });
                }
                break;
            }
            let pat = self.parse_pattern_with_default()?;
            elements.push(Some(pat));
            if !self.eat(TokenTag::Comma) {
                break;
            }
        }
        self.expect(TokenTag::RBracket, "`]`")?;
        Ok(Pattern::Array { elements, rest })
    }

    fn parse_object_pattern(&mut self) -> Result<Pattern, ParseError> {
        self.expect(TokenTag::LBrace, "`{`")?;
        let mut props = Vec::with_capacity(2);
        let mut rest = None;
        while !self.at(TokenTag::RBrace) && !self.at_eof() {
            if self.eat(TokenTag::Ellipsis) {
                let r = self.parse_pattern()?;
                rest = Some(Box::new(r));
                if self.at(TokenTag::Comma) {
                    let sp = self.cur_span();
                    return Err(ParseError::InvalidSyntax {
                        line: sp.line,
                        col: sp.col,
                        message: "rest property must be last in object pattern".to_string(),
                    });
                }
                break;
            }
            let key = self.parse_property_key()?;
            if self.eat(TokenTag::Colon) {
                let value = self.parse_pattern_with_default()?;
                props.push(ObjectPatProp {
                    key,
                    value,
                    shorthand: false,
                });
            } else {
                let name = match &key {
                    PropertyKey::Ident(n) => n.clone(),
                    _ => {
                        let sp = self.cur_span();
                        return Err(ParseError::InvalidSyntax {
                            line: sp.line,
                            col: sp.col,
                            message: "shorthand object pattern requires identifier key".to_string(),
                        });
                    }
                };
                let mut value = Pattern::Ident(name);
                if self.eat(TokenTag::Eq) {
                    let default = self.parse_assignment_expr(true)?;
                    value = Pattern::Assign {
                        left: Box::new(value),
                        right: Box::new(default),
                    };
                }
                props.push(ObjectPatProp {
                    key,
                    value,
                    shorthand: true,
                });
            }
            if !self.eat(TokenTag::Comma) {
                break;
            }
        }
        self.expect(TokenTag::RBrace, "`}`")?;
        Ok(Pattern::Object { props, rest })
    }

    fn parse_pattern_with_default(&mut self) -> Result<Pattern, ParseError> {
        let pat = self.parse_pattern()?;
        if self.eat(TokenTag::Eq) {
            let right = self.parse_assignment_expr(true)?;
            Ok(Pattern::Assign {
                left: Box::new(pat),
                right: Box::new(right),
            })
        } else {
            Ok(pat)
        }
    }

    // -----------------------------------------------------------------------
    // Expressions (Pratt + Recursive Descent)
    // -----------------------------------------------------------------------

    fn parse_expr(&mut self) -> Result<Expr, ParseError> {
        let first = self.parse_assignment_expr(true)?;
        if !self.at(TokenTag::Comma) {
            return Ok(first);
        }
        let mut items = Vec::with_capacity(2);
        items.push(first);
        while self.eat(TokenTag::Comma) {
            items.push(self.parse_assignment_expr(true)?);
        }
        Ok(Expr::Sequence(items))
    }

    fn parse_expr_no_in(&mut self) -> Result<Expr, ParseError> {
        let first = self.parse_assignment_expr(false)?;
        if !self.at(TokenTag::Comma) {
            return Ok(first);
        }
        let mut items = Vec::with_capacity(2);
        items.push(first);
        while self.eat(TokenTag::Comma) {
            items.push(self.parse_assignment_expr(false)?);
        }
        Ok(Expr::Sequence(items))
    }

    #[inline]
    fn has_arrow_after_paren(&self, lparen_pos: usize) -> bool {
        let tokens = &self.buf.tokens;
        let eof = self.buf.eof_idx;
        let mut i = lparen_pos + 1;
        let mut depth: usize = 1;
        while i < eof {
            match tokens[i].kind {
                TokenTag::LParen => depth += 1,
                TokenTag::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        let next = tokens[i + 1];
                        return next.kind == TokenTag::Arrow && !next.had_newline_before();
                    }
                }
                _ => {}
            }
            i += 1;
        }
        false
    }

    fn parse_assignment_expr(&mut self, allow_in: bool) -> Result<Expr, ParseError> {
        self.enter_depth()?;
        let res = self.parse_assignment_expr_inner(allow_in);
        self.leave_depth();
        res
    }

    fn parse_assignment_expr_inner(&mut self, allow_in: bool) -> Result<Expr, ParseError> {
        let cur = self.cur();
        match cur.kind {
            TokenTag::KwYield => {
                self.bump();
                let next = self.cur();
                if next.had_newline_before()
                    || matches!(
                        next.kind,
                        TokenTag::Semi
                            | TokenTag::RBrace
                            | TokenTag::RParen
                            | TokenTag::RBracket
                            | TokenTag::Comma
                            | TokenTag::Colon
                            | TokenTag::Eof
                    )
                {
                    return Ok(Expr::Yield {
                        arg: None,
                        delegate: false,
                    });
                }
                let delegate = self.eat(TokenTag::Star);
                let arg = self.parse_assignment_expr(allow_in)?;
                return Ok(Expr::Yield {
                    arg: Some(Box::new(arg)),
                    delegate,
                });
            }
            TokenTag::Ident => {
                let p1 = self.peek1();
                // Fast zero-alloc check for single-param arrow: `x => ...`
                if p1.kind == TokenTag::Arrow && !p1.had_newline_before() {
                    let span = self.span_of(cur);
                    let name = self.ident_slice(cur).to_string();
                    self.bump(); // ident
                    self.bump(); // `=>`
                    let body = if self.at(TokenTag::LBrace) {
                        ArrowBody::Block(self.parse_block_stmts()?)
                    } else {
                        ArrowBody::Expr(Box::new(self.parse_assignment_expr(allow_in)?))
                    };
                    return Ok(Expr::Arrow {
                        params: vec![Param {
                            pattern: Pattern::Ident(name),
                            default: None,
                            is_rest: false,
                            span,
                        }],
                        body,
                        is_async: false,
                    });
                }
                // Check `async x => ...` or `async (...) => ...`
                if !p1.had_newline_before()
                    && (p1.kind == TokenTag::LParen || p1.kind == TokenTag::Ident)
                    && self.ident_slice(cur) == "async"
                {
                    if p1.kind == TokenTag::Ident {
                        let p2 = self.peek2();
                        if p2.kind == TokenTag::Arrow && !p2.had_newline_before() {
                            self.bump(); // `async`
                            let span = self.span_of(p1);
                            let name = self.ident_slice(p1).to_string();
                            self.bump(); // ident
                            self.bump(); // `=>`
                            let body = if self.at(TokenTag::LBrace) {
                                ArrowBody::Block(self.parse_block_stmts()?)
                            } else {
                                ArrowBody::Expr(Box::new(self.parse_assignment_expr(allow_in)?))
                            };
                            return Ok(Expr::Arrow {
                                params: vec![Param {
                                    pattern: Pattern::Ident(name),
                                    default: None,
                                    is_rest: false,
                                    span,
                                }],
                                body,
                                is_async: true,
                            });
                        }
                    } else if self.has_arrow_after_paren(self.pos + 1) {
                        if let Some(arrow) = self.try_parse_paren_arrow(true, allow_in)? {
                            return Ok(arrow);
                        }
                    }
                }
            }
            TokenTag::LParen => {
                if self.has_arrow_after_paren(self.pos) {
                    if let Some(arrow) = self.try_parse_paren_arrow(false, allow_in)? {
                        return Ok(arrow);
                    }
                }
            }
            _ => {}
        }

        let (lhs, _) = self.parse_binary_bp(0, allow_in)?;

        // Ternary `test ? cons : alt`
        if self.eat(TokenTag::Question) {
            let consequent = self.parse_assignment_expr(true)?;
            self.expect(TokenTag::Colon, "`:`")?;
            let alternate = self.parse_assignment_expr(allow_in)?;
            return Ok(Expr::Conditional {
                test: Box::new(lhs),
                consequent: Box::new(consequent),
                alternate: Box::new(alternate),
            });
        }

        // Assignment operators (`=`, `+=`, `??=`, `||=`, `&&=`, ...)
        if let Some(op) = token_to_assign_op(self.cur().kind) {
            let op_span = self.cur_span();
            self.bump();
            let right = self.parse_assignment_expr(allow_in)?;
            let left = match lhs {
                Expr::Array(_) | Expr::Object(_) => {
                    if op != AssignOp::Assign {
                        return Err(ParseError::InvalidSyntax {
                            line: op_span.line,
                            col: op_span.col,
                            message: "destructuring target only supports `=`".to_string(),
                        });
                    }
                    AssignTarget::Pattern(expr_to_pattern(lhs, op_span)?)
                }
                other => AssignTarget::Expr(Box::new(other)),
            };
            return Ok(Expr::Assign {
                op,
                left,
                right: Box::new(right),
            });
        }

        Ok(lhs)
    }

    #[inline(never)]
    fn try_parse_paren_arrow(
        &mut self,
        is_async: bool,
        allow_in: bool,
    ) -> Result<Option<Expr>, ParseError> {
        let saved = self.pos;
        self.speculative += 1;
        if is_async {
            self.bump(); // consume `async`
        }
        let params = match self.parse_param_list() {
            Ok(p) => p,
            Err(_) => {
                self.speculative -= 1;
                self.pos = saved;
                return Ok(None);
            }
        };
        let tok = self.cur();
        if tok.kind != TokenTag::Arrow || tok.had_newline_before() {
            self.speculative -= 1;
            self.pos = saved;
            return Ok(None);
        }
        self.speculative -= 1;
        self.bump(); // `=>`
        let body = if self.at(TokenTag::LBrace) {
            ArrowBody::Block(self.parse_block_stmts()?)
        } else {
            ArrowBody::Expr(Box::new(self.parse_assignment_expr(allow_in)?))
        };
        Ok(Some(Expr::Arrow {
            params,
            body,
            is_async,
        }))
    }

    /// Pratt expression parser for binary and logical operators.
    fn parse_binary_bp(
        &mut self,
        min_bp: u8,
        allow_in: bool,
    ) -> Result<(Expr, LogicalKind), ParseError> {
        self.enter_depth()?;
        let res = self.parse_binary_bp_inner(min_bp, allow_in);
        self.leave_depth();
        res
    }

    fn parse_binary_bp_inner(
        &mut self,
        min_bp: u8,
        allow_in: bool,
    ) -> Result<(Expr, LogicalKind), ParseError> {
        let lhs_starts_with_paren = self.at(TokenTag::LParen);
        let mut lhs = self.parse_unary_expr()?;
        let mut lhs_log = LogicalKind::None;

        loop {
            let tag = self.cur().kind;
            let (l_bp, r_bp, op_code) = INFIX_BP_TABLE[tag as usize];
            if l_bp == 0 || l_bp < min_bp || (tag == TokenTag::KwIn && !allow_in) {
                break;
            }
            let op_tok = self.cur();

            // ES2016: unary operator cannot be unparenthesized LHS of `**`
            if tag == TokenTag::StarStar
                && !lhs_starts_with_paren
                && matches!(lhs, Expr::Unary { .. } | Expr::Await(_))
            {
                let op_span = self.span_of(op_tok);
                return Err(ParseError::InvalidSyntax {
                    line: op_span.line,
                    col: op_span.col,
                    message: "unary expression on left-hand side of `**` requires parentheses"
                        .to_string(),
                });
            }

            self.bump();
            let (rhs, rhs_log) = self.parse_binary_bp(r_bp, allow_in)?;

            if op_code < LOGICAL_OP_BASE {
                let op = BINARY_OPS[op_code as usize];
                lhs = Expr::Binary {
                    op,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                };
                lhs_log = LogicalKind::None;
            } else {
                let op = LOGICAL_OPS[(op_code - LOGICAL_OP_BASE) as usize];
                match op {
                    LogicalOp::Nullish => {
                        if lhs_log == LogicalKind::OrAnd || rhs_log == LogicalKind::OrAnd {
                            let op_span = self.span_of(op_tok);
                            return Err(ParseError::InvalidNullishMix {
                                line: op_span.line,
                                col: op_span.col,
                            });
                        }
                        lhs_log = LogicalKind::Nullish;
                    }
                    LogicalOp::Or | LogicalOp::And => {
                        if lhs_log == LogicalKind::Nullish || rhs_log == LogicalKind::Nullish {
                            let op_span = self.span_of(op_tok);
                            return Err(ParseError::InvalidNullishMix {
                                line: op_span.line,
                                col: op_span.col,
                            });
                        }
                        lhs_log = LogicalKind::OrAnd;
                    }
                }
                lhs = Expr::Logical {
                    op,
                    left: Box::new(lhs),
                    right: Box::new(rhs),
                };
            }
        }

        Ok((lhs, lhs_log))
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, ParseError> {
        self.enter_depth()?;
        let res = match self.cur().kind {
            TokenTag::Ident if self.ident_slice(self.cur()) == "await" => {
                self.bump();
                self.parse_unary_expr().map(|arg| Expr::Await(Box::new(arg)))
            }
            TokenTag::Bang => {
                self.bump();
                self.parse_unary_expr().map(|arg| Expr::Unary {
                    op: UnaryOp::Not,
                    arg: Box::new(arg),
                })
            }
            TokenTag::Tilde => {
                self.bump();
                self.parse_unary_expr().map(|arg| Expr::Unary {
                    op: UnaryOp::BitNot,
                    arg: Box::new(arg),
                })
            }
            TokenTag::Plus => {
                self.bump();
                self.parse_unary_expr().map(|arg| Expr::Unary {
                    op: UnaryOp::Plus,
                    arg: Box::new(arg),
                })
            }
            TokenTag::Minus => {
                self.bump();
                self.parse_unary_expr().map(|arg| Expr::Unary {
                    op: UnaryOp::Neg,
                    arg: Box::new(arg),
                })
            }
            TokenTag::KwTypeOf => {
                self.bump();
                self.parse_unary_expr().map(|arg| Expr::Unary {
                    op: UnaryOp::TypeOf,
                    arg: Box::new(arg),
                })
            }
            TokenTag::KwVoid => {
                self.bump();
                self.parse_unary_expr().map(|arg| Expr::Unary {
                    op: UnaryOp::Void,
                    arg: Box::new(arg),
                })
            }
            TokenTag::KwDelete => {
                self.bump();
                self.parse_unary_expr().map(|arg| Expr::Unary {
                    op: UnaryOp::Delete,
                    arg: Box::new(arg),
                })
            }
            TokenTag::PlusPlus => {
                self.bump();
                self.parse_unary_expr().map(|arg| Expr::Update {
                    op: UpdateOp::Inc,
                    arg: Box::new(arg),
                    prefix: true,
                })
            }
            TokenTag::MinusMinus => {
                self.bump();
                self.parse_unary_expr().map(|arg| Expr::Update {
                    op: UpdateOp::Dec,
                    arg: Box::new(arg),
                    prefix: true,
                })
            }
            _ => self.parse_postfix_expr(),
        };
        self.leave_depth();
        res
    }

    #[inline]
    fn parse_postfix_expr(&mut self) -> Result<Expr, ParseError> {
        let expr = self.parse_lhs_expr()?;
        let tok = self.cur();
        if !tok.had_newline_before() {
            match tok.kind {
                TokenTag::PlusPlus => {
                    self.bump();
                    return Ok(Expr::Update {
                        op: UpdateOp::Inc,
                        arg: Box::new(expr),
                        prefix: false,
                    });
                }
                TokenTag::MinusMinus => {
                    self.bump();
                    return Ok(Expr::Update {
                        op: UpdateOp::Dec,
                        arg: Box::new(expr),
                        prefix: false,
                    });
                }
                _ => {}
            }
        }
        Ok(expr)
    }

    fn parse_lhs_expr(&mut self) -> Result<Expr, ParseError> {
        let mut expr = if self.at(TokenTag::KwNew) {
            self.parse_new_expr()?
        } else {
            self.parse_primary_expr()?
        };

        loop {
            match self.cur().kind {
                TokenTag::Dot => {
                    self.bump();
                    let property = self.parse_member_prop_after_dot()?;
                    expr = Expr::Member {
                        object: Box::new(expr),
                        property,
                        optional: false,
                    };
                }
                TokenTag::QuestionDot => {
                    self.bump();
                    if self.eat(TokenTag::LBracket) {
                        let index = self.parse_expr()?;
                        self.expect(TokenTag::RBracket, "`]`")?;
                        expr = Expr::Member {
                            object: Box::new(expr),
                            property: MemberProp::Computed(Box::new(index)),
                            optional: true,
                        };
                    } else if self.at(TokenTag::LParen) {
                        let args = self.parse_call_args()?;
                        expr = Expr::Call {
                            callee: Box::new(expr),
                            args,
                            optional: true,
                        };
                    } else {
                        let property = self.parse_member_prop_after_dot()?;
                        expr = Expr::Member {
                            object: Box::new(expr),
                            property,
                            optional: true,
                        };
                    }
                }
                TokenTag::LBracket => {
                    self.bump();
                    let index = self.parse_expr()?;
                    self.expect(TokenTag::RBracket, "`]`")?;
                    expr = Expr::Member {
                        object: Box::new(expr),
                        property: MemberProp::Computed(Box::new(index)),
                        optional: false,
                    };
                }
                TokenTag::LParen => {
                    let args = self.parse_call_args()?;
                    expr = Expr::Call {
                        callee: Box::new(expr),
                        args,
                        optional: false,
                    };
                }
                TokenTag::NoSubTemplate | TokenTag::TemplateHead => {
                    let parts = self.parse_template_parts()?;
                    expr = Expr::Template {
                        tag: Some(Box::new(expr)),
                        parts,
                    };
                }
                _ => break,
            }
        }

        Ok(expr)
    }

    #[inline]
    fn parse_member_prop_after_dot(&mut self) -> Result<MemberProp, ParseError> {
        let tok = self.cur();
        if tok.kind == TokenTag::PrivateIdent {
            let n = self.private_ident_slice(tok).to_string();
            self.bump();
            Ok(MemberProp::Private(n))
        } else {
            let name = self.expect_property_name_str()?;
            Ok(MemberProp::Ident(name))
        }
    }

    fn parse_new_expr(&mut self) -> Result<Expr, ParseError> {
        self.enter_depth()?;
        let res = (|| {
            self.expect(TokenTag::KwNew, "`new`")?;
            let mut callee = if self.at(TokenTag::KwNew) {
                self.parse_new_expr()?
            } else {
                self.parse_primary_expr()?
            };
            loop {
                match self.cur().kind {
                    TokenTag::Dot => {
                        self.bump();
                        let property = self.parse_member_prop_after_dot()?;
                        callee = Expr::Member {
                            object: Box::new(callee),
                            property,
                            optional: false,
                        };
                    }
                    TokenTag::LBracket => {
                        self.bump();
                        let index = self.parse_expr()?;
                        self.expect(TokenTag::RBracket, "`]`")?;
                        callee = Expr::Member {
                            object: Box::new(callee),
                            property: MemberProp::Computed(Box::new(index)),
                            optional: false,
                        };
                    }
                    _ => break,
                }
            }
            let args = if self.at(TokenTag::LParen) {
                self.parse_call_args()?
            } else {
                Vec::new()
            };
            Ok(Expr::New {
                callee: Box::new(callee),
                args,
            })
        })();
        self.leave_depth();
        res
    }

    fn parse_call_args(&mut self) -> Result<Vec<CallArg>, ParseError> {
        self.expect(TokenTag::LParen, "`(`")?;
        if self.eat(TokenTag::RParen) {
            return Ok(Vec::new());
        }
        let mut args = Vec::with_capacity(2);
        while !self.at(TokenTag::RParen) && !self.at_eof() {
            if self.eat(TokenTag::Ellipsis) {
                let expr = self.parse_assignment_expr(true)?;
                args.push(CallArg::Spread(expr));
            } else {
                let expr = self.parse_assignment_expr(true)?;
                args.push(CallArg::Expr(expr));
            }
            if !self.eat(TokenTag::Comma) {
                break;
            }
        }
        self.expect(TokenTag::RParen, "`)`")?;
        Ok(args)
    }

    fn parse_primary_expr(&mut self) -> Result<Expr, ParseError> {
        self.enter_depth()?;
        let res = self.parse_primary_expr_inner();
        self.leave_depth();
        res
    }

    fn parse_primary_expr_inner(&mut self) -> Result<Expr, ParseError> {
        let tok = self.cur();
        match tok.kind {
            TokenTag::Ident => {
                let next = self.peek1();
                if next.kind == TokenTag::KwFunction
                    && !next.had_newline_before()
                    && self.ident_slice(tok) == "async"
                {
                    self.bump();
                    return self.parse_func_expr(true);
                }
                let v = self.ident_slice(tok).to_string();
                self.bump();
                Ok(Expr::Ident(v))
            }
            TokenTag::Number => {
                let v = self.number_value(tok);
                self.bump();
                Ok(Expr::Number(v))
            }
            TokenTag::String => {
                let v = self.string_value(tok);
                self.bump();
                Ok(Expr::String(v))
            }
            TokenTag::KwThis => {
                self.bump();
                Ok(Expr::This)
            }
            TokenTag::KwNull => {
                self.bump();
                Ok(Expr::Null)
            }
            TokenTag::KwTrue => {
                self.bump();
                Ok(Expr::Bool(true))
            }
            TokenTag::KwFalse => {
                self.bump();
                Ok(Expr::Bool(false))
            }
            TokenTag::KwSuper => {
                self.bump();
                Ok(Expr::Super)
            }
            TokenTag::BigInt => {
                let v = self.bigint_value(tok);
                self.bump();
                Ok(Expr::BigInt(v))
            }
            TokenTag::PrivateIdent => {
                let v = self.private_ident_slice(tok).to_string();
                self.bump();
                Ok(Expr::PrivateIdent(v))
            }
            TokenTag::NoSubTemplate | TokenTag::TemplateHead => {
                let parts = self.parse_template_parts()?;
                Ok(Expr::Template { tag: None, parts })
            }
            TokenTag::LParen => {
                self.bump();
                let expr = self.parse_expr()?;
                self.expect(TokenTag::RParen, "`)`")?;
                Ok(expr)
            }
            TokenTag::LBracket => self.parse_array_literal(),
            TokenTag::LBrace => self.parse_object_literal(),
            TokenTag::KwFunction => self.parse_func_expr(false),
            TokenTag::KwClass => {
                let c = self.parse_class(false)?;
                Ok(Expr::Class(c))
            }
            TokenTag::KwImport if self.peek1().kind == TokenTag::LParen => {
                self.bump(); // `import`
                self.bump(); // `(`
                let spec = self.parse_assignment_expr(true)?;
                let _ = self.eat(TokenTag::Comma);
                self.expect(TokenTag::RParen, "`)`")?;
                Ok(Expr::ImportCall(Box::new(spec)))
            }
            TokenTag::KwLet => {
                self.bump();
                Ok(Expr::Ident("let".to_string()))
            }
            _ => Err(self.unexpected_token(tok, "expression")),
        }
    }

    fn parse_template_parts(&mut self) -> Result<Vec<TemplatePart>, ParseError> {
        let tok = self.cur();
        match tok.kind {
            TokenTag::NoSubTemplate => {
                let v = self.template_value(tok);
                self.bump();
                Ok(vec![TemplatePart::Cooked(v)])
            }
            TokenTag::TemplateHead => {
                let mut parts = Vec::with_capacity(3);
                let v = self.template_value(tok);
                self.bump();
                parts.push(TemplatePart::Cooked(v));
                loop {
                    let expr = self.parse_expr()?;
                    parts.push(TemplatePart::Expr(expr));
                    let next = self.cur();
                    match next.kind {
                        TokenTag::TemplateMiddle => {
                            let mv = self.template_value(next);
                            self.bump();
                            parts.push(TemplatePart::Cooked(mv));
                        }
                        TokenTag::TemplateTail => {
                            let tv = self.template_value(next);
                            self.bump();
                            parts.push(TemplatePart::Cooked(tv));
                            break;
                        }
                        _ => {
                            return Err(self.unexpected_token(
                                next,
                                "template continuation or closing `` ` ``",
                            ));
                        }
                    }
                }
                Ok(parts)
            }
            _ => Err(self.unexpected_token(tok, "template literal")),
        }
    }

    fn parse_array_literal(&mut self) -> Result<Expr, ParseError> {
        self.expect(TokenTag::LBracket, "`[`")?;
        if self.eat(TokenTag::RBracket) {
            return Ok(Expr::Array(Vec::new()));
        }
        let mut elements = Vec::with_capacity(4);
        while !self.at(TokenTag::RBracket) && !self.at_eof() {
            if self.eat(TokenTag::Comma) {
                elements.push(None);
                continue;
            }
            if self.eat(TokenTag::Ellipsis) {
                let expr = self.parse_assignment_expr(true)?;
                elements.push(Some(ArrayElement::Spread(expr)));
            } else {
                let expr = self.parse_assignment_expr(true)?;
                elements.push(Some(ArrayElement::Expr(expr)));
            }
            if !self.eat(TokenTag::Comma) {
                break;
            }
        }
        self.expect(TokenTag::RBracket, "`]`")?;
        Ok(Expr::Array(elements))
    }

    fn parse_object_literal(&mut self) -> Result<Expr, ParseError> {
        self.expect(TokenTag::LBrace, "`{`")?;
        if self.eat(TokenTag::RBrace) {
            return Ok(Expr::Object(Vec::new()));
        }
        let mut props = Vec::with_capacity(4);
        while !self.at(TokenTag::RBrace) && !self.at_eof() {
            if self.eat(TokenTag::Ellipsis) {
                let expr = self.parse_assignment_expr(true)?;
                props.push(ObjectProp::Spread(expr));
            } else {
                let span = self.cur_span();
                let mut is_async = false;
                let mut is_generator = false;
                let mut method_kind = MethodKind::Method;

                if self.at_contextual("async")
                    && !self.peek1().had_newline_before()
                    && !matches!(
                        self.peek1().kind,
                        TokenTag::Colon | TokenTag::Comma | TokenTag::RBrace | TokenTag::LParen
                    )
                {
                    self.bump();
                    is_async = true;
                }
                if self.eat(TokenTag::Star) {
                    is_generator = true;
                } else if !is_async
                    && (self.at_contextual("get") || self.at_contextual("set"))
                    && !matches!(
                        self.peek1().kind,
                        TokenTag::Colon | TokenTag::Comma | TokenTag::RBrace | TokenTag::LParen
                    )
                {
                    let is_get = self.ident_slice(self.cur()) == "get";
                    self.bump();
                    method_kind = if is_get {
                        MethodKind::Get
                    } else {
                        MethodKind::Set
                    };
                }

                let key = self.parse_property_key()?;
                if self.at(TokenTag::LParen) {
                    let params = self.parse_param_list()?;
                    let body = self.parse_block_stmts()?;
                    props.push(ObjectProp::Method(MethodDef {
                        key,
                        kind: method_kind,
                        is_static: false,
                        is_async,
                        is_generator,
                        params,
                        body,
                        span,
                    }));
                } else if self.eat(TokenTag::Colon) {
                    let value = self.parse_assignment_expr(true)?;
                    props.push(ObjectProp::KeyValue { key, value });
                } else if let PropertyKey::Ident(name) = key {
                    if self.eat(TokenTag::Eq) {
                        let default = self.parse_assignment_expr(true)?;
                        props.push(ObjectProp::KeyValue {
                            key: PropertyKey::Ident(name.clone()),
                            value: Expr::Assign {
                                op: AssignOp::Assign,
                                left: AssignTarget::Expr(Box::new(Expr::Ident(name))),
                                right: Box::new(default),
                            },
                        });
                    } else {
                        props.push(ObjectProp::Shorthand(name));
                    }
                } else {
                    return Err(ParseError::InvalidSyntax {
                        line: span.line,
                        col: span.col,
                        message: "expected `:` or `(` in object literal property".to_string(),
                    });
                }
            }
            if !self.eat(TokenTag::Comma) {
                break;
            }
        }
        self.expect(TokenTag::RBrace, "`}`")?;
        Ok(Expr::Object(props))
    }

    fn parse_func_expr(&mut self, is_async: bool) -> Result<Expr, ParseError> {
        self.expect(TokenTag::KwFunction, "`function`")?;
        let is_generator = self.eat(TokenTag::Star);
        let name = if self.at(TokenTag::Ident) {
            Some(self.expect_ident()?)
        } else {
            None
        };
        let params = self.parse_param_list()?;
        let body = self.parse_block_stmts()?;
        Ok(Expr::Function {
            name,
            params,
            body,
            is_async,
            is_generator,
        })
    }
}

const LOGICAL_OP_BASE: u8 = 22;

const BINARY_OPS: [BinaryOp; 22] = [
    BinaryOp::Add,
    BinaryOp::Sub,
    BinaryOp::Mul,
    BinaryOp::Div,
    BinaryOp::Mod,
    BinaryOp::Exp,
    BinaryOp::Eq,
    BinaryOp::Neq,
    BinaryOp::StrictEq,
    BinaryOp::StrictNeq,
    BinaryOp::Lt,
    BinaryOp::Lte,
    BinaryOp::Gt,
    BinaryOp::Gte,
    BinaryOp::BitAnd,
    BinaryOp::BitOr,
    BinaryOp::BitXor,
    BinaryOp::Shl,
    BinaryOp::Shr,
    BinaryOp::UShr,
    BinaryOp::In,
    BinaryOp::InstanceOf,
];

const LOGICAL_OPS: [LogicalOp; 3] = [LogicalOp::And, LogicalOp::Or, LogicalOp::Nullish];

// Table indexed by `TokenTag as usize`: (left_bp, right_bp, op_code). l_bp == 0 => not infix.
const INFIX_BP_TABLE: [(u8, u8, u8); 128] = {
    let mut t = [(0u8, 0u8, 0u8); 128];
    t[TokenTag::Nullish as usize] = (4, 5, LOGICAL_OP_BASE + 2);
    t[TokenTag::PipePipe as usize] = (4, 5, LOGICAL_OP_BASE + 1);
    t[TokenTag::AmpAmp as usize] = (6, 7, LOGICAL_OP_BASE);
    t[TokenTag::Pipe as usize] = (8, 9, 15);
    t[TokenTag::Caret as usize] = (10, 11, 16);
    t[TokenTag::Amp as usize] = (12, 13, 14);
    t[TokenTag::EqEq as usize] = (14, 15, 6);
    t[TokenTag::BangEq as usize] = (14, 15, 7);
    t[TokenTag::EqEqEq as usize] = (14, 15, 8);
    t[TokenTag::BangEqEq as usize] = (14, 15, 9);
    t[TokenTag::Lt as usize] = (16, 17, 10);
    t[TokenTag::LtEq as usize] = (16, 17, 11);
    t[TokenTag::Gt as usize] = (16, 17, 12);
    t[TokenTag::GtEq as usize] = (16, 17, 13);
    t[TokenTag::KwInstanceOf as usize] = (16, 17, 21);
    t[TokenTag::KwIn as usize] = (16, 17, 20);
    t[TokenTag::Shl as usize] = (18, 19, 17);
    t[TokenTag::Shr as usize] = (18, 19, 18);
    t[TokenTag::UShr as usize] = (18, 19, 19);
    t[TokenTag::Plus as usize] = (20, 21, 0);
    t[TokenTag::Minus as usize] = (20, 21, 1);
    t[TokenTag::Star as usize] = (22, 23, 2);
    t[TokenTag::Slash as usize] = (22, 23, 3);
    t[TokenTag::Percent as usize] = (22, 23, 4);
    t[TokenTag::StarStar as usize] = (25, 24, 5);
    t
};

#[inline(always)]
fn token_to_assign_op(kind: TokenTag) -> Option<AssignOp> {
    let disc = kind as u8;
    if disc >= ASSIGN_FIRST && disc <= ASSIGN_LAST {
        Some(ASSIGN_OPS[(disc - ASSIGN_FIRST) as usize])
    } else {
        None
    }
}

fn expr_to_pattern(expr: Expr, span: Span) -> Result<Pattern, ParseError> {
    match expr {
        Expr::Ident(name) => Ok(Pattern::Ident(name)),
        Expr::Member { .. } => Ok(Pattern::Member(Box::new(expr))),
        Expr::Assign {
            op: AssignOp::Assign,
            left,
            right,
        } => {
            let pat = match left {
                AssignTarget::Pattern(p) => p,
                AssignTarget::Expr(e) => expr_to_pattern(*e, span)?,
            };
            Ok(Pattern::Assign {
                left: Box::new(pat),
                right,
            })
        }
        Expr::Array(elems) => {
            let len = elems.len();
            let mut out = Vec::with_capacity(len);
            let mut rest = None;
            for (idx, item) in elems.into_iter().enumerate() {
                match item {
                    None => out.push(None),
                    Some(ArrayElement::Expr(e)) => out.push(Some(expr_to_pattern(e, span)?)),
                    Some(ArrayElement::Spread(e)) => {
                        if idx + 1 != len {
                            return Err(ParseError::InvalidSyntax {
                                line: span.line,
                                col: span.col,
                                message: "rest element must be last in array destructuring"
                                    .to_string(),
                            });
                        }
                        rest = Some(Box::new(expr_to_pattern(e, span)?));
                    }
                }
            }
            Ok(Pattern::Array {
                elements: out,
                rest,
            })
        }
        Expr::Object(props) => {
            let len = props.len();
            let mut out = Vec::with_capacity(len);
            let mut rest = None;
            for (idx, prop) in props.into_iter().enumerate() {
                match prop {
                    ObjectProp::Shorthand(name) => out.push(ObjectPatProp {
                        key: PropertyKey::Ident(name.clone()),
                        value: Pattern::Ident(name),
                        shorthand: true,
                    }),
                    ObjectProp::KeyValue { key, value } => out.push(ObjectPatProp {
                        key,
                        value: expr_to_pattern(value, span)?,
                        shorthand: false,
                    }),
                    ObjectProp::Spread(e) => {
                        if idx + 1 != len {
                            return Err(ParseError::InvalidSyntax {
                                line: span.line,
                                col: span.col,
                                message: "rest property must be last in object destructuring"
                                    .to_string(),
                            });
                        }
                        rest = Some(Box::new(expr_to_pattern(e, span)?));
                    }
                    ObjectProp::Method(_) => {
                        return Err(ParseError::InvalidSyntax {
                            line: span.line,
                            col: span.col,
                            message: "method not allowed in destructuring target".to_string(),
                        });
                    }
                }
            }
            Ok(Pattern::Object { props: out, rest })
        }
        _ => Err(ParseError::InvalidSyntax {
            line: span.line,
            col: span.col,
            message: "invalid assignment / destructuring target".to_string(),
        }),
    }
}

fn has_use_strict_directive(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Expr(Expr::String(s)) => {
                if s == "use strict" {
                    return true;
                }
            }
            _ => break,
        }
    }
    false
}

// ===========================================================================
// Static Scope, Hoisting, TDZ & Closure Capture Analyzer
// ===========================================================================

/// Identifier for a lexical scope in [`ScopeTree`].
pub type ScopeId = usize;

/// Kind of lexical scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeKind {
    Global,
    Module,
    Function,
    Block,
    Class,
    Catch,
    StaticBlock,
}

/// Kind of binding declared in a scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingKind {
    Var,
    Let,
    Const,
    Function,
    Class,
    Param,
    CatchParam,
    Import,
}

impl BindingKind {
    /// Returns `true` if the binding is block-scoped with TDZ semantics.
    pub fn is_lexical(self) -> bool {
        matches!(
            self,
            BindingKind::Let | BindingKind::Const | BindingKind::Class | BindingKind::Import
        )
    }

    /// Returns `true` if reassignment is forbidden (`const` or ES module `import`).
    pub fn is_immutable(self) -> bool {
        matches!(self, BindingKind::Const | BindingKind::Import)
    }
}

/// Metadata for a single declared binding inside a [`Scope`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindingInfo {
    pub name: String,
    pub kind: BindingKind,
    /// `true` once the binding's initializer / declaration has been reached in control flow.
    pub initialized: bool,
    /// `true` if captured by a nested closure.
    pub captured: bool,
}

/// Closure upvalue capture record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapturedVar {
    pub name: String,
    pub from_scope: ScopeId,
    pub to_scope: ScopeId,
    pub is_mutable: bool,
}

/// Static semantic / scoping error detected by [`ScopeAnalyzer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScopeError {
    DuplicateDeclaration { scope: ScopeId, name: String },
    TdzViolation { scope: ScopeId, name: String },
    ConstReassignment { scope: ScopeId, name: String },
    ConstMissingInitializer { scope: ScopeId, name: String },
    DuplicateParameter { scope: ScopeId, name: String },
    StrictReservedName { scope: ScopeId, name: String },
    StrictDeleteIdent { scope: ScopeId, name: String },
}

/// A single lexical scope node in [`ScopeTree`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scope {
    pub id: ScopeId,
    pub parent: Option<ScopeId>,
    pub kind: ScopeKind,
    pub strict: bool,
    pub bindings: BTreeMap<String, BindingInfo>,
    pub hoisted_vars: Vec<String>,
    pub captures: Vec<CapturedVar>,
    pub children: Vec<ScopeId>,
}

/// Full lexical scope tree and static diagnostics produced by [`ScopeAnalyzer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopeTree {
    pub scopes: Vec<Scope>,
    pub errors: Vec<ScopeError>,
}

impl ScopeTree {
    /// Returns the root (global or module) scope.
    pub fn root(&self) -> &Scope {
        &self.scopes[0]
    }

    /// Returns all captured upvalues across all scopes.
    pub fn all_captures(&self) -> Vec<&CapturedVar> {
        self.scopes
            .iter()
            .flat_map(|s| s.captures.iter())
            .collect()
    }
}

/// Static scope, hoisting, TDZ, closure-capture, and strict-mode analyzer.
pub struct ScopeAnalyzer {
    scopes: Vec<Scope>,
    errors: Vec<ScopeError>,
}

enum FunctionBody<'a> {
    Block(&'a [Stmt]),
    ArrowExpr(&'a Expr),
}

impl ScopeAnalyzer {
    /// Analyzes a parsed [`Program`] and returns its [`ScopeTree`] and diagnostics.
    pub fn analyze(program: &Program) -> ScopeTree {
        let root_kind = match program.source_type {
            SourceType::Script => ScopeKind::Global,
            SourceType::Module => ScopeKind::Module,
        };
        let mut scopes = Vec::with_capacity(program.body.len().saturating_mul(2).clamp(8, 2048));
        scopes.push(Scope {
            id: 0,
            parent: None,
            kind: root_kind,
            strict: program.strict,
            bindings: BTreeMap::new(),
            hoisted_vars: Vec::new(),
            captures: Vec::new(),
            children: Vec::new(),
        });
        let mut analyzer = Self {
            scopes,
            errors: Vec::new(),
        };
        analyzer.analyze_stmt_list(0, &program.body, true);
        ScopeTree {
            scopes: analyzer.scopes,
            errors: analyzer.errors,
        }
    }

    fn push_scope(&mut self, parent: ScopeId, kind: ScopeKind, strict_override: bool) -> ScopeId {
        let id = self.scopes.len();
        let strict = strict_override || self.scopes[parent].strict;
        self.scopes.push(Scope {
            id,
            parent: Some(parent),
            kind,
            strict,
            bindings: BTreeMap::new(),
            hoisted_vars: Vec::new(),
            captures: Vec::new(),
            children: Vec::new(),
        });
        self.scopes[parent].children.push(id);
        id
    }

    #[inline]
    fn nearest_var_scope(&self, mut scope: ScopeId) -> ScopeId {
        loop {
            match self.scopes[scope].kind {
                ScopeKind::Global
                | ScopeKind::Module
                | ScopeKind::Function
                | ScopeKind::StaticBlock => return scope,
                _ => match self.scopes[scope].parent {
                    Some(p) => scope = p,
                    None => return scope,
                },
            }
        }
    }

    #[inline]
    fn nearest_function_scope(&self, mut scope: ScopeId) -> Option<ScopeId> {
        loop {
            if self.scopes[scope].kind == ScopeKind::Function {
                return Some(scope);
            }
            scope = self.scopes[scope].parent?;
        }
    }

    #[inline(always)]
    fn is_strict(&self, scope: ScopeId) -> bool {
        self.scopes[scope].strict
    }

    #[inline]
    fn check_strict_binding_name(&mut self, scope: ScopeId, name: &str) {
        if self.is_strict(scope) && is_strict_forbidden_binding(name) {
            self.errors.push(ScopeError::StrictReservedName {
                scope,
                name: name.to_string(),
            });
        }
    }

    fn declare_binding(
        &mut self,
        scope: ScopeId,
        name: &str,
        kind: BindingKind,
        initialized: bool,
    ) {
        self.check_strict_binding_name(scope, name);

        if kind == BindingKind::Var {
            let var_scope = self.nearest_var_scope(scope);
            let mut cur = scope;
            loop {
                if let Some(existing) = self.scopes[cur].bindings.get(name) {
                    if existing.kind.is_lexical() {
                        self.errors.push(ScopeError::DuplicateDeclaration {
                            scope: cur,
                            name: name.to_string(),
                        });
                        return;
                    }
                }
                if cur == var_scope {
                    break;
                }
                match self.scopes[cur].parent {
                    Some(p) => cur = p,
                    None => break,
                }
            }
            let target = &mut self.scopes[var_scope];
            if !target.hoisted_vars.iter().any(|v| v == name) {
                target.hoisted_vars.push(name.to_string());
            }
            if !target.bindings.contains_key(name) {
                let owned = name.to_string();
                target.bindings.insert(
                    owned.clone(),
                    BindingInfo {
                        name: owned,
                        kind: BindingKind::Var,
                        initialized: true,
                        captured: false,
                    },
                );
            }
            return;
        }

        if let Some(existing) = self.scopes[scope].bindings.get(name) {
            let conflict = kind.is_lexical()
                || existing.kind.is_lexical()
                || (kind == BindingKind::Function
                    && existing.kind == BindingKind::Function
                    && self.is_strict(scope));
            if conflict {
                self.errors.push(ScopeError::DuplicateDeclaration {
                    scope,
                    name: name.to_string(),
                });
                return;
            }
        }
        let owned = name.to_string();
        self.scopes[scope].bindings.insert(
            owned.clone(),
            BindingInfo {
                name: owned,
                kind,
                initialized,
                captured: false,
            },
        );
    }

    #[inline]
    fn mark_initialized(&mut self, scope: ScopeId, name: &str) {
        if let Some(b) = self.scopes[scope].bindings.get_mut(name) {
            b.initialized = true;
        }
    }

    fn for_each_pattern_name<'a, F: FnMut(&'a str)>(pat: &'a Pattern, f: &mut F) {
        match pat {
            Pattern::Ident(n) => f(n.as_str()),
            Pattern::Assign { left, .. } => Self::for_each_pattern_name(left, f),
            Pattern::Array { elements, rest } => {
                for el in elements.iter().flatten() {
                    Self::for_each_pattern_name(el, f);
                }
                if let Some(r) = rest {
                    Self::for_each_pattern_name(r, f);
                }
            }
            Pattern::Object { props, rest } => {
                for p in props {
                    Self::for_each_pattern_name(&p.value, f);
                }
                if let Some(r) = rest {
                    Self::for_each_pattern_name(r, f);
                }
            }
            Pattern::Member(_) => {}
        }
    }

    /// Pass 1 (hoisting & TDZ pre-registration) + Pass 2 (ordered traversal) on a statement list.
    fn analyze_stmt_list(&mut self, scope: ScopeId, stmts: &[Stmt], defer_func_bodies: bool) {
        for stmt in stmts {
            self.predeclare_stmt(scope, stmt);
        }
        for stmt in stmts {
            self.visit_stmt(scope, stmt, defer_func_bodies);
        }
    }

    fn predeclare_var_decl(&mut self, scope: ScopeId, kind: VarKind, decls: &[VarDeclarator]) {
        let (bk, init) = match kind {
            VarKind::Var => (BindingKind::Var, true),
            VarKind::Let => (BindingKind::Let, false),
            VarKind::Const => (BindingKind::Const, false),
        };
        for d in decls {
            Self::for_each_pattern_name(&d.id, &mut |n| {
                self.declare_binding(scope, n, bk, init);
            });
        }
    }

    fn predeclare_stmt(&mut self, scope: ScopeId, stmt: &Stmt) {
        match stmt {
            Stmt::VarDecl { kind, decls, .. } => self.predeclare_var_decl(scope, *kind, decls),
            Stmt::FuncDecl(f) => {
                self.declare_binding(scope, &f.name, BindingKind::Function, true);
            }
            Stmt::ClassDecl(c) => {
                if let Some(name) = &c.name {
                    self.declare_binding(scope, name, BindingKind::Class, false);
                }
            }
            Stmt::Import(imp) => {
                for spec in &imp.specifiers {
                    let local = match spec {
                        ImportSpecifier::Default(n)
                        | ImportSpecifier::Namespace(n)
                        | ImportSpecifier::Named { local: n, .. } => n,
                    };
                    self.declare_binding(scope, local, BindingKind::Import, true);
                }
            }
            Stmt::Export(ExportDecl::Decl(inner)) => {
                self.predeclare_stmt(scope, inner);
            }
            Stmt::Export(ExportDecl::DefaultFunc(f)) => {
                if f.name != "default" {
                    self.declare_binding(scope, &f.name, BindingKind::Function, true);
                }
            }
            Stmt::Export(ExportDecl::DefaultClass(c)) => {
                if let Some(name) = &c.name {
                    self.declare_binding(scope, name, BindingKind::Class, false);
                }
            }
            Stmt::Block(inner) => {
                for s in inner {
                    self.hoist_vars_only(scope, s);
                }
            }
            Stmt::If {
                consequent,
                alternate,
                ..
            } => {
                self.hoist_vars_only(scope, consequent);
                if let Some(alt) = alternate {
                    self.hoist_vars_only(scope, alt);
                }
            }
            Stmt::While { body, .. } | Stmt::DoWhile { body, .. } | Stmt::Labeled { body, .. } => {
                self.hoist_vars_only(scope, body);
            }
            Stmt::For { init, body, .. } => {
                if let Some(ForInit::VarDecl {
                    kind: VarKind::Var,
                    decls,
                }) = init
                {
                    for d in decls {
                        Self::for_each_pattern_name(&d.id, &mut |n| {
                            self.declare_binding(scope, n, BindingKind::Var, true);
                        });
                    }
                }
                self.hoist_vars_only(scope, body);
            }
            Stmt::ForIn { left, body, .. } | Stmt::ForOf { left, body, .. } => {
                if let ForEachLeft::VarDecl {
                    kind: VarKind::Var,
                    id,
                } = left
                {
                    Self::for_each_pattern_name(id, &mut |n| {
                        self.declare_binding(scope, n, BindingKind::Var, true);
                    });
                }
                self.hoist_vars_only(scope, body);
            }
            Stmt::Try {
                block,
                handler,
                finalizer,
            } => {
                for s in block {
                    self.hoist_vars_only(scope, s);
                }
                if let Some(h) = handler {
                    for s in &h.body {
                        self.hoist_vars_only(scope, s);
                    }
                }
                if let Some(fin) = finalizer {
                    for s in fin {
                        self.hoist_vars_only(scope, s);
                    }
                }
            }
            Stmt::Switch { cases, .. } => {
                for c in cases {
                    for s in &c.consequent {
                        self.hoist_vars_only(scope, s);
                    }
                }
            }
            _ => {}
        }
    }

    fn hoist_vars_only(&mut self, scope: ScopeId, stmt: &Stmt) {
        match stmt {
            Stmt::VarDecl {
                kind: VarKind::Var,
                decls,
                ..
            } => {
                for d in decls {
                    Self::for_each_pattern_name(&d.id, &mut |n| {
                        self.declare_binding(scope, n, BindingKind::Var, true);
                    });
                }
            }
            Stmt::Block(stmts) => {
                for s in stmts {
                    self.hoist_vars_only(scope, s);
                }
            }
            Stmt::If {
                consequent,
                alternate,
                ..
            } => {
                self.hoist_vars_only(scope, consequent);
                if let Some(alt) = alternate {
                    self.hoist_vars_only(scope, alt);
                }
            }
            Stmt::While { body, .. }
            | Stmt::DoWhile { body, .. }
            | Stmt::For { body, .. }
            | Stmt::ForIn { body, .. }
            | Stmt::ForOf { body, .. }
            | Stmt::Labeled { body, .. } => {
                self.hoist_vars_only(scope, body);
            }
            Stmt::Try {
                block,
                handler,
                finalizer,
            } => {
                for s in block {
                    self.hoist_vars_only(scope, s);
                }
                if let Some(h) = handler {
                    for s in &h.body {
                        self.hoist_vars_only(scope, s);
                    }
                }
                if let Some(fin) = finalizer {
                    for s in fin {
                        self.hoist_vars_only(scope, s);
                    }
                }
            }
            Stmt::Switch { cases, .. } => {
                for c in cases {
                    for s in &c.consequent {
                        self.hoist_vars_only(scope, s);
                    }
                }
            }
            _ => {}
        }
    }

    fn visit_var_decl(&mut self, scope: ScopeId, kind: VarKind, decls: &[VarDeclarator]) {
        for d in decls {
            if kind == VarKind::Const && d.init.is_none() {
                Self::for_each_pattern_name(&d.id, &mut |n| {
                    self.errors.push(ScopeError::ConstMissingInitializer {
                        scope,
                        name: n.to_string(),
                    });
                });
            }
            self.visit_pattern_defaults(scope, &d.id);
            if let Some(init) = &d.init {
                self.visit_expr(scope, init);
            }
            if kind != VarKind::Var {
                Self::for_each_pattern_name(&d.id, &mut |n| {
                    self.mark_initialized(scope, n);
                });
            }
        }
    }

    fn visit_stmt(&mut self, scope: ScopeId, stmt: &Stmt, _defer: bool) {
        match stmt {
            Stmt::Empty | Stmt::Debugger | Stmt::Import(_) => {}
            Stmt::Block(stmts) => {
                let block_scope = self.push_scope(scope, ScopeKind::Block, false);
                self.analyze_stmt_list(block_scope, stmts, true);
            }
            Stmt::Expr(expr) => self.visit_expr(scope, expr),
            Stmt::VarDecl { kind, decls, .. } => self.visit_var_decl(scope, *kind, decls),
            Stmt::If {
                test,
                consequent,
                alternate,
            } => {
                self.visit_expr(scope, test);
                self.visit_stmt(scope, consequent, true);
                if let Some(alt) = alternate {
                    self.visit_stmt(scope, alt, true);
                }
            }
            Stmt::While { test, body } => {
                self.visit_expr(scope, test);
                self.visit_stmt(scope, body, true);
            }
            Stmt::DoWhile { body, test } => {
                self.visit_stmt(scope, body, true);
                self.visit_expr(scope, test);
            }
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                let for_scope = self.push_scope(scope, ScopeKind::Block, false);
                if let Some(init) = init {
                    match init {
                        ForInit::VarDecl { kind, decls } => {
                            self.predeclare_var_decl(for_scope, *kind, decls);
                            self.visit_var_decl(for_scope, *kind, decls);
                        }
                        ForInit::Expr(e) => self.visit_expr(for_scope, e),
                    }
                }
                if let Some(t) = test {
                    self.visit_expr(for_scope, t);
                }
                if let Some(u) = update {
                    self.visit_expr(for_scope, u);
                }
                self.visit_stmt(for_scope, body, true);
            }
            Stmt::ForIn { left, right, body } | Stmt::ForOf { left, right, body, .. } => {
                let loop_scope = self.push_scope(scope, ScopeKind::Block, false);
                self.visit_expr(scope, right);
                match left {
                    ForEachLeft::VarDecl { kind, id } => {
                        let bk = match kind {
                            VarKind::Var => BindingKind::Var,
                            VarKind::Let => BindingKind::Let,
                            VarKind::Const => BindingKind::Const,
                        };
                        Self::for_each_pattern_name(id, &mut |n| {
                            self.declare_binding(loop_scope, n, bk, true);
                        });
                    }
                    ForEachLeft::Pattern(p) => self.visit_pattern_assign(loop_scope, p),
                }
                self.visit_stmt(loop_scope, body, true);
            }
            Stmt::Switch {
                discriminant,
                cases,
            } => {
                self.visit_expr(scope, discriminant);
                let sw_scope = self.push_scope(scope, ScopeKind::Block, false);
                for c in cases {
                    for s in &c.consequent {
                        self.predeclare_stmt(sw_scope, s);
                    }
                }
                for c in cases {
                    if let Some(t) = &c.test {
                        self.visit_expr(sw_scope, t);
                    }
                    for s in &c.consequent {
                        self.visit_stmt(sw_scope, s, true);
                    }
                }
            }
            Stmt::Return(Some(e)) | Stmt::Throw(e) => self.visit_expr(scope, e),
            Stmt::Return(None) | Stmt::Break(_) | Stmt::Continue(_) => {}
            Stmt::Try {
                block,
                handler,
                finalizer,
            } => {
                let try_scope = self.push_scope(scope, ScopeKind::Block, false);
                self.analyze_stmt_list(try_scope, block, true);
                if let Some(h) = handler {
                    let catch_scope = self.push_scope(scope, ScopeKind::Catch, false);
                    if let Some(p) = &h.param {
                        Self::for_each_pattern_name(p, &mut |n| {
                            self.declare_binding(catch_scope, n, BindingKind::CatchParam, true);
                        });
                    }
                    self.analyze_stmt_list(catch_scope, &h.body, true);
                }
                if let Some(fin) = finalizer {
                    let fin_scope = self.push_scope(scope, ScopeKind::Block, false);
                    self.analyze_stmt_list(fin_scope, fin, true);
                }
            }
            Stmt::FuncDecl(f) => {
                self.analyze_function_body(scope, None, &f.params, FunctionBody::Block(&f.body));
            }
            Stmt::ClassDecl(c) => {
                self.analyze_class(scope, c);
                if let Some(name) = &c.name {
                    self.mark_initialized(scope, name);
                }
            }
            Stmt::Export(exp) => match exp {
                ExportDecl::DefaultExpr(e) => self.visit_expr(scope, e),
                ExportDecl::DefaultFunc(f) => {
                    self.analyze_function_body(scope, None, &f.params, FunctionBody::Block(&f.body))
                }
                ExportDecl::DefaultClass(c) => {
                    self.analyze_class(scope, c);
                    if let Some(name) = &c.name {
                        self.mark_initialized(scope, name);
                    }
                }
                ExportDecl::Decl(inner) => self.visit_stmt(scope, inner, true),
                ExportDecl::Named { specifiers, source } => {
                    if source.is_none() {
                        for sp in specifiers {
                            self.resolve_reference(scope, &sp.local, false);
                        }
                    }
                }
                ExportDecl::All { .. } => {}
            },
            Stmt::Labeled { body, .. } => self.visit_stmt(scope, body, true),
        }
    }

    fn analyze_function_body<'a>(
        &mut self,
        parent: ScopeId,
        expr_name: Option<&str>,
        params: &'a [Param],
        body: FunctionBody<'a>,
    ) {
        let body_strict = match body {
            FunctionBody::Block(stmts) => has_use_strict_directive(stmts),
            FunctionBody::ArrowExpr(_) => false,
        };
        let strict = self.is_strict(parent) || body_strict;
        let fn_scope = self.push_scope(parent, ScopeKind::Function, strict);

        if let Some(name) = expr_name {
            self.declare_binding(fn_scope, name, BindingKind::Function, true);
        }

        let check_dups = strict
            || params.iter().any(|p| {
                p.is_rest || p.default.is_some() || !matches!(p.pattern, Pattern::Ident(_))
            });

        // Fast stack-allocated duplicate check for <= 16 parameters (zero heap allocs);
        // spills to BTreeSet<&str> only for unusually wide parameter lists.
        let mut small_seen: [&'a str; 16] = [""; 16];
        let mut small_len: usize = 0;
        let mut overflow_seen: Option<BTreeSet<&'a str>> = None;

        for p in params {
            self.visit_pattern_defaults(fn_scope, &p.pattern);
            if let Some(def) = &p.default {
                self.visit_expr(fn_scope, def);
            }
            Self::for_each_pattern_name(&p.pattern, &mut |n: &'a str| {
                if check_dups {
                    let is_dup = if let Some(set) = overflow_seen.as_mut() {
                        !set.insert(n)
                    } else if small_seen[..small_len].contains(&n) {
                        true
                    } else if small_len < small_seen.len() {
                        small_seen[small_len] = n;
                        small_len += 1;
                        false
                    } else {
                        let mut set = BTreeSet::new();
                        for &s in &small_seen {
                            set.insert(s);
                        }
                        let dup = !set.insert(n);
                        overflow_seen = Some(set);
                        dup
                    };
                    if is_dup {
                        self.errors.push(ScopeError::DuplicateParameter {
                            scope: fn_scope,
                            name: n.to_string(),
                        });
                    }
                }
                self.declare_binding(fn_scope, n, BindingKind::Param, true);
            });
        }

        match body {
            FunctionBody::Block(stmts) => self.analyze_stmt_list(fn_scope, stmts, true),
            FunctionBody::ArrowExpr(e) => self.visit_expr(fn_scope, e),
        }
    }

    fn analyze_class(&mut self, parent: ScopeId, class: &ClassDecl) {
        let class_scope = self.push_scope(parent, ScopeKind::Class, true);
        if let Some(name) = &class.name {
            self.declare_binding(class_scope, name, BindingKind::Class, true);
        }
        if let Some(sup) = &class.super_class {
            self.visit_expr(parent, sup);
        }
        for member in &class.members {
            match member {
                ClassMember::Method(m) => {
                    if let PropertyKey::Computed(e) = &m.key {
                        self.visit_expr(class_scope, e);
                    }
                    self.analyze_function_body(
                        class_scope,
                        None,
                        &m.params,
                        FunctionBody::Block(&m.body),
                    );
                }
                ClassMember::Field(f) => {
                    if let PropertyKey::Computed(e) = &f.key {
                        self.visit_expr(class_scope, e);
                    }
                    if let Some(init) = &f.init {
                        self.visit_expr(class_scope, init);
                    }
                }
                ClassMember::StaticBlock(stmts) => {
                    let sb_scope = self.push_scope(class_scope, ScopeKind::StaticBlock, true);
                    self.analyze_stmt_list(sb_scope, stmts, true);
                }
            }
        }
    }

    fn visit_pattern_defaults(&mut self, scope: ScopeId, pat: &Pattern) {
        match pat {
            Pattern::Assign { left, right } => {
                self.visit_pattern_defaults(scope, left);
                self.visit_expr(scope, right);
            }
            Pattern::Array { elements, rest } => {
                for el in elements.iter().flatten() {
                    self.visit_pattern_defaults(scope, el);
                }
                if let Some(r) = rest {
                    self.visit_pattern_defaults(scope, r);
                }
            }
            Pattern::Object { props, rest } => {
                for p in props {
                    if let PropertyKey::Computed(e) = &p.key {
                        self.visit_expr(scope, e);
                    }
                    self.visit_pattern_defaults(scope, &p.value);
                }
                if let Some(r) = rest {
                    self.visit_pattern_defaults(scope, r);
                }
            }
            Pattern::Ident(_) | Pattern::Member(_) => {}
        }
    }

    fn visit_pattern_assign(&mut self, scope: ScopeId, pat: &Pattern) {
        match pat {
            Pattern::Ident(n) => self.resolve_reference(scope, n, true),
            Pattern::Member(e) => self.visit_expr(scope, e),
            Pattern::Assign { left, right } => {
                self.visit_pattern_assign(scope, left);
                self.visit_expr(scope, right);
            }
            Pattern::Array { elements, rest } => {
                for el in elements.iter().flatten() {
                    self.visit_pattern_assign(scope, el);
                }
                if let Some(r) = rest {
                    self.visit_pattern_assign(scope, r);
                }
            }
            Pattern::Object { props, rest } => {
                for p in props {
                    if let PropertyKey::Computed(e) = &p.key {
                        self.visit_expr(scope, e);
                    }
                    self.visit_pattern_assign(scope, &p.value);
                }
                if let Some(r) = rest {
                    self.visit_pattern_assign(scope, r);
                }
            }
        }
    }

    fn visit_expr(&mut self, scope: ScopeId, expr: &Expr) {
        match expr {
            Expr::Null
            | Expr::Bool(_)
            | Expr::Number(_)
            | Expr::BigInt(_)
            | Expr::String(_)
            | Expr::PrivateIdent(_)
            | Expr::This
            | Expr::Super => {}
            Expr::Ident(name) => self.resolve_reference(scope, name, false),
            Expr::Template { tag, parts } => {
                if let Some(t) = tag {
                    self.visit_expr(scope, t);
                }
                for p in parts {
                    if let TemplatePart::Expr(e) = p {
                        self.visit_expr(scope, e);
                    }
                }
            }
            Expr::Array(elems) => {
                for el in elems.iter().flatten() {
                    match el {
                        ArrayElement::Expr(e) | ArrayElement::Spread(e) => {
                            self.visit_expr(scope, e)
                        }
                    }
                }
            }
            Expr::Object(props) => {
                for p in props {
                    match p {
                        ObjectProp::KeyValue { key, value } => {
                            if let PropertyKey::Computed(e) = key {
                                self.visit_expr(scope, e);
                            }
                            self.visit_expr(scope, value);
                        }
                        ObjectProp::Shorthand(name) => self.resolve_reference(scope, name, false),
                        ObjectProp::Method(m) => {
                            if let PropertyKey::Computed(e) = &m.key {
                                self.visit_expr(scope, e);
                            }
                            self.analyze_function_body(
                                scope,
                                None,
                                &m.params,
                                FunctionBody::Block(&m.body),
                            );
                        }
                        ObjectProp::Spread(e) => self.visit_expr(scope, e),
                    }
                }
            }
            Expr::Function {
                name, params, body, ..
            } => {
                self.analyze_function_body(
                    scope,
                    name.as_deref(),
                    params,
                    FunctionBody::Block(body),
                );
            }
            Expr::Arrow { params, body, .. } => {
                let fb = match body {
                    ArrowBody::Block(s) => FunctionBody::Block(s),
                    ArrowBody::Expr(e) => FunctionBody::ArrowExpr(e),
                };
                self.analyze_function_body(scope, None, params, fb);
            }
            Expr::Class(c) => self.analyze_class(scope, c),
            Expr::Unary { op, arg } => {
                if *op == UnaryOp::Delete && self.is_strict(scope) {
                    if let Expr::Ident(name) = arg.as_ref() {
                        self.errors.push(ScopeError::StrictDeleteIdent {
                            scope,
                            name: name.clone(),
                        });
                    }
                }
                self.visit_expr(scope, arg);
            }
            Expr::Update { arg, .. } => {
                if let Expr::Ident(name) = arg.as_ref() {
                    self.resolve_reference(scope, name, true);
                } else {
                    self.visit_expr(scope, arg);
                }
            }
            Expr::Binary { left, right, .. } | Expr::Logical { left, right, .. } => {
                self.visit_expr(scope, left);
                self.visit_expr(scope, right);
            }
            Expr::Assign { left, right, .. } => {
                match left {
                    AssignTarget::Expr(e) => {
                        if let Expr::Ident(name) = e.as_ref() {
                            self.resolve_reference(scope, name, true);
                        } else {
                            self.visit_expr(scope, e);
                        }
                    }
                    AssignTarget::Pattern(p) => self.visit_pattern_assign(scope, p),
                }
                self.visit_expr(scope, right);
            }
            Expr::Conditional {
                test,
                consequent,
                alternate,
            } => {
                self.visit_expr(scope, test);
                self.visit_expr(scope, consequent);
                self.visit_expr(scope, alternate);
            }
            Expr::Sequence(items) => {
                for e in items {
                    self.visit_expr(scope, e);
                }
            }
            Expr::Member {
                object, property, ..
            } => {
                self.visit_expr(scope, object);
                if let MemberProp::Computed(e) = property {
                    self.visit_expr(scope, e);
                }
            }
            Expr::Call { callee, args, .. } | Expr::New { callee, args } => {
                self.visit_expr(scope, callee);
                for a in args {
                    match a {
                        CallArg::Expr(e) | CallArg::Spread(e) => self.visit_expr(scope, e),
                    }
                }
            }
            Expr::Await(e) | Expr::ImportCall(e) => self.visit_expr(scope, e),
            Expr::Yield { arg, .. } => {
                if let Some(e) = arg {
                    self.visit_expr(scope, e);
                }
            }
        }
    }

    fn resolve_reference(&mut self, from_scope: ScopeId, name: &str, is_write: bool) {
        if is_write && self.is_strict(from_scope) && (name == "eval" || name == "arguments") {
            self.errors.push(ScopeError::StrictReservedName {
                scope: from_scope,
                name: name.to_string(),
            });
        }

        let mut cur = from_scope;
        let mut crossed_function = false;
        loop {
            if !self.scopes[cur].bindings.is_empty() {
                if let Some(binding) = self.scopes[cur].bindings.get(name) {
                    let kind = binding.kind;
                    let initialized = binding.initialized;

                    if !crossed_function && kind.is_lexical() && !initialized {
                        self.errors.push(ScopeError::TdzViolation {
                            scope: from_scope,
                            name: name.to_string(),
                        });
                    }

                    if is_write && kind.is_immutable() {
                        self.errors.push(ScopeError::ConstReassignment {
                            scope: from_scope,
                            name: name.to_string(),
                        });
                    }

                    if crossed_function && self.scopes[cur].kind != ScopeKind::Global {
                        if let Some(b) = self.scopes[cur].bindings.get_mut(name) {
                            b.captured = true;
                        }
                        let capture_owner = self
                            .nearest_function_scope(from_scope)
                            .unwrap_or(from_scope);
                        let already = self.scopes[capture_owner]
                            .captures
                            .iter()
                            .any(|c| c.name == name && c.from_scope == cur);
                        if !already {
                            self.scopes[capture_owner].captures.push(CapturedVar {
                                name: name.to_string(),
                                from_scope: cur,
                                to_scope: capture_owner,
                                is_mutable: !kind.is_immutable(),
                            });
                        }
                    }
                    return;
                }
            }

            if self.scopes[cur].kind == ScopeKind::Function {
                crossed_function = true;
            }
            match self.scopes[cur].parent {
                Some(p) => cur = p,
                None => return,
            }
        }
    }
}

fn is_strict_forbidden_binding(name: &str) -> bool {
    matches!(
        name,
        "eval"
            | "arguments"
            | "implements"
            | "interface"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "static"
            | "yield"
    )
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_destructuring_object_array_defaults_rest() {
        let src = r#"
            const { a: x = 1, b = 2, [dynKey]: c, ...rest } = obj;
            const [p, , q = 3, ...tail] = arr;
            ({ x, y = 10 } = target);
            [p, q] = [q, p];
        "#;
        let prog = Es2024Parser::parse_script(src).expect("parse destructuring");
        assert_eq!(prog.body.len(), 4);

        match &prog.body[0] {
            Stmt::VarDecl {
                kind: VarKind::Const,
                decls,
                ..
            } => {
                assert_eq!(decls.len(), 1);
                match &decls[0].id {
                    Pattern::Object { props, rest } => {
                        assert_eq!(props.len(), 3);
                        assert_eq!(props[0].key, PropertyKey::Ident("a".to_string()));
                        assert!(!props[0].shorthand);
                        assert!(matches!(props[0].value, Pattern::Assign { .. }));
                        assert!(props[1].shorthand);
                        assert!(matches!(props[2].key, PropertyKey::Computed(_)));
                        assert_eq!(rest.as_deref(), Some(&Pattern::Ident("rest".to_string())));
                    }
                    other => panic!("expected object pattern, got {:?}", other),
                }
            }
            other => panic!("expected const decl, got {:?}", other),
        }

        match &prog.body[1] {
            Stmt::VarDecl { decls, .. } => match &decls[0].id {
                Pattern::Array { elements, rest } => {
                    assert_eq!(elements.len(), 3);
                    assert_eq!(elements[0], Some(Pattern::Ident("p".to_string())));
                    assert_eq!(elements[1], None); // elision hole
                    assert!(matches!(elements[2], Some(Pattern::Assign { .. })));
                    assert_eq!(rest.as_deref(), Some(&Pattern::Ident("tail".to_string())));
                }
                other => panic!("expected array pattern, got {:?}", other),
            },
            other => panic!("expected var decl, got {:?}", other),
        }
    }

    #[test]
    fn test_classes_extends_private_static_blocks_getters_setters() {
        let src = r#"
            class Store extends EventTarget {
                #state = 0;
                static #instances = 0;
                static {
                    Store.#instances = 1;
                }
                constructor(init) {
                    super();
                    this.#state = init;
                }
                get state() { return this.#state; }
                set state(v) { this.#state = v; }
                static get count() { return Store.#instances; }
                async #sync(url) { return await fetch(url); }
            }
        "#;
        let prog = Es2024Parser::parse_script(src).expect("parse ES2024 class");
        assert_eq!(prog.body.len(), 1);
        match &prog.body[0] {
            Stmt::ClassDecl(cls) => {
                assert_eq!(cls.name.as_deref(), Some("Store"));
                assert!(cls.super_class.is_some());
                assert_eq!(cls.members.len(), 8);
                assert!(matches!(
                    &cls.members[0],
                    ClassMember::Field(FieldDef {
                        key: PropertyKey::Private(n),
                        is_static: false,
                        ..
                    }) if n == "state"
                ));
                assert!(matches!(
                    &cls.members[1],
                    ClassMember::Field(FieldDef {
                        key: PropertyKey::Private(n),
                        is_static: true,
                        ..
                    }) if n == "instances"
                ));
                assert!(matches!(&cls.members[2], ClassMember::StaticBlock(s) if s.len() == 1));
                assert!(matches!(
                    &cls.members[3],
                    ClassMember::Method(MethodDef {
                        kind: MethodKind::Constructor,
                        ..
                    })
                ));
                assert!(matches!(
                    &cls.members[4],
                    ClassMember::Method(MethodDef {
                        kind: MethodKind::Get,
                        ..
                    })
                ));
                assert!(matches!(
                    &cls.members[5],
                    ClassMember::Method(MethodDef {
                        kind: MethodKind::Set,
                        ..
                    })
                ));
                assert!(matches!(
                    &cls.members[7],
                    ClassMember::Method(MethodDef {
                        key: PropertyKey::Private(n),
                        is_async: true,
                        ..
                    }) if n == "sync"
                ));
            }
            other => panic!("expected class decl, got {:?}", other),
        }
    }

    #[test]
    fn test_arrows_async_generators_yield_for_await() {
        let src = r#"
            const add = (a, b = 1, ...rest) => a + b + rest.length;
            const id = x => x;
            const fetchUser = async ({ id }) => await api.get(id);
            function* range(n) {
                for (let i = 0; i < n; i++) {
                    yield i;
                }
            }
            async function* streamPages(urls) {
                for await (const page of urls) {
                    yield* await parsePage(page);
                }
            }
        "#;
        let prog = Es2024Parser::parse_script(src).expect("parse async/generators");
        assert_eq!(prog.body.len(), 5);

        match &prog.body[3] {
            Stmt::FuncDecl(f) => {
                assert_eq!(f.name, "range");
                assert!(!f.is_async);
                assert!(f.is_generator);
            }
            other => panic!("expected generator decl, got {:?}", other),
        }

        match &prog.body[4] {
            Stmt::FuncDecl(f) => {
                assert_eq!(f.name, "streamPages");
                assert!(f.is_async);
                assert!(f.is_generator);
                assert!(matches!(
                    &f.body[0],
                    Stmt::ForOf { is_await: true, .. }
                ));
            }
            other => panic!("expected async generator decl, got {:?}", other),
        }
    }

    #[test]
    fn test_optional_chaining_nullish_and_logical_assignments() {
        let src = r#"
            const title = resp?.data?.items?.[0]?.getTitle?.("en") ?? "Untitled";
            let cfg = {};
            cfg.retries ??= 3;
            cfg.name ||= "default";
            cfg.active &&= isReady();
            const ternary = flag ? .5 : 1.5;
        "#;
        let prog = Es2024Parser::parse_script(src).expect("parse optional chaining & logical assign");
        assert_eq!(prog.body.len(), 6);

        // Verify optional chaining + nullish coalescing
        match &prog.body[0] {
            Stmt::VarDecl { decls, .. } => {
                match decls[0].init.as_ref().unwrap() {
                    Expr::Logical {
                        op: LogicalOp::Nullish,
                        left,
                        right,
                    } => {
                        assert_eq!(**right, Expr::String("Untitled".to_string()));
                        assert!(matches!(**left, Expr::Call { optional: true, .. }));
                    }
                    other => panic!("expected nullish coalescing, got {:?}", other),
                }
            }
            other => panic!("expected var decl, got {:?}", other),
        }

        // Verify `??=`, `||=`, `&&=`
        assert!(matches!(
            &prog.body[2],
            Stmt::Expr(Expr::Assign {
                op: AssignOp::NullishAssign,
                ..
            })
        ));
        assert!(matches!(
            &prog.body[3],
            Stmt::Expr(Expr::Assign {
                op: AssignOp::OrAssign,
                ..
            })
        ));
        assert!(matches!(
            &prog.body[4],
            Stmt::Expr(Expr::Assign {
                op: AssignOp::AndAssign,
                ..
            })
        ));
        // Verify `flag ? .5 : 1.5` was NOT mislexed as `?.`
        match &prog.body[5] {
            Stmt::VarDecl { decls, .. } => {
                assert!(matches!(
                    decls[0].init.as_ref(),
                    Some(Expr::Conditional { .. })
                ));
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn test_nullish_coalescing_precedence_syntax_error() {
        // Mixing `??` with `||` or `&&` without parentheses MUST be a syntax error
        for bad in &[
            "a ?? b || c;",
            "a || b ?? c;",
            "a ?? b && c;",
            "a && b ?? c;",
        ] {
            let err = Es2024Parser::parse_script(bad).expect_err(bad);
            assert!(
                matches!(err, ParseError::InvalidNullishMix { .. }),
                "expected InvalidNullishMix for `{}`, got {:?}",
                bad,
                err
            );
        }

        // Parenthesized combinations MUST succeed
        for ok in &[
            "(a ?? b) || c;",
            "a ?? (b || c);",
            "(a && b) ?? c;",
            "a && (b ?? c);",
        ] {
            Es2024Parser::parse_script(ok).expect(ok);
        }
    }

    #[test]
    fn test_try_catch_finally_and_optional_catch_binding() {
        let src = r#"
            try {
                risky();
            } catch (err) {
                log(err);
            } finally {
                cleanup();
            }
            try {
                JSON.parse(raw);
            } catch {
                fallback();
            }
        "#;
        let prog = Es2024Parser::parse_script(src).expect("parse try/catch/finally");
        assert_eq!(prog.body.len(), 2);

        match &prog.body[0] {
            Stmt::Try {
                handler: Some(h),
                finalizer: Some(_),
                ..
            } => {
                assert_eq!(h.param, Some(Pattern::Ident("err".to_string())));
            }
            other => panic!("expected try/catch/finally, got {:?}", other),
        }

        match &prog.body[1] {
            Stmt::Try {
                handler: Some(h),
                finalizer: None,
                ..
            } => {
                assert_eq!(h.param, None);
            }
            other => panic!("expected optional catch binding, got {:?}", other),
        }
    }

    #[test]
    fn test_nested_templates_bigint_numeric_separators_symbol() {
        let src = r#"
            const big = 1_000_000_000_000n;
            const hexBig = 0xff_ffn;
            const million = 1_000_000;
            const sym = Symbol("react.element");
            const msg = `outer ${`inner ${1 + 2}`} end`;
            const tagged = css`color: ${theme.primary};`;
        "#;
        let prog = Es2024Parser::parse_script(src).expect("parse templates/bigint/separators");
        assert_eq!(prog.body.len(), 6);

        match &prog.body[0] {
            Stmt::VarDecl { decls, .. } => match decls[0].init.as_ref().unwrap() {
                Expr::BigInt(b) => {
                    assert_eq!(b.radix, 10);
                    assert_eq!(b.to_u128(), Some(1_000_000_000_000));
                }
                other => panic!("expected BigInt, got {:?}", other),
            },
            _ => unreachable!(),
        }

        match &prog.body[1] {
            Stmt::VarDecl { decls, .. } => match decls[0].init.as_ref().unwrap() {
                Expr::BigInt(b) => {
                    assert_eq!(b.radix, 16);
                    assert_eq!(b.to_u128(), Some(0xffff));
                }
                other => panic!("expected hex BigInt, got {:?}", other),
            },
            _ => unreachable!(),
        }

        match &prog.body[4] {
            Stmt::VarDecl { decls, .. } => match decls[0].init.as_ref().unwrap() {
                Expr::Template { tag: None, parts } => {
                    assert_eq!(parts.len(), 3);
                    assert_eq!(parts[0], TemplatePart::Cooked("outer ".to_string()));
                    assert!(matches!(parts[1], TemplatePart::Expr(Expr::Template { .. })));
                    assert_eq!(parts[2], TemplatePart::Cooked(" end".to_string()));
                }
                other => panic!("expected nested template, got {:?}", other),
            },
            _ => unreachable!(),
        }

        match &prog.body[5] {
            Stmt::VarDecl { decls, .. } => {
                assert!(matches!(
                    decls[0].init.as_ref(),
                    Some(Expr::Template { tag: Some(_), .. })
                ));
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn test_es_modules_import_export() {
        let src = r#"
            import "polyfill";
            import React, { useState, useEffect as onEffect } from "react";
            import * as Utils from "./utils.js";
            export const VERSION = 2024;
            export { useState as stateHook };
            export * as ReExport from "./re.js";
            export default function App() { return React; }
        "#;
        let prog = Es2024Parser::parse_module(src).expect("parse ES module");
        assert!(prog.strict);
        assert_eq!(prog.source_type, SourceType::Module);
        assert_eq!(prog.body.len(), 7);
        assert!(matches!(&prog.body[0], Stmt::Import(i) if i.specifiers.is_empty()));
        assert!(matches!(&prog.body[1], Stmt::Import(i) if i.specifiers.len() == 3));
        assert!(matches!(&prog.body[2], Stmt::Import(i) if i.specifiers.len() == 1));
        assert!(matches!(&prog.body[3], Stmt::Export(ExportDecl::Decl(_))));
        assert!(matches!(&prog.body[4], Stmt::Export(ExportDecl::Named { .. })));
        assert!(matches!(&prog.body[5], Stmt::Export(ExportDecl::All { exported: Some(_), .. })));
        assert!(matches!(&prog.body[6], Stmt::Export(ExportDecl::DefaultFunc(_))));
    }

    #[test]
    fn test_scope_analyzer_hoisting_tdz_and_duplicates() {
        let src = r#"
            function demo() {
                // `var` hoisting is legal before declaration
                const beforeVar = hoisted;
                var hoisted = 42;

                // TDZ violation: reading `let` before its declaration
                const bad = tdzVar;
                let tdzVar = 10;

                // Duplicate lexical declaration
                let dup = 1;
                let dup = 2;

                // Const reassignment
                const PI = 3.14;
                PI = 3;
            }
        "#;
        let prog = Es2024Parser::parse_script(src).expect("parse scope demo");
        let tree = ScopeAnalyzer::analyze(&prog);

        // Function scope should have hoisted `hoisted`
        let fn_scope = &tree.scopes[1];
        assert_eq!(fn_scope.kind, ScopeKind::Function);
        assert!(fn_scope.hoisted_vars.contains(&"hoisted".to_string()));

        // Check expected diagnostics
        assert!(tree.errors.iter().any(|e| matches!(
            e,
            ScopeError::TdzViolation { name, .. } if name == "tdzVar"
        )));
        assert!(tree.errors.iter().any(|e| matches!(
            e,
            ScopeError::DuplicateDeclaration { name, .. } if name == "dup"
        )));
        assert!(tree.errors.iter().any(|e| matches!(
            e,
            ScopeError::ConstReassignment { name, .. } if name == "PI"
        )));
        // `hoisted` must NOT trigger TDZ
        assert!(!tree.errors.iter().any(|e| matches!(
            e,
            ScopeError::TdzViolation { name, .. } if name == "hoisted"
        )));
    }

    #[test]
    fn test_scope_analyzer_closure_capture_and_strict_mode() {
        let src = r#"
            "use strict";
            function makeCounter(start) {
                let count = start;
                const step = 1;
                return () => {
                    count += step;
                    return count;
                };
            }
            function badStrict(a, a) {
                let eval = 1;
                delete a;
            }
        "#;
        let prog = Es2024Parser::parse_script(src).expect("parse closure & strict");
        assert!(prog.strict);
        let tree = ScopeAnalyzer::analyze(&prog);

        let captures = tree.all_captures();
        assert!(captures
            .iter()
            .any(|c| c.name == "count" && c.is_mutable));
        assert!(captures
            .iter()
            .any(|c| c.name == "step" && !c.is_mutable));

        // Strict-mode errors in `badStrict`
        assert!(tree.errors.iter().any(|e| matches!(
            e,
            ScopeError::DuplicateParameter { name, .. } if name == "a"
        )));
        assert!(tree.errors.iter().any(|e| matches!(
            e,
            ScopeError::StrictReservedName { name, .. } if name == "eval"
        )));
        assert!(tree.errors.iter().any(|e| matches!(
            e,
            ScopeError::StrictDeleteIdent { name, .. } if name == "a"
        )));
    }

    #[test]
    fn test_exponentiation_right_assoc_and_unary_guard() {
        let prog = Es2024Parser::parse_script("const x = 2 ** 3 ** 2;").expect("parse exp");
        match &prog.body[0] {
            Stmt::VarDecl { decls, .. } => match decls[0].init.as_ref().unwrap() {
                Expr::Binary {
                    op: BinaryOp::Exp,
                    left,
                    right,
                } => {
                    assert_eq!(**left, Expr::Number(2.0));
                    assert!(matches!(
                        **right,
                        Expr::Binary {
                            op: BinaryOp::Exp,
                            ..
                        }
                    ));
                }
                other => panic!("expected right-assoc Exp, got {:?}", other),
            },
            _ => unreachable!(),
        }

        // `-2 ** 2` must be rejected without parens
        assert!(Es2024Parser::parse_script("-2 ** 2;").is_err());
        assert!(Es2024Parser::parse_script("(-2) ** 2;").is_ok());
    }

    #[test]
    fn test_max_parse_depth_protection() {
        let mut deep_parens = String::new();
        for _ in 0..200 {
            deep_parens.push('(');
        }
        deep_parens.push('1');
        for _ in 0..200 {
            deep_parens.push(')');
        }
        let err = Es2024Parser::parse_script(&deep_parens).expect_err("must hit depth limit");
        assert!(
            matches!(
                err,
                ParseError::MaxDepthExceeded {
                    limit: MAX_PARSE_DEPTH,
                    ..
                }
            ),
            "expected MaxDepthExceeded, got {:?}",
            err
        );

        let mut deep_blocks = String::new();
        for _ in 0..200 {
            deep_blocks.push('{');
        }
        for _ in 0..200 {
            deep_blocks.push('}');
        }
        let err2 = Es2024Parser::parse_script(&deep_blocks).expect_err("blocks must hit depth limit");
        assert!(matches!(err2, ParseError::MaxDepthExceeded { .. }));
    }
}
