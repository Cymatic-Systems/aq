//! Abstract syntax tree for aq filters.

use arrow::array::ArrayRef;

#[derive(Debug, Clone, PartialEq)]
pub enum Lit {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    /// `a // b`: `a` when it is truthy, otherwise `b`.
    Alt,
}

#[derive(Debug, Clone)]
pub enum Expr {
    /// `.`
    Identity,
    /// `base.name`
    Field(Box<Expr>, String),
    /// `base[idx]`
    Index(Box<Expr>, Box<Expr>),
    /// `base[from:to]`
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>),
    /// `base[]`
    Iterate(Box<Expr>),
    Literal(Lit),
    Neg(Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Pipe(Box<Expr>, Box<Expr>),
    Comma(Box<Expr>, Box<Expr>),
    /// `{key: value, ...}`; shorthand `{a}` is stored as `("a", .a)`.
    Object(Vec<(String, Expr)>),
    /// `if c then a else b end` (`elif` desugars to nested ifs; a missing
    /// `else` is `.`).
    If(Box<Expr>, Box<Expr>, Option<Box<Expr>>),
    /// `name` or `name(arg; arg; ...)`
    Call(String, Vec<Expr>),
    /// `"text \(expr) text"`: the parts are joined as strings (literal text
    /// parts are `Literal(Str)`; other values are converted as by `tostring`).
    Interp(Vec<Expr>),
    /// A pre-computed length-1 value. Never produced by the parser; the
    /// evaluator substitutes aggregate results with this.
    Const(ArrayRef),
}

impl Expr {
    /// Flatten `a, b, c` into `[a, b, c]`.
    pub fn flatten_comma(&self) -> Vec<&Expr> {
        match self {
            Expr::Comma(a, b) => {
                let mut v = a.flatten_comma();
                v.extend(b.flatten_comma());
                v
            }
            e => vec![e],
        }
    }

    /// A human-friendly column name for the result of this expression.
    pub fn label(&self) -> String {
        match self {
            Expr::Field(_, name) => name.clone(),
            Expr::Pipe(a, b) => match b.as_ref() {
                // A converted column keeps its name.
                Expr::Call(n, _) if keeps_name(n) => a.label(),
                Expr::Field(..) | Expr::Call(..) | Expr::Pipe(..) => b.label(),
                _ => a.label(),
            },
            Expr::Index(base, _) | Expr::Slice(base, ..) | Expr::Iterate(base) => base.label(),
            Expr::Call(name, args) => match args.first() {
                Some(arg) if matches!(arg, Expr::Field(..) | Expr::Pipe(..)) => {
                    format!("{name}({})", arg.label())
                }
                _ => name.clone(),
            },
            _ => "value".to_string(),
        }
    }
}

/// Functions that convert their input rather than compute something new
/// from it: a column they are applied to keeps its name.
pub fn keeps_name(function: &str) -> bool {
    matches!(function, "cast" | "try_cast" | "rename")
}
