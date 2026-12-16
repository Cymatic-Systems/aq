//! Recursive-descent parser for the aq filter language.
//!
//! Precedence, lowest to highest (mirrors jq):
//!   `|`  (right assoc)
//!   `,`
//!   `//` (right assoc)
//!   `or`
//!   `and`
//!   `== != < <= > >=` (non-assoc)
//!   `+ -`
//!   `* / %`
//!   unary `-`
//!   postfix `.name`, `[...]`

use crate::ast::{BinOp, Expr, Lit};
use crate::error::ParseError;
use crate::lexer::{TemplatePart, Tok, Token, lex};

const KEYWORDS: &[&str] = &["and", "or", "if", "then", "elif", "else", "end"];

pub fn parse(src: &str) -> Result<Expr, ParseError> {
    let toks = lex(src)?;
    let mut p = Parser { toks, pos: 0 };
    if p.peek() == &Tok::Eof {
        return Ok(Expr::Identity);
    }
    let e = p.parse_pipe(true)?;
    match p.peek() {
        Tok::Eof => Ok(e),
        t => Err(p.err(format!("unexpected {}", t.describe()))),
    }
}

struct Parser {
    toks: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }

    fn peek_at(&self, n: usize) -> &Tok {
        let i = (self.pos + n).min(self.toks.len() - 1);
        &self.toks[i].tok
    }

    fn bump(&mut self) -> Tok {
        let t = self.toks[self.pos].tok.clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t
    }

    fn err(&self, msg: impl Into<String>) -> ParseError {
        ParseError::new(msg, self.toks[self.pos].pos)
    }

    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == t {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, t: &Tok) -> Result<(), ParseError> {
        if self.eat(t) {
            Ok(())
        } else {
            Err(self.err(format!(
                "expected {}, found {}",
                t.describe(),
                self.peek().describe()
            )))
        }
    }

    fn is_keyword(&self, kw: &str) -> bool {
        matches!(self.peek(), Tok::Ident(s) if s == kw)
    }

    fn expect_keyword(&mut self, kw: &str) -> Result<(), ParseError> {
        if self.is_keyword(kw) {
            self.bump();
            Ok(())
        } else {
            Err(self.err(format!("expected `{kw}`, found {}", self.peek().describe())))
        }
    }

    /// `a | b`. When `allow_comma` is false (object values), a top-level
    /// comma ends the expression.
    fn parse_pipe(&mut self, allow_comma: bool) -> Result<Expr, ParseError> {
        let lhs = if allow_comma {
            self.parse_comma()?
        } else {
            self.parse_alt()?
        };
        if self.eat(&Tok::Pipe) {
            let rhs = self.parse_pipe(allow_comma)?;
            Ok(Expr::Pipe(Box::new(lhs), Box::new(rhs)))
        } else {
            Ok(lhs)
        }
    }

    fn parse_comma(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_alt()?;
        while self.eat(&Tok::Comma) {
            let rhs = self.parse_alt()?;
            lhs = Expr::Comma(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_alt(&mut self) -> Result<Expr, ParseError> {
        let lhs = self.parse_or()?;
        if self.eat(&Tok::Alt) {
            let rhs = self.parse_alt()?;
            Ok(Expr::Binary(BinOp::Alt, Box::new(lhs), Box::new(rhs)))
        } else {
            Ok(lhs)
        }
    }

    fn parse_or(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_and()?;
        while self.is_keyword("or") {
            self.bump();
            let rhs = self.parse_and()?;
            lhs = Expr::Binary(BinOp::Or, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_cmp()?;
        while self.is_keyword("and") {
            self.bump();
            let rhs = self.parse_cmp()?;
            lhs = Expr::Binary(BinOp::And, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, ParseError> {
        let lhs = self.parse_add()?;
        let op = match self.peek() {
            Tok::Eq => BinOp::Eq,
            Tok::Ne => BinOp::Ne,
            Tok::Lt => BinOp::Lt,
            Tok::Le => BinOp::Le,
            Tok::Gt => BinOp::Gt,
            Tok::Ge => BinOp::Ge,
            _ => return Ok(lhs),
        };
        self.bump();
        let rhs = self.parse_add()?;
        if matches!(
            self.peek(),
            Tok::Eq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge
        ) {
            return Err(self.err("comparison operators cannot be chained; use parentheses"));
        }
        Ok(Expr::Binary(op, Box::new(lhs), Box::new(rhs)))
    }

    fn parse_add(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => return Ok(lhs),
            };
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
    }

    fn parse_mul(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::Percent => BinOp::Rem,
                _ => return Ok(lhs),
            };
            self.bump();
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
    }

    fn parse_unary(&mut self) -> Result<Expr, ParseError> {
        if self.eat(&Tok::Minus) {
            let e = self.parse_unary()?;
            return Ok(match e {
                Expr::Literal(Lit::Int(i)) => Expr::Literal(Lit::Int(-i)),
                Expr::Literal(Lit::Float(f)) => Expr::Literal(Lit::Float(-f)),
                e => Expr::Neg(Box::new(e)),
            });
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, ParseError> {
        let mut e = self.parse_primary()?;
        loop {
            match self.peek().clone() {
                Tok::Field(name) => {
                    self.bump();
                    e = Expr::Field(Box::new(e), name);
                }
                Tok::LBracket => {
                    self.bump();
                    e = self.parse_bracket(e)?;
                }
                // `.a.[0]` style
                Tok::Dot if self.peek_at(1) == &Tok::LBracket => {
                    self.bump();
                    self.bump();
                    e = self.parse_bracket(e)?;
                }
                _ => return Ok(e),
            }
        }
    }

    /// Parse the inside of `[...]` after the opening bracket.
    fn parse_bracket(&mut self, base: Expr) -> Result<Expr, ParseError> {
        if self.eat(&Tok::RBracket) {
            return Ok(Expr::Iterate(Box::new(base)));
        }
        if self.eat(&Tok::Colon) {
            let to = self.parse_pipe(true)?;
            self.expect(&Tok::RBracket)?;
            return Ok(Expr::Slice(Box::new(base), None, Some(Box::new(to))));
        }
        let idx = self.parse_pipe(true)?;
        if self.eat(&Tok::Colon) {
            let to = if self.peek() == &Tok::RBracket {
                None
            } else {
                Some(Box::new(self.parse_pipe(true)?))
            };
            self.expect(&Tok::RBracket)?;
            return Ok(Expr::Slice(Box::new(base), Some(Box::new(idx)), to));
        }
        self.expect(&Tok::RBracket)?;
        Ok(match idx {
            Expr::Literal(Lit::Str(name)) => Expr::Field(Box::new(base), name),
            idx => Expr::Index(Box::new(base), Box::new(idx)),
        })
    }

    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        match self.peek().clone() {
            Tok::Dot => {
                self.bump();
                if self.eat(&Tok::LBracket) {
                    return self.parse_bracket(Expr::Identity);
                }
                Ok(Expr::Identity)
            }
            Tok::Field(name) => {
                self.bump();
                Ok(Expr::Field(Box::new(Expr::Identity), name))
            }
            Tok::Int(i) => {
                self.bump();
                Ok(Expr::Literal(Lit::Int(i)))
            }
            Tok::Float(f) => {
                self.bump();
                Ok(Expr::Literal(Lit::Float(f)))
            }
            Tok::Str(s) => {
                self.bump();
                Ok(Expr::Literal(Lit::Str(s)))
            }
            Tok::Template(parts) => {
                self.bump();
                let parts = parts
                    .into_iter()
                    .map(|part| match part {
                        TemplatePart::Str(s) => Ok(Expr::Literal(Lit::Str(s))),
                        TemplatePart::Expr(toks) => {
                            let mut sub = Parser { toks, pos: 0 };
                            let e = sub.parse_pipe(true)?;
                            match sub.peek() {
                                Tok::Eof => Ok(e),
                                t => Err(sub.err(format!("unexpected {}", t.describe()))),
                            }
                        }
                    })
                    .collect::<Result<_, _>>()?;
                Ok(Expr::Interp(parts))
            }
            Tok::LParen => {
                self.bump();
                let e = self.parse_pipe(true)?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Tok::LBrace => {
                self.bump();
                self.parse_object()
            }
            Tok::LBracket => Err(self.err("array construction `[...]` is not supported")),
            Tok::Ident(name) => match name.as_str() {
                "true" => {
                    self.bump();
                    Ok(Expr::Literal(Lit::Bool(true)))
                }
                "false" => {
                    self.bump();
                    Ok(Expr::Literal(Lit::Bool(false)))
                }
                "null" => {
                    self.bump();
                    Ok(Expr::Literal(Lit::Null))
                }
                "if" => {
                    self.bump();
                    self.parse_if()
                }
                kw if KEYWORDS.contains(&kw) => Err(self.err(format!("unexpected keyword `{kw}`"))),
                _ => {
                    self.bump();
                    let mut args = Vec::new();
                    if self.eat(&Tok::LParen) {
                        loop {
                            args.push(self.parse_pipe(true)?);
                            if self.eat(&Tok::Semi) {
                                continue;
                            }
                            self.expect(&Tok::RParen)?;
                            break;
                        }
                    }
                    Ok(Expr::Call(name, args))
                }
            },
            t => Err(self.err(format!("unexpected {}", t.describe()))),
        }
    }

    /// After `if`.
    fn parse_if(&mut self) -> Result<Expr, ParseError> {
        let cond = self.parse_pipe(true)?;
        self.expect_keyword("then")?;
        let then = self.parse_pipe(true)?;
        let els = if self.is_keyword("elif") {
            self.bump();
            // `elif` consumes the shared `end`.
            return Ok(Expr::If(
                Box::new(cond),
                Box::new(then),
                Some(Box::new(self.parse_if()?)),
            ));
        } else if self.is_keyword("else") {
            self.bump();
            Some(Box::new(self.parse_pipe(true)?))
        } else {
            None
        };
        self.expect_keyword("end")?;
        Ok(Expr::If(Box::new(cond), Box::new(then), els))
    }

    /// After `{`.
    fn parse_object(&mut self) -> Result<Expr, ParseError> {
        let mut entries: Vec<(String, Expr)> = Vec::new();
        loop {
            if self.eat(&Tok::RBrace) {
                break;
            }
            let key_pos = self.toks[self.pos].pos;
            let key = match self.bump() {
                Tok::Ident(s) | Tok::Str(s) => s,
                t => {
                    return Err(ParseError::new(
                        format!("expected object key, found {}", t.describe()),
                        key_pos,
                    ));
                }
            };
            let value = if self.eat(&Tok::Colon) {
                self.parse_pipe(false)?
            } else {
                Expr::Field(Box::new(Expr::Identity), key.clone())
            };
            if entries.iter().any(|(k, _)| k == &key) {
                return Err(ParseError::new(format!("duplicate key `{key}`"), key_pos));
            }
            entries.push((key, value));
            if self.eat(&Tok::Comma) {
                continue;
            }
            self.expect(&Tok::RBrace)?;
            break;
        }
        Ok(Expr::Object(entries))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(src: &str) -> String {
        format!("{:?}", parse(src).unwrap())
    }

    #[test]
    fn identity_and_empty() {
        assert_eq!(p("."), "Identity");
        assert_eq!(p("   "), "Identity");
    }

    #[test]
    fn paths() {
        assert_eq!(p(".a.b"), r#"Field(Field(Identity, "a"), "b")"#);
        assert_eq!(p(r#".["a"]"#), r#"Field(Identity, "a")"#);
        assert_eq!(
            p(".tags[0]"),
            r#"Index(Field(Identity, "tags"), Literal(Int(0)))"#
        );
        assert_eq!(p(".[]"), "Iterate(Identity)");
        assert_eq!(p(".[1:]"), "Slice(Identity, Some(Literal(Int(1))), None)");
    }

    #[test]
    fn precedence() {
        assert_eq!(
            p(".a + 1 * 2 > 3 and .b"),
            r#"Binary(And, Binary(Gt, Binary(Add, Field(Identity, "a"), Binary(Mul, Literal(Int(1)), Literal(Int(2)))), Literal(Int(3))), Field(Identity, "b"))"#
        );
        assert_eq!(
            p(".a | .b | .c"),
            r#"Pipe(Field(Identity, "a"), Pipe(Field(Identity, "b"), Field(Identity, "c")))"#
        );
        assert_eq!(p("-1"), "Literal(Int(-1))");
    }

    #[test]
    fn calls_and_objects() {
        assert_eq!(
            p("sort_by(.a, .b; desc)"),
            r#"Call("sort_by", [Comma(Field(Identity, "a"), Field(Identity, "b")), Call("desc", [])])"#
        );
        assert_eq!(
            p(r#"{a, "b c": .x | length, d: 1}"#),
            r#"Object([("a", Field(Identity, "a")), ("b c", Pipe(Field(Identity, "x"), Call("length", []))), ("d", Literal(Int(1)))])"#
        );
    }

    #[test]
    fn if_elif() {
        assert_eq!(
            p("if .a then 1 elif .b then 2 else 3 end"),
            r#"If(Field(Identity, "a"), Literal(Int(1)), Some(If(Field(Identity, "b"), Literal(Int(2)), Some(Literal(Int(3))))))"#
        );
        assert_eq!(
            p("if .a then 1 end"),
            r#"If(Field(Identity, "a"), Literal(Int(1)), None)"#
        );
    }

    #[test]
    fn errors() {
        let e = parse("select(").unwrap_err();
        assert_eq!(e.pos, 7);
        assert!(parse(".a == 1 == 2").is_err());
        assert!(parse("{a: 1, a: 2}").is_err());
        assert!(parse("[.a]").is_err());
        assert!(parse(".a )").is_err());
        assert!(parse("if .a then 1").is_err());
    }

    #[test]
    fn interpolation() {
        assert_eq!(
            p(r#""n=\(.a + 1)!""#),
            r#"Interp([Literal(Str("n=")), Binary(Add, Field(Identity, "a"), Literal(Int(1))), Literal(Str("!"))])"#
        );
        assert!(
            parse(r#""\(.a 1)""#)
                .unwrap_err()
                .msg
                .contains("unexpected `1`")
        );
    }
}
