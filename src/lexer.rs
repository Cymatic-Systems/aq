//! Tokenizer for the aq filter language.

use crate::error::ParseError;

#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    /// `.`
    Dot,
    /// `.name` or `."name"`
    Field(String),
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    /// A string with interpolations: `"a \(.x) b"`.
    Template(Vec<TemplatePart>),
    Pipe,
    Comma,
    Semi,
    Colon,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// `//`
    Alt,
    Eof,
}

impl Tok {
    pub fn describe(&self) -> String {
        match self {
            Tok::Dot => "`.`".into(),
            Tok::Field(n) => format!("`.{n}`"),
            Tok::Ident(n) => format!("`{n}`"),
            Tok::Int(i) => format!("`{i}`"),
            Tok::Float(f) => format!("`{f}`"),
            Tok::Str(s) => format!("{s:?}"),
            Tok::Template(_) => "string".into(),
            Tok::Pipe => "`|`".into(),
            Tok::Comma => "`,`".into(),
            Tok::Semi => "`;`".into(),
            Tok::Colon => "`:`".into(),
            Tok::LParen => "`(`".into(),
            Tok::RParen => "`)`".into(),
            Tok::LBracket => "`[`".into(),
            Tok::RBracket => "`]`".into(),
            Tok::LBrace => "`{`".into(),
            Tok::RBrace => "`}`".into(),
            Tok::Plus => "`+`".into(),
            Tok::Minus => "`-`".into(),
            Tok::Star => "`*`".into(),
            Tok::Slash => "`/`".into(),
            Tok::Percent => "`%`".into(),
            Tok::Eq => "`==`".into(),
            Tok::Ne => "`!=`".into(),
            Tok::Lt => "`<`".into(),
            Tok::Le => "`<=`".into(),
            Tok::Gt => "`>`".into(),
            Tok::Ge => "`>=`".into(),
            Tok::Alt => "`//`".into(),
            Tok::Eof => "end of input".into(),
        }
    }
}

/// A piece of an interpolated string: literal text, or the tokens of an
/// embedded `\(...)` expression (ending with `Eof`).
#[derive(Debug, Clone, PartialEq)]
pub enum TemplatePart {
    Str(String),
    Expr(Vec<Token>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub tok: Tok,
    /// Byte offset of the token start in the source.
    pub pos: usize,
}

fn is_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}

fn is_ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

pub fn lex(src: &str) -> Result<Vec<Token>, ParseError> {
    Ok(lex_tokens(src, 0, false)?.0)
}

/// Tokenize from `i`. With `nested` (inside `"\(...)"`), stop at the `)`
/// that closes the interpolation and return the position after it.
fn lex_tokens(src: &str, mut i: usize, nested: bool) -> Result<(Vec<Token>, usize), ParseError> {
    let bytes = src.as_bytes();
    let open = i;
    let mut depth = 0usize;
    let mut out = Vec::new();

    while i < bytes.len() {
        let c = bytes[i];
        let start = i;
        if nested && c == b')' && depth == 0 {
            out.push(Token {
                tok: Tok::Eof,
                pos: start,
            });
            return Ok((out, i + 1));
        }
        match c {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let two = |a: u8, b: u8| c == a && bytes.get(i + 1) == Some(&b);
        let tok = if c == b'.' {
            i += 1;
            if i < bytes.len() && is_ident_start(bytes[i]) {
                let s = i;
                while i < bytes.len() && is_ident_char(bytes[i]) {
                    i += 1;
                }
                Tok::Field(src[s..i].to_string())
            } else if i < bytes.len() && bytes[i] == b'"' {
                let (t, next) = lex_string(src, i)?;
                i = next;
                match t {
                    Tok::Str(s) => Tok::Field(s),
                    _ => {
                        return Err(ParseError::new(
                            "string interpolation is not allowed in a field name",
                            start,
                        ));
                    }
                }
            } else {
                Tok::Dot
            }
        } else if is_ident_start(c) {
            while i < bytes.len() && is_ident_char(bytes[i]) {
                i += 1;
            }
            Tok::Ident(src[start..i].to_string())
        } else if c.is_ascii_digit() {
            lex_number(src, &mut i)?
        } else if c == b'"' {
            let (t, next) = lex_string(src, i)?;
            i = next;
            t
        } else if two(b'/', b'/') {
            i += 2;
            Tok::Alt
        } else if two(b'=', b'=') {
            i += 2;
            Tok::Eq
        } else if two(b'!', b'=') {
            i += 2;
            Tok::Ne
        } else if two(b'<', b'=') {
            i += 2;
            Tok::Le
        } else if two(b'>', b'=') {
            i += 2;
            Tok::Ge
        } else {
            i += 1;
            match c {
                b'|' => Tok::Pipe,
                b',' => Tok::Comma,
                b';' => Tok::Semi,
                b':' => Tok::Colon,
                b'(' => Tok::LParen,
                b')' => Tok::RParen,
                b'[' => Tok::LBracket,
                b']' => Tok::RBracket,
                b'{' => Tok::LBrace,
                b'}' => Tok::RBrace,
                b'+' => Tok::Plus,
                b'-' => Tok::Minus,
                b'*' => Tok::Star,
                b'/' => Tok::Slash,
                b'%' => Tok::Percent,
                b'<' => Tok::Lt,
                b'>' => Tok::Gt,
                b'=' => {
                    return Err(ParseError::new(
                        "unexpected `=` (use `==` for comparison)",
                        start,
                    ));
                }
                _ => {
                    let ch = src[start..].chars().next().unwrap_or('?');
                    return Err(ParseError::new(
                        format!("unexpected character {ch:?}"),
                        start,
                    ));
                }
            }
        };
        out.push(Token { tok, pos: start });
    }
    if nested {
        // `open` is just after `\(`; point at the backslash.
        return Err(ParseError::new(
            "unclosed `\\(` in string",
            open.saturating_sub(2),
        ));
    }
    out.push(Token {
        tok: Tok::Eof,
        pos: src.len(),
    });
    Ok((out, i))
}

fn lex_number(src: &str, i: &mut usize) -> Result<Tok, ParseError> {
    let bytes = src.as_bytes();
    let start = *i;
    let mut is_float = false;
    while *i < bytes.len() && bytes[*i].is_ascii_digit() {
        *i += 1;
    }
    if *i + 1 < bytes.len() && bytes[*i] == b'.' && bytes[*i + 1].is_ascii_digit() {
        is_float = true;
        *i += 1;
        while *i < bytes.len() && bytes[*i].is_ascii_digit() {
            *i += 1;
        }
    }
    if *i < bytes.len() && (bytes[*i] == b'e' || bytes[*i] == b'E') {
        let mut j = *i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        if j < bytes.len() && bytes[j].is_ascii_digit() {
            is_float = true;
            *i = j;
            while *i < bytes.len() && bytes[*i].is_ascii_digit() {
                *i += 1;
            }
        }
    }
    let text = &src[start..*i];
    if is_float {
        text.parse()
            .map(Tok::Float)
            .map_err(|_| ParseError::new(format!("invalid number `{text}`"), start))
    } else {
        match text.parse::<i64>() {
            Ok(v) => Ok(Tok::Int(v)),
            Err(_) => text
                .parse()
                .map(Tok::Float)
                .map_err(|_| ParseError::new(format!("invalid number `{text}`"), start)),
        }
    }
}

/// Lex a string literal starting at the opening quote at `start`. Returns the
/// decoded string and the byte offset after the closing quote.
/// Lex a string literal starting at the opening quote. Returns `Tok::Str`,
/// or `Tok::Template` when it contains `\(...)` interpolations.
fn lex_string(src: &str, start: usize) -> Result<(Tok, usize), ParseError> {
    let mut parts = Vec::new();
    let mut out = String::new();
    let mut i = start + 1;
    while let Some(c) = src[i..].chars().next() {
        let pos = i;
        i += c.len_utf8();
        match c {
            '"' => {
                let tok = if parts.is_empty() {
                    Tok::Str(out)
                } else {
                    if !out.is_empty() {
                        parts.push(TemplatePart::Str(out));
                    }
                    Tok::Template(parts)
                };
                return Ok((tok, i));
            }
            '\\' => {
                let Some(e) = src[i..].chars().next() else {
                    break;
                };
                i += e.len_utf8();
                match e {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\u{8}'),
                    'f' => out.push('\u{c}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let read_hex = |i: &mut usize| {
                            let v = src
                                .get(*i..*i + 4)
                                .filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit()))
                                .and_then(|h| u32::from_str_radix(h, 16).ok())
                                .ok_or_else(|| ParseError::new("invalid \\u escape", pos))?;
                            *i += 4;
                            Ok::<u32, ParseError>(v)
                        };
                        let hi = read_hex(&mut i)?;
                        let code = if (0xD800..0xDC00).contains(&hi) {
                            // Surrogate pair: expect \uDC00-\uDFFF next.
                            if !src[i..].starts_with("\\u") {
                                return Err(ParseError::new(
                                    "unpaired surrogate in \\u escape",
                                    pos,
                                ));
                            }
                            i += 2;
                            let lo = read_hex(&mut i)?;
                            if !(0xDC00..0xE000).contains(&lo) {
                                return Err(ParseError::new("invalid surrogate pair", pos));
                            }
                            0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                        } else {
                            hi
                        };
                        out.push(
                            char::from_u32(code)
                                .ok_or_else(|| ParseError::new("invalid \\u escape", pos))?,
                        );
                    }
                    '(' => {
                        if !out.is_empty() {
                            parts.push(TemplatePart::Str(std::mem::take(&mut out)));
                        }
                        let (toks, next) = lex_tokens(src, i, true)?;
                        if toks.len() == 1 {
                            return Err(ParseError::new("empty `\\()` in string", pos));
                        }
                        parts.push(TemplatePart::Expr(toks));
                        i = next;
                    }
                    other => {
                        return Err(ParseError::new(format!("invalid escape `\\{other}`"), pos));
                    }
                }
            }
            c => out.push(c),
        }
    }
    Err(ParseError::new("unterminated string", start))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(src: &str) -> Vec<Tok> {
        lex(src).unwrap().into_iter().map(|t| t.tok).collect()
    }

    #[test]
    fn fields_and_dots() {
        assert_eq!(
            toks(r#".a.b ."c d" .[0]"#),
            vec![
                Tok::Field("a".into()),
                Tok::Field("b".into()),
                Tok::Field("c d".into()),
                Tok::Dot,
                Tok::LBracket,
                Tok::Int(0),
                Tok::RBracket,
                Tok::Eof
            ]
        );
    }

    #[test]
    fn operators_and_numbers() {
        assert_eq!(
            toks("1 // 2.5e1 <= 3 != -4 # comment"),
            vec![
                Tok::Int(1),
                Tok::Alt,
                Tok::Float(25.0),
                Tok::Le,
                Tok::Int(3),
                Tok::Ne,
                Tok::Minus,
                Tok::Int(4),
                Tok::Eof
            ]
        );
    }

    #[test]
    fn string_escapes() {
        assert_eq!(
            toks(r#""a\n\"\u00e9\ud83d\ude00""#),
            vec![Tok::Str("a\n\"é😀".into()), Tok::Eof]
        );
    }

    #[test]
    fn errors() {
        assert!(lex("\"abc").is_err());
        assert!(lex(".a = 1").is_err());
        assert_eq!(lex("  @").unwrap_err().pos, 2);
        // interpolation: unclosed, empty, in a field name
        assert!(lex(r#""a \(.x"#).unwrap_err().msg.contains("unclosed"));
        assert!(lex(r#""\()""#).unwrap_err().msg.contains("empty"));
        assert!(lex(r#"."a\(.x)""#).unwrap_err().msg.contains("field name"));
    }

    #[test]
    fn templates() {
        let t = |src: &str| match lex(src).unwrap().remove(0).tok {
            Tok::Template(parts) => parts
                .into_iter()
                .map(|p| match p {
                    TemplatePart::Str(s) => format!("{s:?}"),
                    TemplatePart::Expr(ts) => {
                        let ts: Vec<_> = ts.into_iter().map(|t| t.tok.describe()).collect();
                        format!("[{}]", ts.join(" "))
                    }
                })
                .collect::<Vec<_>>()
                .join(" "),
            other => panic!("not a template: {other:?}"),
        };
        assert_eq!(t(r#""a \(.x) b""#), r#""a " [`.x` end of input] " b""#);
        // nested parentheses and strings, adjacent interpolations
        assert_eq!(
            t(r#""\((.x)|f("\(.y)"))\(1)""#),
            r#"[`(` `.x` `)` `|` `f` `(` string `)` end of input] [`1` end of input]"#
        );
        // a plain string stays a plain string
        assert_eq!(
            toks(r#""no \\(interp)""#),
            vec![Tok::Str("no \\(interp)".into()), Tok::Eof]
        );
    }
}
