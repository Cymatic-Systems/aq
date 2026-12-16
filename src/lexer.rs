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

#[derive(Debug, Clone)]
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
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();

    while i < bytes.len() {
        let c = bytes[i];
        let start = i;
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
                let (s, next) = lex_string(src, i)?;
                i = next;
                Tok::Field(s)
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
            let (s, next) = lex_string(src, i)?;
            i = next;
            Tok::Str(s)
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
    out.push(Token {
        tok: Tok::Eof,
        pos: src.len(),
    });
    Ok(out)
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
fn lex_string(src: &str, start: usize) -> Result<(String, usize), ParseError> {
    let mut out = String::new();
    let mut chars = src[start + 1..].char_indices();
    while let Some((off, c)) = chars.next() {
        let pos = start + 1 + off;
        match c {
            '"' => return Ok((out, pos + 1)),
            '\\' => {
                let Some((_, e)) = chars.next() else {
                    break;
                };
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
                        let read_hex = |chars: &mut std::str::CharIndices| {
                            let mut v = 0u32;
                            for _ in 0..4 {
                                let d = chars
                                    .next()
                                    .and_then(|(_, h)| h.to_digit(16))
                                    .ok_or_else(|| ParseError::new("invalid \\u escape", pos))?;
                                v = v * 16 + d;
                            }
                            Ok::<u32, ParseError>(v)
                        };
                        let hi = read_hex(&mut chars)?;
                        let code = if (0xD800..0xDC00).contains(&hi) {
                            // Surrogate pair: expect \uDC00-\uDFFF next.
                            let rest = chars.as_str();
                            if !rest.starts_with("\\u") {
                                return Err(ParseError::new(
                                    "unpaired surrogate in \\u escape",
                                    pos,
                                ));
                            }
                            chars.next();
                            chars.next();
                            let lo = read_hex(&mut chars)?;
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
                        return Err(ParseError::new(
                            "string interpolation `\\(...)` is not supported",
                            pos,
                        ));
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
        assert!(lex("\"\\(x)\"").is_err());
        assert_eq!(lex("  @").unwrap_err().pos, 2);
    }
}
