//! Error types.

use std::fmt;

/// A syntax error in a filter, with the byte offset where it was detected.
#[derive(Debug, Clone)]
pub struct ParseError {
    pub msg: String,
    pub pos: usize,
}

impl ParseError {
    pub fn new(msg: impl Into<String>, pos: usize) -> Self {
        Self {
            msg: msg.into(),
            pos,
        }
    }

    /// Render the error with the offending source line and a caret.
    pub fn render(&self, src: &str) -> String {
        let pos = self.pos.min(src.len());
        let line_start = src[..pos].rfind('\n').map_or(0, |i| i + 1);
        let line_end = src[pos..].find('\n').map_or(src.len(), |i| pos + i);
        let line_no = src[..pos].matches('\n').count() + 1;
        let col = src[line_start..pos].chars().count();
        let line = &src[line_start..line_end];
        format!(
            "syntax error: {} (line {}, column {})\n    {}\n    {}^",
            self.msg,
            line_no,
            col + 1,
            line,
            " ".repeat(col)
        )
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "syntax error: {} at offset {}", self.msg, self.pos)
    }
}

impl std::error::Error for ParseError {}
