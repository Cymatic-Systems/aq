//! jq-style coloured JSON: a `serde_json` formatter that wraps another one
//! (pretty or compact) and paints each token with an ANSI colour.

use std::io::{self, Write};

use serde_json::ser::{CharEscape, Formatter};

// jq's default colours (jq 1.7.1): null, false/true/numbers, strings,
// arrays/objects (brackets and punctuation), object keys.
const NULL: &[u8] = b"\x1b[1;30m";
const SCALAR: &[u8] = b"\x1b[0;39m";
const STRING: &[u8] = b"\x1b[0;32m";
const CONTAINER: &[u8] = b"\x1b[1;39m";
const KEY: &[u8] = b"\x1b[34;1m";
const RESET: &[u8] = b"\x1b[0m";

pub struct ColorFormatter<F> {
    inner: F,
    in_key: bool,
}

impl<F> ColorFormatter<F> {
    pub fn new(inner: F) -> Self {
        Self {
            inner,
            in_key: false,
        }
    }
}

/// Write `color`, run `f`, then reset.
fn paint<W: ?Sized + Write>(
    w: &mut W,
    color: &[u8],
    f: impl FnOnce(&mut W) -> io::Result<()>,
) -> io::Result<()> {
    w.write_all(color)?;
    f(w)?;
    w.write_all(RESET)
}

macro_rules! scalar {
    ($($method:ident: $t:ty),* $(,)?) => {$(
        fn $method<W: ?Sized + Write>(&mut self, w: &mut W, value: $t) -> io::Result<()> {
            paint(w, SCALAR, |w| self.inner.$method(w, value))
        }
    )*};
}

impl<F: Formatter> Formatter for ColorFormatter<F> {
    fn write_null<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        paint(w, NULL, |w| self.inner.write_null(w))
    }

    scalar! {
        write_bool: bool,
        write_i8: i8, write_i16: i16, write_i32: i32, write_i64: i64, write_i128: i128,
        write_u8: u8, write_u16: u16, write_u32: u32, write_u64: u64, write_u128: u128,
        write_f32: f32, write_f64: f64,
        write_number_str: &str,
    }

    fn begin_string<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(if self.in_key { KEY } else { STRING })?;
        self.inner.begin_string(w)
    }

    fn end_string<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.inner.end_string(w)?;
        w.write_all(RESET)
    }

    fn write_string_fragment<W: ?Sized + Write>(&mut self, w: &mut W, s: &str) -> io::Result<()> {
        self.inner.write_string_fragment(w, s)
    }

    fn write_char_escape<W: ?Sized + Write>(&mut self, w: &mut W, c: CharEscape) -> io::Result<()> {
        self.inner.write_char_escape(w, c)
    }

    fn begin_array<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        paint(w, CONTAINER, |w| self.inner.begin_array(w))
    }

    fn end_array<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        paint(w, CONTAINER, |w| self.inner.end_array(w))
    }

    fn begin_array_value<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        paint(w, CONTAINER, |w| self.inner.begin_array_value(w, first))
    }

    fn end_array_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.inner.end_array_value(w)
    }

    fn begin_object<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        paint(w, CONTAINER, |w| self.inner.begin_object(w))
    }

    fn end_object<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        paint(w, CONTAINER, |w| self.inner.end_object(w))
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        paint(w, CONTAINER, |w| self.inner.begin_object_key(w, first))?;
        self.in_key = true;
        Ok(())
    }

    fn end_object_key<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.in_key = false;
        self.inner.end_object_key(w)
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        paint(w, CONTAINER, |w| self.inner.begin_object_value(w))
    }

    fn end_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.inner.end_object_value(w)
    }
}

#[cfg(test)]
mod tests {
    use serde::Serialize;
    use serde_json::ser::{CompactFormatter, PrettyFormatter, Serializer};

    use super::*;

    fn color<F: Formatter>(v: &serde_json::Value, f: F) -> String {
        let mut out = Vec::new();
        v.serialize(&mut Serializer::with_formatter(
            &mut out,
            ColorFormatter::new(f),
        ))
        .unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn paints_each_token() {
        let v = serde_json::json!({"a": [1, null, "x"], "b": true});
        let out = color(&v, CompactFormatter);
        assert_eq!(
            out.replace('\x1b', "E"),
            concat!(
                "E[1;39m{E[0m",
                "E[1;39mE[0mE[34;1m\"a\"E[0mE[1;39m:E[0m",
                "E[1;39m[E[0m",
                "E[1;39mE[0mE[0;39m1E[0m",
                "E[1;39m,E[0mE[1;30mnullE[0m",
                "E[1;39m,E[0mE[0;32m\"x\"E[0m",
                "E[1;39m]E[0m",
                "E[1;39m,E[0mE[34;1m\"b\"E[0mE[1;39m:E[0mE[0;39mtrueE[0m",
                "E[1;39m}E[0m"
            )
        );
    }

    #[test]
    fn stripping_colours_gives_plain_json() {
        let v = serde_json::json!({"name": "a\"b", "n": [1.5, {"k": null}]});
        let strip = |s: String| {
            let re = regex::Regex::new("\x1b\\[[0-9;]*m").unwrap();
            re.replace_all(&s, "").into_owned()
        };
        assert_eq!(strip(color(&v, CompactFormatter)), v.to_string());
        assert_eq!(
            strip(color(&v, PrettyFormatter::new())),
            serde_json::to_string_pretty(&v).unwrap()
        );
    }
}
