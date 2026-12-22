//! Failure modes of the `aq` binary: each kind of mistake gives its exit code
//! (2 usage, 3 syntax, 5 runtime), a message on stderr that says what went
//! wrong, and nothing on stdout.

mod common;

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;

use assert_cmd::Command;
use assert_cmd::cargo::CommandCargoExt;
use predicates::prelude::*;
use tempfile::TempDir;

use common::sample;

fn aq() -> Command {
    Command::cargo_bin("aq").unwrap()
}

struct Fixture {
    dir: TempDir,
    file: PathBuf,
    stream: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("people.arrow");
        let stream = dir.path().join("people.arrows");
        sample::write_file(&file, &sample::people(), 4);
        sample::write_stream(&stream, &sample::people(), 4);
        Fixture { dir, file, stream }
    }

    /// A file in the fixture directory with the given contents.
    fn write(&self, name: &str, contents: &[u8]) -> PathBuf {
        let path = self.dir.path().join(name);
        std::fs::write(&path, contents).unwrap();
        path
    }
}

/// Run `aq ARGS FILE` and check it fails with `code`, prints nothing on
/// stdout, and says `msg` on stderr.
fn fails_on(file: &Path, args: &[&str], code: i32, msg: &str) {
    aq().args(args)
        .arg(file)
        .assert()
        .code(code)
        .stdout("")
        .stderr(predicate::str::contains(msg));
}

// ---------------------------------------------------------------------------
// Usage errors: exit 2

#[test]
fn unknown_flags_are_usage_errors() {
    let f = Fixture::new();
    for flag in ["-x", "--nope", "--csv", "--tsv", "--arrow", "--raw"] {
        fails_on(&f.file, &[flag, "."], 2, "unexpected argument");
    }
}

#[test]
fn output_format_must_be_known() {
    let f = Fixture::new();
    fails_on(
        &f.file,
        &["-o", "parquet", "."],
        2,
        "invalid value 'parquet' for '--output <FORMAT>'",
    );
    fails_on(
        &f.file,
        &["--output=yaml", "."],
        2,
        "[possible values: json, table, csv, tsv, arrow, arrow-file]",
    );
    aq().arg("-o")
        .assert()
        .code(2)
        .stdout("")
        .stderr(predicate::str::contains(
            "a value is required for '--output <FORMAT>'",
        ));
    aq().arg("--input-schema")
        .assert()
        .code(2)
        .stderr(predicate::str::contains(
            "a value is required for '--input-schema <SPEC>'",
        ));
}

#[test]
fn table_flag_conflicts_with_output() {
    let f = Fixture::new();
    for format in ["json", "csv", "table"] {
        fails_on(
            &f.file,
            &["-t", "-o", format, "."],
            2,
            "'--table' cannot be used with '--output <FORMAT>'",
        );
    }
}

#[test]
fn json_only_flags_need_json_output() {
    let f = Fixture::new();
    let cases: &[(&[&str], &str)] = &[
        (
            &["-c", "-o", "csv"],
            "aq: -c only applies to JSON output, not to csv",
        ),
        (
            &["-s", "-o", "tsv"],
            "aq: -s only applies to JSON output, not to tsv",
        ),
        (
            &["-r", "-t"],
            "aq: -r only applies to JSON output, not to table",
        ),
        (
            &["-r", "-o", "arrow"],
            "aq: -r only applies to JSON output, not to arrow",
        ),
        (
            &["-c", "-s", "-r", "-o", "arrow-file"],
            "aq: -c, -s, -r only apply to JSON output, not to arrow-file",
        ),
        (&["-c", "-o", "table"], "not to table"),
    ];
    for (flags, msg) in cases {
        let mut args = flags.to_vec();
        args.push(".");
        fails_on(&f.file, &args, 2, msg);
    }
    // ... but are fine with `-o json`, the default.
    aq().args(["-c", "-s", "-r", "-o", "json", "length"])
        .arg(&f.file)
        .assert()
        .success()
        .stdout("[6]\n");
}

#[test]
fn usage_errors_come_before_reading_input() {
    // A bad flag is reported even when the input doesn't exist.
    aq().args(["-c", "-o", "csv", ".", "/no/such/file.arrow"])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("-c only applies"));
    aq().args(["--input-schema", "a", ".", "/no/such/file.json"])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("aq: --input-schema:"));
}

// ---------------------------------------------------------------------------
// Syntax errors: exit 3, with the position and a caret

#[test]
fn syntax_errors_name_the_problem_and_position() {
    let f = Fixture::new();
    for (filter, msg, column) in [
        ("select(", "unexpected end of input", 8),
        (".age +", "unexpected end of input", 7),
        (".a | | .b", "unexpected `|`", 6),
        ("{a: }", "unexpected `}`", 5),
        ("{a: 1, a: 2}", "duplicate key `a`", 8),
        ("{(.name): 1}", "expected object key, found `(`", 2),
        (r#""unterminated"#, "unterminated string", 1),
        (r#""\q""#, "invalid escape `\\q`", 2),
        (r#""\u12""#, "invalid \\u escape", 2),
        (r#""\ud800""#, "unpaired surrogate in \\u escape", 2),
        (r#""\()""#, "empty `\\()` in string", 2),
        ("1.2.3", "unexpected `.`", 4),
        ("..", "unexpected `.`", 2),
        (".[", "unexpected end of input", 3),
        (".[1:2:3]", "expected `]`, found `:`", 6),
        (
            "if .age > 1 then 1",
            "expected `end`, found end of input",
            19,
        ),
        (
            "if .age then 1 else 2",
            "expected `end`, found end of input",
            22,
        ),
        ("and", "unexpected keyword `and`", 1),
        ("@csv", "unexpected character '@'", 1),
        (".name as $n | $n", "unexpected character '$'", 10),
        (
            "[.age, .score]",
            "array construction `[...]` is not supported",
            1,
        ),
        (".age )", "unexpected `)`", 6),
    ] {
        fails_on(
            &f.file,
            &[filter],
            3,
            &format!("aq: syntax error: {msg} (line 1, column {column})"),
        );
    }
}

#[test]
fn syntax_errors_point_at_the_offending_line() {
    let f = Fixture::new();
    aq().arg("select(.age > 30)\n| {name,\n   age: }")
        .arg(&f.file)
        .assert()
        .code(3)
        .stdout("")
        .stderr(
            "aq: syntax error: unexpected `}` (line 3, column 9)\n       age: }\n            ^\n",
        );
}

#[test]
fn syntax_errors_come_before_reading_input() {
    aq().args(["select(", "/no/such/file.arrow"])
        .assert()
        .code(3)
        .stderr(predicate::str::contains("syntax error"));
    // stdin isn't read either
    aq().arg("select(")
        .write_stdin("not arrow")
        .assert()
        .code(3);
}

// ---------------------------------------------------------------------------
// Runtime errors in filters: exit 5

#[test]
fn filter_errors_explain_themselves() {
    let f = Fixture::new();
    for (filter, msg) in [
        // fields and indexes
        (
            ".nope",
            "no field named \"nope\" (available: id, name, age, country, score, tags, address, joined, last_login)",
        ),
        (
            ".address.nope",
            "no field named \"nope\" (available: city, zip)",
        ),
        (
            ".name.first",
            "cannot get field \"first\" of a value of type Utf8",
        ),
        (
            ".tags.x",
            "cannot get field \"x\" of a value of type List(Utf8)",
        ),
        (
            ".age[0]",
            "cannot index a value of type Int32 with a number",
        ),
        (".age | .[]", "cannot iterate over a value of type Int32"),
        (
            ".tags[] | .x",
            "`.[]` is only supported at the top level of a pipeline",
        ),
        // operators
        (".name + .age", "cannot apply `+` to Utf8 and Int32"),
        (".name * 2", "cannot apply `*` to Utf8 and Int64"),
        (".tags - 1", "cannot apply `-` to List(Utf8) and Int64"),
        (
            ".last_login - .joined",
            "cannot apply `-` to Timestamp(ms, \"UTC\") and Date32",
        ),
        (
            ".age % 0",
            "cannot apply `%` to Int32 and Int64: Divide by zero error",
        ),
        (".name | -.", "cannot negate a value of type Utf8"),
        (".name > 1", "cannot combine values of type Utf8 and Int64"),
        (
            ".joined > 3",
            "cannot combine values of type Date32 and Int64",
        ),
        (
            ".joined > \"soon\"",
            "cannot convert Utf8 to Date32: Cast error: Cannot cast string 'soon'",
        ),
        (
            ".last_login > \"2024-99-99\"",
            "cannot convert Utf8 to Timestamp(ms, \"UTC\")",
        ),
        (
            ".address == .address",
            "cannot compare values of type Struct(\"city\": Utf8, \"zip\": Utf8) with `==`",
        ),
        (
            ".tags < .tags",
            "cannot compare values of type List(Utf8) with `<`",
        ),
        // functions
        ("foo", "unknown function `foo/0`"),
        ("foo(1; 2)", "unknown function `foo/2`"),
        ("length(1)", "`length` takes 0 argument(s), got 1"),
        (
            ".name | sub(\"a\")",
            "`sub` takes 2 or 3 argument(s), got 1",
        ),
        ("sort_by", "`sort_by` takes 1 or 2 argument(s), got 0"),
        (
            ".name | ascii_upcase | floor",
            "`floor` expects a number, got Utf8",
        ),
        (".name | sqrt", "`sqrt` expects a number, got Utf8"),
        (".address | abs", "`abs` expects a number, got Struct("),
        (
            ".age | ascii_upcase",
            "expected a string, got a value of type Int32",
        ),
        (
            ".age | split(\",\")",
            "expected a string, got a value of type Int32",
        ),
        (".name | tonumber", "cannot parse \"Alice\" as a number"),
        (".name | test(\"(\")", "invalid regex \"(\""),
        (".name | test(\"a\"; \"q\")", "unsupported regex flag 'q'"),
        (".name | ltrimstr(1)", "ltrimstr must be a string literal"),
        (".tags | join(1)", "separator must be a string literal"),
        (".name | join(\",\")", "`join` expects an array, got Utf8"),
        (
            ".age | year",
            "`year` expects a date or timestamp, got Int32",
        ),
        (
            ".name | todate",
            "`todate` expects a date, timestamp or number, got Utf8",
        ),
        (
            ".joined | strftime(\"%Q\")",
            "invalid strftime format \"%Q\"",
        ),
        (".address | has(1)", "`has` on an object needs a string key"),
        (
            ".tags | has(\"a\")",
            "`has` on an array needs an integer index",
        ),
        (
            ".age | has(\"a\")",
            "`has` expects an object or an array, got Int32",
        ),
        (".age | cast(\"Int99\")", "`cast`:"),
        (
            ".name | cast(\"Int32\")",
            "cannot cast Utf8 to Int32: Cannot cast string 'Alice' to value of Int32 type (try_cast gives null instead)",
        ),
        // aggregates
        ("sum(.name)", "cannot sum values of type Utf8"),
        ("mean(.address)", "cannot average values of type Struct("),
        ("sum(sum(.age))", "aggregates cannot be nested inside `sum`"),
        (
            "count(.age; .name)",
            "`count` takes at most one argument, got 2",
        ),
        // table operations
        ("head(-1)", "`head` expects a non-negative count, got -1"),
        ("head(.age)", "argument of `head`: expected a literal value"),
        (
            "head(\"x\")",
            "argument of `head`: expected an integer literal",
        ),
        (
            "sort_by(.age; up)",
            "sort direction must be `asc` or `desc`",
        ),
        (
            "desc",
            "`desc` can only be used as the second argument of `sort_by`",
        ),
        (
            "group_by(.country) | describe",
            "`describe` is not supported after `group_by` (use `map(...)` to apply it to each group)",
        ),
        (
            "group_by(.country) | group_by(.age)",
            "`group_by` is not supported after `group_by`",
        ),
        (
            "{n: head(1)}",
            "`head` operates on whole tables and can only be used at the top level of a pipeline",
        ),
        (
            ".name, .age",
            "`,` (multiple outputs) is only supported inside sort_by/group_by/unique_by",
        ),
        (
            "{a: (.name, .age)}",
            "`,` (multiple outputs) is not supported here",
        ),
        (
            ".age | keys",
            "`keys` requires a table, got a column of type Int32",
        ),
        // JSON values (results of `length`, `keys`, literals, ...)
        (
            "keys | describe",
            "`describe` needs a table or a column, not a JSON array or object",
        ),
        ("keys | .[0] | .x", "cannot get field \"x\" of \"address\""),
        ("true | length", "boolean has no length"),
        (
            "schema | .x",
            "no field named \"x\" (available: name, type, nullable, metadata)",
        ),
    ] {
        fails_on(&f.file, &["-c", filter], 5, &format!("aq: error: {msg}"));
    }
}

#[test]
fn errors_are_the_same_for_file_and_stream_input() {
    let f = Fixture::new();
    for filter in [".nope", "sum(.name)", ".name | sqrt", "head(-1)"] {
        let file = aq().arg(filter).arg(&f.file).output().unwrap();
        let stream = aq().arg(filter).arg(&f.stream).output().unwrap();
        assert_eq!(file.status.code(), Some(5));
        assert_eq!(file.status.code(), stream.status.code());
        assert_eq!(file.stderr, stream.stderr, "{filter}");
    }
}

#[test]
fn a_failing_filter_writes_nothing_to_stdout() {
    // The whole result is computed before any of it is written, so an error
    // never leaves half an output behind, in any format.
    let f = Fixture::new();
    for format in ["json", "table", "csv", "tsv", "arrow", "arrow-file"] {
        aq().args(["-o", format, "select(.age > 1) | .nope"])
            .arg(&f.file)
            .assert()
            .code(5)
            .stdout("");
    }
}

// ---------------------------------------------------------------------------
// Input errors: exit 5, naming the input

#[test]
fn missing_and_unreadable_inputs() {
    let f = Fixture::new();
    fails_on(
        Path::new("/no/such/file.arrow"),
        &["."],
        5,
        "reading /no/such/file.arrow",
    );
    // the second of several files
    aq().arg(".")
        .arg(&f.file)
        .arg("/no/such/second.arrow")
        .assert()
        .code(5)
        .stdout("")
        .stderr(predicate::str::contains("reading /no/such/second.arrow"));
    // a directory
    let dir = f.dir.path().to_str().unwrap();
    fails_on(f.dir.path(), &["."], 5, &format!("reading {dir}"));
}

#[cfg(unix)]
#[test]
fn unreadable_files_are_reported() {
    use std::os::unix::fs::PermissionsExt;
    let f = Fixture::new();
    let path = f.write("secret.arrow", &std::fs::read(&f.file).unwrap());
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::File::open(&path).is_ok() {
        return; // running as root: permissions aren't enforced
    }
    fails_on(&path, &["."], 5, "Permission denied");
}

#[test]
fn empty_inputs_are_errors() {
    let f = Fixture::new();
    let empty = f.write("empty.arrow", b"");
    fails_on(&empty, &["."], 5, "the file is empty");
    let blank = f.write("blank.json", b"  \n\t\n");
    fails_on(&blank, &["."], 5, "the file is empty");
    aq().arg(".")
        .write_stdin(" \n ")
        .assert()
        .code(5)
        .stderr(predicate::str::contains(
            "reading <stdin>: no input on stdin",
        ));
    // `-` is stdin, which can only be read once
    let bytes = std::fs::read(&f.stream).unwrap();
    aq().args(["length", "-", "-"])
        .write_stdin(bytes)
        .assert()
        .code(5)
        .stderr(predicate::str::contains("no input on stdin"));
}

#[test]
fn a_zero_row_arrow_file_is_not_empty() {
    // It still has a schema, so it's a valid, empty table.
    let f = Fixture::new();
    let path = f.dir.path().join("none.arrow");
    sample::write_file(&path, &sample::people().slice(0, 0), 4);
    aq().args(["-c", "length"])
        .arg(&path)
        .assert()
        .success()
        .stdout("0\n");
    aq().arg("-c")
        .arg(".")
        .arg(&path)
        .assert()
        .success()
        .stdout("");
    aq().args(["-o", "csv", "."])
        .arg(&path)
        .assert()
        .success()
        .stdout("id,name,age,country,score,tags,address,joined,last_login\n");
}

#[test]
fn corrupt_arrow_input_is_reported() {
    let f = Fixture::new();
    let file = std::fs::read(&f.file).unwrap();
    let stream = std::fs::read(&f.stream).unwrap();

    let cut = f.write("cut.arrow", &file[..file.len() / 2]);
    fails_on(&cut, &["."], 5, "invalid Arrow IPC file");

    let cut = f.write("cut.arrows", &stream[..stream.len() / 2]);
    fails_on(&cut, &["."], 5, "reading");

    let header_only = f.write("magic.arrow", b"ARROW1\0\0");
    fails_on(&header_only, &["."], 5, "invalid Arrow IPC file");

    let noise = f.write(
        "noise.bin",
        &[0x00, 0x13, 0x37, 0xff, 0xfe, 0x42, 0x99, 0x01],
    );
    fails_on(
        &noise,
        &["."],
        5,
        "not JSON, or an Arrow IPC file or stream",
    );

    let csv = f.write("people.csv", b"id,name\n1,Ada\n");
    fails_on(&csv, &["."], 5, "not JSON, or an Arrow IPC file or stream");

    // the same through stdin
    aq().arg(".")
        .write_stdin(&stream[..stream.len() / 2])
        .assert()
        .code(5)
        .stdout("")
        .stderr(predicate::str::contains("reading <stdin>"));
}

#[test]
fn inputs_with_different_schemas_are_rejected() {
    let f = Fixture::new();
    let narrow = f.dir.path().join("narrow.arrow");
    sample::write_file(&narrow, &sample::people().project(&[0, 1]).unwrap(), 4);
    aq().arg(".")
        .arg(&f.file)
        .arg(&narrow)
        .assert()
        .code(5)
        .stdout("")
        .stderr(predicate::str::contains("does not match"));
    // the same schema twice is fine, in either IPC format
    aq().arg("length")
        .arg(&f.file)
        .arg(&f.stream)
        .assert()
        .success()
        .stdout("12\n");
}

#[test]
fn input_schema_is_only_for_json() {
    let f = Fixture::new();
    fails_on(
        &f.file,
        &["--input-schema", "age: Int8", "."],
        5,
        "--input-schema only applies to JSON input, and Arrow input was given",
    );
}

#[test]
fn schema_flag_treats_every_argument_as_a_file() {
    let f = Fixture::new();
    aq().args(["--schema", "select(.age > 1)"])
        .arg(&f.file)
        .assert()
        .code(5)
        .stderr(predicate::str::contains("reading select(.age > 1)"));
}

// ---------------------------------------------------------------------------
// Output errors: exit 5

#[test]
fn results_that_cannot_be_written_in_a_format() {
    let f = Fixture::new();
    for format in ["csv", "tsv"] {
        fails_on(
            &f.file,
            &["-o", format, "group_by(.country)"],
            5,
            "CSV/TSV output needs a table: after group_by, use an object like {k, n: count} or map(...)",
        );
    }
    for format in ["arrow", "arrow-file"] {
        fails_on(
            &f.file,
            &["-o", format, "group_by(.country)"],
            5,
            "Arrow output needs a table: after group_by",
        );
        for filter in ["keys", "\"hello\""] {
            fails_on(
                &f.file,
                &["-o", format, filter],
                5,
                "Arrow output needs a table or a column, not a single JSON value",
            );
        }
        // `length` and `first` are a one-row column and table
        for filter in ["length", "first", "first | .name", "schema"] {
            aq().args(["-o", format, filter])
                .arg(&f.file)
                .assert()
                .success();
        }
    }
}

#[test]
fn a_closed_pipe_is_not_an_error() {
    // `aq ... | head -1`: aq stops quietly when the reader goes away.
    let f = Fixture::new();
    let rows: String = (0..30_000).map(|i| format!("{{\"n\":{i}}}\n")).collect();
    let big = f.write("big.ndjson", rows.as_bytes());
    for args in [
        &["."][..],
        &["-c", "."],
        &["-r", ".n"],
        &["-s", "."],
        &["-C", "."],
        &["group_by(.n % 3)"],
        &["-t", "."],
        &["-o", "csv", "."],
        &["-o", "tsv", "."],
        &["-o", "arrow", "."],
        &["-o", "arrow-file", "."],
    ] {
        let mut child = std::process::Command::cargo_bin("aq")
            .unwrap()
            .args(args)
            .arg(&big)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut first = Vec::new();
        stdout.read_until(b'\n', &mut first).unwrap();
        assert!(!first.is_empty());
        drop(stdout);
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{args:?}: {:?}", out.status);
        assert_eq!(String::from_utf8_lossy(&out.stderr), "", "{args:?}");
    }
}

#[test]
fn stdin_and_files_mix() {
    // `-` reads stdin alongside named files.
    let f = Fixture::new();
    let mut child = std::process::Command::cargo_bin("aq")
        .unwrap()
        .arg("length")
        .arg(&f.file)
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&std::fs::read(&f.stream).unwrap())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "12\n");
}
