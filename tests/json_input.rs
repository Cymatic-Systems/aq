//! JSON input: NDJSON, arrays of objects, type inference, `--input-schema`,
//! mixing JSON with Arrow inputs, and the ways each can fail.

mod common;

use std::io::Cursor;
use std::path::{Path, PathBuf};

use arrow::datatypes::{DataType, SchemaRef, TimeUnit};
use arrow::ipc::reader::StreamReader;
use assert_cmd::Command;
use predicates::prelude::*;
use tempfile::TempDir;

use common::sample;

fn aq() -> Command {
    Command::cargo_bin("aq").unwrap()
}

/// Run aq with `stdin` and return stdout, asserting success.
fn run(args: &[&str], stdin: &str) -> String {
    let out = aq().args(args).write_stdin(stdin).output().unwrap();
    assert!(
        out.status.success(),
        "aq {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

/// Run aq with `stdin`, expecting it to fail with `code` and a message
/// containing `msg`, and to print nothing on stdout.
fn fails(args: &[&str], stdin: &str, code: i32, msg: &str) {
    aq().args(args)
        .write_stdin(stdin)
        .assert()
        .code(code)
        .stdout("")
        .stderr(predicate::str::contains(msg));
}

/// `name: type` for each column of the input.
fn types(args: &[&str], stdin: &str) -> Vec<String> {
    let mut a = vec!["-r", r#"schema | "\(.name): \(.type)""#];
    a.extend(args);
    run(&a, stdin).lines().map(String::from).collect()
}

/// The schema of `-o arrow` output.
fn arrow_schema(args: &[&str], stdin: &str) -> SchemaRef {
    let out = aq()
        .args(["-o", "arrow"])
        .args(args)
        .write_stdin(stdin)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    StreamReader::try_new(Cursor::new(out.stdout), None)
        .unwrap()
        .schema()
}

const PEOPLE: &str = r#"{"id": 1, "name": "Ada", "age": 36, "score": 88.5, "tags": ["a", "b"], "address": {"city": "Dublin"}, "joined": "2024-01-15", "seen": "2024-03-01T10:00:00Z"}
{"id": 2, "name": "Bob", "age": null, "score": 70, "tags": [], "address": {"city": "Cork", "zip": "T12"}, "joined": "2023-06-01", "seen": null}
{"id": 3, "name": "Cy", "score": 91, "active": true}
"#;

#[test]
fn ndjson_types_are_inferred() {
    assert_eq!(
        types(&[], PEOPLE),
        [
            "id: Int64",
            "name: Utf8",
            "age: Int64",
            "score: Float64",
            "tags: List(Utf8)",
            r#"address: Struct("city": Utf8, "zip": Utf8)"#,
            "joined: Utf8",
            "seen: Utf8",
            "active: Boolean",
        ]
    );
}

#[test]
fn missing_keys_are_null_and_columns_keep_first_seen_order() {
    let out = run(&["-c", "."], PEOPLE);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(
        lines[2],
        r#"{"id":3,"name":"Cy","age":null,"score":91.0,"tags":null,"address":null,"joined":null,"seen":null,"active":true}"#
    );
    assert_eq!(
        lines[0],
        r#"{"id":1,"name":"Ada","age":36,"score":88.5,"tags":["a","b"],"address":{"city":"Dublin","zip":null},"joined":"2024-01-15","seen":"2024-03-01T10:00:00Z","active":null}"#
    );
}

#[test]
fn all_json_layouts_give_the_same_table() {
    let expected = "{\"a\":1,\"b\":\"x\"}\n{\"a\":2,\"b\":\"y\"}\n{\"a\":3,\"b\":\"z\"}\n";
    for input in [
        // NDJSON, with a blank line and no final newline
        "{\"a\":1,\"b\":\"x\"}\n\n{\"a\":2,\"b\":\"y\"}\n{\"a\":3,\"b\":\"z\"}",
        // one array
        r#"[{"a":1,"b":"x"},{"a":2,"b":"y"},{"a":3,"b":"z"}]"#,
        // pretty-printed objects, one after another
        "{\n  \"a\": 1,\n  \"b\": \"x\"\n}\n{\n  \"a\": 2,\n  \"b\": \"y\"\n}\n{\"a\": 3, \"b\": \"z\"}\n",
        // arrays and objects mixed, on one line
        r#"[{"a":1,"b":"x"}] {"a":2,"b":"y"} [{"a":3,"b":"z"}]"#,
        // leading whitespace and a UTF-8 byte order mark
        "\u{feff}\n\t  [{\"a\":1,\"b\":\"x\"},{\"a\":2,\"b\":\"y\"},{\"a\":3,\"b\":\"z\"}]\n",
    ] {
        assert_eq!(run(&["-c", "."], input), expected, "input: {input:?}");
    }
}

#[test]
fn mixed_scalars_widen() {
    // ints and floats become Float64
    assert_eq!(types(&[], "{\"n\":1}\n{\"n\":2.5}"), ["n: Float64"]);
    assert_eq!(run(&["-c", ".n"], "{\"n\":1}\n{\"n\":2.5}"), "1.0\n2.5\n");
    // strings mixed with numbers or booleans become strings
    assert_eq!(
        types(&[], r#"[{"v":1},{"v":"two"},{"v":true}]"#),
        ["v: Utf8"]
    );
    assert_eq!(
        run(&["-c", ".v"], r#"[{"v":1},{"v":"two"},{"v":true}]"#),
        "\"1\"\n\"two\"\n\"true\"\n"
    );
    // a scalar and a list of that scalar become a list, in which the scalar
    // is a one-element list
    let input = r#"[{"v":1},{"v":[2,3]},{"v":null},{"s":{"w":[4]}},{"s":{"w":5}}]"#;
    assert_eq!(
        types(&[], input),
        ["v: List(Int64)", r#"s: Struct("w": List(Int64))"#]
    );
    assert_eq!(
        run(&["-c", "{v, w: .s.w}"], input),
        "{\"v\":[1],\"w\":null}\n{\"v\":[2,3],\"w\":null}\n{\"v\":null,\"w\":null}\n{\"v\":null,\"w\":[4]}\n{\"v\":null,\"w\":[5]}\n"
    );
    // a column that is always null
    assert_eq!(types(&[], r#"[{"v":null},{"v":null}]"#), ["v: Null"]);
}

#[test]
fn filters_work_on_json_input() {
    let input = r#"[
      {"name": "Ada", "country": "IE", "age": 36},
      {"name": "Bob", "country": "FR", "age": 41},
      {"name": "Cy",  "country": "IE", "age": 29},
      {"name": "Di",  "country": "FR", "age": null}
    ]"#;
    assert_eq!(
        run(
            &["-c", "select(.age > 30) | sort_by(.age; desc) | .name"],
            input
        ),
        "\"Bob\"\n\"Ada\"\n"
    );
    assert_eq!(
        run(
            &[
                "-c",
                "group_by(.country) | {country, n: count, avg: mean(.age)}"
            ],
            input
        ),
        "{\"country\":\"FR\",\"n\":2,\"avg\":41.0}\n{\"country\":\"IE\",\"n\":2,\"avg\":32.5}\n"
    );
    assert_eq!(run(&["length"], input), "4\n");
    let table = run(&["-t", "{name, age}"], input);
    assert!(table.contains("| Ada  | 36  |"), "{table}");
    assert_eq!(
        run(&["-o", "csv", "{name, age}"], input),
        "name,age\nAda,36\nBob,41\nCy,29\nDi,\n"
    );
}

#[test]
fn json_output_reads_back_as_the_same_json() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("people.arrow");
    sample::write_file(&path, &sample::people(), 4);
    let first = aq().args(["-c", "."]).arg(&path).output().unwrap();
    assert!(first.status.success());
    let first = String::from_utf8(first.stdout).unwrap();
    assert_eq!(run(&["-c", "."], &first), first);
    // and pretty-printed output too
    let pretty = aq().arg(".").arg(&path).output().unwrap().stdout;
    assert_eq!(
        run(&["-c", "."], &String::from_utf8(pretty).unwrap()),
        first
    );
}

#[test]
fn input_schema_sets_the_types_it_names() {
    let spec =
        r#"age: Int32, joined: Date32, seen: Timestamp(ms, "UTC"), name: Dictionary(Int32, Utf8)"#;
    assert_eq!(
        types(&["--input-schema", spec], PEOPLE),
        [
            "id: Int64",
            "name: Dictionary(Int32, Utf8)",
            "age: Int32",
            "score: Float64",
            "tags: List(Utf8)",
            r#"address: Struct("city": Utf8, "zip": Utf8)"#,
            "joined: Date32",
            r#"seen: Timestamp(ms, "UTC")"#,
            "active: Boolean",
        ]
    );
    // dates and timestamps parsed from strings work as temporal values
    assert_eq!(
        run(
            &[
                "-c",
                "--input-schema",
                spec,
                "select(.joined > \"2024-01-01\") | {name, y: (.joined | year), h: (.seen | hour)}"
            ],
            PEOPLE
        ),
        "{\"name\":\"Ada\",\"y\":2024,\"h\":10}\n"
    );
    // the Arrow output carries the given types
    let schema = arrow_schema(&["--input-schema", spec, "."], PEOPLE);
    assert_eq!(
        schema.field_with_name("age").unwrap().data_type(),
        &DataType::Int32
    );
    assert_eq!(
        schema.field_with_name("seen").unwrap().data_type(),
        &DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into()))
    );
    assert!(matches!(
        schema.field_with_name("name").unwrap().data_type(),
        DataType::Dictionary(..)
    ));
}

#[test]
fn input_schema_accepts_numbers_for_timestamps_and_strings_for_numbers() {
    let input = r#"[{"t": 0, "n": "42"}, {"t": 86400000, "n": 7}]"#;
    assert_eq!(
        run(
            &["-c", "--input-schema", "t: Timestamp(ms), n: Int16", "."],
            input
        ),
        "{\"t\":\"1970-01-01T00:00:00\",\"n\":42}\n{\"t\":\"1970-01-02T00:00:00\",\"n\":7}\n"
    );
}

#[test]
fn input_schema_column_names_can_be_quoted() {
    let input = r#"{"a, b": 1, "c:d": "2", "plain": 3}"#;
    assert_eq!(
        types(&["--input-schema", r#""a, b": Int8, "c:d": Int64"#], input),
        ["a, b: Int8", "c:d: Int64", "plain: Int64"]
    );
}

#[test]
fn input_schema_can_type_a_whole_struct() {
    let input = r#"{"p": {"x": 1, "y": 2}}"#;
    assert_eq!(
        types(
            &["--input-schema", r#"p: Struct("x": Int8, "y": Float32)"#],
            input
        ),
        [r#"p: Struct("x": Int8, "y": Float32)"#]
    );
    assert_eq!(
        run(
            &[
                "-c",
                "--input-schema",
                r#"p: Struct("x": Int8, "y": Float32)"#,
                ".p.y"
            ],
            input
        ),
        "2.0\n"
    );
}

/// JSON files and an Arrow file, for the tests of several inputs.
struct Files {
    _dir: TempDir,
    arrow: PathBuf,
    ints: PathBuf,
    floats: PathBuf,
}

fn files() -> Files {
    let dir = TempDir::new().unwrap();
    let arrow = dir.path().join("people.arrow");
    sample::write_file(&arrow, &sample::people(), 4);
    let ints = dir.path().join("ints.ndjson");
    std::fs::write(&ints, "{\"k\":\"a\",\"n\":1}\n{\"k\":\"b\",\"n\":2}\n").unwrap();
    // no extension: the format comes from the content
    let floats = dir.path().join("floats");
    std::fs::write(&floats, r#"[{"n": 2.5, "extra": true}]"#).unwrap();
    Files {
        _dir: dir,
        arrow,
        ints,
        floats,
    }
}

fn run_files(args: &[&str], paths: &[&Path]) -> String {
    let out = aq().args(args).args(paths).output().unwrap();
    assert!(
        out.status.success(),
        "aq {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn several_json_files_are_inferred_together() {
    let f = files();
    assert_eq!(
        run_files(&["-c", "."], &[&f.ints, &f.floats]),
        "{\"k\":\"a\",\"n\":1.0,\"extra\":null}\n\
         {\"k\":\"b\",\"n\":2.0,\"extra\":null}\n\
         {\"k\":null,\"n\":2.5,\"extra\":true}\n"
    );
}

#[test]
fn json_mixed_with_arrow_is_read_with_the_arrow_schema() {
    let f = files();
    let dir = TempDir::new().unwrap();
    let extra = dir.path().join("extra.json");
    std::fs::write(
        &extra,
        r#"{"id": 7, "name": "Gus", "joined": "2025-02-03", "last_login": "2025-02-03T04:05:06Z", "tags": "x", "address": {"city": "Galway"}, "country": "IE"}"#,
    )
    .unwrap();
    // the JSON row's strings become a Date32 and a Timestamp, as in the Arrow file
    let out = run_files(
        &[
            "-c",
            "select(.id == 7) | {id, name, y: (.joined | year), h: (.last_login | hour), tags, age}",
        ],
        &[&f.arrow, &extra],
    );
    assert_eq!(
        out,
        "{\"id\":7,\"name\":\"Gus\",\"y\":2025,\"h\":4,\"tags\":[\"x\"],\"age\":null}\n"
    );
    // JSON first, Arrow second: rows stay in input order
    let ids = run_files(&["-c", ".id"], &[&extra, &f.arrow]);
    assert_eq!(ids, "7\n1\n2\n3\n4\n5\n6\n");
    // and the result has the Arrow file's column types
    let schema = run_files(
        &["-r", r#"schema | "\(.name): \(.type)""#],
        &[&extra, &f.arrow],
    );
    let arrow_types = run_files(&["-r", r#"schema | "\(.name): \(.type)""#], &[&f.arrow]);
    assert_eq!(schema, arrow_types);
}

#[test]
fn json_mixed_with_arrow_fails_when_it_does_not_fit() {
    let f = files();
    // a key that is not a column
    aq().arg(".")
        .arg(&f.arrow)
        .arg(&f.ints)
        .assert()
        .code(5)
        .stdout("")
        .stderr(predicate::str::contains(
            "ints.ndjson: row 1 has key `k`, which is not a column",
        ));
    // a value of the wrong type
    let dir = TempDir::new().unwrap();
    let bad = dir.path().join("bad.json");
    // the sample's non-nullable columns
    let required = r#""id": 9, "country": "IE", "tags": [], "address": {}, "joined": "2025-01-01", "last_login": 0"#;
    std::fs::write(&bad, format!(r#"{{{required}, "age": "old"}}"#)).unwrap();
    aq().arg(".")
        .arg(&f.arrow)
        .arg(&bad)
        .assert()
        .code(5)
        .stderr(predicate::str::contains("bad.json").and(predicate::str::contains("'age'")));
    // a non-nullable column (`id`) that is missing
    std::fs::write(
        &bad,
        format!("{{{required}}}\n{{\"name\": \"No id\", \"country\": \"FR\"}}"),
    )
    .unwrap();
    aq().arg(".")
        .arg(&f.arrow)
        .arg(&bad)
        .assert()
        .code(5)
        .stderr(
            predicate::str::contains("reading ").and(predicate::str::contains(
                "bad.json: row 2 has no value for column `id`, which cannot be null",
            )),
        );
    // --input-schema is for JSON-only input
    aq().args(["--input-schema", "n: Int8", "."])
        .arg(&f.ints)
        .arg(&f.arrow)
        .assert()
        .code(5)
        .stderr(predicate::str::contains(
            "--input-schema only applies to JSON input",
        ));
}

#[test]
fn schema_flag_reads_json_files() {
    let f = files();
    let out = run_files(&["-c", "--schema"], &[&f.ints]);
    assert_eq!(
        out,
        "{\"name\":\"k\",\"type\":\"Utf8\",\"nullable\":true,\"metadata\":{}}\n{\"name\":\"n\",\"type\":\"Int64\",\"nullable\":true,\"metadata\":{}}\n"
    );
}

#[test]
fn empty_json_input_is_an_empty_table() {
    assert_eq!(run(&["length"], "[]"), "0\n");
    assert_eq!(run(&["length"], "[] []\n"), "0\n");
    assert_eq!(run(&["-c", "."], "[]"), "");
}

#[test]
fn invalid_json_is_an_error() {
    fails(&["."], "{\"a\": 1}\n{\"a\": ", 5, "invalid JSON");
    fails(&["."], "{\"a\": 1}\n{\"a\": ", 5, "line 2");
    fails(&["."], "[{\"a\": 1},]", 5, "invalid JSON");
    fails(&["."], "{\"a\": 1} trailing", 5, "invalid JSON");
    fails(&["."], "{'a': 1}", 5, "invalid JSON");
}

#[test]
fn rows_must_be_objects() {
    fails(
        &["."],
        "{\"a\": 1}\n\n3\n",
        5,
        "JSON rows must be objects, but the value ending on line 3 is a number",
    );
    fails(
        &["."],
        "{\"a\": 1}\n\"s\"",
        5,
        "the value ending on line 2 is a string",
    );
    fails(
        &["."],
        "[{\"a\": 1}, [2]]",
        5,
        "element 1 of the array ending on line 1 is an array",
    );
    fails(
        &["."],
        "[null]",
        5,
        "element 0 of the array ending on line 1 is null",
    );
}

#[test]
fn conflicting_shapes_cannot_be_inferred() {
    for input in [
        "{\"a\": {\"b\": 1}}\n{\"a\": 2}",
        "{\"a\": [1]}\n{\"a\": {\"b\": 2}}",
        "{\"a\": 2}\n{\"a\": {\"b\": 1}}",
    ] {
        fails(
            &["."],
            input,
            5,
            "a field holds an object in some rows and a scalar or array in others",
        );
    }
}

#[test]
fn values_that_do_not_fit_the_given_type_are_errors() {
    fails(
        &["--input-schema", "name: Int32", "."],
        PEOPLE,
        5,
        "failed to parse \"Ada\" as Int32",
    );
    fails(
        &["--input-schema", "joined: Date32", "."],
        r#"{"joined": "not a date"}"#,
        5,
        "'joined'",
    );
    fails(
        &["--input-schema", "flag: Boolean", "."],
        r#"{"flag": "yes"}"#,
        5,
        "'flag'",
    );
}

#[test]
fn input_schema_must_name_columns_in_the_input() {
    fails(
        &["--input-schema", "nope: Int32", "."],
        PEOPLE,
        5,
        "--input-schema names column `nope`, which is not in the JSON input (columns: id, name, age, score, tags, address, joined, seen, active)",
    );
}

#[test]
fn bad_input_schema_specs_are_usage_errors() {
    for (spec, msg) in [
        ("age: Intt", "bad type for column `age`"),
        ("age", "expected `name: Type`, found `age`"),
        ("age Int32", "expected `name: Type`, found `age Int32`"),
        (": Int32", "missing column name"),
        ("", "no columns given"),
        (" , ", "no columns given"),
        ("a: Int8, a: Int16", "column `a` is given more than once"),
        (r#""a: Int8"#, "bad column name"),
        ("t: Timestamp(ms, \"UTC\"", "bad type for column `t`"),
    ] {
        aq().args(["--input-schema", spec, "."])
            .write_stdin(PEOPLE)
            .assert()
            .code(2)
            .stdout("")
            .stderr(
                predicate::str::starts_with("aq: --input-schema: ")
                    .and(predicate::str::contains(msg)),
            );
    }
}

#[test]
fn input_that_is_neither_json_nor_arrow() {
    fails(
        &["."],
        "id,name\n1,Ada\n",
        5,
        "not JSON, or an Arrow IPC file or stream",
    );
    fails(
        &["."],
        "\"just a string\"",
        5,
        "not JSON, or an Arrow IPC file or stream",
    );
    fails(&["."], "", 5, "no input on stdin");
    aq().args([".", "/no/such/file.json"])
        .assert()
        .code(5)
        .stderr(predicate::str::contains("reading /no/such/file.json"));
}

#[test]
fn help_describes_json_input() {
    aq().arg("--help").assert().success().stdout(
        predicate::str::contains("--input-schema <SPEC>")
            .and(predicate::str::contains("JSON (NDJSON or")),
    );
}
