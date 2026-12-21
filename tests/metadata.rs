//! Schema and field metadata through the binary: shown by `metadata`,
//! `field_metadata` and `schema`, changed by the `set_*` / `clear_*`
//! functions, and kept in Arrow output, including for a bare column.

mod common;

use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;

use arrow::datatypes::SchemaRef;
use arrow::ipc::reader::{FileReader, StreamReader};
use assert_cmd::Command;
use predicates::prelude::*;
use tempfile::TempDir;

use common::sample;

fn aq() -> Command {
    Command::cargo_bin("aq").unwrap()
}

/// The sample table: schema metadata `{source: test, version: 1}`, field
/// metadata on `name` (`unit: label`) and `score` (`unit: points`).
fn input() -> (TempDir, PathBuf) {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("people.arrow");
    sample::write_file(&path, &sample::people_with_metadata(), 4);
    (dir, path)
}

fn run(args: &[&str], path: &PathBuf) -> String {
    let out = aq().args(args).arg(path).output().unwrap();
    assert!(
        out.status.success(),
        "aq {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn arrow_out(args: &[&str], path: &PathBuf) -> Vec<u8> {
    let out = aq().args(args).arg(path).output().unwrap();
    assert!(
        out.status.success(),
        "aq {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn schema_of(ipc: Vec<u8>) -> SchemaRef {
    if ipc.starts_with(b"ARROW1") {
        FileReader::try_new(Cursor::new(ipc), None)
            .unwrap()
            .schema()
    } else {
        StreamReader::try_new(Cursor::new(ipc), None)
            .unwrap()
            .schema()
    }
}

fn map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

fn field_meta(schema: &SchemaRef, name: &str) -> HashMap<String, String> {
    schema.field_with_name(name).unwrap().metadata().into()
}

#[test]
fn metadata_and_field_metadata_show_it() {
    let (_d, path) = input();
    assert_eq!(
        run(&["-c", "metadata"], &path),
        "{\"source\":\"test\",\"version\":\"1\"}\n"
    );
    let fields = run(&["-c", "field_metadata"], &path);
    assert!(
        fields.starts_with(
            r#"{"id":{},"name":{"unit":"label"},"age":{},"country":{},"score":{"unit":"points"}"#
        ),
        "{fields}"
    );
    assert_eq!(
        run(&["-c", ".score | metadata"], &path),
        "{\"unit\":\"points\"}\n"
    );
}

#[test]
fn schema_shows_field_metadata() {
    let (_d, path) = input();
    let out = run(&["-c", "--schema"], &path);
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 9);
    assert_eq!(
        lines[1],
        r#"{"name":"name","type":"Utf8","nullable":true,"metadata":{"unit":"label"}}"#
    );
    assert_eq!(
        lines[0],
        r#"{"name":"id","type":"Int32","nullable":false,"metadata":{}}"#
    );
    let table = run(&["-t", "--schema"], &path);
    assert!(table.contains("| metadata"), "{table}");
    assert!(table.contains("{unit: points}"), "{table}");
    // CSV writes it as JSON
    let csv = run(&["-o", "csv", "schema | select(.name == \"score\")"], &path);
    assert_eq!(
        csv,
        "name,type,nullable,metadata\nscore,Float64,true,\"{\"\"unit\"\":\"\"points\"\"}\"\n"
    );
}

#[test]
fn a_bare_column_keeps_its_field_metadata_and_nullability() {
    let (_d, path) = input();
    for filter in [
        ".score",
        ".score | head(3)",
        "select(.age > 30) | .score",
        ".score | select(. > 80)",
        r#".score | cast("Float32")"#,
    ] {
        let schema = schema_of(arrow_out(&["-o", "arrow", filter], &path));
        assert_eq!(schema.fields().len(), 1, "{filter}");
        assert_eq!(schema.field(0).name(), "score", "{filter}");
        assert_eq!(
            field_meta(&schema, "score"),
            map(&[("unit", "points")]),
            "{filter}"
        );
        assert!(schema.metadata().is_empty(), "{filter}");
    }
    // a non-nullable column stays non-nullable
    let schema = schema_of(arrow_out(&["-o", "arrow", ".id"], &path));
    assert!(!schema.field(0).is_nullable());
    // a computed column has none
    let schema = schema_of(arrow_out(&["-o", "arrow", ".score * 2"], &path));
    assert!(schema.field(0).metadata().is_empty());
    assert!(schema.field(0).is_nullable());
}

#[test]
fn set_metadata_is_written_to_arrow_output() {
    let (_d, path) = input();
    for fmt in ["arrow", "arrow-file"] {
        let schema = schema_of(arrow_out(
            &[
                "-o",
                fmt,
                r#"set_metadata({owner: "ops", version: null}) | set_field_metadata({age: {unit: "years"}, name: null})"#,
            ],
            &path,
        ));
        assert_eq!(
            schema.metadata(),
            &map(&[("source", "test"), ("owner", "ops")])
        );
        assert_eq!(field_meta(&schema, "age"), map(&[("unit", "years")]));
        assert!(field_meta(&schema, "name").is_empty());
        assert_eq!(field_meta(&schema, "score"), map(&[("unit", "points")]));
    }
    let schema = schema_of(arrow_out(
        &["-o", "arrow", "clear_metadata | clear_field_metadata"],
        &path,
    ));
    assert!(schema.metadata().is_empty());
    assert!(schema.fields().iter().all(|f| f.metadata().is_empty()));
    // on a column
    let schema = schema_of(arrow_out(
        &["-o", "arrow", r#".age | set_metadata({unit: "years"})"#],
        &path,
    ));
    assert_eq!(field_meta(&schema, "age"), map(&[("unit", "years")]));
}

#[test]
fn metadata_set_in_one_command_is_seen_by_the_next() {
    let (_d, path) = input();
    let first = arrow_out(
        &[
            "-o",
            "arrow",
            r#"set_metadata({stage: "1"}) | set_field_metadata({age: {unit: "years"}})"#,
        ],
        &path,
    );
    let second = aq()
        .args(["-o", "arrow", r#"select(.age > 30) | {name, age, score}"#])
        .write_stdin(first)
        .output()
        .unwrap();
    assert!(second.status.success());
    aq().args(["-c", "metadata"])
        .write_stdin(second.stdout.clone())
        .assert()
        .success()
        .stdout("{\"source\":\"test\",\"stage\":\"1\",\"version\":\"1\"}\n");
    aq().args(["-c", "field_metadata"])
        .write_stdin(second.stdout)
        .assert()
        .success()
        .stdout("{\"name\":{\"unit\":\"label\"},\"age\":{\"unit\":\"years\"},\"score\":{\"unit\":\"points\"}}\n");
}

#[test]
fn json_input_can_be_given_metadata() {
    let out = aq()
        .args([
            "-o",
            "arrow",
            r#"set_metadata({source: "form"}) | set_field_metadata({t: {unit: "C"}})"#,
        ])
        .write_stdin("{\"t\": 21.5}\n{\"t\": 19}\n")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let schema = schema_of(out.stdout);
    assert_eq!(schema.metadata(), &map(&[("source", "form")]));
    assert_eq!(field_meta(&schema, "t"), map(&[("unit", "C")]));
}

#[test]
fn metadata_errors_exit_5() {
    let (_d, path) = input();
    for (filter, msg) in [
        (
            r#"set_metadata("x")"#,
            "`set_metadata` takes an object of keys and string values",
        ),
        (
            r#"set_metadata({a: .name})"#,
            "the value of \"a\" must be a literal string, number or boolean, or null to remove the key",
        ),
        (
            r#"set_field_metadata({nmae: {a: "b"}})"#,
            "no column named \"nmae\"",
        ),
        (
            ".score | field_metadata",
            "needs a table or a column of objects, got a column of type Float64",
        ),
        (
            "keys | metadata",
            "`metadata` needs a table or a column, not a JSON value",
        ),
        (
            "select(metadata)",
            "`metadata` operates on whole tables and can only be used at the top level",
        ),
        (
            "clear_metadata(1)",
            "`clear_metadata` takes 0 argument(s), got 1",
        ),
    ] {
        aq().args(["-c", filter])
            .arg(&path)
            .assert()
            .code(5)
            .stdout("")
            .stderr(predicate::str::contains(msg));
    }
}

#[test]
fn metadata_syntax_errors_exit_3() {
    let (_d, path) = input();
    for filter in [
        r#"set_metadata({a: [1]})"#,
        r#"set_metadata({a: "b", a: "c"})"#,
        "set_metadata({a: })",
    ] {
        aq().args(["-c", filter])
            .arg(&path)
            .assert()
            .code(3)
            .stdout("")
            .stderr(predicate::str::contains("syntax error"));
    }
}
