//! `rename`, run through the binary: what it keeps through Arrow output and
//! chains, how it combines with other features, and how it fails.

mod common;

use std::io::Cursor;
use std::path::PathBuf;

use arrow::datatypes::SchemaRef;
use arrow::ipc::reader::StreamReader;
use assert_cmd::Command;
use predicates::prelude::*;
use tempfile::TempDir;

use common::sample;

fn aq() -> Command {
    Command::cargo_bin("aq").unwrap()
}

/// The sample table with schema and field metadata.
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

fn arrow_out(filter: &str, path: &PathBuf) -> Vec<u8> {
    let out = aq()
        .args(["-o", "arrow", filter])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "aq -o arrow {filter} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn schema_of(ipc: Vec<u8>) -> SchemaRef {
    StreamReader::try_new(Cursor::new(ipc), None)
        .unwrap()
        .schema()
}

#[test]
fn renamed_columns_keep_types_nullability_and_metadata() {
    let (_d, path) = input();
    let before = schema_of(arrow_out(".", &path));
    let after = schema_of(arrow_out(
        r#"rename({name: "who", score: "points"})"#,
        &path,
    ));
    assert_eq!(after.metadata(), before.metadata());
    assert_eq!(after.fields().len(), before.fields().len());
    for (b, a) in before.fields().iter().zip(after.fields()) {
        let expected = match b.name().as_str() {
            "name" => "who",
            "score" => "points",
            n => n,
        };
        assert_eq!(a.name(), expected);
        assert_eq!(a.data_type(), b.data_type(), "{expected}");
        assert_eq!(a.is_nullable(), b.is_nullable(), "{expected}");
        assert_eq!(a.metadata(), b.metadata(), "{expected}");
    }
    assert_eq!(
        after.field_with_name("points").unwrap().metadata()["unit"],
        "points"
    );
}

#[test]
fn rename_values_are_unchanged() {
    let (_d, path) = input();
    let before = run(&["-c", "{a: .id, b: .name, c: .score}"], &path);
    let after = run(
        &[
            "-c",
            r#"rename({id: "a", name: "b", score: "c"}) | {a, b, c}"#,
        ],
        &path,
    );
    assert_eq!(before, after);
}

#[test]
fn rename_chains_through_arrow_pipes() {
    let (_d, path) = input();
    let first = arrow_out(r#"rename(ascii_upcase)"#, &path);
    let out = aq()
        .args([
            "-o",
            "arrow",
            r#"rename({NAME: "name"}) | select(.AGE > 40)"#,
        ])
        .write_stdin(first)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let schema = schema_of(out.stdout.clone());
    let names: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(
        names,
        [
            "ID",
            "name",
            "AGE",
            "COUNTRY",
            "SCORE",
            "TAGS",
            "ADDRESS",
            "JOINED",
            "LAST_LOGIN"
        ]
    );
    assert_eq!(schema.metadata()["source"], "test");
    assert_eq!(
        schema.field_with_name("name").unwrap().metadata()["unit"],
        "label"
    );
    aq().args(["-c", "{ID, name}"])
        .write_stdin(out.stdout)
        .assert()
        .success()
        .stdout("{\"ID\":3,\"name\":\"Carol\"}\n{\"ID\":6,\"name\":null}\n");
}

#[test]
fn rename_with_other_output_formats() {
    let (_d, path) = input();
    assert_eq!(
        run(
            &[
                "-o",
                "csv",
                r#"rename({id: "ID", name: "Name"}) | {ID, Name} | head(2)"#
            ],
            &path
        ),
        "ID,Name\n1,Alice\n2,Bob\n"
    );
    let table = run(&["-t", r##"rename({id: "#"}) | head(1)"##], &path);
    assert!(table.lines().nth(1).unwrap().starts_with("| # "), "{table}");
}

#[test]
fn rename_json_input_columns() {
    aq().args(["-c", r#"rename(gsub(" "; "_") | ascii_downcase)"#])
        .write_stdin(r#"{"First Name": "Ada", "Last Name": "Lovelace", "Born": 1815}"#)
        .assert()
        .success()
        .stdout("{\"first_name\":\"Ada\",\"last_name\":\"Lovelace\",\"born\":1815}\n");
}

#[test]
fn a_renamed_object_column_keeps_its_name() {
    let (_d, path) = input();
    let schema = schema_of(arrow_out(r#".address | rename({zip: "postcode"})"#, &path));
    assert_eq!(schema.fields().len(), 1);
    assert_eq!(schema.field(0).name(), "address");
    assert_eq!(
        schema.field(0).data_type().to_string(),
        r#"Struct("city": Utf8, "postcode": Utf8)"#
    );
}

#[test]
fn rename_errors_exit_5() {
    let (_d, path) = input();
    for (filter, msg) in [
        (
            r#"rename({nmae: "who"})"#,
            "no field named \"nmae\" to rename (available: id, name, age, country, score, tags, address, joined, last_login)",
        ),
        (
            r#"rename({name: "age"})"#,
            "would give two fields the name \"age\" (\"name\" and \"age\")",
        ),
        (
            r#"rename({name: ""})"#,
            "cannot give \"name\" an empty name",
        ),
        (
            r#"rename({name: true})"#,
            "takes an object of new names as strings",
        ),
        (
            r#".id | rename({a: "b"})"#,
            "needs objects (a table, or a column of objects), got Int32",
        ),
        (
            r#"rename(length)"#,
            "must give a string for each name, got Int64",
        ),
        (r#"rename"#, "`rename` takes 1 argument(s), got 0"),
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
fn rename_syntax_errors_exit_3() {
    let (_d, path) = input();
    for filter in [
        r#"rename({name: "a", name: "b"})"#,
        r#"rename({name "a"})"#,
        "rename(",
    ] {
        aq().args(["-c", filter])
            .arg(&path)
            .assert()
            .code(3)
            .stdout("")
            .stderr(predicate::str::contains("syntax error"));
    }
}
