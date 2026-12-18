//! `cast` / `try_cast`, run through the binary: the Arrow types they
//! produce, what they keep, and how they fail.

mod common;

use std::io::Cursor;
use std::path::PathBuf;

use arrow::datatypes::{DataType, SchemaRef, TimeUnit};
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

/// The schema of `aq -o arrow FILTER`.
fn arrow_schema(filter: &str, path: &PathBuf) -> SchemaRef {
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
    StreamReader::try_new(Cursor::new(out.stdout), None)
        .unwrap()
        .schema()
}

fn type_of(schema: &SchemaRef, name: &str) -> DataType {
    schema.field_with_name(name).unwrap().data_type().clone()
}

#[test]
fn arrow_output_has_the_cast_types() {
    let (_d, path) = input();
    let schema = arrow_schema(
        r#"{
            id: (.id | cast("Int64")),
            age: (.age | cast("UInt8")),
            score: (.score | cast("Decimal128(6, 2)")),
            joined: (.joined | cast("Timestamp(ms, \"UTC\")")),
            seen: (.last_login | cast("Date32")),
            country: (.country | cast("Dictionary(Int8, Utf8)")),
            tags: (.tags | cast("LargeList(LargeUtf8)")),
            name: (.name | cast("Utf8View"))
        }"#,
        &path,
    );
    assert_eq!(type_of(&schema, "id"), DataType::Int64);
    assert_eq!(type_of(&schema, "age"), DataType::UInt8);
    assert_eq!(type_of(&schema, "score"), DataType::Decimal128(6, 2));
    assert_eq!(
        type_of(&schema, "joined"),
        DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into()))
    );
    assert_eq!(type_of(&schema, "seen"), DataType::Date32);
    assert_eq!(
        type_of(&schema, "country"),
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8))
    );
    assert!(matches!(type_of(&schema, "tags"), DataType::LargeList(_)));
    assert_eq!(type_of(&schema, "name"), DataType::Utf8View);
}

#[test]
fn cast_values_print_as_json() {
    let (_d, path) = input();
    let out = run(
        &[
            "-c",
            r#".[0] | {
                age: (.age | cast("UInt8")),
                score: (.score | cast("Decimal128(6, 2)")),
                joined: (.joined | cast("Timestamp(s)")),
                seen: (.last_login | cast("Date32")),
                tags: (.tags | cast("LargeList(LargeUtf8)")),
                text: (.address | cast("Utf8")),
                n: (.age | cast("Utf8") | length)
            }"#,
        ],
        &path,
    );
    assert_eq!(
        out,
        "{\"age\":34,\"score\":88.5,\"joined\":\"2024-01-15T00:00:00\",\"seen\":\"2024-05-29\",\"tags\":[\"admin\",\"dev\"],\"text\":\"{\\\"city\\\":\\\"Dublin\\\",\\\"zip\\\":\\\"D02\\\"}\",\"n\":2}\n"
    );
}

#[test]
fn casting_named_columns_keeps_everything_else() {
    let (_d, path) = input();
    let schema = arrow_schema(r#"cast({score: "Float32", joined: "Utf8"})"#, &path);
    let names: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(
        names,
        [
            "id",
            "name",
            "age",
            "country",
            "score",
            "tags",
            "address",
            "joined",
            "last_login"
        ]
    );
    assert_eq!(type_of(&schema, "score"), DataType::Float32);
    assert_eq!(type_of(&schema, "joined"), DataType::Utf8);
    assert_eq!(type_of(&schema, "id"), DataType::Int32);
    // schema metadata, and the field metadata of cast and other columns
    assert_eq!(
        schema.metadata().get("source").map(String::as_str),
        Some("test")
    );
    let unit = |n: &str| {
        schema
            .field_with_name(n)
            .unwrap()
            .metadata()
            .get("unit")
            .cloned()
    };
    assert_eq!(unit("score").as_deref(), Some("points"));
    assert_eq!(unit("name").as_deref(), Some("label"));
    // non-nullable columns stay non-nullable
    assert!(!schema.field_with_name("joined").unwrap().is_nullable());
}

#[test]
fn a_cast_column_keeps_its_name() {
    let (_d, path) = input();
    let schema = arrow_schema(r#".age | cast("Int16")"#, &path);
    assert_eq!(schema.fields().len(), 1);
    assert_eq!(schema.field(0).name(), "age");
    assert_eq!(schema.field(0).data_type(), &DataType::Int16);
}

#[test]
fn cast_chains_through_arrow_pipes() {
    let (_d, path) = input();
    let first = aq()
        .args(["-o", "arrow", r#"cast({age: "Int8"})"#])
        .arg(&path)
        .output()
        .unwrap();
    assert!(first.status.success());
    aq().args(["-r", r#"schema | select(.name == "age") | .type"#])
        .write_stdin(first.stdout)
        .assert()
        .success()
        .stdout("Int8\n");
}

#[test]
fn cast_fixes_types_of_json_input() {
    aq().args([
        "-c",
        r#"cast({n: "Int8", d: "Date32"}) | {n, y: (.d | year), t: (.n | type)}"#,
    ])
    .write_stdin("{\"n\": \"7\", \"d\": \"2025-04-05\"}\n")
    .assert()
    .success()
    .stdout("{\"n\":7,\"y\":2025,\"t\":\"number\"}\n");
}

#[test]
fn values_that_do_not_convert_fail_with_exit_5() {
    let (_d, path) = input();
    for (filter, msg) in [
        (
            r#".name | cast("Int32")"#,
            "cannot cast Utf8 to Int32: Cannot cast string 'Alice' to value of Int32 type (try_cast gives null instead)",
        ),
        (
            r#".score | cast("Decimal128(3, 2)")"#,
            "cannot cast Float64 to Decimal128(3, 2)",
        ),
        (
            r#"(.age * 10) | cast("Int8")"#,
            "Can't cast value 340 to type Int8",
        ),
        (
            r#".address | cast({zip: "Int32"})"#,
            "field `zip`: cannot cast Utf8 to Int32: Cannot cast string 'D02'",
        ),
        (
            r#".tags | cast("Int32")"#,
            "cannot cast List(Utf8) to Int32",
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
fn try_cast_gives_nulls() {
    let (_d, path) = input();
    assert_eq!(
        run(&["-c", r#".address.zip | try_cast("Int32")"#], &path),
        "null\n73301\nnull\n69001\n2108\nnull\n"
    );
    assert_eq!(
        run(&["-c", r#"try_cast({name: "Int8"}) | .name"#], &path),
        "null\nnull\nnull\nnull\nnull\nnull\n"
    );
}

#[test]
fn bad_type_names_fail_with_exit_5() {
    let (_d, path) = input();
    for (filter, msg) in [
        (
            r#".age | cast("Integer")"#,
            "`cast`: Unsupported type 'Integer'",
        ),
        (r#".age | cast("Int32"#, "unterminated string"),
        (r#".age | cast(32)"#, "takes an Arrow type name as a string"),
        (r#"cast({nope: "Int8"})"#, "no field named \"nope\" to cast"),
        (r#".age | cast"#, "`cast` takes 1 argument(s), got 0"),
    ] {
        let assert = aq().args(["-c", filter]).arg(&path).assert();
        // a filter that does not parse is a syntax error (3), the rest are 5
        let code = if msg == "unterminated string" { 3 } else { 5 };
        assert
            .code(code)
            .stdout("")
            .stderr(predicate::str::contains(msg));
    }
}
