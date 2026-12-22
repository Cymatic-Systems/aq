//! `-o arrow` / `-o arrow-file`: output that other Arrow tools, and aq
//! itself, can read, with column types, field metadata and schema metadata
//! kept through chained commands.

mod common;

use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use arrow::array::RecordBatch;
use arrow::datatypes::SchemaRef;
use arrow::ipc::reader::{FileReader, StreamReader};
use assert_cmd::Command;
use predicates::prelude::*;
use tempfile::TempDir;

use common::sample;

const FORMATS: [&str; 2] = ["arrow", "arrow-file"];

/// The sample table with schema and field metadata, as an IPC file.
fn input() -> (TempDir, PathBuf) {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("people.arrow");
    sample::write_file(&path, &sample::people_with_metadata(), 4);
    (dir, path)
}

fn aq() -> Command {
    Command::cargo_bin("aq").unwrap()
}

/// Run aq on a file and return stdout, asserting success.
fn run(args: &[&str], input: &Path) -> Vec<u8> {
    let out = aq().args(args).arg(input).output().unwrap();
    assert!(
        out.status.success(),
        "aq {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

/// Run aq on stdin and return stdout, asserting success.
fn run_stdin(args: &[&str], stdin: Vec<u8>) -> Vec<u8> {
    let out = aq().args(args).write_stdin(stdin).output().unwrap();
    assert!(
        out.status.success(),
        "aq {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

/// Parse IPC bytes in either format.
fn read_ipc(bytes: &[u8]) -> (SchemaRef, Vec<RecordBatch>) {
    if bytes.starts_with(b"ARROW1") {
        let r = FileReader::try_new(Cursor::new(bytes.to_vec()), None).unwrap();
        let schema = r.schema();
        (schema, r.collect::<Result<_, _>>().unwrap())
    } else {
        let r = StreamReader::try_new(Cursor::new(bytes), None).unwrap();
        let schema = r.schema();
        (schema, r.collect::<Result<_, _>>().unwrap())
    }
}

fn rows(batches: &[RecordBatch]) -> usize {
    batches.iter().map(|b| b.num_rows()).sum()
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

fn schema_meta(schema: &SchemaRef) -> HashMap<String, String> {
    schema.metadata().into()
}

fn utf8(b: Vec<u8>) -> String {
    String::from_utf8(b).unwrap()
}

#[test]
fn table_operations_keep_schema_fields_and_metadata() {
    let (_d, path) = input();
    let original = sample::people_with_metadata().schema();
    for fmt in FORMATS {
        let out = run(
            &[
                "-o",
                fmt,
                "select(.age != null) | sort_by(.age; desc) | head(3)",
            ],
            &path,
        );
        let (schema, batches) = read_ipc(&out);
        assert_eq!(rows(&batches), 3, "{fmt}");
        // Same fields: names, types, nullability and field metadata.
        assert_eq!(schema.fields(), original.fields(), "{fmt}");
        assert_eq!(
            schema_meta(&schema),
            map(&[("source", "test"), ("version", "1")]),
            "{fmt}"
        );
        assert_eq!(field_meta(&schema, "name"), map(&[("unit", "label")]));
        assert_eq!(field_meta(&schema, "score"), map(&[("unit", "points")]));
    }
}

#[test]
fn chained_commands_keep_everything() {
    let (_d, path) = input();
    let stage1 = run(&["-o", "arrow", r#"select(.country == "IE")"#], &path);
    let stage2 = run_stdin(&["-o", "arrow", "sort_by(.score; desc)"], stage1);
    let stage3 = run_stdin(&["-o", "arrow-file", "head(2)"], stage2);
    let (schema, batches) = read_ipc(&stage3);
    assert_eq!(rows(&batches), 2);
    assert_eq!(
        schema.fields(),
        sample::people_with_metadata().schema().fields()
    );
    assert_eq!(
        schema_meta(&schema),
        map(&[("source", "test"), ("version", "1")])
    );
    // and the data went through: IE by score, descending (nulls last): 99.0, then 88.5
    assert_eq!(
        utf8(run_stdin(&["-c", "{id, score}"], stage3)),
        "{\"id\":6,\"score\":99.0}\n{\"id\":1,\"score\":88.5}\n"
    );
}

#[test]
fn projections_keep_metadata_of_columns_they_copy() {
    let (_d, path) = input();
    for fmt in FORMATS {
        let out = run(
            &["-o", fmt, "{id, nm: .name, score, doubled: (.score * 2)}"],
            &path,
        );
        let (schema, _) = read_ipc(&out);
        // copied columns keep metadata and nullability, under their new name
        assert_eq!(field_meta(&schema, "nm"), map(&[("unit", "label")]));
        assert_eq!(field_meta(&schema, "score"), map(&[("unit", "points")]));
        assert!(!schema.field_with_name("id").unwrap().is_nullable());
        // a computed column is new: no metadata
        assert!(field_meta(&schema, "doubled").is_empty());
        // the table keeps its schema metadata
        assert_eq!(
            schema_meta(&schema),
            map(&[("source", "test"), ("version", "1")])
        );
    }
}

#[test]
fn grouped_objects_keep_schema_metadata() {
    let (_d, path) = input();
    let out = run(
        &["-o", "arrow", "group_by(.country) | {country, n: count}"],
        &path,
    );
    let (schema, batches) = read_ipc(&out);
    assert_eq!(rows(&batches), 3);
    assert_eq!(
        schema_meta(&schema),
        map(&[("source", "test"), ("version", "1")])
    );
}

#[test]
fn arrow_file_is_the_ipc_file_format() {
    let (_d, path) = input();
    let out = run(&["-o", "arrow-file", "."], &path);
    assert!(out.starts_with(b"ARROW1"));
    assert!(out.ends_with(b"ARROW1"));
    // aq reads it back from stdin and from a file
    assert_eq!(utf8(run_stdin(&["length"], out.clone())), "6\n");
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("out.arrow");
    std::fs::write(&file, &out).unwrap();
    assert_eq!(utf8(run(&["length"], &file)), "6\n");
}

#[test]
fn round_trip_gives_the_same_json_and_schema() {
    let (_d, path) = input();
    let json = utf8(run(&["-c", "."], &path));
    let schema = utf8(run(&["--schema", "-c"], &path));
    for fmt in FORMATS {
        let out = run(&["-o", fmt, "."], &path);
        assert_eq!(utf8(run_stdin(&["-c", "."], out.clone())), json, "{fmt}");
        assert_eq!(utf8(run_stdin(&["--schema", "-c"], out)), schema, "{fmt}");
    }
}

#[test]
fn empty_results_are_valid_and_keep_the_schema() {
    let (_d, path) = input();
    for fmt in FORMATS {
        let out = run(&["-o", fmt, "select(.age > 999)"], &path);
        let (schema, batches) = read_ipc(&out);
        assert_eq!(rows(&batches), 0, "{fmt}");
        assert_eq!(
            schema.fields(),
            sample::people_with_metadata().schema().fields()
        );
        assert_eq!(utf8(run_stdin(&["length"], out)), "0\n", "{fmt}");
    }
}

#[test]
fn a_column_becomes_a_one_column_table() {
    let (_d, path) = input();
    let out = run(&["-o", "arrow", ".age"], &path);
    let (schema, batches) = read_ipc(&out);
    assert_eq!(schema.fields().len(), 1);
    assert_eq!(schema.field(0).name(), "age");
    assert_eq!(rows(&batches), 6);
}

#[test]
fn values_that_are_not_tables_are_errors() {
    let (_d, path) = input();
    for fmt in FORMATS {
        aq().args(["-o", fmt, "group_by(.country)"])
            .arg(&path)
            .assert()
            .code(5)
            .stdout("")
            .stderr(predicate::str::contains("Arrow output needs a table"));
        aq().args(["-o", fmt, "keys"])
            .arg(&path)
            .assert()
            .code(5)
            .stdout("")
            .stderr(predicate::str::contains("not a single JSON value"));
    }
}

#[test]
fn output_flag_usage_errors() {
    let (_d, path) = input();
    // unknown format: clap lists the valid ones
    aq().args(["-o", "parquet", "."])
        .arg(&path)
        .assert()
        .code(2)
        .stderr(
            predicate::str::contains("invalid value 'parquet'").and(predicate::str::contains(
                "json, table, csv, tsv, arrow, arrow-file",
            )),
        );
    // JSON-only flags with another format
    for (flags, msg) in [
        (
            &["-c", "-o", "csv"][..],
            "-c only applies to JSON output, not to csv",
        ),
        (
            &["-s", "-o", "arrow"][..],
            "-s only applies to JSON output, not to arrow",
        ),
        (
            &["-r", "-c", "-o", "tsv"][..],
            "-c, -r only apply to JSON output, not to tsv",
        ),
        (
            &["-t", "-c"][..],
            "-c only applies to JSON output, not to table",
        ),
    ] {
        aq().args(flags)
            .arg(".")
            .arg(&path)
            .assert()
            .code(2)
            .stdout("")
            .stderr(predicate::str::contains(msg));
    }
    // -t is -o table, so both at once is a conflict
    aq().args(["-t", "-o", "csv", "."])
        .arg(&path)
        .assert()
        .code(2)
        .stderr(predicate::str::contains("cannot be used with"));
    // the old flags are gone
    for old in ["--csv", "--tsv", "--arrow"] {
        aq().args([old, "."])
            .arg(&path)
            .assert()
            .code(2)
            .stderr(predicate::str::contains("unexpected argument"));
    }
}

#[test]
fn json_output_is_still_the_default() {
    let (_d, path) = input();
    assert_eq!(
        utf8(run(&["-c", "first | {id}"], &path)),
        utf8(run(&["-c", "-o", "json", "first | {id}"], &path))
    );
}
