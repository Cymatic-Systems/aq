//! `describe` through the binary, on a file with one column of each kind of
//! Arrow type, and on the usual sample data.

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BinaryArray, BooleanArray, Date64Array, Decimal128Array, DictionaryArray,
    DurationSecondArray, FixedSizeBinaryArray, Float64Array, Int64Array, Int64Builder,
    LargeStringArray, MapBuilder, NullArray, RecordBatch, StringArray, StringBuilder,
    StringViewArray, StructArray, Time64MicrosecondArray, TimestampMillisecondArray, UInt64Array,
};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{DataType, Field, Int32Type};
use assert_cmd::Command;
use predicates::prelude::*;
use serde_json::Value;
use tempfile::TempDir;

use common::sample;

fn aq() -> Command {
    Command::cargo_bin("aq").unwrap()
}

/// Three rows: two values and a null in every column (all nulls in `nul`
/// and `none`).
fn all_types() -> RecordBatch {
    let mut map = MapBuilder::new(None, StringBuilder::new(), Int64Builder::new());
    map.keys().append_value("a");
    map.values().append_value(1);
    map.append(true).unwrap();
    map.append(true).unwrap();
    map.append(false).unwrap();
    let st = StructArray::try_new(
        vec![
            Arc::new(Field::new("p", DataType::Int64, true)),
            Arc::new(Field::new("q", DataType::Utf8, true)),
        ]
        .into(),
        vec![
            Arc::new(Int64Array::from(vec![1, 1, 0])) as ArrayRef,
            Arc::new(StringArray::from(vec!["z", "a", ""])),
        ],
        Some(NullBuffer::from(vec![true, true, false])),
    )
    .unwrap();
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "b",
            Arc::new(BooleanArray::from(vec![Some(true), Some(false), None])),
        ),
        (
            "f",
            Arc::new(Float64Array::from(vec![Some(1.5), Some(f64::NAN), None])),
        ),
        (
            "dec",
            Arc::new(
                Decimal128Array::from(vec![Some(125), Some(-350), None])
                    .with_precision_and_scale(5, 2)
                    .unwrap(),
            ),
        ),
        (
            "bin",
            Arc::new(BinaryArray::from(vec![
                Some(b"\x01\x02".as_ref()),
                Some(b"\x00".as_ref()),
                None,
            ])),
        ),
        (
            "fsb",
            Arc::new(
                FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                    vec![Some(b"ab"), Some(b"aa"), None].into_iter(),
                    2,
                )
                .unwrap(),
            ),
        ),
        (
            "view",
            Arc::new(StringViewArray::from(vec![Some("x"), Some("a"), None])),
        ),
        (
            "large",
            Arc::new(LargeStringArray::from(vec![Some("m"), Some("n"), None])),
        ),
        (
            "dur",
            Arc::new(DurationSecondArray::from(vec![Some(5), Some(-1), None])),
        ),
        (
            "time",
            Arc::new(Time64MicrosecondArray::from(vec![
                Some(3_720_000_000),
                Some(1_000_000),
                None,
            ])),
        ),
        (
            "date",
            Arc::new(Date64Array::from(vec![Some(86_400_000), Some(0), None])),
        ),
        (
            "tz",
            Arc::new(
                TimestampMillisecondArray::from(vec![
                    Some(1_704_110_400_000),
                    Some(1_685_577_600_000),
                    None,
                ])
                .with_timezone("Europe/Dublin"),
            ),
        ),
        (
            "u64",
            Arc::new(UInt64Array::from(vec![Some(u64::MAX), Some(0), None])),
        ),
        (
            "dict",
            Arc::new(DictionaryArray::<Int32Type>::from_iter(vec![
                Some("b"),
                Some("a"),
                None,
            ])),
        ),
        ("map", Arc::new(map.finish())),
        ("st", Arc::new(st)),
        ("nul", Arc::new(NullArray::new(3))),
        (
            "none",
            Arc::new(DictionaryArray::<Int32Type>::from_iter(vec![
                None::<&str>;
                3
            ])),
        ),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

fn input(batch: &RecordBatch) -> (TempDir, PathBuf) {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("data.arrow");
    sample::write_file(&path, batch, 2);
    (dir, path)
}

/// `describe` as JSON rows.
fn describe(filter: &str, path: &PathBuf) -> Vec<Value> {
    let out = aq().args(["-c", filter]).arg(path).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn describe_handles_every_type() {
    let (_d, path) = input(&all_types());
    let rows = describe("describe", &path);
    let got: Vec<(String, i64, i64, Value, Value)> = rows
        .iter()
        .map(|r| {
            (
                r["name"].as_str().unwrap().to_string(),
                r["count"].as_i64().unwrap(),
                r["nulls"].as_i64().unwrap(),
                r["min"].clone(),
                r["max"].clone(),
            )
        })
        .collect();
    let s = |v: &str| Value::String(v.to_string());
    let expected = vec![
        ("b", 2, 1, s("false"), s("true")),
        ("f", 2, 1, s("1.5"), s("NaN")),
        ("dec", 2, 1, s("-3.50"), s("1.25")),
        ("bin", 2, 1, s("00"), s("0102")),
        ("fsb", 2, 1, s("6161"), s("6162")),
        ("view", 2, 1, s("a"), s("x")),
        ("large", 2, 1, s("m"), s("n")),
        ("dur", 2, 1, s("-PT1S"), s("PT5S")),
        ("time", 2, 1, s("00:00:01"), s("01:02:00")),
        (
            "date",
            2,
            1,
            s("1970-01-01T00:00:00"),
            s("1970-01-02T00:00:00"),
        ),
        (
            "tz",
            2,
            1,
            s("2023-06-01T01:00:00+01:00"),
            s("2024-01-01T12:00:00Z"),
        ),
        ("u64", 2, 1, s("0"), s("18446744073709551615")),
        ("dict", 2, 1, s("a"), s("b")),
        ("map", 2, 1, s("{}"), s(r#"{"a":1}"#)),
        ("st", 2, 1, s(r#"{"p":1,"q":"a"}"#), s(r#"{"p":1,"q":"z"}"#)),
        ("nul", 0, 3, Value::Null, Value::Null),
        ("none", 0, 3, Value::Null, Value::Null),
    ];
    let expected: Vec<(String, i64, i64, Value, Value)> = expected
        .into_iter()
        .map(|(n, c, z, a, b)| (n.to_string(), c, z, a, b))
        .collect();
    for (g, e) in got.iter().zip(&expected) {
        assert_eq!(g, e);
    }
    assert_eq!(got.len(), expected.len());
}

#[test]
fn describe_has_the_types_as_aq_schema_shows_them() {
    let (_d, path) = input(&all_types());
    let described: Vec<String> = describe("describe", &path)
        .iter()
        .map(|r| r["type"].as_str().unwrap().to_string())
        .collect();
    let schema: Vec<String> = describe("schema", &path)
        .iter()
        .map(|r| r["type"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(described, schema);
}

#[test]
fn describe_sample_data() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("people.arrows");
    sample::write_stream(&path, &sample::people(), 4);
    let table = aq().args(["-t", "describe"]).arg(&path).output().unwrap();
    let table = String::from_utf8(table.stdout).unwrap();
    assert!(
        table.contains("| name    | type ") || table.contains("| name "),
        "{table}"
    );
    assert!(
        table.contains("| last_login | Timestamp(ms, \"UTC\")"),
        "{table}"
    );
    let rows = describe("describe | {name, count, nulls, min, max}", &path);
    assert_eq!(rows.len(), 9);
    assert_eq!(
        rows[2].to_string(),
        r#"{"name":"age","count":5,"nulls":1,"min":"28","max":"52"}"#
    );
    assert_eq!(
        rows[6].to_string(),
        r#"{"name":"address","count":6,"nulls":0,"min":"{\"city\":\"Austin\",\"zip\":\"73301\"}","max":"{\"city\":\"Lyon\",\"zip\":\"69001\"}"}"#
    );
    // one column, and after a filter
    assert_eq!(
        describe(".score | describe", &path)[0].to_string(),
        r#"{"name":"score","type":"Float64","count":5,"nulls":1,"min":"60.0","max":"99.0"}"#
    );
    assert_eq!(
        describe(
            r#"select(.country == "IE") | describe | select(.name == "age")"#,
            &path
        )[0]["max"],
        "52"
    );
}

#[test]
fn describe_output_formats() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("people.arrow");
    sample::write_file(&path, &sample::people(), 4);
    let csv = aq()
        .args(["-o", "csv", "describe | head(2)"])
        .arg(&path)
        .output()
        .unwrap();
    assert_eq!(
        String::from_utf8(csv.stdout).unwrap(),
        "name,type,count,nulls,min,max\nid,Int32,6,0,1,6\nname,Utf8,5,1,Alice,Eve\n"
    );
    // Arrow output: count and nulls are integers, min and max strings
    let out = aq()
        .args(["-o", "arrow", "describe"])
        .arg(&path)
        .output()
        .unwrap();
    assert!(out.status.success());
    aq().args(["-r", r#"schema | "\(.name): \(.type)""#])
        .write_stdin(out.stdout)
        .assert()
        .success()
        .stdout("name: Utf8\ntype: Utf8\ncount: Int64\nnulls: Int64\nmin: Utf8\nmax: Utf8\n");
}

#[test]
fn describe_errors() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("people.arrow");
    sample::write_file(&path, &sample::people(), 4);
    for (filter, code, msg) in [
        ("describe(.age)", 5, "`describe` takes 0 argument(s), got 1"),
        (
            "keys | describe",
            5,
            "`describe` needs a table or a column, not a JSON array or object",
        ),
        (
            "group_by(.country) | describe",
            5,
            "`describe` is not supported after `group_by`",
        ),
        ("{d: describe}", 5, "operates on whole tables"),
        ("describe(", 3, "syntax error"),
    ] {
        aq().args(["-c", filter])
            .arg(&path)
            .assert()
            .code(code)
            .stdout("")
            .stderr(predicate::str::contains(msg));
    }
}
