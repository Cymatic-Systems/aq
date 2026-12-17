//! Sample data shared by the integration tests and `examples/make_sample.rs`.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, Date32Array, Float64Array, Int32Array, ListBuilder, RecordBatch, StringArray,
    StringBuilder, StructArray, TimestampMillisecondArray,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::ipc::writer::{FileWriter, IpcWriteOptions, StreamWriter};

/// A small "people" table exercising nulls, lists, structs and temporals.
pub fn people() -> RecordBatch {
    let id: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6]));
    let name: ArrayRef = Arc::new(StringArray::from(vec![
        Some("Alice"),
        Some("Bob"),
        Some("Carol"),
        Some("Dave"),
        Some("Eve"),
        None,
    ]));
    let age: ArrayRef = Arc::new(Int32Array::from(vec![
        Some(34),
        Some(28),
        Some(45),
        None,
        Some(31),
        Some(52),
    ]));
    let country: ArrayRef = Arc::new(StringArray::from(vec!["IE", "US", "IE", "FR", "US", "IE"]));
    let score: ArrayRef = Arc::new(Float64Array::from(vec![
        Some(88.5),
        Some(92.0),
        None,
        Some(75.25),
        Some(60.0),
        Some(99.0),
    ]));
    let mut tags = ListBuilder::new(StringBuilder::new());
    for t in [
        &["admin", "dev"][..],
        &["dev"],
        &[],
        &["ops", "dev"],
        &["sales"],
        &[],
    ] {
        for s in t {
            tags.values().append_value(s);
        }
        tags.append(true);
    }
    let tags: ArrayRef = Arc::new(tags.finish());
    let address: ArrayRef = Arc::new(StructArray::from(vec![
        (
            Arc::new(Field::new("city", DataType::Utf8, true)),
            Arc::new(StringArray::from(vec![
                "Dublin", "Austin", "Cork", "Lyon", "Boston", "Galway",
            ])) as ArrayRef,
        ),
        (
            Arc::new(Field::new("zip", DataType::Utf8, true)),
            Arc::new(StringArray::from(vec![
                Some("D02"),
                Some("73301"),
                None,
                Some("69001"),
                Some("02108"),
                None,
            ])) as ArrayRef,
        ),
    ]));
    // 2024-01-15, 2023-06-01, ...
    let joined: ArrayRef = Arc::new(Date32Array::from(vec![
        19737, 19509, 19000, 19800, 19100, 18000,
    ]));
    let last_login: ArrayRef = Arc::new(
        TimestampMillisecondArray::from(vec![
            Some(1_717_000_000_000),
            Some(1_718_000_000_000),
            None,
            Some(1_719_000_000_000),
            Some(1_720_000_000_000),
            Some(1_721_000_000_000),
        ])
        .with_timezone("UTC"),
    );
    RecordBatch::try_from_iter([
        ("id", id),
        ("name", name),
        ("age", age),
        ("country", country),
        ("score", score),
        ("tags", tags),
        ("address", address),
        ("joined", joined),
        ("last_login", last_login),
    ])
    .expect("valid sample batch")
}

/// `people()` with schema metadata `{source: test, version: 1}` and field
/// metadata on `name` (`unit: label`) and `score` (`unit: points`).
pub fn people_with_metadata() -> RecordBatch {
    let batch = people();
    let fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| {
            let f = f.as_ref().clone();
            match f.name().as_str() {
                "name" => f.with_metadata([("unit", "label")]),
                "score" => f.with_metadata([("unit", "points")]),
                _ => f,
            }
        })
        .collect();
    let schema = Schema::new(fields).with_metadata([("source", "test"), ("version", "1")]);
    batch.with_schema(Arc::new(schema)).expect("same fields")
}

/// Write `batch` in the IPC file format, split into batches of `chunk` rows.
pub fn write_file(path: &Path, batch: &RecordBatch, chunk: usize) {
    write_file_with(path, batch, chunk, IpcWriteOptions::default());
}

/// Like [`write_file`], with explicit writer options (e.g. compression).
pub fn write_file_with(path: &Path, batch: &RecordBatch, chunk: usize, opts: IpcWriteOptions) {
    let file = File::create(path).unwrap();
    let mut w = FileWriter::try_new_with_options(file, &batch.schema(), opts).unwrap();
    for start in (0..batch.num_rows()).step_by(chunk) {
        let len = chunk.min(batch.num_rows() - start);
        w.write(&batch.slice(start, len)).unwrap();
    }
    w.finish().unwrap();
}

/// Write `batch` in the IPC stream format, split into batches of `chunk` rows.
pub fn write_stream(path: &Path, batch: &RecordBatch, chunk: usize) {
    write_stream_with(path, batch, chunk, IpcWriteOptions::default());
}

/// Like [`write_stream`], with explicit writer options (e.g. compression).
pub fn write_stream_with(path: &Path, batch: &RecordBatch, chunk: usize, opts: IpcWriteOptions) {
    let file = File::create(path).unwrap();
    let mut w = StreamWriter::try_new_with_options(file, &batch.schema(), opts).unwrap();
    for start in (0..batch.num_rows()).step_by(chunk) {
        let len = chunk.min(batch.num_rows() - start);
        w.write(&batch.slice(start, len)).unwrap();
    }
    w.finish().unwrap();
}
