//! A table with one column of each kind of Arrow type, for tests that must
//! hold for every type.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, BinaryArray, BooleanArray, Date64Array, Decimal128Array, DictionaryArray,
    DurationSecondArray, FixedSizeBinaryArray, Float64Array, Int64Array, Int64Builder,
    LargeStringArray, MapBuilder, NullArray, RecordBatch, StringArray, StringBuilder,
    StringViewArray, StructArray, Time64MicrosecondArray, TimestampMillisecondArray, UInt64Array,
};
use arrow::buffer::NullBuffer;
use arrow::datatypes::{DataType, Field, Int32Type};

/// Three rows: two values and a null in every column (all nulls in `nul`
/// and `none`).
pub fn all_types() -> RecordBatch {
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
