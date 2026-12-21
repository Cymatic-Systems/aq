//! End-to-end evaluator tests on an in-memory table.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, Date32Array, Float64Array, Int64Array, ListBuilder, RecordBatch,
    StringArray, StringBuilder, StructArray, TimestampMillisecondArray, TimestampSecondArray,
};
use arrow::datatypes::{DataType, Field};

use super::{Value, eval};
use crate::output::{Format, OutputOptions, write_value};
use crate::parser::parse;

fn people() -> RecordBatch {
    let name: ArrayRef = Arc::new(StringArray::from(vec![
        Some("alice"),
        Some("bob"),
        Some("carol"),
        Some("dave"),
        None,
    ]));
    let age: ArrayRef = Arc::new(Int64Array::from(vec![
        Some(34),
        Some(28),
        Some(45),
        None,
        Some(28),
    ]));
    let country: ArrayRef = Arc::new(StringArray::from(vec!["IE", "US", "IE", "FR", "US"]));
    let score: ArrayRef = Arc::new(Float64Array::from(vec![1.5, 2.0, 3.5, 4.0, 0.5]));
    let mut tags = ListBuilder::new(StringBuilder::new());
    for t in [&["a", "b"][..], &[], &["c"], &["a"], &[]] {
        for s in t {
            tags.values().append_value(s);
        }
        tags.append(true);
    }
    let tags: ArrayRef = Arc::new(tags.finish());
    let city: ArrayRef = Arc::new(StringArray::from(vec![
        "Dublin", "NYC", "Cork", "Paris", "LA",
    ]));
    let address: ArrayRef = Arc::new(StructArray::from(vec![(
        Arc::new(Field::new("city", DataType::Utf8, false)),
        city,
    )]));
    RecordBatch::try_from_iter([
        ("name", name),
        ("age", age),
        ("country", country),
        ("score", score),
        ("tags", tags),
        ("address", address),
    ])
    .unwrap()
}

fn run_opts(filter: &str, opts: OutputOptions) -> Result<String, String> {
    run_batch(people(), filter, opts)
}

fn run_batch(batch: RecordBatch, filter: &str, opts: OutputOptions) -> Result<String, String> {
    let e = parse(filter).map_err(|e| e.to_string())?;
    let v = eval(&e, Value::from_batch(batch)).map_err(|e| format!("{e:#}"))?;
    let mut out = Vec::new();
    write_value(&v, opts, &mut out).map_err(|e| e.to_string())?;
    Ok(String::from_utf8(out).unwrap())
}

/// Run a filter and return compact JSON lines.
fn run(filter: &str) -> String {
    run_opts(
        filter,
        OutputOptions {
            compact: true,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("{filter}: {e}"))
    .trim_end()
    .to_string()
}

fn run_err(filter: &str) -> String {
    run_opts(filter, OutputOptions::default()).unwrap_err()
}

#[test]
fn identity_and_paths() {
    assert_eq!(
        run(".[0]"),
        r#"{"name":"alice","age":34,"country":"IE","score":1.5,"tags":["a","b"],"address":{"city":"Dublin"}}"#
    );
    assert_eq!(
        run(".name"),
        "\"alice\"\n\"bob\"\n\"carol\"\n\"dave\"\nnull"
    );
    assert_eq!(run(".[] | .address.city | head(2)"), "\"Dublin\"\n\"NYC\"");
    assert_eq!(run(".tags[0]"), "\"a\"\nnull\n\"c\"\n\"a\"\nnull");
    assert_eq!(run(".tags[-1] | head(1)"), "\"b\"");
    assert_eq!(run(".tags | .[]"), "\"a\"\n\"b\"\n\"c\"\n\"a\"");
    assert_eq!(run(".[1:3] | .name"), "\"bob\"\n\"carol\"");
    assert_eq!(run(".[99]"), "null");
}

#[test]
fn select_and_project() {
    assert_eq!(
        run("select(.age > 30) | {name, age}"),
        "{\"name\":\"alice\",\"age\":34}\n{\"name\":\"carol\",\"age\":45}"
    );
    assert_eq!(run("select(.age == null) | .name"), "\"dave\"");
    assert_eq!(
        run(r#"select(.country == "US" and .name != null) | .name"#),
        "\"bob\""
    );
    assert_eq!(
        run(r#"select(.name | test("^[ab]")) | .name"#),
        "\"alice\"\n\"bob\""
    );
    assert_eq!(
        run("{n: .name // \"?\", double: .age * 2} | .[4]"),
        "{\"n\":\"?\",\"double\":56}"
    );
    assert_eq!(
        run("map(select(.score > 3)) | .name"),
        "\"carol\"\n\"dave\""
    );
}

#[test]
fn sorting_and_slicing() {
    assert_eq!(
        run("sort_by(.age) | .name"),
        "\"dave\"\n\"bob\"\nnull\n\"alice\"\n\"carol\""
    );
    assert_eq!(run("sort_by(.age; desc) | first | .name"), "\"carol\"");
    assert_eq!(
        run("sort_by(.country, .score) | .name"),
        "\"dave\"\n\"alice\"\n\"carol\"\nnull\n\"bob\""
    );
    assert_eq!(run("reverse | head(2) | .country"), "\"US\"\n\"FR\"");
    assert_eq!(run("tail(1) | .score"), "0.5");
    assert_eq!(
        run("unique_by(.country) | .country"),
        "\"FR\"\n\"IE\"\n\"US\""
    );
    assert_eq!(run(".age | unique"), "null\n28\n34\n45");
    assert_eq!(run("last | .name"), "null");
    assert_eq!(run("limit(1; .country)"), "\"IE\"");
}

#[test]
fn aggregates() {
    assert_eq!(run("length"), "5");
    assert_eq!(run("count"), "5");
    assert_eq!(run("count(.age)"), "4");
    assert_eq!(run("sum(.age)"), "135");
    assert_eq!(run(".age | max"), "45");
    assert_eq!(run("min(.name)"), "\"alice\"");
    assert_eq!(run("mean(.score)"), "2.3");
    assert_eq!(
        run("{n: count, total: sum(.score)}"),
        "{\"n\":5,\"total\":11.5}"
    );
    assert_eq!(
        run("select(.score > mean(.score)) | .name"),
        "\"carol\"\n\"dave\""
    );
    assert_eq!(
        run("map({name, diff: .score - mean(.score)}) | .[0]"),
        "{\"name\":\"alice\",\"diff\":-0.7999999999999998}"
    );
}

#[test]
fn grouping() {
    assert_eq!(
        run("group_by(.country) | {country, n: count, avg: mean(.score)}"),
        "{\"country\":\"FR\",\"n\":1,\"avg\":4.0}\n{\"country\":\"IE\",\"n\":2,\"avg\":2.5}\n{\"country\":\"US\",\"n\":2,\"avg\":1.25}"
    );
    // jq style
    assert_eq!(
        run("group_by(.country) | map({c: .[0].country, n: length})"),
        "{\"c\":\"FR\",\"n\":1}\n{\"c\":\"IE\",\"n\":2}\n{\"c\":\"US\",\"n\":2}"
    );
    assert_eq!(run("group_by(.country) | length"), "3");
    assert_eq!(
        run("group_by(.country) | select(length > 1) | map(.country)"),
        "\"IE\"\n\"US\""
    );
    assert_eq!(run("group_by(.age) | .[0] | .name"), "\"dave\"");
    assert_eq!(run("group_by(.country) | first | .name"), "\"dave\"");
    assert_eq!(
        run("group_by(.country) | map(sort_by(.score; desc) | first) | .name"),
        "\"dave\"\n\"carol\"\n\"bob\""
    );
    assert_eq!(
        run("group_by(.country) | head(1)"),
        r#"[{"name":"dave","age":null,"country":"FR","score":4.0,"tags":["a"],"address":{"city":"Paris"}}]"#
    );
}

#[test]
fn meta() {
    assert_eq!(
        run("keys"),
        r#"["address","age","country","name","score","tags"]"#
    );
    assert_eq!(
        run("columns"),
        r#"["name","age","country","score","tags","address"]"#
    );
    assert_eq!(run("columns | length"), "6");
    assert_eq!(run("columns | .[1]"), "\"age\"");
    assert_eq!(run("columns | .[] | ascii_upcase | head(1)"), "\"NAME\"");
    assert_eq!(
        run("schema | select(.name == \"tags\") | .type"),
        "\"List(Utf8)\""
    );
}

#[test]
fn raw_and_slurp() {
    let raw = OutputOptions {
        raw: true,
        ..Default::default()
    };
    assert_eq!(run_opts(".country | head(2)", raw).unwrap(), "IE\nUS\n");
    let slurp = OutputOptions {
        slurp: true,
        compact: true,
        ..Default::default()
    };
    assert_eq!(run_opts(".age | head(3)", slurp).unwrap(), "[34,28,45]\n");
}

#[test]
fn table_output() {
    let t = OutputOptions {
        format: Format::Table,
        ..Default::default()
    };
    let out = run_opts("{name, age} | head(2)", t).unwrap();
    assert!(out.contains("| name  | age |"), "{out}");
    assert!(out.contains("| alice | 34  |"), "{out}");
    let out = run_opts(".country | head(1)", t).unwrap();
    assert!(out.contains("| country |"), "{out}");
}

#[test]
fn errors() {
    assert!(run_err(".nope").contains("no field named \"nope\""));
    assert!(run_err(".name + 1").contains("cannot apply `+`"));
    assert!(run_err("frobnicate").contains("unknown function"));
    assert!(run_err("{x: select(.a)}").contains("top level"));
    assert!(run_err(".name | tonumber").contains("cannot parse"));
}

/// Dates and timestamps: 2024-01-15 (a Monday) and 2024-03-10 (a Sunday).
fn times() -> RecordBatch {
    // 2024-01-15T23:30:00Z and 2024-03-10T08:05:09Z
    let secs = [1_705_361_400_i64, 1_710_057_909];
    let day: ArrayRef = Arc::new(Date32Array::from(vec![Some(19737), Some(19792), None]));
    let utc: ArrayRef = Arc::new(
        TimestampSecondArray::from(vec![Some(secs[0]), Some(secs[1]), None]).with_timezone("UTC"),
    );
    let ny: ArrayRef = Arc::new(
        TimestampMillisecondArray::from(vec![Some(secs[0] * 1000), Some(secs[1] * 1000), None])
            .with_timezone("America/New_York"),
    );
    let epoch: ArrayRef = Arc::new(Int64Array::from(vec![Some(secs[0]), Some(secs[1]), None]));
    RecordBatch::try_from_iter([("day", day), ("utc", utc), ("ny", ny), ("epoch", epoch)]).unwrap()
}

fn run_times(filter: &str) -> String {
    let compact = OutputOptions {
        compact: true,
        ..Default::default()
    };
    run_batch(times(), filter, compact)
        .unwrap_or_else(|e| panic!("{filter}: {e}"))
        .trim_end()
        .replace('\n', " ")
}

#[test]
fn date_parts() {
    assert_eq!(run_times(".day | year"), "2024 2024 null");
    assert_eq!(run_times(".day | month"), "1 3 null");
    assert_eq!(run_times(".day | weekday"), "1 0 null");
    assert_eq!(run_times(".day | dayofyear"), "15 70 null");
    assert_eq!(run_times(".day | hour"), "0 0 null");
    assert_eq!(run_times(".utc | hour"), "23 8 null");
    assert_eq!(run_times(".utc | minute"), "30 5 null");
    assert_eq!(run_times(".utc | second"), "0 9 null");
    // Time-zone-aware timestamps give the parts in their own zone: EST (-5) in
    // January, EDT (-4) from 10 March 2024, when daylight saving starts.
    assert_eq!(run_times(".ny | hour"), "18 4 null");
    assert_eq!(run_times(".ny | day"), "15 10 null");
    assert_eq!(
        run_times("group_by(.utc | weekday) | {wd: (.utc | weekday), n: count}"),
        r#"{"wd":null,"n":1} {"wd":0,"n":1} {"wd":1,"n":1}"#
    );
}

#[test]
fn strftime_and_todate() {
    assert_eq!(
        run_times(r#".utc | strftime("%a %d %b %H:%M")"#),
        r#""Mon 15 Jan 23:30" "Sun 10 Mar 08:05" null"#
    );
    assert_eq!(
        run_times(r#".day | strftime("%Y/%m/%d %H:%M")"#),
        r#""2024/01/15 00:00" "2024/03/10 00:00" null"#
    );
    // Numbers are seconds since the epoch, as in jq.
    assert_eq!(
        run_times(r#".epoch | strftime("%Y-%m-%d %H:%M:%S")"#),
        r#""2024-01-15 23:30:00" "2024-03-10 08:05:09" null"#
    );
    // todate (and its jq alias date) prints the instant in UTC.
    let iso = r#""2024-01-15T23:30:00Z" "2024-03-10T08:05:09Z" null"#;
    for f in [
        ".utc | todate",
        ".ny | todate",
        ".epoch | todate",
        ".utc | date",
    ] {
        assert_eq!(run_times(f), iso, "{f}");
    }
    assert_eq!(
        run_times(".day | todate"),
        r#""2024-01-15T00:00:00Z" "2024-03-10T00:00:00Z" null"#
    );
}

#[test]
fn date_errors() {
    let err = |f: &str| run_err(f);
    assert!(err(".name | hour").contains("`hour` expects a date or timestamp, got Utf8"));
    assert!(err(".name | strftime(\"%Y\")").contains("`strftime` expects"));
    let bad = run_batch(
        times(),
        r#".utc | strftime("%Q")"#,
        OutputOptions::default(),
    );
    assert!(bad.unwrap_err().contains("invalid strftime format"));
}

#[test]
fn min_by_max_by() {
    // ages: alice 34, bob 28, carol 45, dave null, (no name) 28
    assert_eq!(run("max_by(.age) | .name"), "\"carol\"");
    // null is the smallest value, as in jq
    assert_eq!(run("min_by(.age) | .name"), "\"dave\"");
    // ties: min_by takes the first, max_by the last
    assert_eq!(run("select(.age == 28) | min_by(.age) | .name"), "\"bob\"");
    assert_eq!(run("select(.age == 28) | max_by(.age) | .name"), "null");
    assert_eq!(run(".score | max_by(.)"), "4.0");
    assert_eq!(run("select(.age > 99) | max_by(.age)"), "null");
    assert_eq!(
        run("group_by(.country) | map(max_by(.score) | {country, score})"),
        r#"{"country":"FR","score":4.0}
{"country":"IE","score":3.5}
{"country":"US","score":2.0}"#
    );
}

#[test]
fn any_all() {
    assert_eq!(
        run("{a: any(.age > 40), b: all(.age > 20)}"),
        r#"{"a":true,"b":false}"#
    );
    // null counts as false
    assert_eq!(run(".age | {a: all, b: any}"), r#"{"a":false,"b":true}"#);
    // over no rows: any is false, all is true
    assert_eq!(
        run("select(.age > 99) | {a: any(.age), b: all(.age)}"),
        r#"{"a":false,"b":true}"#
    );
    // broadcast in select, and per group
    assert_eq!(run("select(any(.age > 40)) | length"), "5");
    assert_eq!(
        run("group_by(.country) | {country, old: any(.age > 40)}"),
        r#"{"country":"FR","old":false}
{"country":"IE","old":true}
{"country":"US","old":false}"#
    );
}

#[test]
fn has_key_or_index() {
    assert_eq!(
        run(r#"first | {a: has("tags"), b: has("nope")}"#),
        r#"{"a":true,"b":false}"#
    );
    assert_eq!(run(r#".address | has("city") | head(1)"#), "true");
    // tags: [a b], [], [c], [a], []
    assert_eq!(run(".tags | has(0)"), "true\nfalse\ntrue\ntrue\nfalse");
    assert_eq!(run(".tags | has(1)"), "true\nfalse\nfalse\nfalse\nfalse");
    assert_eq!(run(".tags | has(-1)"), "false\nfalse\nfalse\nfalse\nfalse");
    assert!(run_err(r#".tags | has("x")"#).contains("needs an integer index"));
    assert!(run_err(".address | has(0)").contains("needs a string key"));
    assert!(run_err(r#".name | has("x")"#).contains("expects an object or an array"));
}

#[test]
fn string_interpolation() {
    assert_eq!(
        run(r#"head(2) | "\(.name) is \(.age)""#),
        "\"alice is 34\"\n\"bob is 28\""
    );
    // null, numbers, lists and objects as in jq's tostring
    assert_eq!(
        run(r#".[3] | "\(.name)|\(.age)|\(.score)|\(.tags)|\(.address)""#),
        r#""dave|null|4.0|[\"a\"]|{\"city\":\"Paris\"}""#
    );
    // nested, aggregates, constant
    assert_eq!(run(r#"first | "<\("[\(.name)]")>""#), r#""<[alice]>""#);
    assert_eq!(
        run(r#""\(count) rows, \(count(.age)) ages""#),
        r#""5 rows, 4 ages""#
    );
    assert_eq!(run(r#""\(1 + 1)" | head(1)"#), r#""2""#);
    // per group, and inside select
    assert_eq!(
        run(r#"group_by(.country) | "\(.country)=\(count)""#),
        "\"FR=1\"\n\"IE=2\"\n\"US=2\""
    );
    assert_eq!(run(r#"select("\(.age)" == "null") | .name"#), "\"dave\"");
    // tostring on nested values gives JSON
    assert_eq!(run(".tags | tostring | head(1)"), r#""[\"a\",\"b\"]""#);
}

#[test]
fn schema_metadata_follows_the_table() {
    let batch = people();
    let schema = batch
        .schema()
        .as_ref()
        .clone()
        .with_metadata([("source", "test")]);
    let batch = batch.with_schema(Arc::new(schema)).unwrap();
    let expected = std::collections::HashMap::from([("source".to_string(), "test".to_string())]);
    let meta_of = |f: &str| {
        eval(&parse(f).unwrap(), Value::from_batch(batch.clone()))
            .unwrap_or_else(|e| panic!("{f}: {e}"))
            .meta()
    };
    for f in [
        ".",
        "select(.age > 30)",
        "sort_by(.age; desc)",
        "head(2) | reverse",
        "unique_by(.country)",
        "max_by(.age)",
        "{name}",
        "map({n: .name})",
        "group_by(.country)",
        "group_by(.country) | {country, n: count}",
        "group_by(.country) | map(max_by(.score))",
    ] {
        assert!(meta_of(f) == expected, "{f}: {:?}", meta_of(f));
    }
    // columns and JSON values are not tables
    for f in [".name", "length", "keys"] {
        assert!(meta_of(f).is_empty(), "{f}");
    }
}

/// The Arrow type of a filter's result (a column, or a table's struct type).
fn type_of(f: &str) -> DataType {
    eval(&parse(f).unwrap(), Value::from_batch(people()))
        .unwrap_or_else(|e| panic!("{f}: {e:#}"))
        .rows()
        .unwrap()
        .data_type()
        .clone()
}

#[test]
fn cast_converts_between_types() {
    assert_eq!(type_of(r#".age | cast("Int8")"#), DataType::Int8);
    assert_eq!(type_of(r#".score | cast("Float32")"#), DataType::Float32);
    assert_eq!(type_of(r#".age | cast("Utf8")"#), DataType::Utf8);
    assert_eq!(
        type_of(r#".country | cast("Dictionary(Int32, Utf8)")"#),
        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
    );
    assert_eq!(run(r#".age | cast("Utf8") | head(2)"#), "\"34\"\n\"28\"");
    // floats are truncated towards zero
    assert_eq!(run(r#".score | cast("Int32")"#), "1\n2\n3\n4\n0");
    assert_eq!(run(r#".score | cast("Decimal128(5, 1)") | head(1)"#), "1.5");
    // strings to numbers, booleans and dates
    assert_eq!(run(r#""42" | cast("Int16")"#), "42");
    assert_eq!(run(r#""true" | cast("Boolean")"#), "true");
    assert_eq!(run(r#""2024-02-29" | cast("Date32") | dayofyear"#), "60");
    // dates and timestamps
    assert_eq!(
        run(r#""2024-02-29" | cast("Date32") | cast("Timestamp(s, \"UTC\")")"#),
        "\"2024-02-29T00:00:00Z\""
    );
    // lists of one type to lists of another
    assert_eq!(
        run(r#"{t: (.tags | cast("List(Utf8)")), a: (.age | cast("Float64"))} | head(1)"#),
        r#"{"t":["a","b"],"a":34.0}"#
    );
    // nulls stay null
    assert_eq!(run(r#".age | cast("Int8") | .[3]"#), "null");
    // a value already of the type is unchanged
    assert_eq!(run(r#".name | cast("Utf8") | head(1)"#), "\"alice\"");
}

#[test]
fn cast_of_objects_and_arrays_to_strings_gives_json() {
    assert_eq!(
        run(r#".tags | cast("Utf8") | head(1)"#),
        r#""[\"a\",\"b\"]""#
    );
    assert_eq!(
        run(r#".address | cast("LargeUtf8") | head(1)"#),
        r#""{\"city\":\"Dublin\"}""#
    );
}

#[test]
fn cast_works_inside_expressions() {
    assert_eq!(
        run(r#"select((.score | cast("Int64")) >= 3) | .name"#),
        "\"carol\"\n\"dave\""
    );
    assert_eq!(run(r#"sum(.score | cast("Int64"))"#), "10");
    assert_eq!(
        run(r#"sort_by(.age | cast("Utf8"); desc) | .name | head(1)"#),
        "\"carol\""
    );
    assert_eq!(
        run(r#"group_by(.country) | {country, s: sum(.score | cast("Int8"))}"#),
        "{\"country\":\"FR\",\"s\":4}\n{\"country\":\"IE\",\"s\":4}\n{\"country\":\"US\",\"s\":2}"
    );
    assert_eq!(run(r#"(.age | cast("Utf8")) + "y" | head(1)"#), "\"34y\"");
    assert_eq!(
        run(r#"map({n: (.age | cast("Int8") * 2)}) | .[0]"#),
        r#"{"n":68}"#
    );
}

#[test]
fn cast_fails_on_values_it_cannot_convert() {
    let e = run_err(r#".name | cast("Int32")"#);
    assert!(e.contains("cannot cast Utf8 to Int32"), "{e}");
    assert!(e.contains("'alice'"), "{e}");
    assert!(e.contains("try_cast"), "{e}");
    let e = run_err(r#"(.age * 10) | cast("Int8")"#);
    assert!(e.contains("Can't cast value 340 to type Int8"), "{e}");
    // types Arrow cannot convert between at all
    let e = run_err(r#".tags | cast("Int32")"#);
    assert!(e.contains("cannot cast List(Utf8) to Int32"), "{e}");
    let e = run_err(r#".score | cast("Date32")"#);
    assert!(e.contains("cannot cast Float64 to Date32"), "{e}");
}

#[test]
fn try_cast_gives_null_instead() {
    assert_eq!(run(r#".name | try_cast("Int32") | .[0]"#), "null");
    assert_eq!(
        run(r#"(.age * 10) | try_cast("Int8")"#),
        "null\nnull\nnull\nnull\nnull"
    );
    assert_eq!(
        run(r#"(.age * 3) | try_cast("Int8")"#),
        "102\n84\nnull\nnull\n84"
    );
    assert_eq!(run(r#""x" | try_cast("Float64")"#), "null");
}

#[test]
fn bad_cast_arguments() {
    for (f, msg) in [
        (r#".age | cast("Intt")"#, "`cast`: Unsupported type 'Intt'"),
        (r#".age | cast(8)"#, "takes an Arrow type name as a string"),
        (
            r#".age | cast(.name)"#,
            "takes an Arrow type name as a string",
        ),
        (
            r#".age | try_cast("int")"#,
            "`try_cast`: Unsupported type 'int'",
        ),
        (r#".age | cast"#, "takes 1 argument(s), got 0"),
        (
            r#".age | cast("Int8"; "Int16")"#,
            "takes 1 argument(s), got 2",
        ),
        (
            r#"cast({age: 8})"#,
            "field `age`: `cast` takes an Arrow type name",
        ),
        (
            r#"cast({nope: "Int8"})"#,
            "no field named \"nope\" to cast (available: name, age",
        ),
        (r#".age | cast({x: "Int8"})"#, "needs objects, got Int64"),
    ] {
        let e = run_err(f);
        assert!(e.contains(msg), "{f}: {e}");
    }
}

#[test]
fn cast_of_named_columns_keeps_the_rest_of_the_table() {
    let batch = people();
    let schema = batch
        .schema()
        .as_ref()
        .clone()
        .with_metadata([("source", "test")]);
    let mut fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
    fields[1] = fields[1]
        .clone()
        .with_metadata(std::collections::HashMap::from([(
            "unit".to_string(),
            "years".to_string(),
        )]));
    let schema = arrow::datatypes::Schema::new(fields).with_metadata(schema.metadata().clone());
    let batch = batch.with_schema(Arc::new(schema)).unwrap();

    let v = eval(
        &parse(r#"cast({age: "Int8", score: "Utf8"})"#).unwrap(),
        Value::from_batch(batch),
    )
    .unwrap();
    assert!(v.is_table());
    assert_eq!(v.meta().get("source").map(String::as_str), Some("test"));
    let DataType::Struct(fields) = v.rows().unwrap().data_type().clone() else {
        panic!()
    };
    let names: Vec<_> = fields.iter().map(|f| f.name().as_str()).collect();
    assert_eq!(
        names,
        ["name", "age", "country", "score", "tags", "address"]
    );
    assert_eq!(fields[1].data_type(), &DataType::Int8);
    assert_eq!(
        fields[1].metadata().get("unit").map(String::as_str),
        Some("years")
    );
    assert_eq!(fields[3].data_type(), &DataType::Utf8);
    assert_eq!(fields[2].data_type(), &DataType::Utf8);

    assert_eq!(
        run(r#"cast({age: "Utf8"}) | .[0] | {name, age}"#),
        r#"{"name":"alice","age":"34"}"#
    );
    // and on objects (struct values)
    assert_eq!(
        run(r#".address | cast({city: "Dictionary(Int8, Utf8)"}) | head(1)"#),
        r#"{"city":"Dublin"}"#
    );
    // try_cast makes the field nullable when it introduces nulls
    let v = eval(
        &parse(r#"try_cast({name: "Int8"})"#).unwrap(),
        Value::from_batch(people()),
    )
    .unwrap();
    let DataType::Struct(fields) = v.rows().unwrap().data_type().clone() else {
        panic!()
    };
    assert!(fields[0].is_nullable());
}

#[test]
fn cast_column_keeps_its_name() {
    for f in [r#".age | cast("Int8")"#, r#".age | try_cast("Utf8")"#] {
        let v = eval(&parse(f).unwrap(), Value::from_batch(people())).unwrap();
        let Value::Column { name, .. } = v else {
            panic!("{f}: not a column")
        };
        assert_eq!(name, "age", "{f}");
    }
}

/// Column names of a filter's table result, in order.
fn names_of(f: &str) -> Vec<String> {
    let DataType::Struct(fields) = type_of(f) else {
        panic!("{f}: not a table")
    };
    fields.iter().map(|f| f.name().clone()).collect()
}

#[test]
fn rename_named_columns() {
    assert_eq!(
        names_of(r#"rename({name: "who", score: "points"})"#),
        ["who", "age", "country", "points", "tags", "address"]
    );
    assert_eq!(
        run(r#"rename({name: "who"}) | .[0] | {who, age}"#),
        r#"{"who":"alice","age":34}"#
    );
    // all at once: a swap works, and so does a chain a -> b, b -> c
    assert_eq!(
        run(r#"rename({name: "age", age: "name"}) | .[0] | {name, age}"#),
        r#"{"name":34,"age":"alice"}"#
    );
    assert_eq!(
        names_of(r#"rename({name: "age", age: "years"})"#),
        ["age", "years", "country", "score", "tags", "address"]
    );
    // renaming to the same name, or with an empty map, changes nothing
    assert_eq!(
        names_of(r#"rename({name: "name"})"#),
        names_of("rename({})")
    );
    // names that need quoting
    assert_eq!(
        run(r#"rename({"name": "full name"}) | .[0] | ."full name""#),
        "\"alice\""
    );
}

#[test]
fn rename_with_a_function_of_the_name() {
    assert_eq!(
        names_of("rename(ascii_upcase)"),
        ["NAME", "AGE", "COUNTRY", "SCORE", "TAGS", "ADDRESS"]
    );
    assert_eq!(
        names_of(r#"rename("c_" + .)"#),
        [
            "c_name",
            "c_age",
            "c_country",
            "c_score",
            "c_tags",
            "c_address"
        ]
    );
    assert_eq!(
        names_of(r#"rename(if . == "age" then "years" else . end)"#),
        ["name", "years", "country", "score", "tags", "address"]
    );
    assert_eq!(
        names_of(r#"rename(sub("e"; "E"))"#),
        ["namE", "agE", "country", "scorE", "tags", "addrEss"]
    );
}

#[test]
fn rename_keeps_values_types_order_and_metadata() {
    let batch = people();
    let schema = batch
        .schema()
        .as_ref()
        .clone()
        .with_metadata([("source", "test")]);
    let mut fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
    fields[1] = fields[1]
        .clone()
        .with_metadata(std::collections::HashMap::from([(
            "unit".to_string(),
            "years".to_string(),
        )]))
        .with_nullable(true);
    fields[2] = fields[2].clone().with_nullable(false);
    let schema = arrow::datatypes::Schema::new(fields).with_metadata(schema.metadata().clone());
    let batch = batch.with_schema(Arc::new(schema)).unwrap();
    let before = Value::from_batch(batch.clone());

    let after = eval(
        &parse(r#"rename({age: "years", country: "cc"})"#).unwrap(),
        before.clone(),
    )
    .unwrap();
    assert!(after.is_table());
    assert_eq!(after.meta(), before.meta());
    let (DataType::Struct(b), DataType::Struct(a)) = (
        before.rows().unwrap().data_type().clone(),
        after.rows().unwrap().data_type().clone(),
    ) else {
        panic!()
    };
    for (fb, fa) in b.iter().zip(a.iter()) {
        assert_eq!(fb.data_type(), fa.data_type());
        assert_eq!(fb.is_nullable(), fa.is_nullable());
        assert_eq!(fb.metadata(), fa.metadata());
    }
    assert_eq!(a[1].name(), "years");
    assert_eq!(
        a[1].metadata().get("unit").map(String::as_str),
        Some("years")
    );
    // the values are the same arrays
    let (bs, as_) = (
        before.rows().unwrap().as_struct(),
        after.rows().unwrap().as_struct(),
    );
    for (cb, ca) in bs.columns().iter().zip(as_.columns()) {
        assert_eq!(cb.to_data(), ca.to_data());
    }
}

#[test]
fn rename_inside_pipelines() {
    assert_eq!(
        run(r#"rename({country: "cc"}) | select(.cc == "IE") | sort_by(.age; desc) | .name"#),
        "\"carol\"\n\"alice\""
    );
    assert_eq!(
        run(r#"select(.age > 30) | rename({name: "n"}) | {n}"#),
        "{\"n\":\"alice\"}\n{\"n\":\"carol\"}"
    );
    // on objects (struct columns)
    assert_eq!(
        run(r#".address | rename({city: "town"}) | head(1)"#),
        r#"{"town":"Dublin"}"#
    );
    assert_eq!(
        run(r#"{name, where: (.address | rename({city: "town"}))} | .[0]"#),
        r#"{"name":"alice","where":{"town":"Dublin"}}"#
    );
    // and after group_by, keeping the groups
    assert_eq!(
        run(r#"group_by(.country) | rename({country: "cc"}) | {cc, n: count}"#),
        "{\"cc\":\"FR\",\"n\":1}\n{\"cc\":\"IE\",\"n\":2}\n{\"cc\":\"US\",\"n\":2}"
    );
    assert_eq!(
        run(r#"group_by(.country) | cast({age: "Utf8"}) | {country, a: max(.age)}"#),
        "{\"country\":\"FR\",\"a\":null}\n{\"country\":\"IE\",\"a\":\"45\"}\n{\"country\":\"US\",\"a\":\"28\"}"
    );
}

#[test]
fn rename_errors() {
    for (f, msg) in [
        (
            r#"rename({nope: "x"})"#,
            "no field named \"nope\" to rename (available: name, age, country, score, tags, address)",
        ),
        (
            r#"rename({name: "age"})"#,
            "`rename` would give two fields the name \"age\" (\"name\" and \"age\")",
        ),
        (
            r#"rename({name: "x", age: "x"})"#,
            "`rename` would give two fields the name \"x\" (\"name\" and \"age\")",
        ),
        (
            r#"rename({name: ""})"#,
            "cannot give \"name\" an empty name",
        ),
        (
            r#"rename({name: 1})"#,
            "`rename` takes an object of new names as strings",
        ),
        (
            r#"rename({name: .age})"#,
            "`rename` takes an object of new names as strings",
        ),
        (
            r#".age | rename({a: "b"})"#,
            "`rename` needs objects (a table, or a column of objects), got Int64",
        ),
        (
            "rename(length)",
            "`rename(f)` must give a string for each name, got Int64",
        ),
        (r#"rename("x")"#, "would give two fields the name \"x\""),
        (
            r#"rename(if . == "age" then null else . end)"#,
            "got null for \"age\"",
        ),
        ("rename", "`rename` takes 1 argument(s), got 0"),
        (
            r#"rename({a: "b"}; 1)"#,
            "`rename` takes 1 argument(s), got 2",
        ),
    ] {
        let e = run_err(f);
        assert!(e.contains(msg), "{f}: {e}");
    }
}

#[test]
fn renamed_column_keeps_its_name() {
    let v = eval(
        &parse(r#".address | rename({city: "town"})"#).unwrap(),
        Value::from_batch(people()),
    )
    .unwrap();
    let Value::Column { name, .. } = v else {
        panic!("not a column")
    };
    assert_eq!(name, "address");
}

/// `people()` with schema metadata, and field metadata on `name`, `age` and
/// the nested `address.city`.
fn people_meta() -> Value {
    use arrow::datatypes::Schema;
    use std::collections::HashMap;
    let meta = |pairs: &[(&str, &str)]| -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    };
    let batch = people();
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    fields[0] = fields[0].clone().with_metadata(meta(&[("pii", "true")]));
    fields[1] = fields[1].clone().with_metadata(meta(&[("unit", "years")]));
    let address = batch.column(5).as_struct();
    let city = Field::new("city", DataType::Utf8, false).with_metadata(meta(&[("lang", "en")]));
    let address = StructArray::new(
        vec![Arc::new(city)].into(),
        address.columns().to_vec(),
        None,
    );
    fields[5] = fields[5]
        .clone()
        .with_data_type(address.data_type().clone());
    let mut columns = batch.columns().to_vec();
    columns[5] = Arc::new(address);
    let schema = Schema::new(fields).with_metadata(meta(&[("source", "test"), ("version", "1")]));
    Value::from_batch(RecordBatch::try_new(Arc::new(schema), columns).unwrap())
}

fn eval_meta(f: &str) -> Result<Value, String> {
    eval(&parse(f).unwrap(), people_meta()).map_err(|e| format!("{e:#}"))
}

/// Compact JSON of a filter's result on `people_meta()`.
fn run_meta(f: &str) -> String {
    let v = eval_meta(f).unwrap_or_else(|e| panic!("{f}: {e}"));
    let mut out = Vec::new();
    write_value(
        &v,
        OutputOptions {
            compact: true,
            ..Default::default()
        },
        &mut out,
    )
    .unwrap();
    String::from_utf8(out).unwrap().trim_end().to_string()
}

/// The field metadata a column result carries (what `-o arrow` writes).
fn column_meta(f: &str) -> String {
    match eval_meta(f).unwrap_or_else(|e| panic!("{f}: {e}")) {
        Value::Column { field, .. } => field
            .map(|f| format!("{:?}", f.metadata()))
            .unwrap_or_else(|| "none".into()),
        _ => panic!("{f}: not a column"),
    }
}

#[test]
fn metadata_is_shown() {
    assert_eq!(run_meta("metadata"), r#"{"source":"test","version":"1"}"#);
    assert_eq!(
        run_meta("field_metadata"),
        r#"{"name":{"pii":"true"},"age":{"unit":"years"},"country":{},"score":{},"tags":{},"address":{}}"#
    );
    assert_eq!(run_meta(".age | metadata"), r#"{"unit":"years"}"#);
    assert_eq!(run_meta(".score | metadata"), "{}");
    assert_eq!(run_meta(".address.city | metadata"), r#"{"lang":"en"}"#);
    assert_eq!(
        run_meta(".address | field_metadata"),
        r#"{"city":{"lang":"en"}}"#
    );
    assert_eq!(
        run_meta(r#"schema | select(.name == "age") | .metadata"#),
        r#"{"unit":"years"}"#
    );
    assert_eq!(run_meta(".score | schema | .metadata"), "{}");
    // a table without any
    assert_eq!(run("metadata"), "{}");
}

#[test]
fn set_and_clear_table_metadata() {
    assert_eq!(
        run_meta(r#"set_metadata({owner: "ops", version: null}) | metadata"#),
        r#"{"owner":"ops","source":"test"}"#
    );
    assert_eq!(
        run_meta(r#"set_metadata({version: 2, draft: true, ratio: 0.5}) | metadata"#),
        r#"{"draft":"true","ratio":"0.5","source":"test","version":"2"}"#
    );
    assert_eq!(
        run_meta("set_metadata({}) | metadata"),
        r#"{"source":"test","version":"1"}"#
    );
    assert_eq!(
        run_meta(r#"set_metadata({nope: null}) | metadata"#),
        r#"{"source":"test","version":"1"}"#
    );
    assert_eq!(run_meta("clear_metadata | metadata"), "{}");
    // the fields are untouched
    assert_eq!(
        run_meta("clear_metadata | .age | metadata"),
        r#"{"unit":"years"}"#
    );
    // and the result is still the same table
    assert_eq!(
        run_meta(r#"set_metadata({a: "b"}) | select(.age > 30) | .name"#),
        "\"alice\"\n\"carol\""
    );
}

#[test]
fn set_and_clear_column_metadata() {
    assert_eq!(
        run_meta(r#".age | set_metadata({unit: "months", src: "form"}) | metadata"#),
        r#"{"src":"form","unit":"months"}"#
    );
    assert_eq!(run_meta(".age | clear_metadata | metadata"), "{}");
    // a computed column starts without any, and can be given some
    assert_eq!(run_meta(".age * 12 | metadata"), "{}");
    assert_eq!(
        run_meta(r#"(.age * 12) | set_metadata({unit: "months"}) | metadata"#),
        r#"{"unit":"months"}"#
    );
    assert_eq!(
        column_meta(r#".age * 12 | set_metadata({unit: "months"}) | head(2)"#),
        r#"{"unit": "months"}"#
    );
}

#[test]
fn set_and_clear_field_metadata() {
    assert_eq!(
        run_meta(
            r#"set_field_metadata({age: {unit: null, scale: 1}, score: {unit: "points"}, name: null}) | field_metadata"#
        ),
        r#"{"name":{},"age":{"scale":"1"},"country":{},"score":{"unit":"points"},"tags":{},"address":{}}"#
    );
    assert_eq!(
        run_meta("clear_field_metadata | field_metadata"),
        r#"{"name":{},"age":{},"country":{},"score":{},"tags":{},"address":{}}"#
    );
    // schema metadata is untouched
    assert_eq!(
        run_meta("clear_field_metadata | metadata"),
        r#"{"source":"test","version":"1"}"#
    );
    // on the fields of a column of objects
    assert_eq!(
        run_meta(r#".address | set_field_metadata({city: {lang: "ga"}}) | .city | metadata"#),
        r#"{"lang":"ga"}"#
    );
    // the values are untouched
    assert_eq!(
        run_meta(
            r#"clear_field_metadata | set_field_metadata({age: {a: "b"}}) | .[0] | {name, age}"#
        ),
        r#"{"name":"alice","age":34}"#
    );
}

#[test]
fn field_metadata_follows_the_columns_that_read_it() {
    let years = r#"{"unit": "years"}"#;
    let en = r#"{"lang": "en"}"#;
    for f in [
        ".age",
        ".age | head(2)",
        ".age | select(. > 30)",
        ".age | sort",
        ".age | reverse",
        "select(.age > 30) | .age",
        "sort_by(.age) | .age",
        r#".age | cast("Int8")"#,
        r#".age | try_cast("Utf8")"#,
        ". | .age",
        "group_by(.country) | .age",
    ] {
        assert_eq!(column_meta(f), years, "{f}");
    }
    for f in [
        ".address.city",
        ".address | .city",
        "head(1) | .address.city",
    ] {
        assert_eq!(column_meta(f), en, "{f}");
    }
    for f in [
        ".age * 2",
        ".age + 0",
        "max(.age)",
        ".age | tostring",
        ".tags | .[]",
        "length",
        r#".age // 0"#,
    ] {
        assert!(
            matches!(column_meta(f).as_str(), "none" | "{}"),
            "{f}: {}",
            column_meta(f)
        );
    }
}

#[test]
fn objects_keep_the_field_metadata_of_what_they_copy() {
    let v =
        eval_meta(r#"{age, a: .age, c: .address.city, y: (.age | cast("Int8")), x: (.age * 2)}"#)
            .unwrap();
    let DataType::Struct(fields) = v.rows().unwrap().data_type().clone() else {
        panic!()
    };
    let unit = |i: usize| fields[i].metadata().get("unit").cloned();
    assert_eq!(unit(0).as_deref(), Some("years"));
    assert_eq!(unit(1).as_deref(), Some("years"));
    assert_eq!(
        fields[2].metadata().get("lang").map(String::as_str),
        Some("en")
    );
    assert_eq!(unit(3).as_deref(), Some("years"));
    assert!(fields[4].metadata().is_empty());
    // and a group's key
    let v = eval_meta("group_by(.name) | {name, n: count}").unwrap();
    let DataType::Struct(fields) = v.rows().unwrap().data_type().clone() else {
        panic!()
    };
    assert_eq!(
        fields[0].metadata().get("pii").map(String::as_str),
        Some("true")
    );
    assert!(fields[1].metadata().is_empty());
}

#[test]
fn metadata_functions_after_group_by() {
    assert_eq!(
        run_meta(r#"group_by(.country) | set_metadata({grouped: true}) | {country, n: count}"#),
        "{\"country\":\"FR\",\"n\":1}\n{\"country\":\"IE\",\"n\":2}\n{\"country\":\"US\",\"n\":2}"
    );
    assert_eq!(
        run_meta(r#"group_by(.country) | set_metadata({g: 1}) | metadata"#),
        r#"{"g":"1","source":"test","version":"1"}"#
    );
    let v =
        eval_meta(r#"group_by(.country) | set_metadata({g: 1}) | {country, n: count}"#).unwrap();
    assert_eq!(v.meta().get("g").map(String::as_str), Some("1"));
    assert_eq!(
        run_meta(r#"group_by(.country) | set_field_metadata({country: {k: "v"}}) | length"#),
        "3"
    );
}

#[test]
fn metadata_errors() {
    for (f, msg) in [
        (
            r#"set_metadata("x")"#,
            "`set_metadata` takes an object of keys and string values",
        ),
        (
            r#"set_metadata({a: .name})"#,
            "the value of \"a\" must be a literal string, number or boolean, or null",
        ),
        (
            r#"set_metadata({a: {b: "c"}})"#,
            "the value of \"a\" must be a literal",
        ),
        ("set_metadata", "`set_metadata` takes 1 argument(s), got 0"),
        ("metadata(1)", "`metadata` takes 0 argument(s), got 1"),
        (
            r#"set_field_metadata({nope: {a: "b"}})"#,
            "no column named \"nope\" (available: name, age, country, score, tags, address)",
        ),
        (
            r#"set_field_metadata({name: "x"})"#,
            "(for column \"name\"; `name: null` removes all its metadata)",
        ),
        (r#"set_field_metadata("x")"#, "takes an object of columns"),
        (
            ".age | field_metadata",
            "`field_metadata` needs a table or a column of objects, got a column of type Int64",
        ),
        (
            ".age | clear_field_metadata",
            "needs a table or a column of objects",
        ),
        (
            "keys | metadata",
            "`metadata` needs a table or a column, not a JSON value",
        ),
        ("select(metadata)", "`metadata` operates on whole tables"),
        ("{m: metadata}", "`metadata` operates on whole tables"),
    ] {
        let e = eval_meta(f)
            .err()
            .unwrap_or_else(|| panic!("{f}: no error"));
        assert!(e.contains(msg), "{f}: {e}");
    }
}

#[test]
fn describe_every_column() {
    assert_eq!(
        run("describe"),
        [
            r#"{"name":"name","type":"Utf8","count":4,"nulls":1,"min":"alice","max":"dave"}"#,
            r#"{"name":"age","type":"Int64","count":4,"nulls":1,"min":"28","max":"45"}"#,
            r#"{"name":"country","type":"Utf8","count":5,"nulls":0,"min":"FR","max":"US"}"#,
            r#"{"name":"score","type":"Float64","count":5,"nulls":0,"min":"0.5","max":"4.0"}"#,
            r#"{"name":"tags","type":"List(Utf8)","count":5,"nulls":0,"min":"[]","max":"[\"c\"]"}"#,
            r#"{"name":"address","type":"Struct(\"city\": non-null Utf8)","count":5,"nulls":0,"min":"{\"city\":\"Cork\"}","max":"{\"city\":\"Paris\"}"}"#,
        ]
        .join("\n")
    );
}

#[test]
fn describe_a_column_and_a_selection() {
    assert_eq!(
        run(".age | describe"),
        r#"{"name":"age","type":"Int64","count":4,"nulls":1,"min":"28","max":"45"}"#
    );
    assert_eq!(
        run("select(.country == \"US\") | describe | select(.name == \"name\")"),
        r#"{"name":"name","type":"Utf8","count":1,"nulls":1,"min":"bob","max":"bob"}"#
    );
    // no rows: counts are zero and there is no min or max
    assert_eq!(
        run("select(.age > 100) | describe | .[0]"),
        r#"{"name":"name","type":"Utf8","count":0,"nulls":0,"min":null,"max":null}"#
    );
    // and it is a table like any other
    assert_eq!(
        run("describe | select(.nulls > 0) | .name"),
        "\"name\"\n\"age\""
    );
}

#[test]
fn min_and_max_order_every_type() {
    // structs, which Arrow cannot sort, are ordered field by field
    assert_eq!(
        run("{a: min(.address), b: max(.address)}"),
        r#"{"a":{"city":"Cork"},"b":{"city":"Paris"}}"#
    );
    // a column with no values
    assert_eq!(
        run("select(.age > 100) | {a: min(.age), b: max(.name)}"),
        r#"{"a":null,"b":null}"#
    );
    assert_eq!(run("{a: min(null)}"), r#"{"a":null}"#);
    // dictionaries by their values in use
    assert_eq!(
        run(
            r#"select(.country != "FR") | {a: min(.country | cast("Dictionary(Int8, Utf8)")), b: max(.country | cast("Dictionary(Int8, Utf8)"))}"#
        ),
        r#"{"a":"IE","b":"US"}"#
    );
}

#[test]
fn describe_errors() {
    for (f, msg) in [
        ("describe(1)", "`describe` takes 0 argument(s), got 1"),
        (
            "keys | describe",
            "`describe` needs a table or a column, not a JSON array or object",
        ),
        (
            "group_by(.country) | describe",
            "is not supported after `group_by`",
        ),
        ("select(describe)", "operates on whole tables"),
    ] {
        let e = run_err(f);
        assert!(e.contains(msg), "{f}: {e}");
    }
}
