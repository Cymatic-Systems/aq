//! End-to-end evaluator tests on an in-memory table.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, Date32Array, Float64Array, Int64Array, ListBuilder, RecordBatch, StringArray,
    StringBuilder, StructArray, TimestampMillisecondArray, TimestampSecondArray,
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
